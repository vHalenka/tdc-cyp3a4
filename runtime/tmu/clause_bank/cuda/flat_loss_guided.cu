#include <cooperative_groups.h>

namespace cg = cooperative_groups;

extern "C" {
__device__ uint2 flat_loss_half_table[4 * 256];

__global__ void flat_loss_build_half_table()
{
    int entry = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned state = (unsigned)(entry % 256) << (8 * (entry / 256));
    unsigned upper_bits = 0;
    for (int bit = 0; bit < 32; ++bit)
        upper_bits |= (graph_random(state) >> 31) << bit;
    flat_loss_half_table[entry] = make_uint2(upper_bits, state);
}
}

__device__ unsigned loss_flat_half_mask(unsigned &state, const uint2 *table)
{
    // Xorshift is linear over GF(2). Combine the four byte transitions
    // to recover the same 32 upper bits and the exact successor state.
    uint2 a = __ldg(table + (state & 255));
    uint2 b = __ldg(table + 256 + ((state >> 8) & 255));
    uint2 c = __ldg(table + 512 + ((state >> 16) & 255));
    uint2 d = __ldg(table + 768 + (state >> 24));
    state = a.y ^ b.y ^ c.y ^ d.y;
    return ~(a.x ^ b.x ^ c.x ^ d.x);
}

__device__ bool loss_flat_match(const unsigned *clause, const unsigned *patch,
    const unsigned *literals, int chunks, int bits)
{
    for (int k = 0; k < chunks; ++k)
        if (clause[k * bits + bits - 1] & literals[k] & ~patch[k]) return false;
    return true;
}

__device__ int loss_flat_fire(const unsigned *clause, const unsigned *x,
    const unsigned *literals, int chunks, int bits, int patches)
{
    for (int p = 0; p < patches; ++p)
        if (loss_flat_match(clause, x + (size_t)p * chunks, literals, chunks, bits)) return 1;
    return 0;
}

__device__ void loss_flat_pack_mask(const unsigned *clause, const unsigned *literals,
    unsigned *masks, int *addresses, int *counts, int c, int clauses, int chunks, int bits)
{
    int count = 0;
    for (int k = 0; k < chunks; ++k) {
        unsigned included = clause[k * bits + bits - 1] & literals[k];
        if (!included) continue;
        size_t at = (size_t)count++ * clauses + c;
        masks[at] = included;
        addresses[at] = k;
    }
    counts[c] = count;
}

extern "C" __global__ void flat_loss_pack_masks(const unsigned *ta, const unsigned *literals,
    unsigned *masks, int *addresses, int *counts, int clauses, int chunks, int bits)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < clauses)
        loss_flat_pack_mask(ta + (size_t)c * chunks * bits, literals,
                            masks, addresses, counts, c, clauses, chunks, bits);
}

template<int Shift, unsigned Mask>
__device__ unsigned loss_flat_transpose_step(unsigned value, int lane)
{
    unsigned other = __shfl_xor_sync(0xffffffffu, value, Shift);
    return lane & Shift ? (value & ~Mask) | ((other & ~Mask) >> Shift)
                        : (value & Mask) | ((other & Mask) << Shift);
}

extern "C" __global__ void flat_loss_pack_patches(const unsigned *input, const int *order,
    unsigned *bitmaps, int samples, int patches, int chunks)
{
    size_t tile = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31, words = (patches - 1) / 32 + 1;
    size_t sample = tile / ((size_t)words * chunks);
    if (sample >= (size_t)samples) return;
    int word = tile / chunks % words, chunk = tile % chunks;
    int patch = word * 32 + lane;
    unsigned value = patch < patches ? input[((size_t)order[sample] * patches + patch) * chunks + chunk] : 0;
    value = loss_flat_transpose_step<1, 0x55555555u>(value, lane);
    value = loss_flat_transpose_step<2, 0x33333333u>(value, lane);
    value = loss_flat_transpose_step<4, 0x0f0f0f0fu>(value, lane);
    value = loss_flat_transpose_step<8, 0x00ff00ffu>(value, lane);
    value = loss_flat_transpose_step<16, 0x0000ffffu>(value, lane);
    bitmaps[(size_t)tile * 32 + lane] = value;
}

struct LossPatchBitmap {
    const unsigned *row, *masks;
    const int *addresses;
    int count, clause, clauses, chunks, patches;

    __device__ unsigned matches(int word) const
    {
        const unsigned *tile = row + (size_t)word * chunks * 32;
        int valid = patches - word * 32;
        unsigned common = valid < 32 ? (1u << valid) - 1 : 0xffffffffu;
        for (int k = 0; common && k < count; ++k) {
            size_t at = (size_t)k * clauses + clause;
            const unsigned *literals = tile + addresses[at] * 32;
            for (unsigned mask = masks[at]; common && mask; mask &= mask - 1)
                common &= literals[__ffs(mask) - 1];
        }
        return common;
    }

    __device__ bool fires() const
    {
        for (int word = 0; word <= (patches - 1) / 32; ++word)
            if (matches(word)) return true;
        return false;
    }

    __device__ int select(GraphRandom &random) const
    {
        unsigned count = 0;
        int chosen = -1;
        for (int word = 0; word <= (patches - 1) / 32; ++word) {
            for (unsigned found = matches(word); found; found &= found - 1) {
                ++count;
                if (count == 1 || graph_random(random) % count == 0)
                    chosen = word * 32 + __ffs(found) - 1;
            }
        }
        return chosen;
    }
};

__device__ bool loss_flat_sparse_match(const unsigned *x, const unsigned *masks,
    const int *addresses, int count, int c, int clauses)
{
    for (int k = 0; k < count; ++k) {
        size_t at = (size_t)k * clauses + c;
        if (masks[at] & ~x[addresses[at]]) return false;
    }
    return true;
}

__device__ bool loss_flat_draw_under(unsigned draw, float probability)
{
    // r / 2^32 < p is equivalent to r < ceil(p * 2^32).
    return probability >= 1 || draw < __float2uint_ru(probability * 4294967296.0f);
}

template<bool Cached>
__device__ bool loss_flat_feedback(unsigned *clause, const unsigned *x, const unsigned *literals,
    GraphRandom &random, int firing, int type, int chunks, int bits, int patches,
    int max_included, bool boost, float inv_s, const uint2 *half_table, unsigned filter,
    const LossPatchBitmap &bitmap)
{
    int included = 0, chosen = -1;
    if (firing && type > 0 && (!Cached || max_included < (chunks - 1) * 32 + __popc(filter))) {
        for (int k = 0; k < chunks; ++k) {
            unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
            included += __popc(clause[k * bits + bits - 1] & valid);
        }
    }
    if (firing && (type < 0 || included <= max_included)) {
        if (Cached && patches == 1) {
            // The single patch already matched, and selection would draw no RNG.
            chosen = 0;
        } else if (bitmap.row) {
            chosen = bitmap.select(random);
        } else {
            unsigned count = 0;
            for (int p = 0; p < patches; ++p) {
                if (!loss_flat_match(clause, x + (size_t)p * chunks, literals, chunks, bits)) continue;
                ++count;
                if (count == 1 || graph_random(random) % count == 0) chosen = p;
            }
        }
    }
    bool changed = false;
    for (int k = 0; k < chunks; ++k) {
        unsigned *plane = clause + k * bits;
        unsigned active = literals[k];
        unsigned xi = chosen < 0 ? 0u : x[(size_t)chosen * chunks + k];
        unsigned inc = 0, dec = 0;
        if (type < 0) {
            inc = active & ~xi;
        } else {
            unsigned mask;
            if (inv_s >= 1) {
                mask = active;
            } else if (half_table && active == 0xffffffffu) {
                mask = loss_flat_half_mask(random, half_table);
            } else if (Cached && active == 0xffffffffu) {
                mask = 0;
                #pragma unroll 4
                for (int bit = 0; bit < 32; ++bit)
                    mask |= (unsigned)loss_flat_draw_under(graph_random(random), inv_s) << bit;
            } else {
                mask = 0;
                for (unsigned remaining = active; remaining; remaining &= remaining - 1) {
                    if (loss_flat_draw_under(graph_random(random), inv_s))
                        mask |= remaining & -remaining;
                }
            }
            inc = active & xi & (boost ? 0xffffffffu : ~mask);
            dec = mask & ~xi;
        }
        if (!(inc | dec)) continue;
        unsigned previous = plane[bits - 1];
        if (bits == 8) {
            tc_update_disjoint<8>(plane, inc, dec);
        } else {
            if (inc) graph_inc(plane, inc, bits);
            if (dec) graph_dec(plane, dec, bits);
        }
        changed |= ((previous ^ plane[bits - 1]) & active) != 0;
    }
    return changed;
}

__device__ float loss_flat_feedback_bound(const float *weights, int c, int clauses, int classes,
    int label, int mode, float alpha, float beta, const float2 *extrema)
{
    // Categorical CE changes by at most the maximum logit displacement
    // relative to the target. Each independent CE is 1-Lipschitz. For
    // SCE, |p' - p| <= |log(p') - log(p)|. The bound is on |delta loss|.
    float bound = 0.0f;
    float scale = 2.0f / clauses;
    if (mode < 2) {
        float target = weights[(size_t)label * clauses + c];
        if (extrema) {
            const float2 range = extrema[c];
            bound = fmaxf(0.0f, fmaxf(fabsf(range.x - target), fabsf(range.y - target)));
        } else {
            for (int j = 0; j < classes; ++j)
                bound = fmaxf(bound, fabsf(weights[(size_t)j * clauses + c] - target));
        }
        if ((fabsf(target) + bound) * scale >= 0.5f) return CUDART_INF_F;
        if (mode == 1) bound *= alpha + beta;
    } else {
        for (int j = 0; j < classes; ++j) bound += fabsf(weights[(size_t)j * clauses + c]);
        if (bound * scale >= 0.5f) return CUDART_INF_F;
    }
    return bound * scale;
}

extern "C" __global__ void flat_loss_weight_extrema(const float *weights, float2 *extrema,
    int classes, int clauses)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= clauses) return;
    float lo = CUDART_INF_F, hi = -CUDART_INF_F;
    for (int j = 0; j < classes; ++j) {
        float w = weights[(size_t)j * clauses + c];
        lo = fminf(lo, w);
        hi = fmaxf(hi, w);
    }
    extrema[c] = make_float2(lo, hi);
}

__device__ void loss_flat_statistics(float *stats, const int *targets,
    int classes, int label, int mode, float alpha, float beta,
    float gamma_pos, float gamma_neg, float clip)
{
    float *prob = stats, *gradient = stats + classes;
    float *loss = stats + 2 * classes, *logits = stats + 3 * classes;
    if (mode == 4) {
        gradient[0] = logits[0] - reinterpret_cast<const float *>(targets)[0];
    } else if (mode < 2) {
        float maximum = -CUDART_INF_F;
        for (int j = 0; j < classes; ++j) maximum = fmaxf(maximum, logits[j]);
        float total = 0;
        for (int j = 0; j < classes; ++j) {
            logits[j] -= maximum;
            prob[j] = expf(logits[j]);
            total += prob[j];
        }
        float inverse = 1.0f / total;
        float factor = mode == 0 ? 1.0f : alpha + beta * prob[label] * inverse;
        for (int j = 0; j < classes; ++j) {
            prob[j] *= inverse;
            gradient[j] = factor * (prob[j] - (j == label));
        }
        loss[0] = logf(total);
    } else {
        for (int j = 0; j < classes; ++j) {
            bool target = targets[j] != 0;
            if (mode == 3) {
                prob[j] = 1.0f / (1.0f + expf(-logits[j]));
                loss[j] = graph_loss_asl(logits[j], target, gamma_pos, gamma_neg, clip, gradient + j);
            } else {
                float z = target ? -logits[j] : logits[j];
                loss[j] = graph_loss_softplus(z);
                gradient[j] = (target ? -1.0f : 1.0f) / (1.0f + expf(-z));
            }
        }
    }
}

__device__ void loss_flat_prepare(float *stats, const float *partial, const int *targets,
    int classes, int clauses, int blocks, int label, int mode, float alpha, float beta,
    float gamma_pos, float gamma_neg, float clip)
{
    float *logits = stats + 3 * classes;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    for (int j = warp; j < classes; j += 4) {
        float sum = 0;
        for (int block = lane; block < blocks; block += 32) sum += partial[j * blocks + block];
        for (int shift = 16; shift; shift >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, shift);
        if (!lane) logits[j] = sum * (2.0f / clauses);
    }
    __syncthreads();
    if (!threadIdx.x)
        loss_flat_statistics(stats, targets, classes, label, mode, alpha, beta, gamma_pos, gamma_neg, clip);
}

#define FLAT_LOSS_EPOCH_PARAMS unsigned *ta, const unsigned *input, \
    const int *order, const int *labels, const unsigned *literals, const unsigned char *active, \
    float *weights, GraphRandom *rng, unsigned char *firing, float *partial, float *stats, \
    unsigned *masks, int *addresses, int *counts, const unsigned *bitmaps, const uint2 *half_table, float2 *extrema, \
    int samples, int clauses, int classes, int chunks, int bits, int patches, \
    int max_included, int boost, int mode, unsigned filter, \
    float inv_s, float learning_rate, float feedback_rate, float type_i_p, float type_ii_p, \
    float alpha, float beta, float gamma_pos, float gamma_neg, float clip
#define FLAT_LOSS_EPOCH_ARGS ta, input, order, labels, literals, active, weights, rng, firing, \
    partial, stats, masks, addresses, counts, bitmaps, half_table, extrema, samples, clauses, classes, \
    chunks, bits, patches, max_included, boost, mode, filter, inv_s, learning_rate, feedback_rate, \
    type_i_p, type_ii_p, alpha, beta, gamma_pos, gamma_neg, clip

// Ordered epochs in bounded windows. Each clause has one writer. The grid
// synchronizes between samples and waits for complete scores before feedback.
template<bool Cached, bool FastFeedback = Cached>
__device__ void flat_loss_epoch_impl(FLAT_LOSS_EPOCH_PARAMS)
{
    cg::grid_group grid = cg::this_grid();
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    for (int e = 0; e < samples; ++e) {
        int sample = order[e];
        const unsigned *x = input + (size_t)sample * chunks * patches;
        const unsigned *bitmap_row = bitmaps ? bitmaps + (size_t)e * ((patches - 1) / 32 + 1) * chunks * 32 : nullptr;
        const int *targets = labels + (size_t)sample * (mode < 2 ? 1 : classes);
        int label = mode < 2 ? targets[0] : -1;
        for (int c = thread; c < clauses; c += stride) {
            const unsigned *clause = ta + (size_t)c * chunks * bits;
            if (bitmap_row) {
                LossPatchBitmap bitmap{bitmap_row, masks, addresses, counts[c], c, clauses, chunks, patches};
                firing[c] = active[c] && bitmap.fires();
            } else if (counts) {
                firing[c] = active[c] && loss_flat_sparse_match(x, masks, addresses, counts[c], c, clauses);
            } else {
                firing[c] = active[c] && loss_flat_fire(clause, x, literals, chunks, bits, patches);
            }
        }
        __syncthreads();
        for (int j = warp; j < classes; j += 4) {
            float sum = 0;
            const float *w = weights + (size_t)j * clauses;
            for (int base = blockIdx.x * blockDim.x; base < clauses; base += stride)
                for (int c = base + lane; c < min(base + (int)blockDim.x, clauses); c += 32)
                    if (firing[c]) sum += w[c];
            for (int shift = 16; shift; shift >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, shift);
            if (!lane) partial[j * gridDim.x + blockIdx.x] = sum;
        }
        grid.sync();
        if (!blockIdx.x)
            loss_flat_prepare(stats, partial, targets, classes, clauses, gridDim.x, label, mode,
                              alpha, beta, gamma_pos, gamma_neg, clip);
        grid.sync();
        for (int c = thread; c < clauses; c += stride) {
            if (!active[c]) continue;
            int fired = firing[c];
            GraphRandom random = rng[c];
            unsigned draw = graph_random(random);
            // Screen only the cancellation-resistant CE/SCE paths. ASL
            // evaluates a rounded counterfactual logit before subtracting.
            float limit = mode < 3 ? loss_flat_feedback_bound(weights, c, clauses, classes,
                                                              label, mode, alpha, beta, Cached ? extrema : nullptr)
                                   : CUDART_INF_F;
            if (loss_flat_draw_under(draw, feedback_rate * (1.00001f * limit + 1e-7f))) {
                float delta = loss_guided_delta(weights, stats, targets, c, fired, clauses, classes,
                                                label, mode, alpha, beta, gamma_pos, gamma_neg, clip);
                int type = fired && delta > 0 ? -1 : 1;
                float rate = type > 0 ? type_i_p : type_ii_p;
                if ((fired || delta > 0)
                    && loss_flat_draw_under(draw, -expm1f(-feedback_rate * fabsf(delta)) * rate)) {
                    unsigned *clause = ta + (size_t)c * chunks * bits;
                    LossPatchBitmap bitmap{bitmap_row, masks, addresses, bitmap_row ? counts[c] : 0,
                                           c, clauses, chunks, patches};
                    bool changed = loss_flat_feedback<FastFeedback>(clause, x, literals, random, fired,
                                                      type, chunks, bits, patches, max_included, boost,
                                                      inv_s, half_table, filter, bitmap);
                    if (counts && changed)
                        loss_flat_pack_mask(clause, literals, masks, addresses, counts, c, clauses, chunks, bits);
                }
            }
            rng[c] = random;
            if (fired) {
                float lo = CUDART_INF_F, hi = -CUDART_INF_F;
                for (int j = 0; j < classes; ++j) {
                    size_t at = (size_t)j * clauses + c;
                    float value = fmaf(-learning_rate, stats[classes + j], weights[at]);
                    weights[at] = value;
                    if (Cached) {
                        lo = fminf(lo, value);
                        hi = fmaxf(hi, value);
                    }
                }
                if (Cached) extrema[c] = make_float2(lo, hi);
            }
        }
        grid.sync();
    }
}

extern "C" __global__ void flat_loss_epoch(FLAT_LOSS_EPOCH_PARAMS)
{
    flat_loss_epoch_impl<false>(FLAT_LOSS_EPOCH_ARGS);
}

extern "C" __global__ void flat_loss_cached_epoch(FLAT_LOSS_EPOCH_PARAMS)
{
#ifdef TMU_BENCHMARK_LOSS_EXTREMA_ONLY
    flat_loss_epoch_impl<true, false>(FLAT_LOSS_EPOCH_ARGS);
#else
    flat_loss_epoch_impl<true>(FLAT_LOSS_EPOCH_ARGS);
#endif
}

#undef FLAT_LOSS_EPOCH_ARGS
#undef FLAT_LOSS_EPOCH_PARAMS

extern "C" __global__ void flat_loss_scores(const unsigned char *firing, const float *weights,
    float *out, int classes, int clauses)
{
    int row = blockIdx.x / classes, j = blockIdx.x % classes;
    const float *w = weights + (size_t)j * clauses;
    const unsigned char *f = firing + (size_t)row * clauses;
    float value = 0;
    for (int c = threadIdx.x; c < clauses; c += blockDim.x)
        if (f[c]) value += w[c];
    for (int shift = 16; shift; shift >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, shift);
    __shared__ float warps[4];
    if (!(threadIdx.x & 31)) warps[threadIdx.x >> 5] = value;
    __syncthreads();
    if (!threadIdx.x)
        out[blockIdx.x] = (warps[0] + warps[1]) + (warps[2] + warps[3]);
}
