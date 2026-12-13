// One parallel-feedback autoencoder sample. tensor_core.cu and
// tensor_shared.cuh precede this header in the assembled source.
#include <cooperative_groups.h>

extern "C" {

__device__ __forceinline__ void tc_ae_parallel_barrier()
{
    if (gridDim.x == 1) __syncthreads();
    else cooperative_groups::this_grid().sync();
}

__device__ __forceinline__ int tc_ae_parallel_warp_or(int value)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        value |= __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

__device__ __forceinline__ int tc_ae_parallel_warp_sum(int value)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

__global__ void tc_autoencoder_parallel_mirror_init(
    unsigned *mirror, const unsigned *ta, int clauses, int chunks)
{
    unsigned long long count = (unsigned long long)clauses * (unsigned)chunks;
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (; index < count; index += stride)
        mirror[index] = ta[index * 8u + 7u];
}

} // extern "C"


template <bool Fast8, bool UseMirror = false>
__device__ void tc_ae_parallel_step(
    unsigned *ta, const unsigned *x, int *weights,
    const int *clause_active, const unsigned *literal_active,
    int *block_sums, float *update_p,
    int clauses, int chunks, int bits, int T, int label, int squared,
    int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s,
    unsigned filter, unsigned decision_seed, unsigned feedback_seed,
    unsigned *mirror = nullptr)
{
    const int state_bits = Fast8 ? 8 : bits;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int warps = (int)blockDim.x >> 5;
    const int stride = (int)gridDim.x * warps;
    __shared__ int warp_votes[8];

    // Scoring uses the full literal mask, frozen TA state and pre-update
    // weights. Empty clauses fire during training.
    int score = 0;
    for (int clause = (int)blockIdx.x * warps + warp;
         clause < clauses; clause += stride) {
        if (!clause_active[clause]) continue;
        const unsigned *state = ta + (unsigned long long)clause * (unsigned)chunks * (unsigned)state_bits;
        int misses = 0;
        for (int chunk = lane; chunk < chunks; chunk += 32) {
            unsigned valid = chunk == chunks - 1 ? filter : 0xffffffffu;
            unsigned included = (UseMirror ?
                mirror[(unsigned long long)clause * (unsigned)chunks + chunk] :
                state[(unsigned)chunk * (unsigned)state_bits + state_bits - 1]) & valid;
            misses |= (included & ~x[chunk]) != 0u;
        }
        misses = tc_ae_parallel_warp_or(misses);
        if (lane == 0 && !misses) score += weights[clause];
    }
    if (lane == 0) warp_votes[warp] = score;
    __syncthreads();
    if (threadIdx.x == 0) {
        int partial = 0;
        for (int item = 0; item < warps; ++item) partial += warp_votes[item];
        block_sums[blockIdx.x] = partial;
    }
    tc_ae_parallel_barrier();

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int total = 0;
        for (int block = 0; block < (int)gridDim.x; ++block)
            total += block_sums[block];
        int clipped = tc_clip_sum(total, -T, T);
        float probability = label ? (float)(T - clipped) / (2.f * T)
                                  : (float)(T + clipped) / (2.f * T);
        if (squared) probability *= probability;
        update_p[0] = probability;
    }
    tc_ae_parallel_barrier();

    const float probability = update_p[0];
    for (int clause = (int)blockIdx.x * warps + warp;
         clause < clauses; clause += stride) {
        if (!clause_active[clause]) continue;
        unsigned *state = ta + (unsigned long long)clause * (unsigned)chunks * (unsigned)state_bits;
        const int old_weight = weights[clause];
        const int type_i = label ? old_weight >= 0 : old_weight < 0;
        int misses_vote = 0;
        int misses_feedback = 0;
        int includes = 0;
        for (int chunk = lane; chunk < chunks; chunk += 32) {
            unsigned valid = chunk == chunks - 1 ? filter : 0xffffffffu;
            unsigned included = (UseMirror ?
                mirror[(unsigned long long)clause * (unsigned)chunks + chunk] :
                state[(unsigned)chunk * (unsigned)state_bits + state_bits - 1]) & valid;
            includes += __popc(included);
            misses_vote |= (included & ~x[chunk]) != 0u;
            misses_feedback |= (included & literal_active[chunk] & ~x[chunk]) != 0u;
        }
        includes = tc_ae_parallel_warp_sum(includes);
        misses_vote = tc_ae_parallel_warp_or(misses_vote);
        misses_feedback = tc_ae_parallel_warp_or(misses_feedback);
        const int fired_vote = misses_vote == 0;
        const int fired_feedback = misses_feedback == 0;

        // The feedback mask is decided from the sign before this update.
        if (lane == 0 && fired_vote) {
            unsigned hash = tc_hash(
                decision_seed ^ 0xB5297A4Du ^ 0x9e3779b9u ^
                (unsigned)(clause + 1) * 0x85ebca6bu ^ 0xc2b2ae35u);
            if (probability >= 1.f || tc_u01(hash) <= probability)
                weights[clause] = label ? old_weight + 1 : old_weight - 1;
        }

        const float feedback_probability = probability * (type_i ? type_i_p : type_ii_p);
        unsigned feedback_hash = tc_hash(
            feedback_seed ^ (unsigned)(clause + 1) * 0x85ebca6bu ^
            0xc2b2ae35u ^ (type_i ? 0x9e3779b9u : 0x27d4eb2fu));
        if (!(feedback_probability >= 1.f ||
              tc_u01(feedback_hash) < feedback_probability)) continue;
        if (!type_i && !fired_feedback) continue;
        for (int chunk = lane; chunk < chunks; chunk += 32) {
            unsigned lit = literal_active[chunk];
            if (chunk == chunks - 1) lit &= filter;
            if (lit == 0u) continue;
            unsigned *plane_base = state + (unsigned)chunk * (unsigned)state_bits;
            if (Fast8) {
                unsigned p0 = plane_base[0], p1 = plane_base[1];
                unsigned p2 = plane_base[2], p3 = plane_base[3];
                unsigned p4 = plane_base[4], p5 = plane_base[5];
                unsigned p6 = plane_base[6], p7 = plane_base[7];
                unsigned word_x = x[chunk];
                if (type_i) {
                    if (fired_feedback && includes <= max_included) {
                        if (boost) {
                            unsigned false_literals = lit & ~word_x;
                            tc_inc8(p0, p1, p2, p3, p4, p5, p6, p7, lit & word_x);
                            if (false_literals) {
                                unsigned feedback = tc_fb(feedback_seed, 0, clause, 0,
                                                          chunk, inv_s);
                                tc_dec8(p0, p1, p2, p3, p4, p5, p6, p7,
                                        false_literals & feedback);
                            }
                        } else {
                            unsigned feedback = tc_fb(feedback_seed, 0, clause, 0,
                                                      chunk, inv_s);
                            tc_inc8(p0, p1, p2, p3, p4, p5, p6, p7,
                                    lit & word_x & ~feedback);
                            tc_dec8(p0, p1, p2, p3, p4, p5, p6, p7,
                                    lit & ~word_x & feedback);
                        }
                    } else {
                        unsigned feedback = tc_fb(feedback_seed, 0, clause, 0,
                                                  chunk, inv_s);
                        tc_dec8(p0, p1, p2, p3, p4, p5, p6, p7, lit & feedback);
                    }
                } else if (fired_feedback) {
                    tc_inc8(p0, p1, p2, p3, p4, p5, p6, p7, lit & ~word_x);
                }
                plane_base[0] = p0; plane_base[1] = p1;
                plane_base[2] = p2; plane_base[3] = p3;
                plane_base[4] = p4; plane_base[5] = p5;
                plane_base[6] = p6; plane_base[7] = p7;
                if (UseMirror)
                    mirror[(unsigned long long)clause * (unsigned)chunks + chunk] = p7;
            } else {
                unsigned plane[16];
                for (int bit = 0; bit < bits; ++bit) plane[bit] = plane_base[bit];
                tc_apply_decision(plane, bits, lit, x[chunk], type_i,
                                  fired_feedback, includes, max_included, boost,
                                  feedback_seed, clause, 0, chunk, inv_s);
                for (int bit = 0; bit < bits; ++bit) plane_base[bit] = plane[bit];
            }
        }
    }
}

extern "C" {

__global__ void tc_autoencoder_parallel_one(
    unsigned *ta, const unsigned *x, int *weights,
    const int *clause_active, const unsigned *literal_active,
    int *block_sums, float *update_p,
    int clauses, int chunks, int bits, int T, int label, int squared,
    int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s,
    unsigned filter, unsigned decision_seed, unsigned feedback_seed)
{
    tc_ae_parallel_step<false>(ta, x, weights, clause_active, literal_active,
                        block_sums, update_p, clauses, chunks, bits, T, label,
                        squared, boost, max_included, type_i_p, type_ii_p,
                        inv_s, filter, decision_seed, feedback_seed);
}

__global__ void tc_autoencoder_parallel_one_bits8(
    unsigned *ta, const unsigned *x, int *weights,
    const int *clause_active, const unsigned *literal_active,
    int *block_sums, float *update_p,
    int clauses, int chunks, int bits, int T, int label, int squared,
    int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s,
    unsigned filter, unsigned decision_seed, unsigned feedback_seed)
{
    (void)bits;
    tc_ae_parallel_step<true>(ta, x, weights, clause_active, literal_active,
                               block_sums, update_p, clauses, chunks, 8, T, label,
                               squared, boost, max_included, type_i_p, type_ii_p,
                               inv_s, filter, decision_seed, feedback_seed);
}

__global__ void tc_autoencoder_parallel_batch(
    unsigned *ta, const unsigned *X, int *weights,
    const int *clause_active, const unsigned *literal_by_head,
    const int *heads, const int *labels, const unsigned *seeds,
    int *block_sums, float *update_p,
    int samples, int head_count, int clauses, int chunks, int bits,
    int T, int squared, int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s, unsigned filter)
{
    for (int sample = 0; sample < samples; ++sample) {
        int head = heads[sample];
        if (head >= 0 && head < head_count) {
            tc_ae_parallel_step<false>(
                ta, X + (unsigned long long)sample * (unsigned)chunks,
                weights + (unsigned long long)head * (unsigned)clauses,
                clause_active,
                literal_by_head + (unsigned long long)head * (unsigned)chunks,
                block_sums, update_p, clauses, chunks, bits, T,
                labels[sample] != 0, squared, boost, max_included,
                type_i_p, type_ii_p, inv_s, filter,
                seeds[(unsigned long long)sample * 2u],
                seeds[(unsigned long long)sample * 2u + 1u]);
        }
        // The next head must see all preceding weight and TA changes.
        tc_ae_parallel_barrier();
    }
}

__global__ void tc_autoencoder_parallel_batch_bits8(
    unsigned *ta, const unsigned *X, int *weights,
    const int *clause_active, const unsigned *literal_by_head,
    const int *heads, const int *labels, const unsigned *seeds,
    int *block_sums, float *update_p,
    int samples, int head_count, int clauses, int chunks, int bits,
    int T, int squared, int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s, unsigned filter)
{
    (void)bits;
    for (int sample = 0; sample < samples; ++sample) {
        int head = heads[sample];
        if (head >= 0 && head < head_count) {
            tc_ae_parallel_step<true>(
                ta, X + (unsigned long long)sample * (unsigned)chunks,
                weights + (unsigned long long)head * (unsigned)clauses,
                clause_active,
                literal_by_head + (unsigned long long)head * (unsigned)chunks,
                block_sums, update_p, clauses, chunks, 8, T,
                labels[sample] != 0, squared, boost, max_included,
                type_i_p, type_ii_p, inv_s, filter,
                seeds[(unsigned long long)sample * 2u],
                seeds[(unsigned long long)sample * 2u + 1u]);
        }
        tc_ae_parallel_barrier();
    }
}

} // extern "C"

template <bool Fast8, bool UseMirror = false>
__device__ void tc_ae_parallel_epochs(
    unsigned *ta, const unsigned *X, int *weights,
    const int *base_active, const unsigned *literal_by_head,
    const int *heads, const int *labels, const unsigned *seeds,
    const float *gate_draws, int *gate,
    int *block_sums, float *update_p,
    int outer_count, int head_count, int clauses, int chunks, int bits,
    int T, int squared, int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s, unsigned filter,
    unsigned *mirror = nullptr)
{
    int thread = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int thread_stride = (int)gridDim.x * (int)blockDim.x;
    for (int outer = 0; outer < outer_count; ++outer) {
        // This matches tc_autoencoder_gate: current full weight rows,
        // 64-bit absolute sum, float32 average, clipped probability and <=.
        for (int clause = thread; clause < clauses; clause += thread_stride) {
            long long total = 0;
            for (int head = 0; head < head_count; ++head) {
                int weight = weights[(unsigned long long)head * (unsigned)clauses + clause];
                total += weight < 0 ? -(long long)weight : (long long)weight;
            }
            float average = (float)total / (float)head_count;
            if (average > T) average = (float)T;
            float probability = ((float)T - average) / (float)T;
            float draw = gate_draws[(unsigned long long)outer * (unsigned)clauses + clause];
            gate[clause] = base_active[clause] && draw <= probability;
        }
        tc_ae_parallel_barrier();

        for (int local = 0; local < head_count; ++local) {
            int sample = outer * head_count + local;
            int head = heads[sample];
            if (head >= 0 && head < head_count) {
                tc_ae_parallel_step<Fast8, UseMirror>(
                    ta, X + (unsigned long long)sample * (unsigned)chunks,
                    weights + (unsigned long long)head * (unsigned)clauses,
                    gate, literal_by_head + (unsigned long long)head * (unsigned)chunks,
                    block_sums, update_p, clauses, chunks, bits, T,
                    labels[sample] != 0, squared, boost, max_included,
                    type_i_p, type_ii_p, inv_s, filter,
                    seeds[(unsigned long long)sample * 2u],
                    seeds[(unsigned long long)sample * 2u + 1u], mirror);
            }
            // The next head and the next outer gate see completed state.
            tc_ae_parallel_barrier();
        }
    }
}

extern "C" {

__global__ void tc_autoencoder_parallel_epochs(
    unsigned *ta, const unsigned *X, int *weights,
    const int *base_active, const unsigned *literal_by_head,
    const int *heads, const int *labels, const unsigned *seeds,
    const float *gate_draws, int *gate,
    int *block_sums, float *update_p,
    int outer_count, int head_count, int clauses, int chunks, int bits,
    int T, int squared, int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s, unsigned filter)
{
    tc_ae_parallel_epochs<false>(
        ta, X, weights, base_active, literal_by_head, heads, labels, seeds,
        gate_draws, gate, block_sums, update_p, outer_count, head_count,
        clauses, chunks, bits, T, squared, boost, max_included,
        type_i_p, type_ii_p, inv_s, filter);
}

__global__ void tc_autoencoder_parallel_epochs_bits8(
    unsigned *ta, const unsigned *X, int *weights,
    const int *base_active, const unsigned *literal_by_head,
    const int *heads, const int *labels, const unsigned *seeds,
    const float *gate_draws, int *gate,
    int *block_sums, float *update_p,
    int outer_count, int head_count, int clauses, int chunks, int bits,
    int T, int squared, int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s, unsigned filter)
{
    (void)bits;
    tc_ae_parallel_epochs<true>(
        ta, X, weights, base_active, literal_by_head, heads, labels, seeds,
        gate_draws, gate, block_sums, update_p, outer_count, head_count,
        clauses, chunks, 8, T, squared, boost, max_included,
        type_i_p, type_ii_p, inv_s, filter);
}

__global__ void tc_autoencoder_parallel_epochs_bits8_mirror(
    unsigned *ta, const unsigned *X, int *weights,
    const int *base_active, const unsigned *literal_by_head,
    const int *heads, const int *labels, const unsigned *seeds,
    const float *gate_draws, int *gate,
    int *block_sums, float *update_p,
    int outer_count, int head_count, int clauses, int chunks, int bits,
    int T, int squared, int boost, int max_included,
    float type_i_p, float type_ii_p, float inv_s, unsigned filter,
    unsigned *mirror)
{
    (void)bits;
    tc_ae_parallel_epochs<true, true>(
        ta, X, weights, base_active, literal_by_head, heads, labels, seeds,
        gate_draws, gate, block_sums, update_p, outer_count, head_count,
        clauses, chunks, 8, T, squared, boost, max_included,
        type_i_p, type_ii_p, inv_s, filter, mirror);
}

} // extern "C"
