// Shared-bank CUDA extension. Appended after tensor_core.cu.
// Decision and feedback logic derives from the optimized Tensor backend.
#include <cooperative_groups.h>
extern "C" {
__global__ void tc_shared_threshold(int *values, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) values[index] = values[index] >= 0;
}

// NumPy clip applies the upper bound last, including reversed bounds.
__global__ void tc_shared_clipped_binary(int *values, int size, int threshold) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        values[index] = min(threshold, max(-threshold, values[index])) >= 0;
}

__global__ void tc_shared_channel_alive(const int *scores, unsigned *alive,
                                       int size, int threshold) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        alive[index] &= min(threshold, max(-threshold, scores[index])) >= 0;
}

__global__ void tc_shared_channel_labels(const unsigned *alive, const int *bounds,
                                        unsigned *labels, int rows, int outputs) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int best = -2147483647;
    unsigned label = 0;
    for (int output = 0; output < outputs; ++output) {
        int value = min(bounds[2 * output + 1],
                        max(-bounds[2 * output], (int)alive[(unsigned long long)row * outputs + output]));
        if (value > best) {
            best = value;
            label = output;
        }
    }
    labels[row] = label;
}

// Reduce clipped pairwise votes and keep NumPy's first-class tie policy.
// Unsigned accumulation explicitly preserves the historical int32 group wrap.
__global__ void tc_shared_grouped_labels(const int *scores, unsigned *labels,
    int rows, int outputs, int group_size, int threshold)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int best = (-2147483647 - 1);
    unsigned label = 0;
    int groups = outputs / group_size;
    for (int group = 0; group < groups; ++group) {
        unsigned total = 0;
        for (int head = 0; head < group_size; ++head) {
            int value = scores[(unsigned long long)row * outputs + group * group_size + head];
            total += (unsigned)max(-threshold, min(threshold, value));
        }
        int vote = (int)total;
        if (group == 0 || vote > best) {
            best = vote;
            label = group;
        }
    }
    labels[row] = label;
}
__global__ void tc_transpose_u8(const unsigned char *src, unsigned char *dst, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols) dst[i] = src[(unsigned long long)(i % cols) * rows + i / cols];
}
__device__ __forceinline__ unsigned tc_example_word(const unsigned *X, int sample, int patch, int chunk, int chunks, int patches) {
    return X[((unsigned long long)sample * patches + patch) * chunks + chunk];
}
__device__ void tc_apply_decision(
    unsigned int *plane,
    int bits,
    unsigned lit,
    unsigned x,
    int type_i,
    int fired_s,
    int includes,
    int max_included,
    int boost,
    unsigned seed,
    int clause,
    int step,
    int chunk,
    float inv_s)
{
    if (type_i) {
        if (fired_s && includes <= max_included) {
            if (boost) {
                unsigned false_literals = lit & ~x;
                tc_inc(plane, lit & x, bits);
                if (false_literals) {
                    unsigned fb = tc_fb(seed, 0, clause, step, chunk, inv_s);
                    tc_dec(plane, false_literals & fb, bits);
                }
            } else {
                unsigned fb = tc_fb(seed, 0, clause, step, chunk, inv_s);
                tc_inc(plane, lit & x & ~fb, bits);
                tc_dec(plane, lit & ~x & fb, bits);
            }
        } else {
            unsigned fb = tc_fb(seed, 0, clause, step, chunk, inv_s);
            tc_dec(plane, lit & fb, bits);
        }
    } else if (fired_s) {
        tc_inc(plane, lit & ~x, bits);
    }
}

__device__ int tc_shared_block_sum(int value);

__global__ void tc_masked_feedback(
    unsigned int *ta,
    const unsigned int *X,
    const unsigned char *fired,
    const unsigned char *mask,
    const int *rows,
    const float *update_p,
    const int *counts,
    const unsigned int *literal_active,
    int n_steps,
    int n_clauses,
    int n_rows,
    int chunks,
    int bits,
    int boost,
    int max_included,
    float type_i_p,
    float type_ii_p,
    float inv_s,
    unsigned int filter,
    unsigned int seed,
    const int *patch_index,
    int n_patches,
    const int *device_steps)
{
    if (device_steps != nullptr) n_steps = *device_steps;
    if (n_steps <= 0) return;
    (void)fired;
    (void)counts;
    (void)patch_index;
    int clause = (int)blockIdx.x;
    if (clause >= n_clauses) {
        return;
    }
    int tx = threadIdx.x;
    int lane = tx & 31;
    int warp = tx >> 5;
    int warps = blockDim.x >> 5;
    unsigned int *base_clause = ta + (unsigned long long)clause * (unsigned)chunks * (unsigned)bits;

    // CPU feedback matches the current automata before every Type I/II
    // call. Earlier feedback can change both the firing result and the
    // full-state inclusion budget, even within a one-sample batch. The
    // feedback literal mask can also differ from the scoring match mask.
    __shared__ unsigned best_patch_hash;
    __shared__ int best_patch_id;
    for (int step = 0; step < n_steps; ++step) {
        unsigned char decision = mask[(unsigned)step * (unsigned)n_clauses + clause];
        if (decision != 1 && decision != 2) continue;
        int type_i = decision == 1;
        float probability = update_p[step] * (type_i ? type_i_p : type_ii_p);
        unsigned h = tc_hash(
            seed ^ (unsigned)(clause + 1) * 0x85ebca6bu ^
            (unsigned)(step + 1) * 0xc2b2ae35u ^
            (type_i ? 0x9e3779b9u : 0x27d4eb2fu));
        if (!(probability >= 1.f || tc_u01(h) < probability)) continue;
        int row = rows[step];
        if (row < 0 || row >= n_rows) continue;

        int local_includes = 0;
        int local_misses = 0;
        for (int chunk = warp * 32 + lane; chunk < chunks; chunk += warps * 32) {
            unsigned valid = chunk == chunks - 1 ? filter : 0xffffffffu;
            unsigned included = base_clause[(unsigned)chunk * (unsigned)bits + bits - 1] & valid;
            if (type_i) local_includes += __popc(included);
            if (n_patches == 1) {
                unsigned x = tc_example_word(X, row, 0, chunk, chunks, 1);
                local_misses += __popc(included & literal_active[chunk] & ~x);
            }
        }
        int includes = type_i ? tc_shared_block_sum(local_includes) : 0;
        int fired_s;
        int patch = 0;
        if (n_patches == 1) {
            fired_s = tc_shared_block_sum(local_misses) == 0;
        } else {
            if (tx == 0) {
                best_patch_hash = 0xffffffffu;
                best_patch_id = n_patches;
            }
            __syncthreads();
            unsigned local_best_hash = 0xffffffffu;
            int local_best_patch = n_patches;
            for (int candidate = tx; candidate < n_patches; candidate += blockDim.x) {
                int matches = 1;
                for (int chunk = 0; chunk < chunks; ++chunk) {
                    unsigned valid = chunk == chunks - 1 ? filter : 0xffffffffu;
                    unsigned included = base_clause[(unsigned)chunk * (unsigned)bits + bits - 1] & valid;
                    unsigned x = tc_example_word(X, row, candidate, chunk, chunks, n_patches);
                    if (included & literal_active[chunk] & valid & ~x) {
                        matches = 0;
                        break;
                    }
                }
                if (matches) {
                    unsigned candidate_hash = tc_hash(
                        seed ^ (unsigned)(clause + 1) * 0x85ebca6bu ^
                        (unsigned)(step + 1) * 0xc2b2ae35u ^
                        (unsigned)(candidate + 1) * 0x9e3779b9u);
                    if (candidate_hash < local_best_hash ||
                        (candidate_hash == local_best_hash && candidate < local_best_patch)) {
                        local_best_hash = candidate_hash;
                        local_best_patch = candidate;
                    }
                }
            }
            if (local_best_patch < n_patches) atomicMin(&best_patch_hash, local_best_hash);
            __syncthreads();
            if (local_best_hash == best_patch_hash && local_best_patch < n_patches)
                atomicMin(&best_patch_id, local_best_patch);
            __syncthreads();
            fired_s = best_patch_id < n_patches;
            patch = fired_s ? best_patch_id : 0;
        }

        for (int chunk = warp * 32 + lane; chunk < chunks; chunk += warps * 32) {
            unsigned lit = literal_active[chunk];
            if (chunk == chunks - 1) lit &= filter;
            if (lit == 0u) continue;
            unsigned int *base = base_clause + (unsigned)chunk * (unsigned)bits;
            unsigned int plane[16];
            for (int b = 0; b < bits; ++b) plane[b] = base[b];
            unsigned x = tc_example_word(X, row, patch, chunk, chunks, n_patches);
            tc_apply_decision(plane, bits, lit, x, type_i, fired_s,
                              includes, max_included, boost, seed, clause,
                              step, chunk, inv_s);
            for (int b = 0; b < bits; ++b) base[b] = plane[b];
        }
        __syncthreads();
    }
}

/*
Shared-bank decisions. One clause bank, many weight rows. The include mask is
already frozen for this minibatch. Samples run in order: class sums are taken
from the current weights, then Type I/II masks and weight updates are recorded
for tc_masked_feedback. Blocks meet at a grid barrier between those phases.
*/
struct StepRec {
    int class_id;
    int row;
    float update_p;
    int mask_mode;
    int weight_op;
    int mask_gate;
    int weight_gate;
    int check_pos;
};
static_assert(sizeof(StepRec) == 32, "StepRec must stay 32 bytes");

enum {
    SHARED_REGRESSION = 0,
    SHARED_COALESCED = 1,
    SHARED_OVO = 2,
    SHARED_MULTIOUTPUT = 3,
    SHARED_MULTITASK = 4,
    SHARED_MULTICHANNEL = 5,
    SHARED_AUTOENCODER = 6
};

__device__ int tc_shared_block_sum(int value)
{
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int mask = 16; mask > 0; mask >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, mask);
    }
    __shared__ int warp_sum[32];
    if (lane == 0) {
        warp_sum[warp] = value;
    }
    __syncthreads();
    int warps = (blockDim.x + 31) >> 5;
    value = (threadIdx.x < warps) ? warp_sum[lane] : 0;
    if (warp == 0) {
        for (int mask = 16; mask > 0; mask >>= 1) {
            value += __shfl_xor_sync(0xffffffffu, value, mask);
        }
        if (lane == 0) {
            warp_sum[0] = value;
        }
    }
    __syncthreads();
    return warp_sum[0];
}

__device__ void tc_grid_barrier(int *count, int *generation)
{
    (void)count;
    (void)generation;
    if (gridDim.x == 1) {
        __syncthreads();
    } else {
        // The host launches this grid cooperatively after checking residency.
        cooperative_groups::this_grid().sync();
    }
}

__device__ int tc_clip_sum(int value, int low, int high)
{
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

__device__ void tc_dot_row(
    const unsigned char *fired_row,
    const int *weight_row,
    const int *clause_active,
    int n_clauses,
    volatile int *sum_out,
    volatile int *pos_out)
{
    int acc = 0;
    int pos = 0;
    int stride = blockDim.x * gridDim.x;
    for (int clause = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; clause < n_clauses; clause += stride) {
        int weight = weight_row[clause];
        if (weight >= 0) {
            pos++;
        }
        if (clause_active[clause] && fired_row[clause]) {
            acc += weight;
        }
    }
    acc = tc_shared_block_sum(acc);
    pos = tc_shared_block_sum(pos);
    if (threadIdx.x == 0) {
        atomicAdd((int *)sum_out, acc);
        atomicAdd((int *)pos_out, pos);
    }
}

__device__ int tc_push_step(
    StepRec *steps,
    volatile int *step_base,
    int max_total,
    int class_id,
    int row,
    float update_p,
    int mask_mode,
    int weight_op,
    int mask_gate,
    int weight_gate,
    int check_pos)
{
    int slot = *step_base;
    if (slot >= max_total) {
        return slot;
    }
    StepRec step;
    step.class_id = class_id;
    step.row = row;
    step.update_p = update_p;
    step.mask_mode = mask_mode;
    step.weight_op = weight_op;
    step.mask_gate = mask_gate;
    step.weight_gate = weight_gate;
    step.check_pos = check_pos;
    steps[slot] = step;
    *step_base = slot + 1;
    return slot + 1;
}

__global__ void tc_shared_decide(
    const unsigned char *fired,
    int *weights,
    const int *clause_active,
    const int *targets,
    const int *aux,
    const int *plan_class,
    const int *plan_kind,
    const int *is_positive,
    const int *bounds,
    const int *labels,
    const float *draws,
    const int *order,
    unsigned char *mask,
    int *rows_out,
    float *update_out,
    int *step_count,
    volatile int *sums,
    volatile int *pos,
    int *barrier,
    int *generation,
    unsigned char *gate,
    float *last_ps,
    StepRec *steps,
    volatile int *step_base,
    volatile int *sample_steps,
    int max_total_steps,
    int n_samples,
    int n_clauses,
    int n_classes,
    int n_groups,
    int n_rows,
    int T,
    int max_positive,
    int focused,
    int weighted,
    int mode,
    int confidence,
    unsigned int seed)
{
    (void)n_rows;
    for (int sample = 0; sample < n_samples; ++sample) {
        if (blockIdx.x == 0 && threadIdx.x < 64) {
            sums[threadIdx.x] = 0;
            pos[threadIdx.x] = 0;
        }
        tc_grid_barrier(barrier, generation);

        if (mode == SHARED_MULTICHANNEL) {
            int target = targets[sample];
            int other = aux[sample];
            const int *target_w = weights + (unsigned long long)target * (unsigned)n_clauses;
            const int *other_w = weights + (unsigned long long)other * (unsigned)n_clauses;
            for (int channel = 0; channel < n_groups; ++channel) {
                const unsigned char *fired_row = fired + ((unsigned long long)sample * (unsigned)n_groups + (unsigned)channel) * (unsigned)n_clauses;
                tc_dot_row(fired_row, target_w, clause_active, n_clauses, sums + channel, pos + 0);
                tc_dot_row(fired_row, other_w, clause_active, n_clauses, sums + 8 + channel, pos + 1);
            }
        } else if (mode == SHARED_OVO) {
            int target = targets[sample];
            int other = aux[sample];
            int classes = n_classes;
            int first = target * (classes - 1) + other - (other > target);
            int second = other * (classes - 1) + target - (target > other);
            const unsigned char *fired_row = fired + (unsigned long long)sample * (unsigned)n_clauses;
            tc_dot_row(
                fired_row, weights + (unsigned long long)first * (unsigned)n_clauses,
                clause_active, n_clauses, sums + 0, pos + 0);
            tc_dot_row(
                fired_row, weights + (unsigned long long)second * (unsigned)n_clauses,
                clause_active, n_clauses, sums + 1, pos + 1);
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                sums[62] = first;
                sums[63] = second;
            }
        } else if (mode == SHARED_AUTOENCODER) {
            int target = plan_class[sample * n_classes];
            tc_dot_row(fired + (unsigned long long)sample * n_clauses,
                weights + (unsigned long long)target * n_clauses,
                clause_active, n_clauses, sums + target, pos + target);
        } else if (mode == SHARED_REGRESSION) {
            tc_dot_row(
                fired + (unsigned long long)sample * (unsigned)n_clauses,
                weights, clause_active, n_clauses, sums + 0, pos + 0);
        } else if (mode == SHARED_MULTITASK) {
            for (int cls = 0; cls < n_classes; ++cls) {
                const unsigned char *fired_row = fired + ((unsigned long long)sample * (unsigned)n_groups + (unsigned)cls) * (unsigned)n_clauses;
                tc_dot_row(
                    fired_row, weights + (unsigned long long)cls * (unsigned)n_clauses,
                    clause_active, n_clauses, sums + cls, pos + cls);
            }
            int stride = blockDim.x * gridDim.x;
            for (int clause = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; clause < n_clauses; clause += stride) {
                int absolute = 0;
                for (int cls = 0; cls < n_classes; ++cls) {
                    int weight = weights[(unsigned long long)cls * (unsigned)n_clauses + clause];
                    absolute += weight < 0 ? -weight : weight;
                }
                float average = (float)absolute / (float)n_classes;
                if (average < 0.f) average = 0.f;
                if (average > (float)T) average = (float)T;
                float threshold = (float)T == 0.f ? 0.f : ((float)T - average) / (float)T;
                gate[clause] = (clause_active[clause] && draws[(unsigned long long)sample * (unsigned)n_clauses + clause] <= threshold) ? 1 : 0;
            }
        } else if (n_classes <= 16) {
            int acc[16];
            int positive[16];
            for (int cls = 0; cls < n_classes; ++cls) {
                acc[cls] = 0;
                positive[cls] = 0;
            }
            const unsigned char *fired_row = fired + (unsigned long long)sample * (unsigned)n_clauses;
            int stride = (int)blockDim.x * (int)gridDim.x;
            for (int clause = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; clause < n_clauses; clause += stride) {
                int bit = fired_row[clause];
                int active = clause_active[clause];
                for (int cls = 0; cls < n_classes; ++cls) {
                    int weight = weights[(unsigned long long)cls * (unsigned)n_clauses + clause];
                    if (weight >= 0) {
                        positive[cls]++;
                    }
                    if (active && bit) {
                        acc[cls] += weight;
                    }
                }
            }
            for (int cls = 0; cls < n_classes; ++cls) {
                int sum = tc_shared_block_sum(acc[cls]);
                int count = tc_shared_block_sum(positive[cls]);
                if (threadIdx.x == 0) {
                    atomicAdd((int *)(sums + cls), sum);
                    atomicAdd((int *)(pos + cls), count);
                }
            }
        } else {
            const unsigned char *fired_row = fired + (unsigned long long)sample * (unsigned)n_clauses;
            for (int cls = 0; cls < n_classes; ++cls) {
                tc_dot_row(
                    fired_row, weights + (unsigned long long)cls * (unsigned)n_clauses,
                    clause_active, n_clauses, sums + cls, pos + cls);
            }
        }
        tc_grid_barrier(barrier, generation);

        if (blockIdx.x == 0 && threadIdx.x == 0) {
            int begin = *step_base;
            if (mode == SHARED_REGRESSION) {
                int prediction = tc_clip_sum(sums[0], 0, T);
                int encoded_y = aux[sample];
                if (prediction != encoded_y && T != 0) {
                    float delta = (float)(prediction - encoded_y) / (float)T;
                    tc_push_step(
                        steps, step_base, max_total_steps, 0, sample, delta * delta,
                        prediction < encoded_y ? 3 : 4,
                        weighted ? (prediction < encoded_y ? 2 : 4) : 0,
                        0, 0, 0);
                }
            } else if (mode == SHARED_COALESCED) {
                int target = targets[sample];
                int class_sum = tc_clip_sum(sums[target], -T, T);
                float target_p = T == 0 ? 0.f : (float)(T - class_sum) / (float)(2 * T);
                tc_push_step(
                    steps, step_base, max_total_steps, target, sample, target_p, 1,
                    pos[target] < max_positive ? 1 : 0, 0, 0, 0);
                float total = 0.f;
                float probability[64];
                for (int cls = 0; cls < n_classes; ++cls) {
                    if (cls == target) {
                        probability[cls] = 0.f;
                    } else {
                        int other = tc_clip_sum(sums[cls], -T, T);
                        probability[cls] = T == 0 ? 0.f : (float)(T + other) / (float)(2 * T);
                    }
                    last_ps[cls] = probability[cls];
                    total += probability[cls];
                }
                if (total > 0.f) {
                    int chosen = 0;
                    if (focused) {
                        float mark = tc_u01(tc_hash(seed ^ 0xC0A1E5CEu ^ (unsigned)(sample + 1) * 0x9e3779b9u)) * total;
                        float running = 0.f;
                        chosen = -1;
                        for (int cls = 0; cls < n_classes; ++cls) {
                            running += probability[cls];
                            if (chosen < 0 && running > mark) {
                                chosen = cls;
                            }
                        }
                        if (chosen < 0) {
                            for (int cls = n_classes - 1; cls >= 0; --cls) {
                                if (probability[cls] > 0.f) {
                                    chosen = cls;
                                    break;
                                }
                            }
                        }
                    } else {
                        unsigned draw = tc_hash(seed ^ 0x51A7E31Du ^ (unsigned)(sample + 1) * 0x85ebca6bu);
                        // Draw from the other classes directly. A capped
                        // retry loop can silently omit negative feedback.
                        chosen = (int)(draw % (unsigned)(n_classes - 1));
                        if (chosen >= target) ++chosen;
                    }
                    if (chosen >= 0 && chosen != target) {
                        tc_push_step(
                            steps, step_base, max_total_steps, chosen, sample, probability[chosen], 2, 3, 0, 0, 0);
                    }
                }
            } else if (mode == SHARED_OVO) {
                int first = sums[62];
                int second = sums[63];
                int positive_sum = tc_clip_sum(sums[0], -T, T);
                int negative_sum = tc_clip_sum(sums[1], -T, T);
                float positive_p = T == 0 ? 0.f : (float)(T - positive_sum) / (float)(2 * T);
                float negative_p = T == 0 ? 0.f : (float)(T + negative_sum) / (float)(2 * T);
                tc_push_step(steps, step_base, max_total_steps, first, sample, positive_p, 1, 1, 0, 0, 0);
                tc_push_step(steps, step_base, max_total_steps, second, sample, negative_p, 2, 3, 0, 0, 0);
            } else if (mode == SHARED_MULTIOUTPUT) {
                int negatives_alive = 0;
                for (int cls = 0; cls < n_classes; ++cls) {
                    if (is_positive[sample * n_classes + cls]) {
                        continue;
                    }
                    if (tc_clip_sum(sums[cls], -T, T) != -T) {
                        negatives_alive = 1;
                    }
                }
                for (int slot = 0; slot < n_classes; ++slot) {
                    int cls = plan_class[sample * n_classes + slot];
                    int kind = plan_kind[sample * n_classes + slot];
                    if (cls < 0) {
                        continue;
                    }
                    if (kind == 2 && !negatives_alive) {
                        continue;
                    }
                    int class_sum = tc_clip_sum(sums[cls], -T, T);
                    float update_p = T == 0 ? 0.f : (kind == 1
                        ? (float)(T - class_sum) / (float)(2 * T)
                        : (float)(T + class_sum) / (float)(2 * T));
                    int weight_op = kind == 1 ? (pos[cls] < max_positive ? 1 : 0) : 3;
                    tc_push_step(
                        steps, step_base, max_total_steps, cls, sample, update_p, kind == 1 ? 1 : 2, weight_op, 0, 0, 0);
                }
            } else if (mode == SHARED_AUTOENCODER) {
                int cls = plan_class[sample * n_classes];
                int positive = labels[sample] != 0;
                int class_sum = tc_clip_sum(sums[cls], -T, T);
                float update_p = positive ? (float)(T - class_sum) / (2.f * T)
                                          : (float)(T + class_sum) / (2.f * T);
                if (confidence) update_p *= update_p;
                tc_push_step(steps, step_base, max_total_steps, cls, sample,
                    update_p, positive ? 1 : 2, positive ? 1 : 3, 0, 0, 0);
            } else if (mode == SHARED_MULTITASK) {
                for (int slot = 0; slot < n_groups; ++slot) {
                    int cls = order[sample * n_groups + slot];
                    int positive = labels[sample * n_groups + cls] == 1;
                    int class_sum = tc_clip_sum(sums[cls], -T, T);
                    float update_p;
                    if (T == 0) {
                        update_p = 0.f;
                    } else if (confidence) {
                        int magnitude = class_sum < 0 ? -class_sum : class_sum;
                        update_p = (float)(T - magnitude) / (float)T;
                    } else if (positive) {
                        update_p = (float)(T - class_sum) / (float)(2 * T);
                    } else {
                        update_p = (float)(T + class_sum) / (float)(2 * T);
                    }
                    tc_push_step(
                        steps, step_base, max_total_steps, cls, sample * n_groups + cls, update_p,
                        positive ? 1 : 2, positive ? 1 : 3, 1, positive ? 1 : 0, 0);
                }
            } else if (mode == SHARED_MULTICHANNEL) {
                int target = targets[sample];
                int other = aux[sample];
                int global_sum = 0;
                for (int channel = 0; channel < n_groups; ++channel) {
                    global_sum += tc_clip_sum(sums[channel], -T, T);
                }
                int low = bounds[target * 2];
                int high = bounds[target * 2 + 1];
                global_sum = tc_clip_sum(global_sum, -low, high);
                float global_p = (low + high) == 0 ? 0.f : (float)(high - global_sum) / (float)(low + high);
                for (int channel = 0; channel < n_groups; ++channel) {
                    int local = tc_clip_sum(sums[channel], -T, T);
                    float local_p = T == 0 ? 0.f : (float)(T - local) / (float)(2 * T);
                    float update_p = local_p < global_p ? local_p : global_p;
                    tc_push_step(
                        steps, step_base, max_total_steps, target, sample * n_groups + channel, update_p, 1, 1, 0, 0, 0);
                }
                global_sum = 0;
                for (int channel = 0; channel < n_groups; ++channel) {
                    global_sum += tc_clip_sum(sums[8 + channel], -T, T);
                }
                low = bounds[other * 2];
                high = bounds[other * 2 + 1];
                global_sum = tc_clip_sum(global_sum, -low, high);
                global_p = (low + high) == 0 ? 0.f : (float)(low + global_sum) / (float)(low + high);
                for (int channel = 0; channel < n_groups; ++channel) {
                    int local = tc_clip_sum(sums[8 + channel], -T, T);
                    float local_p = T == 0 ? 0.f : (float)(T + local) / (float)(2 * T);
                    float update_p = local_p < global_p ? local_p : global_p;
                    tc_push_step(
                        steps, step_base, max_total_steps, other, sample * n_groups + channel, update_p, 2, 3, 0, 0, 0);
                }
            }
            *sample_steps = *step_base - begin;
        }
        tc_grid_barrier(barrier, generation);

        int count = *sample_steps;
        int begin = *step_base - count;
        for (int step_id = 0; step_id < count; ++step_id) {
            StepRec step = steps[begin + step_id];
            int global_step = begin + step_id;
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                rows_out[global_step] = step.row;
                update_out[global_step] = step.update_p;
            }
            int *weight_row = weights + (unsigned long long)step.class_id * (unsigned)n_clauses;
            const unsigned char *fired_row = fired + (unsigned long long)step.row * (unsigned)n_clauses;
            int stride = blockDim.x * gridDim.x;
            for (int clause = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; clause < n_clauses; clause += stride) {
                int weight = weight_row[clause];
                int active = clause_active[clause] != 0;
                int fired_clause = fired_row[clause] != 0;
                int open = !step.mask_gate || gate[clause];
                unsigned char decision = 0;
                if (active && open) {
                    if (step.mask_mode == 1) decision = weight >= 0 ? 1 : 2;
                    else if (step.mask_mode == 2) decision = weight >= 0 ? 2 : 1;
                    else if (step.mask_mode == 3) decision = 1;
                    else if (step.mask_mode == 4) decision = 2;
                }
                mask[(unsigned long long)global_step * (unsigned)n_clauses + clause] = decision;
                int weight_open = active && fired_clause && (!step.weight_gate || gate[clause]);
                if (step.weight_op && weight_open) {
                    unsigned hash = tc_hash(
                        seed ^ 0xB5297A4Du ^ (unsigned)(step.class_id + 1) * 0x9e3779b9u ^
                        (unsigned)(clause + 1) * 0x85ebca6bu ^
                        (unsigned)(global_step + 1) * 0xc2b2ae35u);
                    if (step.update_p >= 1.f || tc_u01(hash) <= step.update_p) {
                        if (step.weight_op == 1) {
                            weight++;
                        } else if (step.weight_op == 2 && weight != -1) {
                            weight++;
                        } else if (step.weight_op == 3) {
                            weight--;
                        } else if (step.weight_op == 4 && weight != 1) {
                            weight--;
                        }
                    }
                    weight_row[clause] = weight;
                }
            }
            tc_grid_barrier(barrier, generation);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *step_count = *step_base;
    }
}

__global__ void tc_score_shared(
    const unsigned char *fired,
    const int *weights,
    int *scores,
    int n,
    int n_clauses,
    int n_outputs)
{
    unsigned long long item =
        ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (item >= (unsigned long long)n * (unsigned)n_outputs) return;
    int lane = threadIdx.x & 31;
    int image = (int)(item / (unsigned)n_outputs);
    int output = (int)(item % (unsigned)n_outputs);
    unsigned total = 0u;
    for (int clause = lane; clause < n_clauses; clause += 32) {
        unsigned vote = __ldg(fired + (unsigned long long)clause * (unsigned)n + (unsigned)image);
        int weight = __ldg(weights + (unsigned long long)output * (unsigned)n_clauses + (unsigned)clause);
        total += vote * (unsigned)weight;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    if (lane == 0) scores[item] = (int)total;
}

} // extern "C"
