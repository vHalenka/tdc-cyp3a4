/* Resident single-bank regression. Scoring and weight-update outputs freeze
   for a minibatch. TA feedback rechecks evolving actions in sample order, as
   the CPU regressor does; sign-preserving weight updates retain sample order. */
extern "C" {
__global__ void tc_regression_weights(const int *weights, const int *active,
                                      int *scores, int clauses) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause < clauses) scores[clause] = active[clause] ? weights[clause] : 0;
}

__global__ void tc_regression_feedback(
    unsigned *ta, int *weights, int *score_weights, const unsigned *X,
    const unsigned char *fired, const int *sums, const int *targets,
    const int *indices, const int *active, const unsigned *literal,
    unsigned *masks, int *counts, int *included,
    const int *steps, const int *step_base, const unsigned *seeds,
    int step_offset, int n, int clauses, int chunks, int bits, int T,
    float inv_s, int boost, int max_included, int weighted, unsigned filter)
{
    int clause = blockIdx.x;
    if (clause >= clauses || !active[clause]) return;
    const int *step = steps + (step_base[0] + step_offset) * 8;
    int start = step[0];
    int tx = threadIdx.x;
    extern __shared__ unsigned int regression_shared[];
    unsigned *meta = regression_shared;
    __shared__ int reduction[32];
    // Independent TA/weight gates use the same frozen clipped regression error.
    // Weight gates retain the original scored output; accepted TA gates below
    // re-evaluate firing and include counts against the current automata.
    for (int sample = tx; sample < n; sample += blockDim.x) {
        int prediction = max(0, min(T, sums[sample]));
        int target = targets[indices[start + sample]];
        int error = prediction - target;
        unsigned decision = 0;
        if (error) {
            float fraction = (float)error / (float)T;
            float probability = fraction * fraction;
            unsigned seed = seeds[start + sample];
            unsigned key = seed ^ (unsigned)(clause + 3) * 0x85ebca6bu;
            bool hit = fired[(unsigned long long)clause * n + sample] != 0;
            if (tc_u01(tc_hash(key)) < probability || probability >= 1.f) {
                decision |= 1u | (error < 0 ? 2u : 0u);
            }
            if (weighted && hit &&
                    (tc_u01(tc_hash(key ^ 0xB5297A4Du)) < probability || probability >= 1.f))
                decision |= 8u | (error < 0 ? 16u : 0u);
        }
        meta[sample] = decision;
    }
    __syncthreads();
    if (tx == 0 && weighted) {
        int weight = weights[clause];
        for (int sample = 0; sample < n; ++sample) {
            unsigned decision = meta[sample];
            if (decision & 8u) {
                if (decision & 16u) { if (weight != -1) weight = (int)((unsigned)weight + 1u); }
                else if (weight != 1) weight = (int)((unsigned)weight - 1u);
            }
        }
        weights[clause] = weight;
        score_weights[clause] = weight;
    }
    for (int sample = 0; sample < n; ++sample) {
        unsigned decision = meta[sample];
        if (!(decision & 1u)) continue;
        const unsigned *row = X + (unsigned long long)(unsigned)indices[start + sample] * chunks;
        int local_includes = 0;
        unsigned missing = 0;
        for (int chunk = tx; chunk < chunks; chunk += blockDim.x) {
            unsigned tail = chunk == chunks - 1 ? filter : 0xffffffffu;
            unsigned action = ta[((unsigned long long)clause * chunks + chunk) * bits + bits - 1] & tail;
            local_includes += __popc(action);
            missing |= action & literal[chunk] & ~row[chunk];
        }
        int hit, includes;
        if (blockDim.x == 32) {
            hit = !__any_sync(0xffffffffu, missing != 0);
            includes = tc_online2_warp_sum<true>(local_includes);
        } else {
            hit = !__syncthreads_or(missing != 0);
            includes = tc_online2_block_sum<false>(local_includes, reduction);
        }
        if ((decision & 2u) || hit) {
            for (int chunk = tx; chunk < chunks; chunk += blockDim.x) {
                unsigned lit = literal[chunk] & (chunk == chunks - 1 ? filter : 0xffffffffu);
                if (!lit) continue;
                unsigned *word = ta + ((unsigned long long)clause * chunks + chunk) * bits;
                unsigned seed = seeds[start + sample];
                if (bits == 8)
                    tc_online2_update_word<8>(word, bits, lit, row[chunk], (decision & 2u) != 0,
                        hit, includes, max_included, boost, seed, 0, clause, chunk, inv_s);
                else
                    tc_online2_update_word<0>(word, bits, lit, row[chunk], (decision & 2u) != 0,
                        hit, includes, max_included, boost, seed, 0, clause, chunk, inv_s);
            }
        }
        if (blockDim.x == 32) __syncwarp();
        else __syncthreads();
    }
    __syncthreads();
    // All feedback decisions have been consumed before counters reuse shared
    // storage. Publishing the action masks makes the next batch independent.
    tc_publish_clause_mask(ta, literal, masks, counts, included,
        reinterpret_cast<int *>(meta), reinterpret_cast<int *>(meta + 1),
        clause, 0, clauses, chunks, bits, filter, tx, blockDim.x);
}
}

/* A cooperative online epoch keeps the ordered sample loop on the device.
   Runtime occupancy is checked before launch so every panel can reside. */
template<int StaticBits>
__device__ void tc_regression_online_impl(
    unsigned *ta, int *weights, const unsigned *X, const int *indices,
    const int *targets, const unsigned *seeds, const int *active,
    const unsigned *literal, unsigned *masks, int *counts, int *included,
    int *partial, int *sums, int start, int rows, int clauses, int chunks,
    int bits, int T, int boost, int max_included, int weighted,
    unsigned filter, float inv_s)
{
    cooperative_groups::grid_group group = cooperative_groups::this_grid();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int clause = blockIdx.x * warps + warp;
    bool valid = clause < clauses;
    __shared__ int scratch[32];
    for (int sample = start; sample < start + rows; ++sample) {
        const unsigned *row = X + (unsigned long long)(unsigned)indices[sample] * chunks;
        unsigned missing = 0;
        if (valid) {
            for (int chunk = lane; chunk < chunks; chunk += 32)
                missing |= masks[(unsigned long long)clause * chunks + chunk] & ~row[chunk];
        }
        bool hit = __all_sync(0xffffffffu, missing == 0);
        int score = lane == 0 && valid && active[clause] && hit ? weights[clause] : 0;
        int block_score = tc_online2_block_sum(score, scratch);
        if (threadIdx.x == 0) partial[blockIdx.x] = block_score;
        group.sync();
        if (blockIdx.x == 0 && warp == 0) {
            int total = 0;
            for (int panel = lane; panel < gridDim.x; panel += 32) total += partial[panel];
            total = tc_online2_warp_sum<false>(total);
            if (lane == 0) sums[0] = total;
        }
        group.sync();
        unsigned decision = 0;
        unsigned seed = seeds[sample];
        if (valid && active[clause]) {
            if (lane == 0) {
                int prediction = max(0, min(T, sums[0]));
                int error = prediction - targets[indices[sample]];
                if (error) {
                    float fraction = (float)error / (float)T;
                    float probability = fraction * fraction;
                    unsigned key = seed ^ (unsigned)(clause + 3) * 0x85ebca6bu;
                    if (tc_u01(tc_hash(key)) < probability || probability >= 1.f) {
                        if (error < 0 || hit)
                            decision = 1u | (error < 0 ? 2u : 0u) | (hit ? 4u : 0u);
                    }
                    if (weighted && hit &&
                            (tc_u01(tc_hash(key ^ 0xB5297A4Du)) < probability || probability >= 1.f)) {
                        int weight = weights[clause];
                        if (error < 0) {
                            if (weight != -1) weight = (int)((unsigned)weight + 1u);
                        } else if (weight != 1) weight = (int)((unsigned)weight - 1u);
                        weights[clause] = weight;
                    }
                }
            }
            decision = __shfl_sync(0xffffffffu, decision, 0);
            if (decision & 1u) {
                int old_includes = included[clause];
                int inc = 0, pop = 0;
                for (int chunk = lane; chunk < chunks; chunk += 32) {
                    unsigned tail = chunk == chunks - 1 ? filter : 0xffffffffu;
                    unsigned lit = literal[chunk] & tail;
                    unsigned *word = ta + ((unsigned long long)clause * chunks + chunk) * bits;
                    unsigned action;
                    if (lit)
                        action = tc_online2_update_word<StaticBits>(word, bits, lit, row[chunk],
                            (decision & 2u) != 0, (decision & 4u) != 0, old_includes,
                            max_included, boost, seed, 0, clause, chunk, inv_s);
                    else action = word[bits - 1];
                    action &= tail;
                    inc += __popc(action);
                    pop += __popc(action & lit);
                    masks[(unsigned long long)clause * chunks + chunk] = action & lit;
                }
                inc = tc_online2_warp_sum<false>(inc);
                pop = tc_online2_warp_sum<false>(pop);
                if (lane == 0) {
                    included[clause] = inc;
                    counts[clause] = pop;
                }
            }
        }
        group.sync();
    }
}

#define TC_REGRESSION_ONLINE_ARGS \
    unsigned *ta, int *weights, const unsigned *X, const int *indices, \
    const int *targets, const unsigned *seeds, const int *active, \
    const unsigned *literal, unsigned *masks, int *counts, int *included, \
    int *partial, int *sums, int start, int rows, int clauses, int chunks, \
    int bits, int T, int boost, int max_included, int weighted, \
    unsigned filter, float inv_s
#define TC_REGRESSION_ONLINE_VALUES \
    ta, weights, X, indices, targets, seeds, active, literal, masks, counts, \
    included, partial, sums, start, rows, clauses, chunks, bits, T, boost, \
    max_included, weighted, filter, inv_s
extern "C" __global__ void tc_regression_online8(TC_REGRESSION_ONLINE_ARGS) {
    tc_regression_online_impl<8>(TC_REGRESSION_ONLINE_VALUES);
}
extern "C" __global__ void tc_regression_online(TC_REGRESSION_ONLINE_ARGS) {
    tc_regression_online_impl<0>(TC_REGRESSION_ONLINE_VALUES);
}
#undef TC_REGRESSION_ONLINE_ARGS
#undef TC_REGRESSION_ONLINE_VALUES
