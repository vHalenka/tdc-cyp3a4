// Opt-in grid-cooperative exact CPU autoencoder feedback.
// tensor_autoencoder_cpu_direct.cuh must precede this file.
#include <cooperative_groups.h>

__device__ __noinline__ void tc_ae_coop_precompute(
    const unsigned *ta, const unsigned *x, const int *clause_active,
    const unsigned *literal_active,
    unsigned char *votes, unsigned char *matches, unsigned *included_counts,
    int clauses, int chunks, int bits, unsigned filter, bool include_votes)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int stride = gridDim.x * warps;
    for (int clause = blockIdx.x * warps + warp;
         clause < clauses; clause += stride) {
        if (!clause_active[clause]) {
            if (lane == 0) {
                matches[clause] = 0;
                if (include_votes) {
                    votes[clause] = 0;
                    included_counts[clause] = 0;
                }
            }
            continue;
        }
        const unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
        bool masked_mismatch = false;
        bool vote_mismatch = false;
        int included = 0;
        for (int k = lane; k < chunks; k += 32) {
            unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
            unsigned top = plane[k * bits + bits - 1] & valid;
            unsigned absent = top & ~x[k];
            masked_mismatch |= (absent & literal_active[k]) != 0;
            if (include_votes) {
                vote_mismatch |= absent != 0;
                included += __popc(top);
            }
        }
        unsigned masked = __ballot_sync(0xffffffffu, masked_mismatch);
        unsigned vote = __ballot_sync(0xffffffffu, vote_mismatch);
        if (include_votes) {
            for (int offset = 16; offset; offset >>= 1)
                included += __shfl_down_sync(0xffffffffu, included, offset);
        }
        if (lane == 0) {
            matches[clause] = masked == 0u;
            if (include_votes) {
                votes[clause] = vote == 0u;
                included_counts[clause] = (unsigned)included;
            }
        }
    }
}

__device__ __noinline__ void tc_ae_coop_apply(
    unsigned *ta, const unsigned *x, const unsigned *literal_active,
    const unsigned char *decisions, const unsigned *feedback_masks,
    const unsigned *reuse_mask, int clauses, int chunks, int bits,
    unsigned filter, int boost, int reuse, float s)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int stride = gridDim.x * warps;
    for (int clause = blockIdx.x * warps + warp;
         clause < clauses; clause += stride) {
        int decision = decisions[clause];
        if (!decision) continue;
        unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
        const unsigned *mask = reuse && decision != 3
            ? reuse_mask : feedback_masks + (unsigned long long)clause * chunks;
        for (int k = lane; k < chunks; k += 32) {
            unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
            unsigned lit = literal_active[k] & valid;
            unsigned *word = plane + k * bits;
            if (decision == 1) {
                unsigned inc = lit & x[k];
                if (boost != 1 && s > 1.0f) inc &= ~mask[k];
                tc_inc(word, inc, bits);
                unsigned dec = lit & ~x[k];
                if (s > 1.0f) dec &= mask[k];
                tc_dec(word, dec, bits);
            } else if (decision == 2) {
                unsigned dec = lit;
                if (s > 1.0f) dec &= mask[k];
                tc_dec(word, dec, bits);
            } else {
                tc_inc(word, lit & ~x[k], bits);
            }
        }
    }
}

__device__ __noinline__ void tc_ae_coop_plan_type_i(
    const int *clause_active, const int *weight_row,
    unsigned char *decisions, const unsigned *included_counts,
    unsigned *feedback_masks, unsigned *reuse_mask,
    unsigned *first, unsigned *mask_scratch, TCPCG32 *rng,
    TCAEBlockScratch *scratch, uint64_t lane_power,
    int clauses, int chunks, int literals, int max_included,
    int reuse, float s, float probability, int reinforce)
{
    if (reuse && s > 1.0f) {
        tc_ae_direct_feedback_mask(first, mask_scratch, chunks, literals,
                                   s, rng, scratch, lane_power);
        for (int k = threadIdx.x; k < chunks; k += blockDim.x)
            reuse_mask[k] = mask_scratch[k];
        __syncthreads();
    }
    for (int clause = 0; clause < clauses; ++clause) {
        if (threadIdx.x == 0) {
            float draw = tc_pcg32_uniform(rng);
            bool correct_sign = reinforce ? weight_row[clause] >= 0
                                          : weight_row[clause] < 0;
            scratch->selected = !(draw > probability) &&
                                clause_active[clause] && correct_sign;
            if (scratch->selected && decisions[clause])
                (void)tc_pcg32_next(rng);
        }
        __syncthreads();
        if (scratch->selected && s > 1.0f && !reuse) {
            tc_ae_direct_feedback_mask(first, mask_scratch, chunks, literals,
                                       s, rng, scratch, lane_power);
            for (int k = threadIdx.x; k < chunks; k += blockDim.x)
                feedback_masks[(unsigned long long)clause * chunks + k] =
                    mask_scratch[k];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            bool fired = decisions[clause] != 0;
            decisions[clause] = !scratch->selected ? 0
                : fired && (int)included_counts[clause] <= max_included ? 1 : 2;
        }
        __syncthreads();
    }
}

__device__ __noinline__ void tc_ae_coop_plan_type_ii(
    const int *clause_active, const int *weight_row,
    unsigned char *decisions, TCPCG32 *rng, int clauses,
    float probability, int reinforce)
{
    if (threadIdx.x != 0) return;
    for (int clause = 0; clause < clauses; ++clause) {
        float draw = tc_pcg32_uniform(rng);
        bool correct_sign = reinforce ? weight_row[clause] < 0
                                      : weight_row[clause] >= 0;
        bool selected = !(draw > probability) &&
                        clause_active[clause] && correct_sign;
        bool fired = decisions[clause] != 0;
        if (selected && fired) (void)tc_pcg32_next(rng);
        decisions[clause] = selected && fired ? 3 : 0;
    }
}

// Consume all rejected Type I gates on thread 0 until the next selected
// clause. A selected clause must stop the scan before its patch and mask
// draws so the native PCG stream keeps its exact conditional order.
__device__ __noinline__ void tc_ae_coop_plan_type_i_scan(
    const int *clause_active, const int *weight_row,
    unsigned char *decisions, const unsigned *included_counts,
    unsigned *feedback_masks, unsigned *reuse_mask,
    unsigned *first, unsigned *mask_scratch, TCPCG32 *rng,
    TCAEBlockScratch *scratch, uint64_t lane_power,
    int clauses, int chunks, int literals, int max_included,
    int reuse, float s, float probability, int reinforce)
{
    if (reuse && s > 1.0f) {
        tc_ae_direct_feedback_mask(first, mask_scratch, chunks, literals,
                                   s, rng, scratch, lane_power);
        for (int k = threadIdx.x; k < chunks; k += blockDim.x)
            reuse_mask[k] = mask_scratch[k];
        __syncthreads();
    }
    int clause = 0;
    while (clause < clauses) {
        if (threadIdx.x == 0) {
            int selected = clauses;
            for (int next = clause; next < clauses; ++next) {
                float draw = tc_pcg32_uniform(rng);
                bool correct_sign = reinforce ? weight_row[next] >= 0
                                              : weight_row[next] < 0;
                if (!(draw > probability) && clause_active[next] && correct_sign) {
                    selected = next;
                    if (decisions[next]) (void)tc_pcg32_next(rng);
                    break;
                }
                decisions[next] = 0;
            }
            scratch->selected = selected;
        }
        __syncthreads();
        clause = scratch->selected;
        if (clause == clauses) break;
        if (s > 1.0f && !reuse) {
            tc_ae_direct_feedback_mask(first, mask_scratch, chunks, literals,
                                       s, rng, scratch, lane_power);
            for (int k = threadIdx.x; k < chunks; k += blockDim.x)
                feedback_masks[(unsigned long long)clause * chunks + k] =
                    mask_scratch[k];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            bool fired = decisions[clause] != 0;
            decisions[clause] = fired &&
                (int)included_counts[clause] <= max_included ? 1 : 2;
        }
        __syncthreads();
        ++clause;
    }
}

extern "C" __global__ __launch_bounds__(1024)
void tc_autoencoder_cpu_cooperative_train(
    unsigned *ta, const unsigned *X, int *weights,
    const int *clause_active, const unsigned *literal_active,
    const int *targets, const int *aux, const int *labels,
    const int *bounds, const int *Y,
    unsigned char *votes, int *local_sums, int *negative_order,
    double *draws, unsigned char *decisions, unsigned *feedback_masks,
    unsigned *reuse_mask, uint64_t *pcg_state,
    uint32_t *mt_keys, int *mt_position,
    int samples, int clauses, int chunks, int literals,
    int classes, int groups, int T, int max_positive,
    int bits, int boost, int max_included, int reuse,
    int mode, int option, unsigned filter,
    float s, double type_i_p, double type_ii_p, double q)
{
    auto grid = cooperative_groups::this_grid();
    __shared__ TCAEBlockScratch scratch;
    extern __shared__ unsigned shared_words[];
    unsigned *first = shared_words;
    unsigned *mask_scratch = first + literals;
    unsigned *included_counts = feedback_masks +
        (unsigned long long)clauses * chunks;
    TCPCG32 pcg{0};
    uint64_t lane_power = 1;
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) pcg.state = *pcg_state;
        lane_power = tc_ae_pcg_power(threadIdx.x);
        for (int literal = threadIdx.x; literal < literals;
             literal += blockDim.x) first[literal] = 0xffffffffu;
        tc_ae_block_initialize(&scratch, literals);
        tc_ae_direct_power_initialize(&scratch, lane_power);
    }
    grid.sync();
    for (int sample = 0; sample < samples; ++sample) {
        const unsigned *x = X + (unsigned long long)sample * chunks;
        int target = targets[sample];
        int *weight_row = weights + (unsigned long long)target * clauses;
        const unsigned *feedback_literal = literal_active +
            (classes > 1 ? (unsigned long long)target * chunks : 0);
        tc_ae_coop_precompute(ta, x, clause_active, feedback_literal,
                              votes, decisions, included_counts,
                              clauses, chunks, bits, filter, true);
        grid.sync();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            int sum = tc_cpu_clip(tc_cpu_vote_sum(weight_row, votes,
                                                  clause_active, clauses), -T, T);
            double p = labels[sample] ? (double)(T - sum) / (2 * T)
                                      : (double)(T + sum) / (2 * T);
            draws[0] = option ? p * p : p;
        }
        grid.sync();
        int reinforce = labels[sample] != 0;
        if (blockIdx.x == 0)
            tc_ae_coop_plan_type_i(
                clause_active, weight_row, decisions, included_counts,
                feedback_masks, reuse_mask, first, mask_scratch, &pcg, &scratch,
                lane_power, clauses, chunks, literals, max_included,
                reuse, s, (float)(draws[0] * type_i_p), reinforce);
        grid.sync();
        tc_ae_coop_apply(ta, x, feedback_literal, decisions,
                         feedback_masks, reuse_mask, clauses, chunks, bits,
                         filter, boost, reuse, s);
        grid.sync();
        tc_ae_coop_precompute(ta, x, clause_active, feedback_literal,
                              votes, decisions, included_counts,
                              clauses, chunks, bits, filter, false);
        grid.sync();
        if (blockIdx.x == 0)
            tc_ae_coop_plan_type_ii(
                clause_active, weight_row, decisions, &pcg, clauses,
                (float)(draws[0] * type_ii_p), reinforce);
        grid.sync();
        tc_ae_coop_apply(ta, x, feedback_literal, decisions,
                         feedback_masks, reuse_mask, clauses, chunks, bits,
                         filter, boost, reuse, s);
        grid.sync();
        if (blockIdx.x == 0)
            tc_cpu_weight_pass(weight_row, votes, clause_active, decisions,
                               &pcg, clauses, (float)draws[0], reinforce, 1);
        grid.sync();
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *pcg_state = pcg.state;
}

// Experimental Type I run-scan variant; the baseline kernel above remains intact.
extern "C" __global__ __launch_bounds__(1024)
void tc_autoencoder_cpu_cooperative_runscan_train(
    unsigned *ta, const unsigned *X, int *weights,
    const int *clause_active, const unsigned *literal_active,
    const int *targets, const int *aux, const int *labels,
    const int *bounds, const int *Y,
    unsigned char *votes, int *local_sums, int *negative_order,
    double *draws, unsigned char *decisions, unsigned *feedback_masks,
    unsigned *reuse_mask, uint64_t *pcg_state,
    uint32_t *mt_keys, int *mt_position,
    int samples, int clauses, int chunks, int literals,
    int classes, int groups, int T, int max_positive,
    int bits, int boost, int max_included, int reuse,
    int mode, int option, unsigned filter,
    float s, double type_i_p, double type_ii_p, double q)
{
    auto grid = cooperative_groups::this_grid();
    __shared__ TCAEBlockScratch scratch;
    extern __shared__ unsigned shared_words[];
    unsigned *first = shared_words;
    unsigned *mask_scratch = first + literals;
    unsigned *included_counts = feedback_masks +
        (unsigned long long)clauses * chunks;
    TCPCG32 pcg{0};
    uint64_t lane_power = 1;
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) pcg.state = *pcg_state;
        lane_power = tc_ae_pcg_power(threadIdx.x);
        for (int literal = threadIdx.x; literal < literals;
             literal += blockDim.x) first[literal] = 0xffffffffu;
        tc_ae_block_initialize(&scratch, literals);
        tc_ae_direct_power_initialize(&scratch, lane_power);
    }
    grid.sync();
    for (int sample = 0; sample < samples; ++sample) {
        const unsigned *x = X + (unsigned long long)sample * chunks;
        int target = targets[sample];
        int *weight_row = weights + (unsigned long long)target * clauses;
        const unsigned *feedback_literal = literal_active +
            (classes > 1 ? (unsigned long long)target * chunks : 0);
        tc_ae_coop_precompute(ta, x, clause_active, feedback_literal,
                              votes, decisions, included_counts,
                              clauses, chunks, bits, filter, true);
        grid.sync();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            int sum = tc_cpu_clip(tc_cpu_vote_sum(weight_row, votes,
                                                  clause_active, clauses), -T, T);
            double p = labels[sample] ? (double)(T - sum) / (2 * T)
                                      : (double)(T + sum) / (2 * T);
            draws[0] = option ? p * p : p;
        }
        grid.sync();
        int reinforce = labels[sample] != 0;
        if (blockIdx.x == 0)
            tc_ae_coop_plan_type_i_scan(
                clause_active, weight_row, decisions, included_counts,
                feedback_masks, reuse_mask, first, mask_scratch, &pcg, &scratch,
                lane_power, clauses, chunks, literals, max_included,
                reuse, s, (float)(draws[0] * type_i_p), reinforce);
        grid.sync();
        tc_ae_coop_apply(ta, x, feedback_literal, decisions,
                         feedback_masks, reuse_mask, clauses, chunks, bits,
                         filter, boost, reuse, s);
        grid.sync();
        tc_ae_coop_precompute(ta, x, clause_active, feedback_literal,
                              votes, decisions, included_counts,
                              clauses, chunks, bits, filter, false);
        grid.sync();
        if (blockIdx.x == 0)
            tc_ae_coop_plan_type_ii(
                clause_active, weight_row, decisions, &pcg, clauses,
                (float)(draws[0] * type_ii_p), reinforce);
        grid.sync();
        tc_ae_coop_apply(ta, x, feedback_literal, decisions,
                         feedback_masks, reuse_mask, clauses, chunks, bits,
                         filter, boost, reuse, s);
        grid.sync();
        if (blockIdx.x == 0)
            tc_cpu_weight_pass(weight_row, votes, clause_active, decisions,
                               &pcg, clauses, (float)draws[0], reinforce, 1);
        grid.sync();
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *pcg_state = pcg.state;
}
