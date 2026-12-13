// Optional clause-parallel match planning for exact ordered AE feedback.
// tensor_autoencoder_cpu_block.cuh must precede this file.

// Keeping this scan out of the monolithic trainer avoids a ptxas sm_90
// segmentation fault when the full Tensor module is assembled to CUBIN.
__device__ __noinline__ void tc_ae_precompute_clauses(
    const unsigned *ta, const unsigned *x, const int *clause_active,
    const unsigned *literal_active,
    unsigned char *votes, unsigned char *matches, unsigned *included_counts,
    int clauses, int chunks, int bits, unsigned filter, int include_votes)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int clause = warp; clause < clauses; clause += warps) {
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
    __syncthreads();
}

__device__ void tc_ae_block_feedback_precomputed(
    unsigned *ta, const unsigned *x, const int *clause_active,
    const unsigned *literal_active, const int *weight_row,
    const unsigned char *matches, const unsigned *included_counts,
    unsigned *mask_scratch, TCPCG32 *rng, TCAEBlockScratch *scratch,
    uint64_t lane_power, int clauses, int chunks, int literals, int bits,
    unsigned filter, int boost, int max_included, int reuse, float s,
    float probability, int type_i, int reinforce)
{
    if (type_i && reuse && s > 1.0f)
        tc_ae_block_feedback_mask(mask_scratch, chunks, literals,
                                  s, rng, scratch, lane_power);
    for (int clause = 0; clause < clauses; ++clause) {
        if (threadIdx.x == 0) {
            float draw = tc_pcg32_uniform(rng);
            int correct_sign = type_i
                ? (reinforce ? weight_row[clause] >= 0 : weight_row[clause] < 0)
                : (reinforce ? weight_row[clause] < 0 : weight_row[clause] >= 0);
            scratch->selected = !(draw > probability) &&
                                clause_active[clause] && correct_sign;
        }
        __syncthreads();
        if (scratch->selected) {
            bool fired = matches[clause] != 0;
            if (threadIdx.x == 0 && fired) (void)tc_pcg32_next(rng);
            int decision = 0;
            if (type_i) {
                if (s > 1.0f && !reuse)
                    tc_ae_block_feedback_mask(mask_scratch, chunks, literals,
                                              s, rng, scratch, lane_power);
                decision = fired && (int)included_counts[clause] <= max_included
                    ? 1 : 2;
            } else if (fired) {
                decision = 3;
            }
            if (decision)
                tc_ae_block_apply(ta, x, literal_active, mask_scratch,
                                  clause, decision, chunks, bits, filter,
                                  boost, s);
        }
        __syncthreads();
    }
}

extern "C" __global__ void tc_autoencoder_cpu_block_precompute_train(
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
    if (blockIdx.x != 0) return;
    __shared__ TCAEBlockScratch scratch;
    extern __shared__ unsigned mask_scratch[];
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *pcg_state;
    const uint64_t lane_power = tc_ae_pcg_power(threadIdx.x);
    tc_ae_block_initialize(&scratch, literals);
    for (int sample = 0; sample < samples; ++sample) {
        const unsigned *x = X + (unsigned long long)sample * chunks;
        int target = targets[sample];
        int *weight_row = weights + (unsigned long long)target * clauses;
        const unsigned *feedback_literal = literal_active +
            (classes > 1 ? (unsigned long long)target * chunks : 0);
        tc_ae_precompute_clauses(ta, x, clause_active, feedback_literal,
                                 votes, decisions, feedback_masks,
                                 clauses, chunks, bits, filter, 1);
        if (threadIdx.x == 0) {
            int sum = tc_cpu_clip(tc_cpu_vote_sum(weight_row, votes,
                                                  clause_active, clauses), -T, T);
            double p = labels[sample] ? (double)(T - sum) / (2 * T)
                                      : (double)(T + sum) / (2 * T);
            scratch.step_p = option ? p * p : p;
        }
        __syncthreads();
        int reinforce = labels[sample] != 0;
        tc_ae_block_feedback_precomputed(
            ta, x, clause_active, feedback_literal, weight_row,
            decisions, feedback_masks, mask_scratch, &pcg, &scratch,
            lane_power, clauses, chunks, literals, bits, filter,
            boost, max_included, reuse, s,
            (float)(scratch.step_p * type_i_p), 1, reinforce);
        tc_ae_precompute_clauses(ta, x, clause_active, feedback_literal,
                                 votes, decisions, feedback_masks,
                                 clauses, chunks, bits, filter, 0);
        tc_ae_block_feedback_precomputed(
            ta, x, clause_active, feedback_literal, weight_row,
            decisions, feedback_masks, mask_scratch, &pcg, &scratch,
            lane_power, clauses, chunks, literals, bits, filter,
            boost, max_included, reuse, s,
            (float)(scratch.step_p * type_ii_p), 0, reinforce);
        tc_cpu_weight_pass(weight_row, votes, clause_active, decisions, &pcg,
                           clauses, (float)scratch.step_p, reinforce, 1);
        __syncthreads();
    }
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}

// Keep the ordinary precompute kernel for 128–512 threads. This variant
// constrains register use so a 1024-thread CTA can fit one SM register file.
extern "C" __global__ __launch_bounds__(1024)
void tc_autoencoder_cpu_block_precompute_1024_train(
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
    if (blockIdx.x != 0) return;
    __shared__ TCAEBlockScratch scratch;
    extern __shared__ unsigned mask_scratch[];
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *pcg_state;
    const uint64_t lane_power = tc_ae_pcg_power(threadIdx.x);
    tc_ae_block_initialize(&scratch, literals);
    for (int sample = 0; sample < samples; ++sample) {
        const unsigned *x = X + (unsigned long long)sample * chunks;
        int target = targets[sample];
        int *weight_row = weights + (unsigned long long)target * clauses;
        const unsigned *feedback_literal = literal_active +
            (classes > 1 ? (unsigned long long)target * chunks : 0);
        tc_ae_precompute_clauses(ta, x, clause_active, feedback_literal,
                                 votes, decisions, feedback_masks,
                                 clauses, chunks, bits, filter, 1);
        if (threadIdx.x == 0) {
            int sum = tc_cpu_clip(tc_cpu_vote_sum(weight_row, votes,
                                                  clause_active, clauses), -T, T);
            double p = labels[sample] ? (double)(T - sum) / (2 * T)
                                      : (double)(T + sum) / (2 * T);
            scratch.step_p = option ? p * p : p;
        }
        __syncthreads();
        int reinforce = labels[sample] != 0;
        tc_ae_block_feedback_precomputed(
            ta, x, clause_active, feedback_literal, weight_row,
            decisions, feedback_masks, mask_scratch, &pcg, &scratch,
            lane_power, clauses, chunks, literals, bits, filter,
            boost, max_included, reuse, s,
            (float)(scratch.step_p * type_i_p), 1, reinforce);
        tc_ae_precompute_clauses(ta, x, clause_active, feedback_literal,
                                 votes, decisions, feedback_masks,
                                 clauses, chunks, bits, filter, 0);
        tc_ae_block_feedback_precomputed(
            ta, x, clause_active, feedback_literal, weight_row,
            decisions, feedback_masks, mask_scratch, &pcg, &scratch,
            lane_power, clauses, chunks, literals, bits, filter,
            boost, max_included, reuse, s,
            (float)(scratch.step_p * type_ii_p), 0, reinforce);
        tc_cpu_weight_pass(weight_row, votes, clause_active, decisions, &pcg,
                           clauses, (float)scratch.step_p, reinforce, 1);
        __syncthreads();
    }
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}
