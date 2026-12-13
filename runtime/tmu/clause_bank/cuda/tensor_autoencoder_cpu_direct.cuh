// Opt-in direct-index literal deduplication for ordered AE feedback.
// tensor_autoencoder_cpu_precompute.cuh must precede this file.

__device__ void tc_ae_direct_power_initialize(
    TCAEBlockScratch *scratch, uint64_t lane_power)
{
    // Direct deduplication uses the separate first[] table, leaving these
    // shared hash arrays available for powers A^0 ... A^blockDim.
    const int tid = threadIdx.x;
    scratch->hash_keys[tid] = (unsigned)lane_power;
    scratch->hash_first[tid] = (unsigned)(lane_power >> 32);
    if (tid == 0) {
        uint64_t last = tc_ae_pcg_power(blockDim.x);
        scratch->hash_keys[blockDim.x] = (unsigned)last;
        scratch->hash_first[blockDim.x] = (unsigned)(last >> 32);
    }
    __syncthreads();
}

__device__ int tc_ae_direct_subset(
    unsigned *first, unsigned *mask, int chunks, int literals, int count,
    TCPCG32 *rng, TCAEBlockScratch *scratch, uint64_t lane_power)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned divisor = (unsigned)literals;
    for (int k = tid; k < chunks; k += blockDim.x) mask[k] = 0u;
    if (tid == 0) {
        scratch->base = rng->state;
        scratch->remaining = count;
    }
    __syncthreads();
    int consumed = 0;
    while (scratch->remaining > 0) {
        uint64_t candidate_state = scratch->base * lane_power;
        unsigned raw = tc_ae_pcg_output(candidate_state);
        unsigned quotient = __umulhi(raw, scratch->reciprocal);
        unsigned candidate = divisor == 1u ? 0u : raw - quotient * divisor;
        if (candidate >= divisor) candidate -= divisor;
        unsigned bit = 1u << (candidate & 31);
        bool unseen = !(mask[candidate >> 5] & bit);
        if (unseen) atomicMin(first + candidate, (unsigned)tid);
        __syncthreads();
        bool owner = unseen && first[candidate] == (unsigned)tid;
        unsigned ballot = __ballot_sync(0xffffffffu, owner);
        if (lane == 0) scratch->eligible_masks[warp] = ballot;
        __syncthreads();
        int novel = 0;
        if (warp == 0) {
            int partial = lane < blockDim.x / 32
                ? __popc(scratch->eligible_masks[lane]) : 0;
            novel = __reduce_add_sync(0xffffffffu, partial);
        }
        if (tid == 0) {
            int needed = scratch->remaining;
            int cutoff = blockDim.x - 1;
            if (novel >= needed) {
                int rank = needed;
                for (int w = 0; w < blockDim.x / 32; ++w) {
                    unsigned bits = scratch->eligible_masks[w];
                    int population = __popc(bits);
                    if (rank > population) {
                        rank -= population;
                    } else {
                        for (int n = 1; n < rank; ++n) bits &= bits - 1;
                        cutoff = w * 32 + __ffs((int)bits) - 1;
                        break;
                    }
                }
            }
            scratch->cutoff = cutoff;
            scratch->accepted = novel < needed ? novel : needed;
            int advance = cutoff + 1;
            uint64_t power = ((uint64_t)scratch->hash_first[advance] << 32)
                             | scratch->hash_keys[advance];
            scratch->base *= power;
            rng->state = scratch->base;
            scratch->remaining -= scratch->accepted;
            consumed += advance;
        }
        __syncthreads();
        if (owner && tid <= scratch->cutoff)
            atomicOr(mask + (candidate >> 5), bit);
        // Clear all owners, including speculative candidates after cutoff.
        if (owner) first[candidate] = 0xffffffffu;
        __syncthreads();
    }
    return consumed;
}

__device__ void tc_ae_direct_feedback_mask(
    unsigned *first, unsigned *mask, int chunks, int literals, float s,
    TCPCG32 *rng, TCAEBlockScratch *scratch, uint64_t lane_power)
{
    if (threadIdx.x == 0) {
        float p = (float)(1.0 / (double)s);
        float mean = (float)literals * p;
        float variance = (float)literals * p * (1.0f - p);
        scratch->normal_active = tc_cpu_clip(tc_pcg32_normal(
            rng, (double)mean, (double)variance), 0, literals);
    }
    __syncthreads();
    (void)tc_ae_direct_subset(first, mask, chunks, literals,
                              scratch->normal_active, rng, scratch, lane_power);
}

__device__ void tc_ae_direct_feedback_precomputed(
    unsigned *ta, const unsigned *x, const int *clause_active,
    const unsigned *literal_active, const int *weight_row,
    const unsigned char *matches, const unsigned *included_counts,
    unsigned *first, unsigned *mask_scratch, TCPCG32 *rng,
    TCAEBlockScratch *scratch, uint64_t lane_power,
    int clauses, int chunks, int literals, int bits,
    unsigned filter, int boost, int max_included, int reuse, float s,
    float probability, int type_i, int reinforce)
{
    if (type_i && reuse && s > 1.0f)
        tc_ae_direct_feedback_mask(first, mask_scratch, chunks, literals,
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
                    tc_ae_direct_feedback_mask(first, mask_scratch, chunks,
                                               literals, s, rng, scratch, lane_power);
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

extern "C" __global__ __launch_bounds__(1024)
void tc_autoencoder_cpu_block_direct_train(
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
    extern __shared__ unsigned shared_words[];
    unsigned *first = shared_words;
    unsigned *mask_scratch = first + literals;
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *pcg_state;
    const uint64_t lane_power = tc_ae_pcg_power(threadIdx.x);
    for (int literal = threadIdx.x; literal < literals; literal += blockDim.x)
        first[literal] = 0xffffffffu;
    tc_ae_block_initialize(&scratch, literals);
    tc_ae_direct_power_initialize(&scratch, lane_power);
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
        tc_ae_direct_feedback_precomputed(
            ta, x, clause_active, feedback_literal, weight_row,
            decisions, feedback_masks, first, mask_scratch, &pcg, &scratch,
            lane_power, clauses, chunks, literals, bits, filter,
            boost, max_included, reuse, s,
            (float)(scratch.step_p * type_i_p), 1, reinforce);
        tc_ae_precompute_clauses(ta, x, clause_active, feedback_literal,
                                 votes, decisions, feedback_masks,
                                 clauses, chunks, bits, filter, 0);
        tc_ae_direct_feedback_precomputed(
            ta, x, clause_active, feedback_literal, weight_row,
            decisions, feedback_masks, first, mask_scratch, &pcg, &scratch,
            lane_power, clauses, chunks, literals, bits, filter,
            boost, max_included, reuse, s,
            (float)(scratch.step_p * type_ii_p), 0, reinforce);
        tc_cpu_weight_pass(weight_row, votes, clause_active, decisions, &pcg,
                           clauses, (float)scratch.step_p, reinforce, 1);
        __syncthreads();
    }
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}
