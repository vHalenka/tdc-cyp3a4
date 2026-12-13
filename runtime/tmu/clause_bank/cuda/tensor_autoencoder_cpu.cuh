// Autoencoder-only ordered feedback. The PCG draw order is identical to
// tc_shared_cpu_train; random mask construction uses CTA shared memory.
// shared_cpu_compatible.cuh must precede this file in the CUDA source.

__device__ void tc_ae_type_i_feedback_pass(
    unsigned *ta, const unsigned *x, const int *clause_active,
    const unsigned *literal_active, const int *weight_row,
    unsigned char *decisions, unsigned *feedback_masks,
    unsigned *mask_scratch, TCPCG32 *rng,
    int clauses, int chunks, int literals, int bits, unsigned filter,
    int boost, int max_included, int reuse, float s,
    float probability, int reinforce)
{
    if (threadIdx.x == 0) {
        if (reuse && s > 1.0f)
            tc_cpu_feedback_mask(mask_scratch, chunks, literals, s, rng);
        for (int clause = 0; clause < clauses; ++clause) {
            decisions[clause] = 0;
            // Native Type I draws before testing the clause active flag.
            float draw = tc_pcg32_uniform(rng);
            int correct_sign = reinforce ? weight_row[clause] >= 0
                                         : weight_row[clause] < 0;
            if (draw > probability || !clause_active[clause] || !correct_sign)
                continue;
            bool fired = tc_cpu_clause_match(ta, x, literal_active,
                                             clause, chunks, bits, filter);
            if (fired) (void)tc_pcg32_next(rng);
            unsigned *mask = feedback_masks + (unsigned long long)clause * chunks;
            if (s > 1.0f) {
                if (!reuse)
                    tc_cpu_feedback_mask(mask_scratch, chunks, literals, s, rng);
                for (int k = 0; k < chunks; ++k) mask[k] = mask_scratch[k];
            }
            decisions[clause] = fired && tc_cpu_included_count(
                ta, clause, chunks, bits, filter) <= max_included ? 1 : 2;
        }
    }
    __syncthreads();
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        int decision = decisions[clause];
        if (!decision) continue;
        unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
        const unsigned *mask = feedback_masks + (unsigned long long)clause * chunks;
        for (int k = 0; k < chunks; ++k) {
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
            } else {
                unsigned dec = lit;
                if (s > 1.0f) dec &= mask[k];
                tc_dec(word, dec, bits);
            }
        }
    }
    __syncthreads();
}

__device__ void tc_ae_class_step(
    unsigned *ta, const unsigned *x, int *weight_row,
    const unsigned char *votes, const int *clause_active,
    const unsigned *literal_active, unsigned char *decisions,
    unsigned *feedback_masks, unsigned *mask_scratch, TCPCG32 *rng,
    int clauses, int chunks, int literals, int bits, unsigned filter,
    int boost, int max_included, int reuse, float s,
    double type_i_p, double type_ii_p, double update_p, int reinforce)
{
    tc_ae_type_i_feedback_pass(ta, x, clause_active, literal_active, weight_row,
                               decisions, feedback_masks, mask_scratch, rng,
                               clauses, chunks, literals, bits, filter, boost,
                               max_included, reuse, s,
                               (float)(update_p * type_i_p), reinforce);
    tc_cpu_feedback_pass(ta, x, clause_active, literal_active, weight_row,
                         decisions, feedback_masks, mask_scratch, rng,
                         clauses, chunks, literals, bits, filter, boost,
                         max_included, reuse, s,
                         (float)(update_p * type_ii_p), 0, reinforce);
    tc_cpu_weight_pass(weight_row, votes, clause_active, decisions, rng,
                       clauses, (float)update_p, reinforce, 1);
}

extern "C" __global__ void tc_autoencoder_cpu_train(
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
    extern __shared__ unsigned mask_scratch[];
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *pcg_state;
    __shared__ double step_p;
    for (int sample = 0; sample < samples; ++sample) {
        const unsigned *x = X + (unsigned long long)sample * chunks;
        int *weight_row = weights + (unsigned long long)targets[sample] * clauses;
        const unsigned *feedback_literal = literal_active +
            (classes > 1 ? (unsigned long long)targets[sample] * chunks : 0);
        for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x)
            votes[clause] = tc_cpu_clause_match(ta, x, nullptr,
                                                clause, chunks, bits, filter);
        __syncthreads();
        if (threadIdx.x == 0) {
            int sum = tc_cpu_clip(tc_cpu_vote_sum(weight_row, votes, clause_active,
                                                  clauses), -T, T);
            double p = labels[sample] ? (double)(T - sum) / (2 * T)
                                      : (double)(T + sum) / (2 * T);
            step_p = option ? p * p : p;
        }
        __syncthreads();
        tc_ae_class_step(ta, x, weight_row, votes, clause_active, feedback_literal,
                         decisions, feedback_masks, mask_scratch, &pcg,
                         clauses, chunks, literals, bits, filter, boost,
                         max_included, reuse, s, type_i_p, type_ii_p,
                         step_p, labels[sample] != 0);
        __syncthreads();
    }
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}

// PCG is a multiplicative congruential generator. Lanes may calculate
// speculative draws independently, provided that the cursor commits only
// through the final accepted candidate in a batch.
__device__ __forceinline__ uint64_t tc_ae_pcg_power(unsigned count)
{
    uint64_t result = 1;
    uint64_t factor = UINT64_C(6364136223846793005);
    while (count) {
        if (count & 1u) result *= factor;
        factor *= factor;
        count >>= 1;
    }
    return result;
}

__device__ __forceinline__ uint32_t tc_ae_pcg_output(uint64_t state)
{
    uint32_t count = (uint32_t)(state >> 61);
    return (uint32_t)((state ^ (state >> 22)) >> (22 + count));
}

__device__ int tc_ae_subset_warp(
    unsigned *mask, int chunks, int literals, int count, TCPCG32 *rng)
{
    const unsigned full = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    for (int k = lane; k < chunks; k += 32) mask[k] = 0u;
    __syncwarp(full);
    int remaining = count;
    int consumed = 0;
    const uint64_t lane_power = tc_ae_pcg_power(lane);
    const unsigned divisor = (unsigned)literals;
    const unsigned reciprocal = divisor == 1u ? 0u
        : (unsigned)((UINT64_C(1) << 32) / divisor);
    while (remaining > 0) {
        uint64_t base = rng->state;
        unsigned low = __shfl_sync(full, (unsigned)base, 0);
        unsigned high = __shfl_sync(full, (unsigned)(base >> 32), 0);
        base = ((uint64_t)high << 32) | low;
        uint64_t candidate_state = base * lane_power;
        unsigned raw = tc_ae_pcg_output(candidate_state);
        unsigned quotient = __umulhi(raw, reciprocal);
        unsigned candidate = divisor == 1u ? 0u : raw - quotient * divisor;
        if (candidate >= divisor) candidate -= divisor;
        unsigned bit = 1u << (candidate & 31);
        bool unseen = !(mask[candidate >> 5] & bit);
        unsigned peers = __match_any_sync(full, candidate);
        bool eligible = unseen && (__ffs((int)peers) == lane + 1);
        unsigned eligible_mask = __ballot_sync(full, eligible);
        int cutoff = 31;
        if (lane == 0 && __popc(eligible_mask) >= remaining) {
            unsigned pending = eligible_mask;
            for (int n = 1; n < remaining; ++n) pending &= pending - 1;
            cutoff = __ffs((int)pending) - 1;
        }
        cutoff = __shfl_sync(full, cutoff, 0);
        if (eligible && lane <= cutoff) atomicOr(mask + (candidate >> 5), bit);
        unsigned committed = eligible_mask & (cutoff == 31
            ? 0xffffffffu : ((1u << (cutoff + 1)) - 1u));
        remaining -= __popc(committed);
        consumed += cutoff + 1;
        uint64_t successor = candidate_state * UINT64_C(6364136223846793005);
        unsigned successor_low = __shfl_sync(full, (unsigned)successor, cutoff);
        unsigned successor_high = __shfl_sync(full, (unsigned)(successor >> 32), cutoff);
        if (lane == 0)
            rng->state = ((uint64_t)successor_high << 32) | successor_low;
        __syncwarp(full);
    }
    return consumed;
}

__device__ void tc_ae_feedback_mask_warp(
    unsigned *mask, int chunks, int literals, float s, TCPCG32 *rng)
{
    int active = 0;
    if ((threadIdx.x & 31) == 0) {
        float p = (float)(1.0 / (double)s);
        float mean = (float)literals * p;
        float variance = (float)literals * p * (1.0f - p);
        active = tc_cpu_clip(tc_pcg32_normal(rng, (double)mean,
                                            (double)variance), 0, literals);
    }
    active = __shfl_sync(0xffffffffu, active, 0);
    (void)tc_ae_subset_warp(mask, chunks, literals, active, rng);
}

extern "C" __global__ void tc_ae_mask_probe(
    uint64_t *state, unsigned *mask, int *consumed,
    int literals, int count)
{
    if (blockIdx.x != 0) return;
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *state;
    int draws = tc_ae_subset_warp(mask, (literals + 31) / 32,
                                  literals, count, &pcg);
    if (threadIdx.x == 0) {
        *state = pcg.state;
        *consumed = draws;
    }
}

__device__ __forceinline__ bool tc_ae_match_warp(
    const unsigned *ta, const unsigned *x, const unsigned *literal_active,
    int clause, int chunks, int bits, unsigned filter)
{
    const int lane = threadIdx.x & 31;
    const unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
    bool mismatch = false;
    for (int k = lane; k < chunks; k += 32) {
        unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
        unsigned active = literal_active ? literal_active[k] : valid;
        mismatch |= (plane[k * bits + bits - 1] & active & valid & ~x[k]) != 0;
    }
    return __ballot_sync(0xffffffffu, mismatch) == 0u;
}

__device__ __forceinline__ int tc_ae_included_warp(
    const unsigned *ta, int clause, int chunks, int bits, unsigned filter)
{
    const int lane = threadIdx.x & 31;
    const unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
    int included = 0;
    for (int k = lane; k < chunks; k += 32) {
        unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
        included += __popc(plane[k * bits + bits - 1] & valid);
    }
    for (int offset = 16; offset; offset >>= 1)
        included += __shfl_down_sync(0xffffffffu, included, offset);
    return __shfl_sync(0xffffffffu, included, 0);
}

__device__ void tc_ae_apply_warp(
    unsigned *ta, const unsigned *x, const unsigned *literal_active,
    const unsigned *mask, int clause, int decision, int chunks, int bits,
    unsigned filter, int boost, float s)
{
    const int lane = threadIdx.x & 31;
    unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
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
    __syncwarp(0xffffffffu);
}

__device__ void tc_ae_warp_feedback_pass(
    unsigned *ta, const unsigned *x, const int *clause_active,
    const unsigned *literal_active, const int *weight_row,
    unsigned *mask_scratch, TCPCG32 *rng,
    int clauses, int chunks, int literals, int bits, unsigned filter,
    int boost, int max_included, int reuse, float s,
    float probability, int type_i, int reinforce)
{
    const int lane = threadIdx.x & 31;
    if (type_i && reuse && s > 1.0f)
        tc_ae_feedback_mask_warp(mask_scratch, chunks, literals, s, rng);
    for (int clause = 0; clause < clauses; ++clause) {
        int selected = 0;
        if (lane == 0) {
            float draw = tc_pcg32_uniform(rng);
            int correct_sign = type_i
                ? (reinforce ? weight_row[clause] >= 0 : weight_row[clause] < 0)
                : (reinforce ? weight_row[clause] < 0 : weight_row[clause] >= 0);
            selected = !(draw > probability) && clause_active[clause] && correct_sign;
        }
        selected = __shfl_sync(0xffffffffu, selected, 0);
        if (!selected) continue;
        bool fired = tc_ae_match_warp(ta, x, literal_active,
                                      clause, chunks, bits, filter);
        if (lane == 0 && fired) (void)tc_pcg32_next(rng);
        int decision = 0;
        if (type_i) {
            if (s > 1.0f && !reuse)
                tc_ae_feedback_mask_warp(mask_scratch, chunks, literals, s, rng);
            int included = fired ? tc_ae_included_warp(
                ta, clause, chunks, bits, filter) : 0;
            decision = fired && included <= max_included ? 1 : 2;
        } else if (fired) {
            decision = 3;
        }
        if (decision)
            tc_ae_apply_warp(ta, x, literal_active, mask_scratch,
                             clause, decision, chunks, bits, filter, boost, s);
    }
}

extern "C" __global__ void tc_autoencoder_cpu_warp_train(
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
    extern __shared__ unsigned mask_scratch[];
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *pcg_state;
    __shared__ double step_p;
    for (int sample = 0; sample < samples; ++sample) {
        const unsigned *x = X + (unsigned long long)sample * chunks;
        int *weight_row = weights + (unsigned long long)targets[sample] * clauses;
        const unsigned *feedback_literal = literal_active +
            (classes > 1 ? (unsigned long long)targets[sample] * chunks : 0);
        for (int clause = 0; clause < clauses; ++clause) {
            bool fired = tc_ae_match_warp(ta, x, nullptr,
                                           clause, chunks, bits, filter);
            if (threadIdx.x == 0) votes[clause] = fired;
        }
        __syncwarp(0xffffffffu);
        if (threadIdx.x == 0) {
            int sum = tc_cpu_clip(tc_cpu_vote_sum(weight_row, votes,
                                                  clause_active, clauses), -T, T);
            double p = labels[sample] ? (double)(T - sum) / (2 * T)
                                      : (double)(T + sum) / (2 * T);
            step_p = option ? p * p : p;
        }
        __syncwarp(0xffffffffu);
        int reinforce = labels[sample] != 0;
        tc_ae_warp_feedback_pass(ta, x, clause_active, feedback_literal,
                                 weight_row, mask_scratch, &pcg,
                                 clauses, chunks, literals, bits, filter,
                                 boost, max_included, reuse, s,
                                 (float)(step_p * type_i_p), 1, reinforce);
        tc_ae_warp_feedback_pass(ta, x, clause_active, feedback_literal,
                                 weight_row, mask_scratch, &pcg,
                                 clauses, chunks, literals, bits, filter,
                                 boost, max_included, reuse, s,
                                 (float)(step_p * type_ii_p), 0, reinforce);
        tc_cpu_weight_pass(weight_row, votes, clause_active, decisions, &pcg,
                           clauses, (float)step_p, reinforce, 1);
        __syncwarp(0xffffffffu);
    }
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}
