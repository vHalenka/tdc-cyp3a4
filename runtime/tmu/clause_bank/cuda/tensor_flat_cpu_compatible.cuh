// Native ordered flat-classifier feedback. cpu_random.cuh and
// shared_cpu_compatible.cuh precede this header in the Tensor module.

__device__ __forceinline__ uint64_t tc_flat_pcg_power(int count)
{
    uint64_t factor = UINT64_C(6364136223846793005), power = 1;
    while (count) {
        if (count & 1) power *= factor;
        factor *= factor;
        count >>= 1;
    }
    return power;
}

__device__ __forceinline__ unsigned tc_flat_literal_index(
    unsigned raw, unsigned literals, unsigned reciprocal)
{
    if (literals == 1) return 0;
    // floor(2^32 / literals) underestimates the quotient by at most one.
    unsigned item = raw - __umulhi(raw, reciprocal) * literals;
    return item >= literals ? item - literals : item;
}

__device__ __forceinline__ int tc_flat_mask_count(
    TCPCG32 *pcg, int literals, float mean, float variance)
{
    return tc_cpu_clip(tc_pcg32_normal(pcg, (double)mean, (double)variance), 0, literals);
}

__device__ void tc_flat_scalar_mask(
    unsigned *output, int chunks, unsigned literals, unsigned reciprocal,
    float mean, float variance, TCPCG32 *pcg)
{
    for (int k = 0; k < chunks; ++k) output[k] = 0;
    int remaining = tc_flat_mask_count(pcg, literals, mean, variance);
    while (remaining-- > 0) {
        unsigned item;
        do {
            item = tc_flat_literal_index(tc_pcg32_next(pcg), literals, reciprocal);
        } while (output[item >> 5] & (1u << (item & 31)));
        output[item >> 5] |= 1u << (item & 31);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void tc_flat_warp_mask(
    unsigned *output, unsigned *scratch, int chunks, unsigned literals,
    unsigned reciprocal, float mean, float variance, TCPCG32 *pcg, uint64_t power)
{
    constexpr unsigned Full = 0xffffffffu;
    int lane = threadIdx.x & 31;
    for (int k = lane; k < chunks; k += 32) scratch[k] = 0;
    int remaining = lane == 0 ? tc_flat_mask_count(pcg, literals, mean, variance) : 0;
    remaining = __shfl_sync(Full, remaining, 0);
    __syncwarp(Full);
    while (remaining > 0) {
        // Speculate one draw per lane. Rank the first appearance of each
        // missing literal, then commit only the scalar sampler's prefix.
        uint64_t start = __shfl_sync(Full, (unsigned long long)pcg->state, 0);
        TCPCG32 speculative{start * power};
        unsigned item = tc_flat_literal_index(tc_pcg32_next(&speculative), literals, reciprocal);
        unsigned bit = 1u << (item & 31);
        unsigned peers = __match_any_sync(Full, item);
        bool novel = __ffs(peers) == lane + 1 && !(scratch[item >> 5] & bit);
        unsigned accepted = __ballot_sync(Full, novel);
        int hits = __popc(accepted);
        int rank = __popc(accepted & ((1u << lane) - 1u));
        bool keep = novel && rank < remaining;
        unsigned consumed = hits >= remaining
            ? __reduce_max_sync(Full, (unsigned)(keep ? lane + 1 : 0)) : 32u;
        __syncwarp(Full);  // Finish every lane's novelty read before any mask write.
        if (keep) atomicOr(scratch + (item >> 5), bit);
        uint64_t cursor = __shfl_sync(Full, (unsigned long long)speculative.state, consumed - 1);
        if (lane == 0) pcg->state = cursor;
        remaining -= min(remaining, hits);
        __syncwarp(Full);
    }
    for (int k = lane; k < chunks; k += 32) output[k] = scratch[k];
    __syncwarp(Full);
}
#endif

__device__ __forceinline__ int tc_flat_next_clause(
    int &next, int end, unsigned char *decisions, const int *active,
    const unsigned char *votes, TCPCG32 *pcg, float gate)
{
    while (next < end) {
        int clause = next++;
        decisions[clause] = 0;
        if (tc_pcg32_uniform(pcg) > gate || !active[clause]) continue;
        if (votes[clause]) (void)tc_pcg32_next(pcg);
        return clause;
    }
    return end;
}

__device__ __forceinline__ int tc_flat_type_i_decision(
    const unsigned char *votes, const unsigned *ta, int clause, int chunks,
    int literals, int bits, unsigned filter, int max_included)
{
    return votes[clause] && (max_included >= literals ||
        tc_cpu_included_count(ta, clause, chunks, bits, filter) <= max_included) ? 1 : 2;
}

__device__ void tc_flat_cpu_step_body(
    unsigned *ta, const unsigned *x, int *weights,
    const int *clause_active, const unsigned *literal_active,
    unsigned char *votes, unsigned char *decisions,
    unsigned *feedback_masks, TCPCG32 *pcg, float *update_history,
    int step, int clauses, int chunks, int literals, int bits, unsigned filter,
    int T, int weighted, int type_i, int type_ii, int confidence,
    int positive, int boost, int max_included,
    float s, double type_i_p, double type_ii_p)
{
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x)
        votes[clause] = tc_cpu_clause_match(ta, x, literal_active,
                                             clause, chunks, bits, filter);
    __syncthreads();
    __shared__ double probability;
    if (threadIdx.x == 0) {
        int sum = 0;
        for (int clause = 0; clause < clauses; ++clause)
            if (clause_active[clause] && votes[clause])
                sum += weights[clause];
        sum = tc_cpu_clip(sum, -T, T);
        probability = confidence ? (double)(T - abs(sum)) / (double)T
            : positive ? (double)(T - sum) / (double)(2 * T)
                       : (double)(T + sum) / (double)(2 * T);
        if (update_history) update_history[step] = (float)probability;
        if (weighted) {
            for (int clause = 0; clause < clauses; ++clause) {
                if (clause_active[clause] && votes[clause]
                    && (positive ? weights[clause] != -1 : weights[clause] != 1)
                    && tc_pcg32_uniform(pcg) <= (float)probability)
                    weights[clause] += positive ? 1 : -1;
            }
        }
    }
    __syncthreads();
    float p = s > 1.f ? (float)(1.0 / (double)s) : 0.f;
    float mean = (float)literals * p;
    float variance = (float)literals * p * (1.f - p);
    unsigned reciprocal = literals > 1 ? (unsigned)((1ull << 32) / (unsigned)literals) : 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ unsigned local_mask[64];
#endif
    for (int kind = 0; kind < 2; ++kind) {
        if ((kind == 0 && !type_i) || (kind == 1 && !type_ii)) continue;
        bool first_half = (kind == 0) == (positive != 0);
        int begin = first_half ? 0 : clauses / 2;
        int end = first_half ? clauses / 2 : clauses;
        float gate = (float)(probability * (kind == 0 ? type_i_p : type_ii_p));
        // Gates of the other polarity still consume their unconditional draws.
        // Matches remain valid because Type I and II touch disjoint clauses.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (kind == 0 && s > 1.f && blockDim.x >= 32 && chunks <= 64
                && literals >= 256 && mean >= 16.f) {
            if (threadIdx.x < 32) {
                int lane = threadIdx.x;
                int next = begin;
                if (lane == 0 && begin) pcg->state *= tc_flat_pcg_power(begin);
                uint64_t power = tc_flat_pcg_power(lane);
                while (true) {
                    int clause = lane == 0
                        ? tc_flat_next_clause(next, end, decisions, clause_active, votes, pcg, gate)
                        : end;
                    clause = __shfl_sync(0xffffffffu, clause, 0);
                    if (clause == end) break;
                    tc_flat_warp_mask(feedback_masks + (unsigned long long)clause * chunks,
                                      local_mask, chunks, literals, reciprocal, mean, variance, pcg, power);
                    if (lane == 0)
                        decisions[clause] = tc_flat_type_i_decision(
                            votes, ta, clause, chunks, literals, bits, filter, max_included);
                }
                if (lane == 0 && end < clauses) pcg->state *= tc_flat_pcg_power(clauses - end);
            }
        } else
#endif
        if (threadIdx.x == 0) {
            int next = begin;
            if (begin) pcg->state *= tc_flat_pcg_power(begin);
            for (int clause = tc_flat_next_clause(next, end, decisions, clause_active, votes, pcg, gate);
                 clause < end;
                 clause = tc_flat_next_clause(next, end, decisions, clause_active, votes, pcg, gate)) {
                if (kind == 0) {
                    unsigned *mask = feedback_masks + (unsigned long long)clause * chunks;
                    if (s > 1.f)
                        tc_flat_scalar_mask(mask, chunks, literals, reciprocal, mean, variance, pcg);
                    decisions[clause] = tc_flat_type_i_decision(
                        votes, ta, clause, chunks, literals, bits, filter, max_included);
                } else if (votes[clause]) {
                    decisions[clause] = 3;
                }
            }
            if (end < clauses) pcg->state *= tc_flat_pcg_power(clauses - end);
        }
        __syncthreads();
        for (int clause = begin + threadIdx.x; clause < end; clause += blockDim.x) {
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
                } else if (decision == 2) {
                    unsigned dec = lit;
                    if (s > 1.0f) dec &= mask[k];
                    tc_dec(word, dec, bits);
                } else {
                    tc_inc(word, lit & ~x[k], bits);
                }
            }
        }
        __syncthreads();
    }
    __syncthreads();
}

extern "C" __global__ void tc_flat_cpu_step(
    unsigned *ta, const unsigned *x, int *weights,
    const int *clause_active, const unsigned *literal_active,
    unsigned char *votes, unsigned char *decisions,
    unsigned *feedback_masks, uint64_t *pcg_state, float *update_history,
    int step, int clauses, int chunks, int literals, int bits, unsigned filter,
    int T, int weighted, int type_i, int type_ii, int confidence,
    int positive, int boost, int max_included,
    float s, double type_i_p, double type_ii_p)
{
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *pcg_state;
    tc_flat_cpu_step_body(ta, x, weights, clause_active, literal_active,
                          votes, decisions, feedback_masks, &pcg, update_history,
                          step, clauses, chunks, literals, bits, filter,
                          T, weighted, type_i, type_ii, confidence,
                          positive, boost, max_included, s, type_i_p, type_ii_p);
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}

extern "C" __global__ void tc_flat_cpu_epoch(
    unsigned *const *ta_ptrs, const unsigned *X, int *weights,
    const int *clause_active, const unsigned *literal_active,
    unsigned char *votes, unsigned char *decisions,
    unsigned *feedback_masks, uint64_t *pcg_state, float *update_history,
    const int *sample_index, const int *targets, const int *negative,
    int samples, int clauses, int chunks, int literals, int bits,
    unsigned filter, int T, int weighted, int type_i, int type_ii,
    int confidence, int boost, int max_included,
    float s, double type_i_p, double type_ii_p)
{
    if (blockIdx.x != 0) return;
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *pcg_state;
    for (int sample = 0; sample < samples; ++sample) {
        const unsigned *x = X + (unsigned long long)sample_index[sample] * chunks;
        for (int role = 0; role < 2; ++role) {
            int cls = role == 0 ? targets[sample] : negative[sample];
            if (cls < 0) continue;
            tc_flat_cpu_step_body(
                ta_ptrs[cls], x, weights + (unsigned long long)cls * clauses,
                clause_active + (unsigned long long)cls * clauses,
                literal_active, votes, decisions, feedback_masks,
                &pcg, update_history, 2 * sample + role,
                clauses, chunks, literals, bits, filter,
                T, weighted, type_i, type_ii, confidence,
                role == 0, boost, max_included, s, type_i_p, type_ii_p);
        }
    }
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}
