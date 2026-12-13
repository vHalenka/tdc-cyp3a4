// Experimental CTA-cooperative exact CPU-compatible autoencoder feedback.
// tensor_autoencoder_cpu.cuh must precede this file.

struct TCAEBlockScratch {
    unsigned hash_keys[2048];
    unsigned hash_first[2048];
    unsigned eligible_masks[32];
    int count_sums[32];
    uint64_t base;
    uint64_t successor;
    unsigned reciprocal;
    int remaining;
    int accepted;
    int cutoff;
    int normal_active;
    int selected;
    double step_p;
};

__device__ void tc_ae_block_initialize(
    TCAEBlockScratch *scratch, int literals)
{
    for (int slot = threadIdx.x; slot < 2 * blockDim.x; slot += blockDim.x) {
        scratch->hash_keys[slot] = 0xffffffffu;
        scratch->hash_first[slot] = 0xffffffffu;
    }
    if (threadIdx.x == 0) {
        unsigned divisor = (unsigned)literals;
        scratch->reciprocal = divisor == 1u ? 0u
            : (unsigned)((UINT64_C(1) << 32) / divisor);
    }
    __syncthreads();
}

__device__ int tc_ae_block_subset(
    unsigned *mask, int chunks, int literals, int count,
    TCPCG32 *rng, TCAEBlockScratch *scratch, uint64_t lane_power)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned full = 0xffffffffu;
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
        int slot = -1;
        if (unseen) {
            int hash_mask = 2 * blockDim.x - 1;
            slot = (int)((candidate * 2654435761u) & (unsigned)hash_mask);
            for (;;) {
                unsigned prior = atomicCAS(scratch->hash_keys + slot,
                                           0xffffffffu, candidate);
                if (prior == 0xffffffffu || prior == candidate) {
                    atomicMin(scratch->hash_first + slot, (unsigned)tid);
                    break;
                }
                slot = (slot + 1) & hash_mask;
            }
        }
        __syncthreads();
        bool owner = unseen && scratch->hash_first[slot] == (unsigned)tid;
        unsigned ballot = __ballot_sync(full, owner);
        if (lane == 0) scratch->eligible_masks[warp] = ballot;
        __syncthreads();
        if (tid == 0) {
            int novel = 0;
            for (int w = 0; w < blockDim.x / 32; ++w)
                novel += __popc(scratch->eligible_masks[w]);
            int remaining = scratch->remaining;
            int cutoff = blockDim.x - 1;
            if (novel >= remaining) {
                int rank = remaining;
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
            scratch->accepted = novel < remaining ? novel : remaining;
        }
        __syncthreads();
        if (owner && tid <= scratch->cutoff)
            atomicOr(mask + (candidate >> 5), bit);
        if (tid == scratch->cutoff)
            scratch->successor = candidate_state * UINT64_C(6364136223846793005);
        // Every occupied slot has exactly one minimum-tid owner, including
        // speculative candidates beyond the cutoff. Clear after the ballot.
        if (owner) {
            scratch->hash_first[slot] = 0xffffffffu;
            scratch->hash_keys[slot] = 0xffffffffu;
        }
        __syncthreads();
        if (tid == 0) {
            scratch->base = scratch->successor;
            rng->state = scratch->base;
            scratch->remaining -= scratch->accepted;
            consumed += scratch->cutoff + 1;
        }
        __syncthreads();
    }
    return consumed;
}

__device__ void tc_ae_block_feedback_mask(
    unsigned *mask, int chunks, int literals, float s,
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
    (void)tc_ae_block_subset(mask, chunks, literals,
                             scratch->normal_active, rng, scratch, lane_power);
}

extern "C" __global__ void tc_ae_block_mask_probe(
    uint64_t *state, unsigned *mask, int *consumed,
    int literals, int count)
{
    if (blockIdx.x != 0) return;
    __shared__ TCAEBlockScratch scratch;
    extern __shared__ unsigned mask_scratch[];
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *state;
    const uint64_t lane_power = tc_ae_pcg_power(threadIdx.x);
    tc_ae_block_initialize(&scratch, literals);
    int draws = tc_ae_block_subset(mask_scratch, (literals + 31) / 32,
                                   literals, count, &pcg, &scratch, lane_power);
    for (int k = threadIdx.x; k < (literals + 31) / 32; k += blockDim.x)
        mask[k] = mask_scratch[k];
    if (threadIdx.x == 0) {
        *state = pcg.state;
        *consumed = draws;
    }
}

__device__ bool tc_ae_block_match(
    const unsigned *ta, const unsigned *x, const unsigned *literal_active,
    int clause, int chunks, int bits, unsigned filter,
    TCAEBlockScratch *scratch)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
    bool mismatch = false;
    for (int k = tid; k < chunks; k += blockDim.x) {
        unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
        unsigned active = literal_active ? literal_active[k] : valid;
        mismatch |= (plane[k * bits + bits - 1] & active & valid & ~x[k]) != 0;
    }
    unsigned ballot = __ballot_sync(0xffffffffu, mismatch);
    if (lane == 0) scratch->eligible_masks[tid >> 5] = ballot;
    __syncthreads();
    bool fired = true;
    for (int warp = 0; warp < blockDim.x / 32; ++warp)
        fired &= scratch->eligible_masks[warp] == 0u;
    __syncthreads();
    return fired;
}

__device__ int tc_ae_block_included(
    const unsigned *ta, int clause, int chunks, int bits,
    unsigned filter, TCAEBlockScratch *scratch)
{
    const int tid = threadIdx.x;
    const unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
    int included = 0;
    for (int k = tid; k < chunks; k += blockDim.x) {
        unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
        included += __popc(plane[k * bits + bits - 1] & valid);
    }
    for (int offset = 16; offset; offset >>= 1)
        included += __shfl_down_sync(0xffffffffu, included, offset);
    if ((tid & 31) == 0) scratch->count_sums[tid >> 5] = included;
    __syncthreads();
    int total = 0;
    for (int warp = 0; warp < blockDim.x / 32; ++warp)
        total += scratch->count_sums[warp];
    __syncthreads();
    return total;
}

__device__ void tc_ae_block_apply(
    unsigned *ta, const unsigned *x, const unsigned *literal_active,
    const unsigned *mask, int clause, int decision, int chunks, int bits,
    unsigned filter, int boost, float s)
{
    unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
    for (int k = threadIdx.x; k < chunks; k += blockDim.x) {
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
    __syncthreads();
}

__device__ void tc_ae_block_feedback_pass(
    unsigned *ta, const unsigned *x, const int *clause_active,
    const unsigned *literal_active, const int *weight_row,
    unsigned *mask_scratch, TCPCG32 *rng, TCAEBlockScratch *scratch,
    uint64_t lane_power,
    int clauses, int chunks, int literals, int bits, unsigned filter,
    int boost, int max_included, int reuse, float s,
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
            bool fired = tc_ae_block_match(ta, x, literal_active,
                                           clause, chunks, bits, filter, scratch);
            if (threadIdx.x == 0 && fired) (void)tc_pcg32_next(rng);
            int decision = 0;
            if (type_i) {
                if (s > 1.0f && !reuse)
                    tc_ae_block_feedback_mask(mask_scratch, chunks, literals,
                                              s, rng, scratch, lane_power);
                int included = fired ? tc_ae_block_included(
                    ta, clause, chunks, bits, filter, scratch) : 0;
                decision = fired && included <= max_included ? 1 : 2;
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

extern "C" __global__ void tc_autoencoder_cpu_block_train(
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
        int *weight_row = weights + (unsigned long long)targets[sample] * clauses;
        const unsigned *feedback_literal = literal_active +
            (classes > 1 ? (unsigned long long)targets[sample] * chunks : 0);
        for (int clause = 0; clause < clauses; ++clause) {
            bool fired = tc_ae_block_match(ta, x, nullptr,
                                            clause, chunks, bits, filter, &scratch);
            if (threadIdx.x == 0) votes[clause] = fired;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int sum = tc_cpu_clip(tc_cpu_vote_sum(weight_row, votes,
                                                  clause_active, clauses), -T, T);
            double p = labels[sample] ? (double)(T - sum) / (2 * T)
                                      : (double)(T + sum) / (2 * T);
            scratch.step_p = option ? p * p : p;
        }
        __syncthreads();
        int reinforce = labels[sample] != 0;
        tc_ae_block_feedback_pass(ta, x, clause_active, feedback_literal,
                                  weight_row, mask_scratch, &pcg, &scratch,
                                  lane_power,
                                  clauses, chunks, literals, bits, filter,
                                  boost, max_included, reuse, s,
                                  (float)(scratch.step_p * type_i_p), 1, reinforce);
        tc_ae_block_feedback_pass(ta, x, clause_active, feedback_literal,
                                  weight_row, mask_scratch, &pcg, &scratch,
                                  lane_power,
                                  clauses, chunks, literals, bits, filter,
                                  boost, max_included, reuse, s,
                                  (float)(scratch.step_p * type_ii_p), 0, reinforce);
        tc_cpu_weight_pass(weight_row, votes, clause_active, decisions, &pcg,
                           clauses, (float)scratch.step_p, reinforce, 1);
        __syncthreads();
    }
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}
