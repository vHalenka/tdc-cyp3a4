__device__ __forceinline__ void tc_fp_route_feedback(
    int cls, int clause, int sample, int clauses, int role, int cs, bool fired,
    int features, int draws, int T, float p_i, float p_ii, int do_i, int do_ii,
    unsigned seed, unsigned char *action, unsigned *addresses) {
    *action = FP_SKIP;
    if (!role) return;
    bool type_i = role == 1 ? clause < clauses / 2 : clause >= clauses / 2;
    if ((type_i && !do_i) || (!type_i && !do_ii)) return;
    float p = (role == 1 ? (float)(T - cs) : (float)(T + cs)) / (float)(2 * T);
    p *= type_i ? p_i : p_ii;
    unsigned h = tc_hash(seed ^ (unsigned)(cls + 1) * 0x9e3779b9u ^
                         (unsigned)(clause + 3) * 0x85ebca6bu ^
                         (unsigned)(sample + 1) * 0xc2b2ae35u);
    if (p < 1.f && tc_u01(h) >= p) return;
    if (fired) {
        *action = type_i ? FP_TYPE_I : FP_TYPE_II;
    } else if (type_i && draws) {
        *action = FP_TYPE_IB;
        h = tc_hash(h ^ 0xF1A5EED5u);
        if (!h) h = 1u;
        for (int i = 0; i < draws; ++i) {
            addresses[2 * i] = tc_xorshift(h) % (unsigned)features;
            addresses[2 * i + 1] = features + tc_xorshift(h) % (unsigned)features;
        }
    }
}

// Reduce clause matches and route feedback within one sample/class block.
#define TC_FP_FUSED_ARGS const unsigned long long *ptrs, const unsigned *X, const unsigned *masks, \
    const int *counts, const int *weights, int *sums, const int *targets, const int *negatives, \
    const int *active, unsigned char *actions, unsigned *addresses, int rows, int slots, \
    int clauses, int chunks, int features, int lf, int draws, int T, \
    float p_i, float p_ii, int do_i, int do_ii, unsigned seed
#define TC_FP_FUSED_PASS ptrs, X, masks, counts, weights, sums, targets, negatives, active, actions, addresses, \
    rows, slots, clauses, chunks, features, lf, draws, T, p_i, p_ii, do_i, do_ii, seed

template<int Group>
__device__ int tc_fp_group_strength(const unsigned *x, const unsigned *mask, int chunks, int limit) {
    int lane = threadIdx.x % Group;
    int failures = 0;
    unsigned group_mask = ((1u << Group) - 1) << ((threadIdx.x & 31) - lane);
    for (int start = 0; start < chunks && failures < limit; start += 4 * Group) {
        int misses = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = start + lane + j * Group;
            if (k < chunks) misses += __popc(mask[k] & ~x[k]);
        }
        #pragma unroll
        for (int offset = Group / 2; offset; offset >>= 1)
            misses += __shfl_down_sync(group_mask, misses, offset, Group);
        failures += __shfl_sync(group_mask, misses, 0, Group);
    }
    return max(0, limit - failures);
}

template<int Group>
__device__ __forceinline__ unsigned tc_fp_score_groups(
        const unsigned *x, const unsigned *masks, const int *counts,
        const int *weights, int cls, int clauses, int chunks, int lf, unsigned *firing) {
    __shared__ unsigned partial[4];
    int warp_lane = threadIdx.x % 32;
    unsigned score = 0;
    for (int clause = threadIdx.x / Group; clause < clauses; clause += blockDim.x / Group) {
        int index = cls * clauses + clause;
        int included = counts[index];
        int initial = tc_fuzzy_vote_start(included, lf);
        int strength = included ? tc_fp_group_strength<Group>(
            x, masks + (size_t)index * chunks, chunks, initial) : initial;
        if (threadIdx.x % Group == 0) {
            if (firing) firing[clause] = strength != 0;
            score += (unsigned)weights[index] * (unsigned)strength;
        }
    }
    for (int offset = 16; offset; offset >>= 1)
        score += __shfl_down_sync(0xffffffffu, score, offset);
    if (warp_lane == 0) partial[threadIdx.x / 32] = score;
    __syncthreads();
    if (!threadIdx.x) {
        for (int i = 1; i < blockDim.x / 32; ++i) score += partial[i];
    }
    return score;
}

template<int Group>
__device__ void tc_fp_score_and_prepare(TC_FP_FUSED_ARGS) {
    extern __shared__ unsigned fused_clause_firing[];
    __shared__ int clipped;
    int row = blockIdx.x;
    int cls = blockIdx.y;
    if (!ptrs[cls]) {
        if (!threadIdx.x) sums[row * slots + cls] = 0;
        return;
    }
    unsigned score = tc_fp_score_groups<Group>(
        X + (size_t)row * chunks, masks, counts, weights, cls, clauses, chunks, lf, fused_clause_firing);
    if (!threadIdx.x) {
        sums[row * slots + cls] = (int)score;
        clipped = max(-T, min(T, (int)score));
    }
    __syncthreads();
    int role = tc_fp_feedback_role(cls, targets[row], negatives[row]);
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        int index = cls * clauses + clause;
        if (!active[index]) continue;
        size_t item = (size_t)index * rows + row;
        tc_fp_route_feedback(cls, clause, row, clauses, role, clipped, fused_clause_firing[clause],
                             features, draws, T, p_i, p_ii, do_i, do_ii, seed,
                             actions + item, addresses + item * (2 * draws));
    }
}

#define TC_FP_FUSED_KERNEL(group) \
    extern "C" __global__ void tc_fp_score_prepare##group(TC_FP_FUSED_ARGS) { \
        tc_fp_score_and_prepare<group>(TC_FP_FUSED_PASS); \
    }
TC_FP_FUSED_KERNEL(8)
TC_FP_FUSED_KERNEL(16)

extern "C" __global__ void tc_fp_score_grouped(
        const unsigned long long *ptrs, const unsigned *X, const unsigned *masks,
        const int *counts, const int *weights, int *sums,
        int rows, int slots, int clauses, int chunks, int lf) {
    int row = blockIdx.x;
    int cls = blockIdx.y;
    if (row >= rows || cls >= slots) return;
    unsigned score = 0;
    if (ptrs[cls]) {
        const unsigned *x = X + (size_t)row * chunks;
        if (clauses >= 128)
            score = tc_fp_score_groups<8>(x, masks, counts, weights, cls, clauses, chunks, lf, nullptr);
        else
            score = tc_fp_score_groups<16>(x, masks, counts, weights, cls, clauses, chunks, lf, nullptr);
    }
    if (!threadIdx.x) sums[row * slots + cls] = (int)score;
}

#undef TC_FP_FUSED_KERNEL
#undef TC_FP_FUSED_PASS
#undef TC_FP_FUSED_ARGS

// Independent feature partitions keep a small training batch parallel.
extern "C" __global__ void tc_fp_bmma_train_match(
        const unsigned *X, const unsigned *masks, int *partial, int n, int clauses,
        int slots, int chunks, int panels, int tiles_per_partition) {
    int panel = blockIdx.z % panels;
    int partition = blockIdx.z / panels;
    int cls = blockIdx.y;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row0 = blockIdx.x * 16 + g;
    int row1 = row0 + 8;
    int bclause = panel * 8 + g;
    const unsigned *x0 = row0 < n ? X + (size_t)row0 * chunks : X;
    const unsigned *x1 = row1 < n ? X + (size_t)row1 * chunks : X;
    const unsigned *mask = bclause < clauses ? masks + ((size_t)cls * clauses + bclause) * chunks : masks;
    int start = partition * tiles_per_partition * 8;
    int stop = min(chunks, start + tiles_per_partition * 8);
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    // Complete tiles can load every fragment without checking each word.
    if (!(n & 15) && !(clauses & 7) && !(chunks & 7)) {
        #pragma unroll 4
        for (int k = start; k < stop; k += 8) {
            int word0 = k + t, word1 = word0 + 4;
            tc_bmma_op(d0, d1, d2, d3, x0[word0], x1[word0], x0[word1], x1[word1],
                       mask[word0], mask[word1]);
        }
    } else {
        for (int k = start; k < stop; k += 8) {
            int word0 = k + t, word1 = k + 4 + t;
            unsigned a0 = row0 < n && word0 < stop ? x0[word0] : 0;
            unsigned a1 = row1 < n && word0 < stop ? x1[word0] : 0;
            unsigned a2 = row0 < n && word1 < stop ? x0[word1] : 0;
            unsigned a3 = row1 < n && word1 < stop ? x1[word1] : 0;
            unsigned b0 = bclause < clauses && word0 < stop ? mask[word0] : 0;
            unsigned b1 = bclause < clauses && word1 < stop ? mask[word1] : 0;
            tc_bmma_op(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    }
    int c0 = panel * 8 + t * 2, c1 = c0 + 1;
    int *destination = partial + ((size_t)partition * slots + cls) * n * clauses;
    if (row0 < n && c0 < clauses) destination[row0 * clauses + c0] = d0;
    if (row0 < n && c1 < clauses) destination[row0 * clauses + c1] = d1;
    if (row1 < n && c0 < clauses) destination[row1 * clauses + c0] = d2;
    if (row1 < n && c1 < clauses) destination[row1 * clauses + c1] = d3;
}

extern "C" __global__ void tc_fp_bmma_train_route(
        const unsigned long long *ptrs, const int *partial, const int *counts, const int *weights,
        const int *targets, const int *negatives, const int *active, int *sums,
        unsigned char *actions, unsigned *addresses, int n, int slots, int clauses,
        int partitions, int features, int lf, int draws, int T, float p_i, float p_ii,
        int do_i, int do_ii, unsigned seed, int *next_counts) {
    int sample = blockIdx.x, cls = blockIdx.y;
    // The first sample block seeds the next batch's counters for its class slot.
    if (next_counts && sample == 0) {
        for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x)
            next_counts[cls * clauses + clause] = counts[cls * clauses + clause];
    }
    if (!ptrs[cls]) {
        if (!threadIdx.x) sums[sample * slots + cls] = 0;
        return;
    }
    extern __shared__ unsigned char bmma_firing[];
    __shared__ unsigned subtotals[8];
    __shared__ int clipped;
    unsigned score = 0;
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        int c = cls * clauses + clause;
        const int *src = partial + ((size_t)cls * n + sample) * clauses + clause;
        int matches = 0;
        for (int k = 0; k < partitions; ++k) matches += src[(size_t)k * n * slots * clauses];
        int strength = tc_fuzzy_panel_vote(counts[c], matches, lf);
        score += (unsigned)strength * (unsigned)weights[c];
        bmma_firing[clause] = strength != 0;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    score = __reduce_add_sync(0xffffffffu, score);
#else
    for (int offset = 16; offset; offset >>= 1)
        score += __shfl_down_sync(0xffffffffu, score, offset);
#endif
    if ((threadIdx.x & 31) == 0) subtotals[threadIdx.x >> 5] = score;
    __syncthreads();
    if (!threadIdx.x) {
        for (int k = 1; k < (blockDim.x >> 5); ++k) score += subtotals[k];
        sums[sample * slots + cls] = (int)score;
        clipped = max(-T, min(T, (int)score));
    }
    __syncthreads();
    int role = tc_fp_feedback_role(cls, targets[sample], negatives[sample]);
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        int c = cls * clauses + clause;
        if (!active[c]) continue;
        size_t at = (size_t)c * n + sample;
        tc_fp_route_feedback(cls, clause, sample, clauses, role, clipped, bmma_firing[clause], features, draws, T,
                       p_i, p_ii, do_i, do_ii, seed, actions + at, addresses + at * (2 * draws));
    }
}
