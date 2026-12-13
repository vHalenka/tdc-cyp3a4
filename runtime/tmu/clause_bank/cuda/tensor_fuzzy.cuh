/* Flat Fuzzy Pattern TM: bounded miss votes and fixed-polarity TA feedback. */
extern "C" {

__device__ __forceinline__ int tc_fp_vote(int included, int failures, int lf) {
    int initial = tc_fuzzy_vote_start(included, lf);
    int vote = initial - failures;
    return vote > 0 ? vote : 0;
}

__device__ __forceinline__ int tc_fp_failures(
        const unsigned *row, const unsigned *mask, int chunks, int stop) {
    int failures = 0;
    for (int k = 0; k < chunks; ++k) {
        failures += __popc(mask[k] & ~row[k]);
        if (failures >= stop) break;
    }
    return failures;
}

__global__ void tc_fp_score(
        const unsigned *X, const unsigned *masks, const int *counts,
        const int *weights, int *sums, int rows, int slots, int clauses,
        int chunks, int lf) {
    int row = (int)blockIdx.x;
    int cls = (int)blockIdx.y;
    if (row >= rows || cls >= slots) return;
    const unsigned *x = X + (unsigned long long)row * (unsigned)chunks;
    int score = 0;
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        int index = cls * clauses + clause;
        int included = counts[index];
        const unsigned *mask = masks + (unsigned long long)index * (unsigned)chunks;
        int initial = tc_fuzzy_vote_start(included, lf);
        int failures = tc_fp_failures(x, mask, chunks, initial);
        score += weights[index] * tc_fp_vote(included, failures, lf);
    }
    for (int offset = 16; offset > 0; offset >>= 1) score += __shfl_down_sync(0xffffffffu, score, offset);
    if ((threadIdx.x & 31) == 0) atomicAdd(sums + row * slots + cls, score);
}

enum { TC_FP_LIST_CAPACITY = 128 };

__global__ void tc_fp_build_lists(const unsigned *masks, const int *counts,
                                   int *literals, int chunks) {
    int clause = blockIdx.x;
    int count = counts[clause];
    if (count <= 0 || count > TC_FP_LIST_CAPACITY) return;
    __shared__ unsigned length;
    if (threadIdx.x == 0) length = 0;
    __syncthreads();
    const unsigned *mask = masks + (size_t)clause * chunks;
    int *list = literals + (size_t)clause * TC_FP_LIST_CAPACITY;
    for (int k = threadIdx.x; k < chunks; k += blockDim.x) {
        unsigned word = mask[k];
        if (word) {
            unsigned offset = atomicAdd(&length, __popc(word));
            while (word) {
                list[offset++] = k * 32 + __ffs(word) - 1;
                word &= word - 1u;
            }
        }
    }
}

__device__ __forceinline__ int tc_fp_list_failures(const unsigned *row,
    const int *literals, int count, int stop, int lane, int stride) {
    int failures = 0;
    for (int i = lane; i < count && failures < stop; i += stride) {
        int lit = literals[i];
        failures += ((row[lit >> 5] >> (lit & 31)) & 1u) == 0;
    }
    return failures;
}

// Training batches are small. Split the clauses of a sample among lanes,
// just as the packed-mask scorer does, and publish one sum per block.
__global__ void tc_fp_score_train_lists(const unsigned *X, const unsigned *masks,
    const int *counts, const int *literals, const int *weights, int *sums,
    int slots, int clauses, int chunks, int lf) {
    int row = blockIdx.x, cls = blockIdx.y;
    const unsigned *x = X + (size_t)row * chunks;
    unsigned score = 0;
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        int index = cls * clauses + clause;
        int included = counts[index];
        int initial = tc_fuzzy_vote_start(included, lf);
        int failures = included <= TC_FP_LIST_CAPACITY
            ? tc_fp_list_failures(x, literals + (size_t)index * TC_FP_LIST_CAPACITY,
                                  included, initial, 0, 1)
            : tc_fp_failures(x, masks + (size_t)index * chunks, chunks, initial);
        score += (unsigned)weights[index] * (unsigned)tc_fp_vote(included, failures, lf);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        score += __shfl_down_sync(0xffffffffu, score, offset);
    __shared__ unsigned warp_scores[4];
    if ((threadIdx.x & 31) == 0) warp_scores[threadIdx.x >> 5] = score;
    __syncthreads();
    if (threadIdx.x == 0)
        sums[(size_t)row * slots + cls] = (int)(warp_scores[0] + warp_scores[1] +
                                               warp_scores[2] + warp_scores[3]);
}

__global__ void tc_fp_score_lists(const unsigned *X, const unsigned *masks, const int *counts,
    const int *literals, const int *weights, int *sums, int *strengths,
    int rows, int slots, int clauses, int chunks, int lf) {
    constexpr int lanes_per_row = 4;
    int row = blockIdx.x * (blockDim.x / lanes_per_row) + threadIdx.x / lanes_per_row;
    int lane = threadIdx.x % lanes_per_row;
    int cls = blockIdx.y;
    const unsigned *x = X + (size_t)(row < rows ? row : 0) * chunks;
    unsigned score = 0;
    for (int clause = 0; clause < clauses; ++clause) {
        int index = cls * clauses + clause;
        int included = counts[index];
        int initial = tc_fuzzy_vote_start(included, lf);
        int failures = 0;
        if (row < rows) {
            if (included <= TC_FP_LIST_CAPACITY) {
                const int *list = literals + (size_t)index * TC_FP_LIST_CAPACITY;
                failures = tc_fp_list_failures(x, list, included, initial, lane, lanes_per_row);
            } else if (!lane) {
                const unsigned *mask = masks + (size_t)index * chunks;
                failures = tc_fp_failures(x, mask, chunks, initial);
            }
        }
        // The final tile's padding threads also take part in the reduction.
        failures += __shfl_xor_sync(0xffffffffu, failures, 2);
        failures += __shfl_xor_sync(0xffffffffu, failures, 1);
        if (!lane && row < rows) {
            int vote = tc_fp_vote(included, failures, lf);
            if (strengths) strengths[(size_t)row * slots * clauses + index] = vote;
            score += (unsigned)weights[index] * (unsigned)vote;
        }
    }
    if (!lane && row < rows) sums[(size_t)row * slots + cls] = (int)score;
}

__device__ __forceinline__ void tc_fp_change_literal(
        unsigned *ta, int clause, int literal, int chunks, int bits, int increase) {
    int chunk = literal >> 5;
    unsigned bit = 1u << (literal & 31);
    unsigned *base = ta + ((unsigned long long)clause * (unsigned)chunks + (unsigned)chunk) * (unsigned)bits;
    unsigned plane[16];
    for (int b = 0; b < bits; ++b) plane[b] = base[b];
    if (increase) tc_inc(plane, bit, bits); else tc_dec(plane, bit, bits);
    for (int b = 0; b < bits; ++b) base[b] = plane[b];
}

__device__ __forceinline__ int tc_fp_feedback_role(int cls, int target, int negative) {
    // -2 enables every non-target class. -1 still means no negative class.
    return cls == target ? 1 : (negative == -2 || cls == negative ? 2 : 0);
}

__device__ void tc_fp_bernoulli_decrement(
        unsigned *ta, const unsigned *active, int clause, int chunks,
        int bits, int features, double scale, unsigned &random) {
    if (isinf(scale)) return;
    for (int polarity = 0; polarity < 2; ++polarity) {
        for (int next = 0; next < features; ++next) {
            if (scale > 0.) {
                // Sample the number of failures before the next Bernoulli hit.
                double u = ((double)tc_xorshift(random) + 0.5) * 0x1p-32;
                double skip = -log1p(-u) * scale;
                if (skip >= features - next) break;
                next += (int)skip;
            }
            int address = polarity * features + next;
            if (active[address >> 5] & (1u << (address & 31)))
                tc_fp_change_literal(ta, clause, address, chunks, bits, 0);
        }
    }
}

__global__ void tc_fp_feedback(
        const unsigned long long *ta_ptrs, const unsigned *X,
        const unsigned *masks, const int *counts, const int *sums,
        const int *targets, const int *negatives, const int *active,
        const unsigned *literal_active, int rows, int slots, int clauses,
        int chunks, int bits, int features, int lf, int max_included,
        int random_updates, int T, float type_i_p, float type_ii_p,
        int do_i, int do_ii, unsigned filter, unsigned seed, double skip_scale) {
    int clause = (int)blockIdx.x;
    int cls = (int)blockIdx.y;
    if (clause >= clauses || cls >= slots || !ta_ptrs[cls]) return;
    if (!active[cls * clauses + clause]) return;
    unsigned *ta = (unsigned *)ta_ptrs[cls];
    int index = cls * clauses + clause;
    int included = counts[index];
    const unsigned *mask = masks + (unsigned long long)index * (unsigned)chunks;
    int positive = clause < clauses / 2;
    for (int sample = 0; sample < rows; ++sample) {
        int role = tc_fp_feedback_role(cls, targets[sample], negatives[sample]);
        if (!role) continue;
        int cs = sums[sample * slots + cls];
        if (cs > T) cs = T;
        if (cs < -T) cs = -T;
        int is_i = role == 1 ? positive : !positive;
        float p = (role == 1 ? (float)(T - cs) : (float)(T + cs)) / (float)(2 * T);
        p *= is_i ? type_i_p : type_ii_p;
        unsigned h = tc_hash(seed ^ (unsigned)(cls + 1) * 0x9e3779b9u ^
                             (unsigned)(clause + 3) * 0x85ebca6bu ^
                             (unsigned)(sample + 1) * 0xc2b2ae35u);
        if (p < 1.f && tc_u01(h) >= p) continue;
        if ((is_i && !do_i) || (!is_i && !do_ii)) continue;
        const unsigned *x = X + (unsigned long long)sample * (unsigned)chunks;
        int initial = tc_fuzzy_vote_start(included, lf);
        int failures = tc_fp_failures(x, mask, chunks, initial);
        int fires = tc_fp_vote(included, failures, lf) > 0;
        if (!fires && !is_i) continue;
        if (!fires) {
            h = tc_hash(h ^ 0xF1A5EED5u);
            if (!h) h = 1u;
            if (skip_scale >= 0.) {
                tc_fp_bernoulli_decrement(ta, literal_active, clause, chunks, bits,
                                          features, skip_scale, h);
                continue;
            }
            for (int r = 0; r < random_updates; ++r) {
                h ^= h << 13; h ^= h >> 17; h ^= h << 5;
                int pos = (int)(h % (unsigned)features);
                h ^= h << 13; h ^= h >> 17; h ^= h << 5;
                int neg = features + (int)(h % (unsigned)features);
                if (literal_active[pos >> 5] & (1u << (pos & 31)))
                    tc_fp_change_literal(ta, clause, pos, chunks, bits, 0);
                if (literal_active[neg >> 5] & (1u << (neg & 31)))
                    tc_fp_change_literal(ta, clause, neg, chunks, bits, 0);
            }
            continue;
        }
        for (int chunk = 0; chunk < chunks; ++chunk) {
            unsigned lit = literal_active[chunk];
            if (chunk == chunks - 1) lit &= filter;
            if (!lit) continue;
            unsigned *base = ta + ((unsigned long long)clause * (unsigned)chunks + (unsigned)chunk) * (unsigned)bits;
            unsigned plane[16];
            for (int b = 0; b < bits; ++b) plane[b] = base[b];
            unsigned excluded_miss = lit & ~x[chunk] & ~plane[bits - 1];
            if (is_i) {
                if (included <= max_included) tc_inc(plane, lit & x[chunk], bits);
                tc_dec(plane, excluded_miss, bits);
            } else {
                tc_inc(plane, excluded_miss, bits);
            }
            for (int b = 0; b < bits; ++b) base[b] = plane[b];
        }
    }
}
}
