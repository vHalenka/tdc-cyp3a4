// The decision and its random addresses depend only on the frozen batch.
enum { FP_SKIP = 0, FP_TYPE_I = 1, FP_TYPE_II = 2, FP_TYPE_IB = 3 };

__device__ __forceinline__ int tc_fp_warp_misses(int local) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, local);
#else
    for (int offset = 16; offset; offset >>= 1)
        local += __shfl_down_sync(0xffffffffu, local, offset);
    return __shfl_sync(0xffffffffu, local, 0);
#endif
}

extern "C" __global__ void tc_fp_prepare_feedback(
        const unsigned long long *ta_ptrs, const unsigned *X, const unsigned *masks,
        const int *counts, const int *sums, const int *targets, const int *negatives,
        const int *active, unsigned char *actions, unsigned *addresses, int rows,
        int slots, int clauses, int chunks, int features, int lf, int draws,
        int T, float type_i_p, float type_ii_p, int do_i, int do_ii, unsigned seed) {
    int cls = blockIdx.z;
    int clause = blockIdx.y;
    int index = cls * clauses + clause;
    if (!ta_ptrs[cls] || !active[index]) return;
    int lane = threadIdx.x % 32;
    int sample = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (sample >= rows) return;
    size_t action = (size_t)index * rows + sample;
    if (!lane) actions[action] = FP_SKIP;
    int role = tc_fp_feedback_role(cls, targets[sample], negatives[sample]);
    if (!role) return;
    int is_i = role == 1 ? clause < clauses / 2 : clause >= clauses / 2;
    if ((is_i && !do_i) || (!is_i && !do_ii)) return;
    int cs = max(-T, min(T, sums[sample * slots + cls]));
    float p = (role == 1 ? (float)(T - cs) : (float)(T + cs)) / (float)(2 * T);
    p *= is_i ? type_i_p : type_ii_p;
    unsigned h = tc_hash(seed ^ (unsigned)(cls + 1) * 0x9e3779b9u ^
                         (unsigned)(clause + 3) * 0x85ebca6bu ^
                         (unsigned)(sample + 1) * 0xc2b2ae35u);
    if (p < 1.f && tc_u01(h) >= p) return;
    int included = counts[index];
    int initial = tc_fuzzy_vote_start(included, lf);
    const unsigned *x = X + (size_t)sample * chunks;
    const unsigned *mask = masks + (size_t)index * chunks;
    int failures = 0;
    if (included) {
        for (int start = 0; start < chunks && failures < initial; start += 32) {
            int k = start + lane;
            failures += tc_fp_warp_misses(k < chunks ? __popc(mask[k] & ~x[k]) : 0);
        }
    }
    if (lane) return;
    if (failures < initial) {
        actions[action] = is_i ? FP_TYPE_I : FP_TYPE_II;
    } else if (is_i && draws) {
        actions[action] = FP_TYPE_IB;
        h = tc_hash(h ^ 0xF1A5EED5u);
        if (!h) h = 1u;
        unsigned *list = addresses + action * (2 * draws);
        for (int r = 0; r < draws; ++r) {
            list[2 * r] = tc_xorshift(h) % (unsigned)features;
            list[2 * r + 1] = features + tc_xorshift(h) % (unsigned)features;
        }
    }
}

// Each thread owns one automaton word for the whole batch. Replay samples
// in order. Type Ib only decrements, so independent bits can be combined.
extern "C" __global__ void tc_fp_apply_feedback8(
        const unsigned long long *ta_ptrs, const unsigned *X, const int *counts,
        const int *active, const unsigned *literal_active, const unsigned char *actions,
        const unsigned *addresses, int rows, int clauses, int chunks, int limit,
        int draws, unsigned filter) {
    int cls = blockIdx.z;
    int clause = blockIdx.y;
    int index = cls * clauses + clause;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= chunks || !ta_ptrs[cls] || !active[index]) return;
    unsigned eligible = literal_active[k];
    if (!eligible) return;
    unsigned valid = k == chunks - 1 ? eligible & filter : eligible;
    bool reinforce = counts[index] <= limit;
    uint4 *base = reinterpret_cast<uint4 *>(ta_ptrs[cls]) + 2 * ((size_t)clause * chunks + k);
    uint4 lo = base[0], hi = base[1];
    bool changed = false;
    for (int sample = 0; sample < rows; ++sample) {
        size_t index_sample = (size_t)index * rows + sample;
        int action = actions[index_sample];
        if (!action) continue;
        unsigned inc = 0, dec = 0;
        if (action == FP_TYPE_IB) {
            const unsigned *list = addresses + index_sample * (2 * draws);
            for (int r = 0; r < 2 * draws; ++r) {
                unsigned address = list[r];
                if ((address >> 5) != (unsigned)k) continue;
                unsigned bit = eligible & (1u << (address & 31));
                // One subtraction now preserves each repeated hit.
                if (dec & bit) tc_dec8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, bit);
                dec |= bit;
            }
        } else {
            unsigned word = X[(size_t)sample * chunks + k];
            unsigned excluded_miss = valid & ~word & ~hi.w;
            if (action == FP_TYPE_I) {
                inc = reinforce ? valid & word : 0;
                dec = excluded_miss;
            } else {
                inc = excluded_miss;
            }
        }
        if (inc) tc_inc8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, inc);
        if (dec) tc_dec8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, dec);
        changed |= (inc | dec) != 0;
    }
    if (changed) {
        base[0] = lo;
        base[1] = hi;
    }
}

// Two (sample, bit) pairs fit in the low 20 bits. A saturated count tells
// the apply kernel to replay the original draw list for that word.
// Six bits for the sample and five for the literal offset. Two events and
// the two-bit count fit in one word even for a 64-image frozen batch.
static constexpr unsigned FP_INDEX_EVENT_BITS = 11;
static constexpr unsigned FP_INDEX_EVENT_MASK = (1u << FP_INDEX_EVENT_BITS) - 1u;

__device__ __forceinline__ void tc_fp_index_draw(unsigned *words, unsigned address, int sample) {
    unsigned *entry = words + (address >> 5);
    unsigned event = ((unsigned)sample << 5) | (address & 31u);
    unsigned old = atomicCAS(entry, 0u, (1u << 30) | event);
    while (old != 0u && (old >> 30) < 3u) {
        unsigned next = (old >> 30) == 1u
            ? (2u << 30) | (event << FP_INDEX_EVENT_BITS) | (old & FP_INDEX_EVENT_MASK)
            : 3u << 30;
        unsigned previous = atomicCAS(entry, old, next);
        if (previous == old) break;
        old = previous;
    }
}

extern "C" __global__ void tc_fp_index_random_feedback(
        const unsigned long long *ptrs, const int *active, const unsigned char *actions,
        const unsigned *addresses, unsigned *indexed, int rows, int clauses, int chunks, int draws) {
    int index = blockIdx.y * clauses + blockIdx.x;
    if (!ptrs[blockIdx.y] || !active[index]) return;
    int lane = threadIdx.x & 31;
    if (lane >= draws) return;
    unsigned *words = indexed + (size_t)index * chunks;
    for (int sample = threadIdx.x >> 5; sample < rows; sample += blockDim.x >> 5) {
        size_t item = (size_t)index * rows + sample;
        if (actions[item] != FP_TYPE_IB) continue;
        const unsigned *list = addresses + item * (2 * draws);
        for (int draw = lane; draw < draws; draw += 32) {
            tc_fp_index_draw(words, list[2 * draw], sample);
            tc_fp_index_draw(words, list[2 * draw + 1], sample);
        }
    }
}

template<typename SampleMask>
__device__ __forceinline__ int tc_fp_apply_indexed_word(
        const unsigned long long *ptrs, const unsigned *X, const int *counts,
        const int *active, const unsigned *literal_active, const unsigned char *actions,
        const unsigned *addresses, const unsigned *indexed, int rows, int clauses,
        int chunks, int limit, int draws, unsigned filter, unsigned *masks) {
    int cls = blockIdx.z, clause = blockIdx.y;
    int index = cls * clauses + clause;
    if (!ptrs[cls] || !active[index]) return 0;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    const unsigned char *clause_actions = actions + (size_t)index * rows;
    int lane_action = lane < rows ? clause_actions[lane] : 0;
    SampleMask dense = __ballot_sync(0xffffffffu, lane_action == FP_TYPE_I || lane_action == FP_TYPE_II);
    SampleMask any_random = __ballot_sync(0xffffffffu, lane_action == FP_TYPE_IB);
    if (sizeof(SampleMask) > sizeof(unsigned)) {
        int upper_action = lane + 32 < rows ? clause_actions[lane + 32] : 0;
        unsigned upper_dense = __ballot_sync(0xffffffffu, upper_action == FP_TYPE_I || upper_action == FP_TYPE_II);
        unsigned upper_random = __ballot_sync(0xffffffffu, upper_action == FP_TYPE_IB);
        dense |= static_cast<SampleMask>(static_cast<unsigned long long>(upper_dense) << 32);
        any_random |= static_cast<SampleMask>(static_cast<unsigned long long>(upper_random) << 32);
    }
    if (k >= chunks) return 0;
    unsigned eligible = literal_active[k];
    if (!eligible) return 0;
    unsigned packed = any_random ? indexed[(size_t)index * chunks + k] : 0;
    unsigned count = packed >> 30;
    unsigned event0 = packed & FP_INDEX_EVENT_MASK;
    unsigned event1 = (packed >> FP_INDEX_EVENT_BITS) & FP_INDEX_EVENT_MASK;
    unsigned sample0 = event0 >> 5, sample1 = event1 >> 5;
    SampleMask random = count == 3 ? any_random :
        (count >= 1 ? SampleMask(1) << sample0 : 0u) | (count == 2 ? SampleMask(1) << sample1 : 0u);
    SampleMask pending = dense | random;
    if (!pending) return 0;
    unsigned valid = k == chunks - 1 ? eligible & filter : eligible;
    bool reinforce = counts[index] <= limit;
    uint4 *base = reinterpret_cast<uint4 *>(ptrs[cls]) + 2 * ((size_t)clause * chunks + k);
    uint4 lo = base[0], hi = base[1];
    unsigned previous = hi.w & valid;
    bool changed = false;
    while (pending) {
        int sample = (sizeof(SampleMask) == sizeof(unsigned)
            ? __ffs(static_cast<unsigned>(pending))
            : __ffsll(static_cast<unsigned long long>(pending))) - 1;
        pending &= pending - 1;
        unsigned inc = 0, dec = 0;
        if (dense & (SampleMask(1) << sample)) {
            unsigned word = X[(size_t)sample * chunks + k];
            unsigned excluded_miss = valid & ~word & ~hi.w;
            if (clause_actions[sample] == FP_TYPE_I) {
                inc = reinforce ? valid & word : 0;
                dec = excluded_miss;
            } else {
                inc = excluded_miss;
            }
        } else if (count == 3) {
            const unsigned *list = addresses + ((size_t)index * rows + sample) * (2 * draws);
            for (int r = 0; r < 2 * draws; ++r) {
                unsigned address = list[r];
                if ((address >> 5) != (unsigned)k) continue;
                unsigned bit = eligible & (1u << (address & 31));
                if (dec & bit) tc_dec8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, bit);
                dec |= bit;
            }
        } else {
            if (count >= 1 && sample0 == (unsigned)sample) dec = eligible & (1u << (event0 & 31));
            if (count == 2 && sample1 == (unsigned)sample) {
                unsigned bit = eligible & (1u << (event1 & 31));
                if (dec & bit) tc_dec8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, bit);
                dec |= bit;
            }
        }
        if (inc) tc_inc8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, inc);
        if (dec) tc_dec8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, dec);
        changed |= (inc | dec) != 0;
    }
    if (changed) {
        base[0] = lo;
        base[1] = hi;
        unsigned current = hi.w & valid;
        if (previous != current) {
            masks[(size_t)index * chunks + k] = current;
            return __popc(current) - __popc(previous);
        }
    }
    return 0;
}

extern "C" __global__ void tc_fp_apply_indexed_refresh8(
        const unsigned long long *ptrs, const unsigned *X, const int *counts,
        const int *active, const unsigned *literal_active, const unsigned char *actions,
        const unsigned *addresses, const unsigned *indexed, int rows, int clauses,
        int chunks, int limit, int draws, unsigned filter,
        unsigned *masks, int *next_counts) {
    int delta = rows <= 32
        ? tc_fp_apply_indexed_word<unsigned>(ptrs, X, counts, active, literal_active, actions, addresses, indexed,
                                            rows, clauses, chunks, limit, draws, filter, masks)
        : tc_fp_apply_indexed_word<unsigned long long>(ptrs, X, counts, active, literal_active, actions, addresses,
                                                       indexed, rows, clauses, chunks, limit, draws, filter, masks);
    for (int offset = 16; offset; offset >>= 1)
        delta += __shfl_down_sync(0xffffffffu, delta, offset);
    if ((threadIdx.x & 31) == 0 && delta)
        atomicAdd(next_counts + blockIdx.z * clauses + blockIdx.y, delta);
}
