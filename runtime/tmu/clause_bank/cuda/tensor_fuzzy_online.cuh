/* All clauses of one class share the current image's pre-update score. */
#include <cuda/atomic>

extern "C" {

__device__ __forceinline__ int tc_fp_live_vote(
        const unsigned *x, const unsigned *mask, int chunks, int included, int lf) {
    int limit = tc_fuzzy_vote_start(included, lf);
    if (!included) return limit;
    int lane = threadIdx.x & 31;
    int failed = 0;
    for (int start = 0; start < chunks && failed < limit; start += 512) {
        int local = 0;
        for (int k = start + lane; k < min(chunks, start + 512); k += 32)
            local += __popc(mask[k] & ~x[k]);
        failed += tc_fp_warp_misses(local);
    }
    return tc_fp_vote(included, failed, lf);
}

__device__ __forceinline__ int tc_fp_live_decrement(
        unsigned *ta, unsigned *mask, const unsigned *active, int chunks, int address, int threshold) {
    int word = address >> 5;
    unsigned bit = 1u << (address & 31);
    if (!(active[word] & bit)) return 0;
    unsigned previous = mask[word];
    tc_fp_change_literal(ta, 0, address, chunks, 8, 0);
    unsigned current = previous & (tc_ta_at_least(ta + word * 8, 8, threshold) | ~bit);
    mask[word] = current;
    return __popc(current) - __popc(previous);
}

__device__ __forceinline__ bool tc_fp_live_can_reinforce(
        const unsigned *masks, int included, int chunks, int features, int limit, bool julia_cap) {
    if (!julia_cap) return included <= limit;
    if (included < limit) return true;
    if (included - limit >= limit) return false;

    // The literal count only leaves an ambiguity when repeated polarities
    // could move the number of included base features below the limit.
    const int lane = threadIdx.x & 31;
    const int words = (features + 31) >> 5, offset = features >> 5, shift = features & 31;
    int unique = 0;
    for (int start = 0; start < words && unique < limit; start += 512) {
        int local = 0;
        for (int word = start + lane; word < min(words, start + 512); word += 32) {
            const int negative_word = word + offset;
            unsigned negative = masks[negative_word];
            if (shift && negative_word + 1 < chunks)
                negative = __funnelshift_r(negative, masks[negative_word + 1], shift);
            else
                negative >>= shift;
            unsigned enabled = masks[word] | negative;
            if (shift && word + 1 == words) enabled &= (1u << shift) - 1u;
            local += __popc(enabled);
        }
        unique += tc_fp_warp_misses(local);
    }
    return unique < limit;
}

__device__ bool tc_fp_live_feedback(
        unsigned *ta, const unsigned *x, unsigned *mask, int *count,
        const unsigned *literal, int chunks, int features, int max_included, int draws,
        bool type_i, bool fires, unsigned filter, unsigned seed, double skip_scale,
        int threshold_flags, bool track_mask) {
    int lane = threadIdx.x & 31;
    const int threshold = threshold_flags & 255;
    const bool julia_cap = threshold_flags & 256;
    if (!fires && !type_i) return false;
    if (!fires && skip_scale != 0.) {
        int delta = 0;
        if (!lane && !isinf(skip_scale)) {
            unsigned random = tc_hash(seed ^ 0xF1A5EED5u);
            if (!random) random = 1u;
            if (skip_scale < 0.) {
                for (int i = 0; i < draws; ++i) {
                    int positive = tc_xorshift(random) % (unsigned)features;
                    int negative = features + tc_xorshift(random) % (unsigned)features;
                    delta += tc_fp_live_decrement(ta, mask, literal, chunks, positive, threshold);
                    delta += tc_fp_live_decrement(ta, mask, literal, chunks, negative, threshold);
                }
            } else {
                for (int polarity = 0; polarity < 2; ++polarity) {
                    for (int next = 0; next < features; ++next) {
                        double u = ((double)tc_xorshift(random) + 0.5) * 0x1p-32;
                        double skip = -log1p(-u) * skip_scale;
                        if (skip >= features - next) break;
                        next += (int)skip;
                        delta += tc_fp_live_decrement(ta, mask, literal, chunks,
                                                       polarity * features + next, threshold);
                    }
                }
            }
            *count += delta;
        }
        return track_mask && __any_sync(0xffffffffu, delta != 0);
    }

    bool reinforce = fires && type_i
        && tc_fp_live_can_reinforce(mask, *count, chunks, features, max_included, julia_cap);
    int delta = 0;
    bool changed = false;
    for (int word = lane; word < chunks; word += 32) {
        unsigned valid = literal[word];
        if (word == chunks - 1) valid &= filter;
        if (!valid) continue;
        unsigned *base = ta + (size_t)word * 8;
        unsigned previous = mask[word];
        unsigned planes[8];
        #pragma unroll
        for (int bit = 0; bit < 8; ++bit) planes[bit] = base[bit];
        unsigned inc = 0, dec = valid;
        if (fires) {
            unsigned miss = valid & ~x[word] & ~previous;
            inc = type_i ? (reinforce ? valid & x[word] : 0) : miss;
            dec = type_i ? miss : 0;
        }
        if (!(inc | dec)) continue;
        tc_inc(planes, inc, 8);
        tc_dec(planes, dec, 8);
        #pragma unroll
        for (int bit = 0; bit < 8; ++bit) base[bit] = planes[bit];
        unsigned current = tc_ta_at_least(planes, 8, threshold) & valid;
        if (previous != current) {
            mask[word] = current;
            delta += __popc(current) - __popc(previous);
            changed = true;
        }
    }
    for (int shift = 16; shift; shift >>= 1)
        delta += __shfl_down_sync(0xffffffffu, delta, shift);
    if (!lane) *count += delta;
    return track_mask && __any_sync(0xffffffffu, changed);
}

// A held lock sets the high bit. The other bits version the include mask.
static constexpr unsigned FP_CLAUSE_LOCK = 1u << 31;

__device__ __forceinline__ unsigned tc_fp_lock_clause(unsigned *state) {
    unsigned version = 0;
    if (!(threadIdx.x & 31)) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> lock(*state);
        version = lock.load(cuda::memory_order_relaxed);
        while ((version & FP_CLAUSE_LOCK) ||
               !lock.compare_exchange_weak(version, version | FP_CLAUSE_LOCK,
                                           cuda::memory_order_acquire, cuda::memory_order_relaxed)) {
            __nanosleep(64);
            version = lock.load(cuda::memory_order_relaxed);
        }
    }
    __syncwarp();
    return __shfl_sync(0xffffffffu, version, 0);
}

__device__ __forceinline__ void tc_fp_unlock_clause(unsigned *state, unsigned version) {
    __syncwarp();
    if (!(threadIdx.x & 31)) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> lock(*state);
        lock.store(version & (FP_CLAUSE_LOCK - 1), cuda::memory_order_release);
    }
    __syncwarp();
}

__device__ __forceinline__ void tc_fp_live_step(
        unsigned *ta, const unsigned *x, unsigned *masks, int *counts, const int *weights,
        const int *active, const unsigned *literal, int *votes, int *class_score, int *output,
        int cls, int role, int clauses, int chunks, int features, int lf, int max_included,
        int draws, int T, float type_i_p, float type_ii_p, int do_i, int do_ii,
        unsigned filter, unsigned seed, double skip_scale, int threshold_flags, unsigned *locks = nullptr) {
    int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    unsigned *scored_version = reinterpret_cast<unsigned *>(votes + clauses);
    for (int c = warp; c < clauses; c += warps) {
        int vote = 0;
        if (active[c]) {
            unsigned version = locks ? tc_fp_lock_clause(locks + c) : 0;
            vote = tc_fp_live_vote(x, masks + (size_t)c * chunks, chunks, counts[c], lf);
            if (locks) {
                if (!(threadIdx.x & 31)) scored_version[c] = version;
                tc_fp_unlock_clause(locks + c, version);
            }
        }
        if (!(threadIdx.x & 31)) votes[c] = vote;
    }
    __syncthreads();
    if (!threadIdx.x) {
        unsigned score = 0;
        for (int c = 0; c < clauses; ++c) score += (unsigned)weights[c] * (unsigned)votes[c];
        *class_score = (int)score;
        if (output) *output = (int)score;
    }
    __syncthreads();
    if (role) {
        int clipped = max(-T, min(T, *class_score));
        float p = (role == 1 ? (float)(T - clipped) : (float)(T + clipped)) / (2.0f * T);
        for (int c = warp; c < clauses; c += warps) {
            if (!active[c]) continue;
            bool type_i = role == 1 ? c < clauses / 2 : c >= clauses / 2;
            if (type_i ? !do_i : !do_ii) continue;
            float probability = p * (type_i ? type_i_p : type_ii_p);
            unsigned hash = tc_hash(seed ^ (unsigned)(cls + 1) * 0x9e3779b9u ^
                                    (unsigned)(c + 3) * 0x85ebca6bu ^ 0xc2b2ae35u);
            if (probability < 1.f && tc_u01(hash) >= probability) continue;
            unsigned *mask = masks + (size_t)c * chunks;
            bool fires = votes[c] > 0;
            unsigned version = 0;
            if (locks) {
                version = tc_fp_lock_clause(locks + c);
                if (version != scored_version[c])
                    fires = tc_fp_live_vote(x, mask, chunks, counts[c], lf) > 0;
            }
            bool changed = tc_fp_live_feedback(ta + (size_t)c * chunks * 8, x, mask,
                                               counts + c, literal, chunks, features, max_included, draws,
                                               type_i, fires, filter, hash, skip_scale, threshold_flags, locks);
            if (locks) tc_fp_unlock_clause(locks + c, version + (unsigned)changed);
        }
    }
    __syncthreads();
}

__global__ void tc_fp_online(
        const unsigned long long *ptrs, const unsigned *X, const int *metadata,
        const int *weights, const int *active, const unsigned *literal, unsigned *masks,
        int *counts, int *scores, int start, int stop, int rows, int slots, int clauses,
        int chunks, int features, int lf, int max_included, int draws, int T,
        float type_i_p, float type_ii_p, int do_i, int do_ii, unsigned filter,
        double skip_scale, int threshold_flags) {
    int cls = blockIdx.x;
    if (!ptrs[cls]) return;
    extern __shared__ int votes[];
    __shared__ int class_score;
    size_t index = (size_t)cls * clauses;
    for (int row = start; row < stop; ++row) {
        int role = tc_fp_feedback_role(cls, metadata[rows + row], metadata[2 * rows + row]);
        if (!role && !scores) continue;
        const unsigned *x = X + (size_t)metadata[row] * chunks;
        tc_fp_live_step((unsigned *)ptrs[cls], x, masks + index * chunks, counts + index,
                        weights + index, active + index, literal, votes, &class_score,
                        scores ? scores + (size_t)row * slots + cls : nullptr,
                        cls, role, clauses, chunks, features, lf, max_included, draws, T,
                        type_i_p, type_ii_p, do_i, do_ii, filter,
                        (unsigned)metadata[3 * rows + row], skip_scale, threshold_flags);
    }
}

__global__ void tc_fp_async(
        const unsigned long long *ptrs, const unsigned *X, const int *metadata,
        const int *weights, const int *active, const unsigned *literal, unsigned *masks,
        int *counts, int *scores, int start, int stop, int rows, int slots, int clauses,
        int chunks, int features, int lf, int max_included, int draws, int T,
        float type_i_p, float type_ii_p, int do_i, int do_ii, unsigned filter,
        double skip_scale, int threshold_flags, unsigned *locks) {
    int cls = blockIdx.x, row = start + blockIdx.y;
    if (row >= stop || !ptrs[cls]) return;
    int role = tc_fp_feedback_role(cls, metadata[rows + row], metadata[2 * rows + row]);
    if (!role && !scores) return;
    extern __shared__ int votes[];
    __shared__ int class_score;
    size_t index = (size_t)cls * clauses;
    const unsigned *x = X + (size_t)metadata[row] * chunks;
    tc_fp_live_step((unsigned *)ptrs[cls], x, masks + index * chunks, counts + index,
                    weights + index, active + index, literal, votes, &class_score,
                    scores ? scores + (size_t)row * slots + cls : nullptr,
                    cls, role, clauses, chunks, features, lf, max_included, draws, T,
                    type_i_p, type_ii_p, do_i, do_ii, filter,
                    (unsigned)metadata[3 * rows + row], skip_scale, threshold_flags, locks + index);
}

}
