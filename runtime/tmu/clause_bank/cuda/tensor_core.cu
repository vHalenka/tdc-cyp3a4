/*
Tensor-core clause bank.

A clause matches when the included literals are a subset of the example:
  agree = sum_k X[k] * Include[k]     (int8 0/1)
  match = agree == popcount(Include)
which is (include & ~X) == 0. SM80-SM90 uses one m16n8k256.b1 AND+POPC
instruction per eight packed words. Other supported architectures use the
m16n8k32.s8 fallback, expanding four bits into INT8 registers at load time.
The automata update is not a multiply: training freezes the include mask for
a minibatch, scores it here, then applies Type I / Type II on CUDA cores.
Predict rejects a clause with no included literals. Update does not.
*/
#ifndef TMU_SHARD_OFFSET
#define TMU_SHARD_OFFSET 0
#define TMU_SHARD_TOTAL 0
#endif
extern "C" {

extern __shared__ unsigned int tc_dyn[];

__device__ __forceinline__ unsigned tc_pack4(unsigned bits, int k0)
{
    // Four included-literal bits become four INT8 lanes of 0 or 1.
    unsigned v = (bits >> k0) & 0xfu;
    return (v & 1u)
         | ((v & 2u) << 7)
         | ((v & 4u) << 14)
         | ((v & 8u) << 21);
}

__device__ __forceinline__ void tc_mma(int &d0, int &d1, int &d2, int &d3,
                                       unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1)
{
    int o0, o1, o2, o3;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(d0), "r"(d1), "r"(d2), "r"(d3));
    d0 = o0;
    d1 = o1;
    d2 = o2;
    d3 = o3;
}

__device__ __forceinline__ void tc_bmma_op(
    int &d0, int &d1, int &d2, int &d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ <= 900)
    int o0, o1, o2, o3;
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(d0), "r"(d1), "r"(d2), "r"(d3));
    d0 = o0;
    d1 = o1;
    d2 = o2;
    d3 = o3;
#else
    // The runtime never selects this kernel where the PTX operation is absent.
    d0 = d1 = d2 = d3 = 0;
#endif
}

__device__ __forceinline__ unsigned tc_hash(unsigned x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ unsigned tc_xorshift(unsigned &s)
{
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float tc_u01(unsigned h)
{
    return (h >> 8) * (1.0f / 16777216.0f);
}

__device__ void tc_inc(unsigned int *ta_state, unsigned int active, int bits)
{
    unsigned int carry = active;
    for (int b = 0; b < bits; ++b) {
        unsigned int carry_next = ta_state[b] & carry;
        ta_state[b] ^= carry;
        carry = carry_next;
    }
    if (carry) {
        for (int b = 0; b < bits; ++b) {
            ta_state[b] |= carry;
        }
    }
}

__device__ void tc_dec(unsigned int *ta_state, unsigned int active, int bits)
{
    unsigned int carry = active;
    for (int b = 0; b < bits; ++b) {
        unsigned int carry_next = (~ta_state[b]) & carry;
        ta_state[b] ^= carry;
        carry = carry_next;
    }
    if (carry) {
        for (int b = 0; b < bits; ++b) {
            ta_state[b] &= ~carry;
        }
    }
}

__device__ __forceinline__ void tc_inc8(
    unsigned &p0, unsigned &p1, unsigned &p2, unsigned &p3,
    unsigned &p4, unsigned &p5, unsigned &p6, unsigned &p7,
    unsigned active)
{
    unsigned carry = active;
    unsigned next;
    next = p0 & carry; p0 ^= carry; carry = next;
    next = p1 & carry; p1 ^= carry; carry = next;
    next = p2 & carry; p2 ^= carry; carry = next;
    next = p3 & carry; p3 ^= carry; carry = next;
    next = p4 & carry; p4 ^= carry; carry = next;
    next = p5 & carry; p5 ^= carry; carry = next;
    next = p6 & carry; p6 ^= carry; carry = next;
    next = p7 & carry; p7 ^= carry; carry = next;
    if (carry) {
        p0 |= carry; p1 |= carry; p2 |= carry; p3 |= carry;
        p4 |= carry; p5 |= carry; p6 |= carry; p7 |= carry;
    }
}

__device__ __forceinline__ void tc_dec8(
    unsigned &p0, unsigned &p1, unsigned &p2, unsigned &p3,
    unsigned &p4, unsigned &p5, unsigned &p6, unsigned &p7,
    unsigned active)
{
    unsigned carry = active;
    unsigned next;
    next = (~p0) & carry; p0 ^= carry; carry = next;
    next = (~p1) & carry; p1 ^= carry; carry = next;
    next = (~p2) & carry; p2 ^= carry; carry = next;
    next = (~p3) & carry; p3 ^= carry; carry = next;
    next = (~p4) & carry; p4 ^= carry; carry = next;
    next = (~p5) & carry; p5 ^= carry; carry = next;
    next = (~p6) & carry; p6 ^= carry; carry = next;
    next = (~p7) & carry; p7 ^= carry; carry = next;
    if (carry) {
        p0 &= ~carry; p1 &= ~carry; p2 &= ~carry; p3 &= ~carry;
        p4 &= ~carry; p5 &= ~carry; p6 &= ~carry; p7 &= ~carry;
    }
}

__device__ unsigned tc_fb(unsigned seed, int cls, int clause, int sample, int chunk, float inv_s)
{
    if (inv_s >= 1.0f) {
        return 0xffffffffu;
    }
    if (inv_s <= 0.0f) {
        return 0u;
    }
    unsigned state = tc_hash(seed ^ (unsigned)(cls + 1) * 0x9e3779b9u ^
                             (unsigned)(clause + 1) * 0x85ebca6bu ^
                             (unsigned)(sample + 1) * 0xc2b2ae35u ^
                             (unsigned)(chunk + 1) * 0x27d4eb2fu);
    if (state == 0u) {
        state = 1u;
    }
    unsigned threshold = (unsigned)(inv_s * 4294967296.0f);
#ifdef TMU_TENSOR_MASK_MWC_PREFIX6
    auto rng = tmu_tensor_rng::seed_mwc(seed, cls, clause, sample, chunk);
    return tmu_tensor_rng::mask_sliced_tail_s10(rng, threshold);
#else
    unsigned mask = 0u;
    // Keep the same 32 draws; unroll their fixed loop to remove loop overhead.
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (tc_xorshift(state) < threshold) {
            mask |= 1u << i;
        }
    }
    return mask;
#endif
}

__device__ __forceinline__ unsigned tc_ta_at_least(const unsigned *planes, int bits, int threshold) {
    if (!threshold || threshold == 128) return planes[bits - 1];
    if (threshold == 240) return planes[7] & planes[6] & planes[5] & planes[4];
    unsigned at_least = 0xffffffffu;
    #pragma unroll
    for (int bit = 0; bit < 8; ++bit)
        at_least = threshold & (1 << bit) ? at_least & planes[bit] : at_least | planes[bit];
    return at_least;
}

/*
One warp owns one clause of one class. Lanes split the literal words. Masks
stay bit-packed: BMMA consumes them directly and IMMA expands them in registers.
The popcount is a warp sum.
*/
__device__ __forceinline__ void tc_extract_body(
    const unsigned long long *ta_ptrs,
    const unsigned int *literal_active,
    unsigned int *packed,
    int *counts,
    int *included_counts,
    int n_clauses,
    int n_slots,
    int chunks,
    int bits,
    unsigned int filter,
    int apply_literal,
    int threshold)
{
    int lane = threadIdx.x & 31;
    int warp_id = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int total = n_slots * n_clauses;
    if (warp_id >= total) {
        return;
    }
    int cls = warp_id / n_clauses;
    int clause = warp_id - cls * n_clauses;
    int empty = ta_ptrs[cls] == 0ull;
    int pop = 0;
    int included = 0;
    const unsigned int *base = 0;
    if (!empty) {
        const unsigned int *ta = (const unsigned int *)ta_ptrs[cls];
        base = ta + ((unsigned long long)clause * (unsigned)chunks) * (unsigned)bits;
    }
    for (int k = lane; k < chunks; k += 32) {
        unsigned int m = 0u;
        if (!empty) {
            m = tc_ta_at_least(base + k * bits, bits, threshold);
            if (k == chunks - 1) {
                m &= filter;
            }
            included += __popc(m);
            if (apply_literal) {
                m &= literal_active[k];
            }
            pop += __popc(m);
        }
        packed[(unsigned long long)warp_id * (unsigned)chunks + (unsigned)k] = m;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        pop += __shfl_xor_sync(0xffffffffu, pop, off);
        included += __shfl_xor_sync(0xffffffffu, included, off);
    }
    if (lane == 0) {
        counts[warp_id] = empty ? -1 : pop;
        included_counts[warp_id] = empty ? -1 : included;
    }
}

__global__ void tc_extract(
    const unsigned long long *ta_ptrs, const unsigned *literal_active,
    unsigned *packed, int *counts, int *included_counts,
    int n_clauses, int n_slots, int chunks, int bits, unsigned filter, int apply_literal)
{
    tc_extract_body(ta_ptrs, literal_active, packed, counts, included_counts,
                    n_clauses, n_slots, chunks, bits, filter, apply_literal, 0);
}

__global__ void tc_fp_extract_threshold(
    const unsigned long long *ta_ptrs, const unsigned *literal_active,
    unsigned *packed, int *counts, int *included_counts,
    int n_clauses, int n_slots, int chunks, int bits, unsigned filter, int apply_literal, int threshold)
{
    tc_extract_body(ta_ptrs, literal_active, packed, counts, included_counts,
                    n_clauses, n_slots, chunks, bits, filter, apply_literal, threshold);
}


// A flat graph step is [start, n, 0, class0, class1, slots, 0, seed].
// All schedule data changes between epochs without changing graph parameters.
__global__ void tc_graph_advance(int *base, int count) { if (threadIdx.x == 0) base[0] += count; }

__global__ void tc_flat_graph_gather(
    const unsigned int *X, const int *index, unsigned int *dst,
    int n, int chunks, const int *steps, const int *base, int offset)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * chunks) return;
    int start = steps[(base[0] + offset) * 8];
    int s = i / chunks;
    dst[i] = X[(unsigned long long)(unsigned)index[start + s] * (unsigned)chunks + i % chunks];
}

// Store the exact integer sums; NumPy performs the original probability
// arithmetic once at the call boundary, preserving diagnostic rounding.
__global__ void tc_collect_update_sums(
    const int *sums, const int *targets, const int *negatives, int *out,
    int n, int slots, int start, const int *steps, const int *base, int offset)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    int input_start = 0;
    if (steps) {
        start = steps[(base[0] + offset) * 8];
        input_start = start;
    }
    int target = targets[input_start + s];
    int negative = negatives[input_start + s];
    out[(start + s) * 2] = sums[s * slots + target];
    out[(start + s) * 2 + 1] = negative >= 0 ? sums[s * slots + negative] : 0;
}

__global__ void tc_gather(
    const unsigned int *X,
    const int *index,
    unsigned int *dst,
    int n,
    int chunks)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * chunks;
    if (i >= total) {
        return;
    }
    int s = i / chunks;
    int k = i - s * chunks;
    dst[i] = X[(unsigned long long)index[s] * (unsigned)chunks + k];
}

__device__ __forceinline__ int tc_fuzzy_vote_start(int included, int lf) {
    // A negative LF selects the Julia vote with the same kernel signature.
    if (lf < 0) return -lf;
    return included > 0 && included < lf ? included : lf;
}

__device__ __forceinline__ int tc_fuzzy_panel_vote(int included, int matches, int lf) {
    if (included < 0) return 0;
    return max(0, tc_fuzzy_vote_start(included, lf) - (included - matches));
}

__device__ __forceinline__ void tc_finish_panel(
    int d0, int d1, int d2, int d3,
    const int *counts,
    const int *weights,
    unsigned char *fired,
    int *partial,
    int sample0,
    int warp,
    int g,
    int t,
    int p,
    int local,
    int cls,
    int n,
    int n_clauses,
    int n_slots,
    int reject_empty,
    int write_fired,
    int lf = 0)
{
    const int *ccounts = counts + cls * n_clauses;
    const int *cw = weights + cls * n_clauses;
    unsigned char *cfired = fired;
    if (write_fired) {
        cfired += ((unsigned long long)cls * (unsigned)n_clauses) * (unsigned)n;
    }
    unsigned long long span = (unsigned long long)n * (unsigned long long)n_slots;
    int col0 = t * 2;
    int col1 = col0 + 1;
    int c0 = p * 8 + col0;
    int c1 = p * 8 + col1;
    int need0 = (c0 < n_clauses) ? __ldg(ccounts + c0) : -1;
    int need1 = (c1 < n_clauses) ? __ldg(ccounts + c1) : -1;
    if (reject_empty) {
        if (need0 == 0) need0 = -1;
        if (need1 == 0) need1 = -1;
    }
    int h0 = lf ? tc_fuzzy_panel_vote(need0, d0, lf) : (c0 < n_clauses) && d0 == need0;
    int h1 = lf ? tc_fuzzy_panel_vote(need1, d1, lf) : (c1 < n_clauses) && d1 == need1;
    int h2 = lf ? tc_fuzzy_panel_vote(need0, d2, lf) : (c0 < n_clauses) && d2 == need0;
    int h3 = lf ? tc_fuzzy_panel_vote(need1, d3, lf) : (c1 < n_clauses) && d3 == need1;
    int row0 = sample0 + warp * 16 + g;
    int row1 = row0 + 8;
    if (write_fired) {
        if (c0 < n_clauses && row0 < n) cfired[(unsigned long long)c0 * (unsigned)n + row0] = (unsigned char)(h0 != 0);
        if (c1 < n_clauses && row0 < n) cfired[(unsigned long long)c1 * (unsigned)n + row0] = (unsigned char)(h1 != 0);
        if (c0 < n_clauses && row1 < n) cfired[(unsigned long long)c0 * (unsigned)n + row1] = (unsigned char)(h2 != 0);
        if (c1 < n_clauses && row1 < n) cfired[(unsigned long long)c1 * (unsigned)n + row1] = (unsigned char)(h3 != 0);
    }
    int w0 = (c0 < n_clauses) ? __ldg(cw + c0) : 0;
    int w1 = (c1 < n_clauses) ? __ldg(cw + c1) : 0;
    int p0 = lf ? h0 * w0 + h1 * w1 : (h0 ? w0 : 0) + (h1 ? w1 : 0);
    int p1 = lf ? h2 * w0 + h3 * w1 : (h2 ? w0 : 0) + (h3 ? w1 : 0);
    p0 += __shfl_xor_sync(0xffffffff, p0, 1);
    p0 += __shfl_xor_sync(0xffffffff, p0, 2);
    p1 += __shfl_xor_sync(0xffffffff, p1, 1);
    p1 += __shfl_xor_sync(0xffffffff, p1, 2);
    if (t == 0) {
        if (row0 < n) {
            partial[(unsigned long long)local * span + (unsigned long long)row0 * (unsigned)n_slots + cls] = p0;
        }
        if (row1 < n) {
            partial[(unsigned long long)local * span + (unsigned long long)row1 * (unsigned)n_slots + cls] = p1;
        }
    }
}

/*
One block owns one row tile, one class, and one panel of 8 clauses.
grid: (row tiles, classes, panels in this group).

Eight clauses is one m16n8 tile and sixteen rows is one warp. Class scores
are the sum of panel scores. tc_reduce combines panel groups so the partial
matrix remains under the runtime memory budget.
*/
__global__ void tc_imma(
    const unsigned int *X,
    const unsigned int *masks,
    const int *counts,
    const int *weights,
    unsigned char *fired,
    int *partial,
    int n,
    int n_clauses,
    int n_slots,
    int chunks,
    int reject_empty,
    int write_fired,
    int panel_base)
{
    int tile_rows = blockDim.x >> 1;
    int sample0 = blockIdx.x * tile_rows;
    int cls = blockIdx.y;
    int local = blockIdx.z;
    int p = panel_base + local;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row0 = sample0 + warp * 16 + g;
    int row1 = row0 + 8;
    int bclause = p * 8 + g;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll 1
    for (int word = 0; word < chunks; ++word) {
        unsigned abit0 = row0 < n
            ? __ldg(X + (unsigned long long)row0 * (unsigned)chunks + word) : 0u;
        unsigned abit1 = row1 < n
            ? __ldg(X + (unsigned long long)row1 * (unsigned)chunks + word) : 0u;
        unsigned a0 = tc_pack4(abit0, 4 * t);
        unsigned a1 = tc_pack4(abit1, 4 * t);
        unsigned a2 = tc_pack4(abit0, 16 + 4 * t);
        unsigned a3 = tc_pack4(abit1, 16 + 4 * t);
        unsigned b0 = 0u;
        unsigned b1 = 0u;
        if (bclause < n_clauses) {
            const unsigned int *bp = masks
                + (((unsigned long long)cls * (unsigned)n_clauses + (unsigned)bclause)
                   * (unsigned)chunks + (unsigned)word);
            unsigned mask = __ldg(bp);
            b0 = tc_pack4(mask, 4 * t);
            b1 = tc_pack4(mask, 16 + 4 * t);
        }
        tc_mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    tc_finish_panel(
        d0, d1, d2, d3, counts, weights, fired, partial,
        sample0, warp, g, t, p, local, cls, n, n_clauses, n_slots,
        reject_empty, write_fired);
}

/*
The binary path consumes eight packed uint32 words (K=256) per instruction.
Missing words in the final K tile and missing rows/clauses are explicit zeros.
*/
__device__ __forceinline__ void tc_bmma_panel(
    const unsigned int *X,
    const unsigned int *masks,
    const int *counts,
    const int *weights,
    unsigned char *fired,
    int *partial,
    int n,
    int n_clauses,
    int n_slots,
    int chunks,
    int reject_empty,
    int write_fired,
    int panel_base,
    int lf)
{
    int tile_rows = blockDim.x >> 1;
    int sample0 = blockIdx.x * tile_rows;
    int cls = blockIdx.y;
    int local = blockIdx.z;
    int p = panel_base + local;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row0 = sample0 + warp * 16 + g;
    int row1 = row0 + 8;
    int bclause = p * 8 + g;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll 1
    for (int tile = 0; tile < chunks; tile += 8) {
        int word0 = tile + t;
        int word1 = tile + 4 + t;
        unsigned a0 = (row0 < n && word0 < chunks)
            ? __ldg(X + (unsigned long long)row0 * (unsigned)chunks + word0) : 0u;
        unsigned a1 = (row1 < n && word0 < chunks)
            ? __ldg(X + (unsigned long long)row1 * (unsigned)chunks + word0) : 0u;
        unsigned a2 = (row0 < n && word1 < chunks)
            ? __ldg(X + (unsigned long long)row0 * (unsigned)chunks + word1) : 0u;
        unsigned a3 = (row1 < n && word1 < chunks)
            ? __ldg(X + (unsigned long long)row1 * (unsigned)chunks + word1) : 0u;
        unsigned b0 = 0u;
        unsigned b1 = 0u;
        if (bclause < n_clauses) {
            const unsigned int *bp = masks
                + ((unsigned long long)cls * (unsigned)n_clauses + (unsigned)bclause)
                  * (unsigned)chunks;
            if (word0 < chunks) b0 = __ldg(bp + word0);
            if (word1 < chunks) b1 = __ldg(bp + word1);
        }
        tc_bmma_op(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    tc_finish_panel(
        d0, d1, d2, d3, counts, weights, fired, partial,
        sample0, warp, g, t, p, local, cls, n, n_clauses, n_slots,
        reject_empty, write_fired, lf);
}

__global__ void tc_bmma(
    const unsigned *X, const unsigned *masks, const int *counts, const int *weights,
    unsigned char *fired, int *partial, int n, int n_clauses, int n_slots,
    int chunks, int reject_empty, int write_fired, int panel_base)
{
    tc_bmma_panel(X, masks, counts, weights, fired, partial, n, n_clauses, n_slots,
                  chunks, reject_empty, write_fired, panel_base, 0);
}

__global__ void tc_bmma_fuzzy(
    const unsigned *X, const unsigned *masks, const int *counts, const int *weights,
    int *partial, int n, int n_clauses, int n_slots, int chunks, int lf)
{
    tc_bmma_panel(X, masks, counts, weights, nullptr, partial, n, n_clauses, n_slots,
                  chunks, 0, 0, 0, lf);
}

__global__ void tc_reduce(
    const int *partial,
    int *sums,
    int n,
    int n_slots,
    int panels,
    int accumulate)
{
    unsigned long long span = (unsigned long long)n * (unsigned long long)n_slots;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= span) {
        return;
    }
    int acc = 0;
    for (int p = 0; p < panels; ++p) {
        acc += partial[(unsigned long long)p * span + idx];
    }
    if (accumulate) {
        sums[idx] += acc;
    } else {
        sums[idx] = acc;
    }
}

__device__ __forceinline__ float tc_feedback_probability(int cs, int T, int role, int confidence) {
    if (T == 0) return 0.f;
    if (cs > T) cs = T;
    if (cs < -T) cs = -T;
    return confidence
        ? (float)(T - (cs < 0 ? -cs : cs)) / (float)T
        : (role == 1 ? (float)(T - cs) / (float)(2 * T)
                     : (float)(T + cs) / (float)(2 * T));
}

/* Small flat-training reductions share each output across panel groups.
 * The caller uses 256 threads and ceil(n * slots / 16) blocks.
 * Original tc_reduce remains the general reduction and prediction path.
 */
__device__ __forceinline__ void tc_reduce_tile16_impl(
        const int *partial, int *sums, int n, int slots,
        int panels, int accumulate, const int *targets, const int *negatives,
        int T, int confidence) {
    constexpr int Tile = 16;
    constexpr int Threads = 256;
    constexpr int Groups = Threads / Tile;
    constexpr int Warps = Threads / 32;
    __shared__ unsigned scratch[Warps * Tile];
    unsigned long long span = (unsigned long long)n * (unsigned)slots;
    int tx = (int)threadIdx.x;
    int lane = tx & 31;
    unsigned long long idx = (unsigned long long)blockIdx.x * Tile + tx % Tile;
    unsigned acc = 0u;
    if (idx < span) {
        for (int p = tx / Tile; p < panels; p += Groups)
            acc += (unsigned)partial[(unsigned long long)p * span + idx];
    }
    // Every lane participates, including outputs past the span boundary.
    #pragma unroll
    for (int distance = 16; distance >= Tile; distance >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, distance);
    if (lane < Tile) scratch[(tx >> 5) * Tile + lane] = acc;
    __syncthreads();
    if (tx < Tile && idx < span) {
        unsigned total = 0u;
        #pragma unroll
        for (int warp = 0; warp < Warps; ++warp)
            total += scratch[warp * Tile + tx];
        // Unsigned additions define the same low 32 bits even at overflow.
        if (accumulate) total += (unsigned)sums[idx];
        if (targets) {
            int sample = idx / slots;
            int cls = idx % slots;
            int role = cls == targets[sample] ? 1 : (cls == negatives[sample] ? 2 : 0);
            unsigned score = 0;
            if (role) {
                float up = tc_feedback_probability((int)total, T, role, confidence);
                score = __float_as_uint(up) | (role == 2 ? 0x80000000u : 0u);
            }
            // Store samples contiguously so a clause warp reads a coalesced row.
            sums[(size_t)cls * n + sample] = (int)score;
        } else {
            sums[idx] = (int)total;
        }
    }
}

__global__ void tc_reduce_tile16(const int *partial, int *sums, int n, int slots,
                                 int panels, int accumulate) {
    tc_reduce_tile16_impl(partial, sums, n, slots, panels, accumulate, nullptr, nullptr, 0, 0);
}

__global__ void tc_reduce_tile16_feedback(
        const int *partial, int *scores, int n, int slots, int panels,
        const int *targets, const int *negatives, const int *steps,
        const int *base, int offset, int T, int confidence) {
    int start = steps[8 * (base[0] + offset)];
    tc_reduce_tile16_impl(partial, scores, n, slots, panels, 0, targets + start,
                          negatives + start, T, confidence);
}

/*
One block owns one clause of one class. Its warps stride over literal words,
while all warps reuse one ordered byte of feedback metadata per sample.
*/
__device__ __forceinline__ int tc_next_feedback_sample(
    unsigned long long &low, unsigned long long &high, int previous, int n)
{
    if (n > 128) return previous + 1;
    unsigned long long pending = low ? low : high;
    if (pending == 0ull) return n;
    unsigned first = (unsigned)pending;
    int bit = first ? __ffs(first) - 1 : 31 + __ffs((unsigned)(pending >> 32));
    int sample = low ? bit : 64 + bit;
    if (low) low &= low - 1;
    else high &= high - 1;
    return sample;
}

/* Publish final actions for the next frozen minibatch. Raw include counts
   ignore literal dropout; matching masks include it. */
__device__ void tc_publish_clause_mask(
    unsigned int *ta,
    const unsigned int *literal_active,
    unsigned int *masks,
    int *match_counts,
    int *included_counts,
    int *scratch_pop,
    int *scratch_inc,
    int clause,
    int cls,
    int n_clauses,
    int chunks,
    int bits,
    unsigned int filter,
    int tx,
    int stride)
{
    if (tx == 0) {
        *scratch_pop = 0;
        *scratch_inc = 0;
    }
    __syncthreads();
    int local_pop = 0;
    int local_inc = 0;
    unsigned int *packed = masks
        + ((unsigned long long)cls * (unsigned)n_clauses + (unsigned)clause) * (unsigned)chunks;
    for (int chunk = tx; chunk < chunks; chunk += stride) {
        unsigned int *base = ta
            + ((unsigned long long)clause * (unsigned)chunks + (unsigned)chunk) * (unsigned)bits;
        unsigned int action = base[bits - 1];
        if (chunk == chunks - 1) {
            action &= filter;
        }
        local_inc += __popc(action);
        unsigned int masked = action & literal_active[chunk];
        local_pop += __popc(masked);
        packed[chunk] = masked;
    }
    atomicAdd(scratch_pop, local_pop);
    atomicAdd(scratch_inc, local_inc);
    __syncthreads();
    if (tx == 0) {
        int id = cls * n_clauses + clause;
        match_counts[id] = *scratch_pop;
        included_counts[id] = *scratch_inc;
    }
}

__device__ __forceinline__ unsigned tc_feedback_word(
    const unsigned *X, const int *patch_index, int patches,
    int cls, int clause, int clauses, int n, int sample, int chunk, int chunks)
{
    int patch = patches == 1 ? 0 : patch_index[
        ((unsigned long long)cls * clauses + clause) * n + sample];
    return X[((unsigned long long)sample * patches + patch) * chunks + chunk];
}

__device__ __forceinline__ int tc_apply_weight_feedback(int weight, unsigned decision) {
    if (decision & 16u) {
        if (weight != -1) ++weight;
    } else {
        if (weight != 1) --weight;
    }
    return weight;
}

__device__ __forceinline__ void tc_feedback_impl(
    const unsigned long long *ta_ptrs,
    int *weights,
    const unsigned int *X,
    const unsigned char *fired_all,
    const int *sums,
    const int *targets,
    const int *not_targets,
    const int *clause_active,
    const unsigned int *literal_active,
    int *counts,
    int n,
    int n_clauses,
    int n_slots,
    int chunks,
    int bits,
    int T,
    float inv_s,
    int boost,
    int max_included,
    int weighted,
    float type_i_p,
    float type_ii_p,
    int do_type_i,
    int do_type_ii,
    int confidence_driven,
    unsigned int filter,
    unsigned int seed,
    unsigned int *masks,
    int *match_counts,
    int class0,
    int class1,
    const int *steps,
    const int *step_base,
    int step_offset,
    const int *patch_index,
    int patches,
    const float *clause_inv_s = nullptr,
    bool prepared_scores = false)
{
    const int *step = steps ? steps + (step_base[0] + step_offset) * 8 : nullptr;
    if (step) {
        if ((int)blockIdx.y >= step[5]) return;
        class0 = step[3];
        class1 = step[4];
        seed = (unsigned)step[7];
        targets += step[0];
        not_targets += step[0];
        if (step[6]) X += (unsigned long long)(unsigned)step[2] * (unsigned)chunks;
    }
    int tx = threadIdx.x;
    int lane = tx & 31;
    int warp = tx >> 5;
    int warps = blockDim.x >> 5;
    int clause = (int)blockIdx.x;
    if (clause_inv_s != nullptr && clause < n_clauses) inv_s = clause_inv_s[clause];
    int slot = (int)blockIdx.y;
    int cls = class0 < 0 ? slot : (slot == 0 ? class0 : class1);
    if (clause >= n_clauses || cls < 0 || cls >= n_slots || ta_ptrs[cls] == 0ull) {
        return;
    }
    if (!clause_active[cls * n_clauses + clause]) {
        return;
    }
    unsigned char *meta = reinterpret_cast<unsigned char *>(tc_dyn);
    int aligned_n = (n + 3) & ~3;
    int *alive = reinterpret_cast<int *>(meta + aligned_n);
    const unsigned char *fired = fired_all + ((unsigned long long)cls * (unsigned)n_clauses + clause) * (unsigned)n;
    // Local storage stays compact; polarity and RNG use the original clause ID.
    int global_clause = clause + TMU_SHARD_OFFSET;
    int half = (TMU_SHARD_TOTAL ? TMU_SHARD_TOTAL : n_clauses) >> 1;
    int positive = global_clause < half;
    int includes = counts[cls * n_clauses + clause];

    if (tx == 0) {
        *alive = 0;
    }
    __syncthreads();
    for (int s = tx; s < n; s += blockDim.x) {
        int role = 0;
        float up = 0.f;
        if (prepared_scores) {
            unsigned score = (unsigned)sums[(size_t)cls * n + s];
            up = __uint_as_float(score & 0x7fffffffu);
            role = 1 + (score >> 31);
        } else {
            if (cls == targets[s]) role = 1;
            else if (cls == not_targets[s]) role = 2;
            if (role) {
                up = tc_feedback_probability(sums[(size_t)s * n_slots + cls], T, role, confidence_driven);
            }
        }
        unsigned packed = 0u;
        if (up != 0.f) {
            int fired_s = fired[s] ? 1 : 0;
            // Parallel decisions reuse this sample's clipped sum/probability.
            // Bits 3/4 record an accepted weight update and its target role.
            if (weighted && fired_s) {
                unsigned wh = tc_hash(seed ^ 0xB5297A4Du ^ (unsigned)(cls + 1) * 0x9e3779b9u ^
                                      (unsigned)(global_clause + 1) * 0x85ebca6bu ^
                                      (unsigned)(s + 1) * 0xc2b2ae35u);
                if (up >= 1.f || tc_u01(wh) < up) {
                    packed |= 8u | (role == 1 ? 16u : 0u);
                }
            }
            int type_i = role == 1 ? positive : !positive;
            float gate = up * (type_i ? type_i_p : type_ii_p);
            unsigned h = tc_hash(seed ^ (unsigned)(cls + 1) * 0x9e3779b9u ^
                                 (unsigned)(global_clause + 3) * 0x85ebca6bu ^
                                 (unsigned)(s + 1) * 0xc2b2ae35u);
            int pass = gate >= 1.f || tc_u01(h) < gate;
            int do_i = type_i && do_type_i && pass;
            int do_ii = !type_i && do_type_ii && pass;
            // Nonfiring Type II feedback cannot update TA state.
            if (do_i || (do_ii && fired_s)) {
                packed |= 1u | (do_i ? 2u : 0u) | (fired_s ? 4u : 0u);
                atomicExch(alive, 1);
            }
        }
        meta[s] = (unsigned char)packed;
    }
    __syncthreads();

    // Keep sample order: +1/-1 bounds depend on the preceding weight.
    if (weighted && n >= 16 && n <= 128) {
        if (warp == 0) {
            #pragma unroll
            for (int group = 0; group < 4; ++group) {
                int sample = group * 32 + lane;
                unsigned pending = __ballot_sync(0xffffffffu, sample < n && (meta[sample] & 8u));
                if (tx == 0 && pending) {
                    int &weight = weights[cls * n_clauses + clause];
                    int w = weight;
                    while (pending) {
                        int offset = __ffs(pending) - 1;
                        w = tc_apply_weight_feedback(w, meta[group * 32 + offset]);
                        pending &= pending - 1;
                    }
                    weight = w;
                }
            }
        }
    } else if (tx == 0 && weighted) {
        int &weight = weights[cls * n_clauses + clause];
        int w = weight;
        for (int s = 0; s < n; ++s) {
            unsigned decision = meta[s];
            if (decision & 8u) w = tc_apply_weight_feedback(w, decision);
        }
        weight = w;
    }

    if (*alive == 0) {
        return;
    }
    unsigned int *ta = (unsigned int *)ta_ptrs[cls];
    // All lanes vote before literal dropout can make their paths diverge.
    // Each warp sees the same eligible samples; set bits keep their order.
    unsigned long long eligible_low = 0ull, eligible_high = 0ull;
    if (n <= 128) {
        unsigned word0 = __ballot_sync(0xffffffffu, lane < n && (meta[lane] & 1u));
        unsigned word1 = __ballot_sync(0xffffffffu, lane + 32 < n && (meta[lane + 32] & 1u));
        eligible_low = (unsigned long long)word0 | ((unsigned long long)word1 << 32);
        if (n > 64) {
            unsigned word2 = __ballot_sync(0xffffffffu, lane + 64 < n && (meta[lane + 64] & 1u));
            unsigned word3 = __ballot_sync(0xffffffffu, lane + 96 < n && (meta[lane + 96] & 1u));
            eligible_high = (unsigned long long)word2 | ((unsigned long long)word3 << 32);
        }
    }
    for (int chunk = warp * 32 + lane; chunk < chunks; chunk += warps * 32) {
        unsigned int lit = literal_active[chunk];
        if (chunk == chunks - 1) {
            lit &= filter;
        }
        if (lit == 0u) {
            continue;
        }
        unsigned int *base = ta + ((unsigned long long)clause * (unsigned)chunks + (unsigned)chunk) * (unsigned)bits;
        unsigned long long pending_low = eligible_low, pending_high = eligible_high;
        if (bits == 8) {
            uint4 lo = *reinterpret_cast<uint4 *>(base);
            uint4 hi = *reinterpret_cast<uint4 *>(base + 4);
            unsigned p0 = lo.x, p1 = lo.y, p2 = lo.z, p3 = lo.w;
            unsigned p4 = hi.x, p5 = hi.y, p6 = hi.z, p7 = hi.w;
            for (int s = tc_next_feedback_sample(pending_low, pending_high, -1, n); s < n;
                 s = tc_next_feedback_sample(pending_low, pending_high, s, n)) {
                unsigned packed = meta[s];
                if ((packed & 1u) == 0u) continue;
                int fired_s = (packed & 4u) != 0u;
                if (packed & 2u) {
                    if (fired_s && includes <= max_included) {
                        unsigned x = tc_feedback_word(X, patch_index, patches, cls, clause, n_clauses, n, s, chunk, chunks);
                        if (boost) {
                            unsigned false_literals = lit & ~x;
                            tc_inc8(p0, p1, p2, p3, p4, p5, p6, p7, lit & x);
                            if (false_literals) {
                                unsigned fb = tc_fb(seed, cls, global_clause, s, chunk, inv_s);
                                tc_dec8(p0, p1, p2, p3, p4, p5, p6, p7, false_literals & fb);
                            }
                        } else {
                            unsigned fb = tc_fb(seed, cls, global_clause, s, chunk, inv_s);
                            tc_inc8(p0, p1, p2, p3, p4, p5, p6, p7, lit & x & ~fb);
                            tc_dec8(p0, p1, p2, p3, p4, p5, p6, p7, lit & ~x & fb);
                        }
                    } else {
                        unsigned fb = tc_fb(seed, cls, global_clause, s, chunk, inv_s);
                        tc_dec8(p0, p1, p2, p3, p4, p5, p6, p7, lit & fb);
                    }
                } else {
                    unsigned x = tc_feedback_word(X, patch_index, patches, cls, clause, n_clauses, n, s, chunk, chunks);
                    tc_inc8(p0, p1, p2, p3, p4, p5, p6, p7, lit & ~x);
                }
            }
            lo = make_uint4(p0, p1, p2, p3);
            hi = make_uint4(p4, p5, p6, p7);
            *reinterpret_cast<uint4 *>(base) = lo;
            *reinterpret_cast<uint4 *>(base + 4) = hi;
        } else {
            unsigned int plane[16];
            for (int b = 0; b < bits; ++b) plane[b] = base[b];
            for (int s = tc_next_feedback_sample(pending_low, pending_high, -1, n); s < n;
                 s = tc_next_feedback_sample(pending_low, pending_high, s, n)) {
                unsigned packed = meta[s];
                if ((packed & 1u) == 0u) continue;
                int fired_s = (packed & 4u) != 0u;
                if (packed & 2u) {
                    if (fired_s && includes <= max_included) {
                        unsigned x = tc_feedback_word(X, patch_index, patches, cls, clause, n_clauses, n, s, chunk, chunks);
                        if (boost) {
                            unsigned false_literals = lit & ~x;
                            tc_inc(plane, lit & x, bits);
                            if (false_literals) {
                                unsigned fb = tc_fb(seed, cls, global_clause, s, chunk, inv_s);
                                tc_dec(plane, false_literals & fb, bits);
                            }
                        } else {
                            unsigned fb = tc_fb(seed, cls, global_clause, s, chunk, inv_s);
                            tc_inc(plane, lit & x & ~fb, bits);
                            tc_dec(plane, lit & ~x & fb, bits);
                        }
                    } else {
                        unsigned fb = tc_fb(seed, cls, global_clause, s, chunk, inv_s);
                        tc_dec(plane, lit & fb, bits);
                    }
                } else {
                    unsigned x = tc_feedback_word(X, patch_index, patches, cls, clause, n_clauses, n, s, chunk, chunks);
                    tc_inc(plane, lit & ~x, bits);
                }
            }
            for (int b = 0; b < bits; ++b) base[b] = plane[b];
        }
    }
    if (masks) {
        // Finish every metadata read before reusing its bytes as counters.
        // This keeps the original shared-memory budget and batch boundary.
        __syncthreads();
        int *scratch = reinterpret_cast<int *>(meta);
        tc_publish_clause_mask(
            ta, literal_active, masks, match_counts, counts,
            scratch, scratch + 1, clause, cls, n_clauses, chunks, bits,
            filter, tx, blockDim.x);
    }

}

__global__ void tc_feedback(
    const unsigned long long *ta_ptrs,
    int *weights,
    const unsigned int *X,
    const unsigned char *fired_all,
    const int *sums,
    const int *targets,
    const int *not_targets,
    const int *clause_active,
    const unsigned int *literal_active,
    int *counts,
    int n,
    int n_clauses,
    int n_slots,
    int chunks,
    int bits,
    int T,
    float inv_s,
    int boost,
    int max_included,
    int weighted,
    float type_i_p,
    float type_ii_p,
    int do_type_i,
    int do_type_ii,
    int confidence_driven,
    unsigned int filter,
    unsigned int seed,
    unsigned int *masks,
    int *match_counts,
    int class0,
    int class1) {
    tc_feedback_impl(ta_ptrs, weights, X, fired_all, sums, targets, not_targets, clause_active, literal_active, counts, n, n_clauses, n_slots, chunks, bits, T, inv_s, boost, max_included, weighted, type_i_p, type_ii_p, do_type_i, do_type_ii, confidence_driven, filter, seed, masks, match_counts, class0, class1, nullptr, nullptr, 0, nullptr, 1);
}

__global__ void tc_feedback_graph(
    const unsigned long long *ta_ptrs,
    int *weights,
    const unsigned int *X,
    const unsigned char *fired_all,
    const int *sums,
    const int *targets,
    const int *not_targets,
    const int *clause_active,
    const unsigned int *literal_active,
    int *counts,
    int n,
    int n_clauses,
    int n_slots,
    int chunks,
    int bits,
    int T,
    float inv_s,
    int boost,
    int max_included,
    int weighted,
    float type_i_p,
    float type_ii_p,
    int do_type_i,
    int do_type_ii,
    int confidence_driven,
    unsigned int filter,
    unsigned int seed,
    unsigned int *masks,
    int *match_counts,
    int class0,
    int class1,
    const int *steps,
    const int *step_base,
    int step_offset) {
    tc_feedback_impl(ta_ptrs, weights, X, fired_all, sums, targets, not_targets, clause_active, literal_active, counts, n, n_clauses, n_slots, chunks, bits, T, inv_s, boost, max_included, weighted, type_i_p, type_ii_p, do_type_i, do_type_ii, confidence_driven, filter, seed, masks, match_counts, class0, class1, steps, step_base, step_offset, nullptr, 1);
}

__global__ void tc_feedback_graph_prepared(
    const unsigned long long *ta_ptrs, int *weights, const unsigned *X,
    const unsigned char *fired, const int *scores, const int *targets, const int *negatives,
    const int *clause_active, const unsigned *literal_active, int *counts,
    int n, int n_clauses, int n_slots, int chunks, int bits, int T, float inv_s,
    int boost, int max_included, int weighted, float type_i_p, float type_ii_p,
    int do_type_i, int do_type_ii, int confidence, unsigned filter, unsigned seed,
    unsigned *masks, int *match_counts, int class0, int class1,
    const int *steps, const int *step_base, int step_offset) {
    tc_feedback_impl(ta_ptrs, weights, X, fired, scores, targets, negatives,
                     clause_active, literal_active, counts, n, n_clauses, n_slots, chunks,
                     bits, T, inv_s, boost, max_included, weighted, type_i_p, type_ii_p,
                     do_type_i, do_type_ii, confidence, filter, seed, masks, match_counts,
                     class0, class1, steps, step_base, step_offset, nullptr, 1, nullptr, true);
}


/* One warp packs 32 flat literals in the canonical C bit order. */
} // extern "C": templates keep C++ linkage.
template <typename Input>
__device__ __forceinline__ void tc_encode_flat_impl(const Input *x, unsigned *out, int features, int chunks)
{
    int lane = threadIdx.x & 31;
    int chunk = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
    if (chunk >= chunks) return;
    unsigned long long row = blockIdx.y;
    unsigned long long literal = (unsigned long long)chunk * 32u + (unsigned)lane;
    bool value = false;
    if (literal < (unsigned long long)features * 2u) {
        bool positive = literal < features;
        unsigned long long feature = positive ? literal : literal - (unsigned)features;
        value = positive == (x[row * (unsigned)features + (unsigned)feature] == 1u);
    }
    unsigned packed = __ballot_sync(0xffffffffu, value);
    if (lane == 0) out[row * (unsigned)chunks + (unsigned)chunk] = packed;
}
extern "C" {
__global__ void tc_encode_flat(const unsigned *x, unsigned *out, int features, int chunks)
{
    tc_encode_flat_impl(x, out, features, chunks);
}
__global__ void tc_encode_flat_u8(const unsigned char *x, unsigned *out, int features, int chunks)
{
    tc_encode_flat_impl(x, out, features, chunks);
}

/* Prediction skips words unused by every clause in an eight-clause panel. */
__global__ void tc_build_panel_live(
    const unsigned int *masks,
    int *live_counts,
    int *live_idx,
    int n_clauses,
    int n_slots,
    int chunks,
    int n_panels)
{
    int lane = threadIdx.x & 31;
    unsigned long long panel_id =
        ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (panel_id >= (unsigned long long)n_slots * (unsigned)n_panels) return;
    int cls = (int)(panel_id / (unsigned)n_panels);
    int panel = (int)(panel_id % (unsigned)n_panels);
    int *out = live_idx + panel_id * (unsigned)chunks;
    int live = 0;
    for (int base = 0; base < chunks; base += 32) {
        int word = base + lane;
        unsigned included = 0;
        if (word < chunks) {
            for (int column = 0; column < 8; ++column) {
                int clause = panel * 8 + column;
                if (clause >= n_clauses) break;
                unsigned long long id = (unsigned long long)cls * (unsigned)n_clauses + clause;
                included |= masks[id * (unsigned)chunks + (unsigned)word];
            }
        }
        unsigned active = __ballot_sync(0xffffffffu, included != 0u);
        if (included) {
            int position = __popc(active & ((1u << lane) - 1u));
            out[live + position] = word;
        }
        live += __popc(active);
    }
    if (lane == 0) live_counts[panel_id] = live;
}

__global__ void tc_bmma_live(
    const unsigned int *X,
    const unsigned int *masks,
    const int *counts,
    const int *weights,
    unsigned char *fired,
    int *partial,
    const int *live_counts,
    const int *live_idx,
    int n,
    int n_clauses,
    int n_slots,
    int chunks,
    int n_panels,
    int reject_empty,
    int write_fired,
    int panel_base)
{
    int tile_rows = blockDim.x >> 1;
    int sample0 = blockIdx.x * tile_rows;
    int cls = blockIdx.y;
    int local = blockIdx.z;
    int p = panel_base + local;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row0 = sample0 + warp * 16 + g;
    int row1 = row0 + 8;
    int bclause = p * 8 + g;
    int panel_id = cls * n_panels + p;
    int nlive = live_counts[panel_id];
    const int *idx = live_idx + (unsigned long long)panel_id * (unsigned)chunks;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll 1
    for (int tile = 0; tile < nlive; tile += 8) {
        int slot0 = tile + t;
        int slot1 = tile + 4 + t;
        int word0 = (slot0 < nlive) ? idx[slot0] : -1;
        int word1 = (slot1 < nlive) ? idx[slot1] : -1;
        unsigned a0 = (row0 < n && word0 >= 0)
            ? __ldg(X + (unsigned long long)row0 * (unsigned)chunks + word0) : 0u;
        unsigned a1 = (row1 < n && word0 >= 0)
            ? __ldg(X + (unsigned long long)row1 * (unsigned)chunks + word0) : 0u;
        unsigned a2 = (row0 < n && word1 >= 0)
            ? __ldg(X + (unsigned long long)row0 * (unsigned)chunks + word1) : 0u;
        unsigned a3 = (row1 < n && word1 >= 0)
            ? __ldg(X + (unsigned long long)row1 * (unsigned)chunks + word1) : 0u;
        unsigned b0 = 0u;
        unsigned b1 = 0u;
        if (bclause < n_clauses) {
            const unsigned int *bp = masks
                + ((unsigned long long)cls * (unsigned)n_clauses + (unsigned)bclause)
                  * (unsigned)chunks;
            if (word0 >= 0) b0 = __ldg(bp + word0);
            if (word1 >= 0) b1 = __ldg(bp + word1);
        }
        tc_bmma_op(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    tc_finish_panel(
        d0, d1, d2, d3, counts, weights, fired, partial,
        sample0, warp, g, t, p, local, cls, n, n_clauses, n_slots,
        reject_empty, write_fired);
}

}

// Exact NumPy-style argmax: compare signed scores, clip before comparison,
// and keep the first column in caller order on ties. Only labels leave GPU.
extern "C" __global__ void tc_argmax_labels(
    const int *scores, const int *columns, unsigned *labels,
    int rows, int slots, int classes, int clip, double threshold)
{
    for (int row = blockIdx.x * blockDim.x + threadIdx.x;
         row < rows; row += blockDim.x * gridDim.x) {
        unsigned best = 0;
        double maximum = -1.7976931348623157e308;
        for (int column = 0; column < classes; ++column) {
            int slot = columns ? columns[column] : column;
            double value = (double)scores[(size_t)row * slots + slot];
            if (clip) {
                value = value < -threshold ? -threshold : value;
                value = value > threshold ? threshold : value;
                if (threshold != threshold) value = threshold;
            }
            if (column == 0 || value > maximum) {
                maximum = value;
                best = (unsigned)column;
            }
        }
        labels[row] = best;
    }
}

/* One warp owns a clause and checks 32 patches at a time. The ballot preserves
   patch order for reservoir selection; one atomic adds each eight-clause panel. */
extern "C" __global__ void tc_conv_match(
    const unsigned *X, const unsigned *masks, const int *counts,
    const int *weights, unsigned char *fired, int *patch_index, int *sums,
    int n, int clauses, int slots, int chunks, int patches,
    int reject_empty, int write_fired, unsigned seed,
    int class0, int class1, int image_base)
{
    int cls = class0 < 0 ? (int)blockIdx.y : (blockIdx.y == 0 ? class0 : class1);
    int image = image_base + (int)blockIdx.z;
    if (image >= n || cls < 0 || cls >= slots) return;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int clause = (int)blockIdx.x * 8 + warp;
    unsigned long long bank = (unsigned long long)cls * clauses;
    int count = clause < clauses ? __ldg(counts + bank + clause) : -1;
    int eligible = count >= 0 && (!reject_empty || count > 0);
    int hit = 0, chosen = 0, seen = 0;
    unsigned rng = tc_hash(seed ^ (unsigned)(bank + clause + 1) * 0x9e3779b9u
                           ^ (unsigned)(image + 1) * 0xc2b2ae35u);
    if (rng == 0u) rng = 1u;
    if (eligible) {
        const unsigned *mask = masks + (bank + clause) * chunks;
        const unsigned *x_image = X + (unsigned long long)image * patches * chunks;
        for (unsigned base = 0; base < (unsigned)patches; base += 32u) {
            unsigned patch = base + (unsigned)lane;
            int match = patch < (unsigned)patches;
            if (count > 0 && match) {
                const unsigned *x_patch = x_image + (unsigned long long)patch * chunks;
                for (int word = 0; word < chunks; ++word) {
                    unsigned included = __ldg(mask + word);
                    if (included && (included & ~__ldg(x_patch + word))) {
                        match = 0;
                        break;
                    }
                }
            }
            unsigned matching = __ballot_sync(0xffffffffu, match);
            if (!write_fired) {
                if (matching) { hit = 1; break; }
            } else if (lane == 0) {
                while (matching) {
                    int bit = __ffs(matching) - 1;
                    matching &= matching - 1u;
                    ++seen;
                    if (tc_xorshift(rng) % (unsigned)seen == 0u)
                        chosen = (int)(base + (unsigned)bit);
                }
            }
        }
        if (write_fired && lane == 0) hit = seen > 0;
    }
    __shared__ int panel_scores[8];
    if (lane == 0) {
        int score = 0;
        if (clause < clauses) {
            unsigned long long id = (bank + clause) * n + image;
            if (write_fired) {
                fired[id] = (unsigned char)hit;
                patch_index[id] = chosen;
            }
            if (hit) score = __ldg(weights + bank + clause);
        }
        panel_scores[warp] = score;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int score = 0;
        for (int i = 0; i < 8; ++i) score += panel_scores[i];
        atomicAdd(sums + (unsigned long long)image * slots + cls, score);
    }
}

extern "C" __global__ void tc_patchwise(
    const unsigned *X, const unsigned *masks, const int *counts, unsigned *out,
    int chunks, int clauses, int patches)
{
    int job = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= clauses * patches) return;
    int clause = job / patches;
    int patch = job % patches;
    int hit = 1;
    for (int chunk = 0; hit && chunk < chunks; ++chunk) {
        unsigned mask = masks[(unsigned long long)clause * chunks + chunk];
        unsigned x = X[(unsigned long long)patch * chunks + chunk];
        if ((mask & x) != mask) hit = 0;
    }
    out[job] = (unsigned)hit;
}

/* Literal order follows tmu_encode: y thresholds, x thresholds, content,
   then their negations. Image storage is [y, x, channel]. */
template <typename Input>
__device__ __forceinline__ void tc_encode_patches_impl(
    const Input *X, unsigned *out, int rows, int dim_x, int dim_y, int dim_z, int patch_w, int patch_h,
    int append_negated, int class_features)
{
    int nx = dim_x - patch_w + 1;
    int ny = dim_y - patch_h + 1;
    int patches = nx * ny;
    unsigned long long job = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (nx <= 0 || ny <= 0 || job >= (unsigned long long)rows * patches) return;
    int image = (int)(job / patches);
    int patch = (int)(job % patches);
    int x = patch % nx, y = patch / nx;
    int yspan = dim_y - patch_h, xspan = dim_x - patch_w;
    int features = class_features + yspan + xspan + patch_w * patch_h * dim_z;
    int chunks = ((features * (append_negated ? 2 : 1) - 1) / 32) + 1;
    unsigned *dst = out + job * chunks;
    for (int c = 0; c < chunks; ++c) dst[c] = 0u;
    for (int f = 0; f < class_features; ++f) {
        int lit = f + features;
        dst[lit / 32] |= 1u << (lit % 32);
    }
    for (int f = 0; f < yspan + xspan; ++f) {
        int pos = class_features + f;
        int value = f < yspan ? y > f : x > f - yspan;
        if (value || append_negated) {
            int lit = pos + (value ? 0 : features);
            dst[lit / 32] |= 1u << (lit % 32);
        }
    }
    const Input *src = X + (unsigned long long)image * dim_x * dim_y * dim_z;
    int start = class_features + yspan + xspan;
    for (int py = 0; py < patch_h; ++py)
        for (int px = 0; px < patch_w; ++px)
            for (int z = 0; z < dim_z; ++z) {
                int f = start + (py * patch_w + px) * dim_z + z;
                int lit = f + (src[((y + py) * dim_x + x + px) * dim_z + z] == 1u ? 0 : features);
                if (lit < features || append_negated) dst[lit / 32] |= 1u << (lit % 32);
            }
}
extern "C" {
__global__ void tc_encode_patches(const unsigned *X, unsigned *out, int rows, int dim_x, int dim_y, int dim_z, int patch_w, int patch_h,
    int append_negated, int class_features)
{
    tc_encode_patches_impl(X, out, rows, dim_x, dim_y, dim_z, patch_w, patch_h, append_negated, class_features);
}
__global__ void tc_encode_patches_u8(const unsigned char *X, unsigned *out, int rows, int dim_x, int dim_y, int dim_z, int patch_w, int patch_h,
    int append_negated, int class_features)
{
    tc_encode_patches_impl(X, out, rows, dim_x, dim_y, dim_z, patch_w, patch_h, append_negated, class_features);
}

} // extern "C"

extern "C" __global__ void tc_feedback_conv(
    const unsigned long long *ta_ptrs, int *weights, const unsigned *X,
    const unsigned char *fired_all, const int *sums, const int *targets,
    const int *not_targets, const int *clause_active,
    const unsigned *literal_active, int *counts,
    int n, int n_clauses, int n_slots, int chunks, int bits, int T,
    float inv_s, int boost, int max_included, int weighted,
    float type_i_p, float type_ii_p, int do_type_i, int do_type_ii,
    int confidence_driven, unsigned filter, unsigned seed,
    unsigned *masks, int *match_counts, int class0, int class1,
    const int *patch_index, int patches)
{
    tc_feedback_impl(ta_ptrs, weights, X, fired_all, sums, targets, not_targets,
        clause_active, literal_active, counts, n, n_clauses, n_slots, chunks,
        bits, T, inv_s, boost, max_included, weighted, type_i_p, type_ii_p,
        do_type_i, do_type_ii, confidence_driven, filter, seed, masks,
        match_counts, class0, class1, nullptr, nullptr, 0, patch_index, patches);
}
