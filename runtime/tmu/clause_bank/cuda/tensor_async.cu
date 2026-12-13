/* Copyright (c) 2020 Ole-Christoffer Granmo
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
/* Asynchronous clause-local learning, following PyTsetlinMachineCUDA's
 * cached-vote algorithm (Ole-Christoffer Granmo, MIT, 2020).
 * TMU keeps signed int32 weights and split positive/negative clause teams.
 * Geometry macros are supplied by tensor_async.py. No grid barrier occurs
 * inside an update launch: score deltas are atomic, clause state has one owner.
 */
#include <curand_kernel.h>
#include <limits.h>
#ifdef TMU_ASYNC_GROUP_TILE
#include <cuda/atomic>
#endif
static_assert(sizeof(curandState) <= 64, "Async RNG checkpoint stride is too small");

#ifndef TMU_ASYNC_TA_STRIDE
#define TMU_ASYNC_TA_STRIDE 1
#endif
#if TMU_ASYNC_VOTE_BYTES == 1
using Vote = signed char;
#elif TMU_ASYNC_VOTE_BYTES == 2
using Vote = short;
#else
using Vote = int;
#endif

__device__ size_t vote_offset(int clause, int row, int rows) {
#if TMU_ASYNC_ROW_MAJOR_VOTES
    return (size_t)row * CLASSES * CLAUSES + clause;
#else
    return (size_t)clause * rows + row;
#endif
}

extern "C" __global__ void async_widen_votes(
    const void *previous, Vote *votes, size_t count, int previous_bytes) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = index; i < count; i += stride) {
        votes[i] = previous_bytes == 1 ? static_cast<const signed char *>(previous)[i]
                                      : static_cast<const short *>(previous)[i];
    }
}

__device__ void async_inc(unsigned *ta, int chunk, unsigned active) {
    unsigned carry = active;
    for (int b = 0; b < STATE_BITS && carry; ++b) {
        unsigned next = ta[(chunk * STATE_BITS + b) * TMU_ASYNC_TA_STRIDE] & carry;
        ta[(chunk * STATE_BITS + b) * TMU_ASYNC_TA_STRIDE] ^= carry;
        carry = next;
    }
    if (carry) for (int b = 0; b < STATE_BITS; ++b) ta[(chunk * STATE_BITS + b) * TMU_ASYNC_TA_STRIDE] |= carry;
}
__device__ void async_dec(unsigned *ta, int chunk, unsigned active) {
    unsigned carry = active;
    for (int b = 0; b < STATE_BITS && carry; ++b) {
        unsigned next = ~ta[(chunk * STATE_BITS + b) * TMU_ASYNC_TA_STRIDE] & carry;
        ta[(chunk * STATE_BITS + b) * TMU_ASYNC_TA_STRIDE] ^= carry;
        carry = next;
    }
    if (carry) for (int b = 0; b < STATE_BITS; ++b) ta[(chunk * STATE_BITS + b) * TMU_ASYNC_TA_STRIDE] &= ~carry;
}
__device__ unsigned valid_word(int chunk, const unsigned *literal) {
#if TMU_ASYNC_FULL_LITERALS
    unsigned mask = 0xffffffffu;
#else
    unsigned mask = literal[chunk];
#endif
    if (chunk == CHUNKS - 1 && LITERALS % 32) mask &= 0xffffffffu >> ((32 - LITERALS % 32) % 32);
    return mask;
}
__device__ int clause_index(int i) {
    int c = i % CLAUSES;
#if !REGRESSION
    // Retain upstream's alternating polarity owner order, mapped to TMU teams.
    c = (c & 1) ? CLAUSES / 2 + c / 2 : c / 2;
#endif
    return (i / CLAUSES) * CLAUSES + c;
}
__device__ unsigned *clause_state(const unsigned long long *ptrs, int j) {
#if TMU_ASYNC_TA_STRIDE == 1
    return reinterpret_cast<unsigned *>(ptrs[j / CLAUSES]) + (j % CLAUSES) * CHUNKS * STATE_BITS;
#else
    return reinterpret_cast<unsigned *>(ptrs[j / CLAUSES]) + j % CLAUSES;
#endif
}
__device__ int match_clause(const unsigned *ta, const unsigned *x, const unsigned *literal) {
    for (int k = 0; k < CHUNKS; ++k) {
        unsigned included = ta[(k * STATE_BITS + STATE_BITS - 1) * TMU_ASYNC_TA_STRIDE] & valid_word(k, literal);
        if ((included & x[k]) != included) return 0;
    }
    return 1; // Training treats an empty clause as true, as in TMU/upstream.
}

__device__ inline void publish_vote(Vote *votes, int *score, size_t offset, int vote) {
    int delta = vote - votes[offset];
    if (delta) {
        atomicAdd(score, delta);
        votes[offset] = vote;
    }
}

#ifdef TMU_ASYNC_GROUP_TILE
__device__ unsigned match_tile(const unsigned *ta, const unsigned *x, const unsigned *literal,
                               const int *tile_rows, int count) {
    unsigned matches = (1u << count) - 1;
    for (int word = 0; word < CHUNKS && matches; ++word) {
        unsigned included = ta[(word * STATE_BITS + STATE_BITS - 1) * TMU_ASYNC_TA_STRIDE]
            & valid_word(word, literal);
        if (!included) continue;
        unsigned remaining = matches;
        while (remaining) {
            int item = __ffs(remaining) - 1;
            unsigned bit = 1u << item;
            if ((x[(size_t)tile_rows[item] * CHUNKS + word] & included) != included)
                matches &= ~bit;
            remaining &= ~bit;
        }
    }
    return matches;
}
#endif
extern "C" __global__ void async_seed(curandState *states, unsigned long long seed, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) curand_init(seed, i, 0, states + i);
}
extern "C" __global__ void async_cache_init(
    const unsigned long long *ptrs, const int *weights, const int *active,
    const unsigned *literal, const unsigned *x, Vote *votes, int *scores, int rows) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = index; i < CLASSES * CLAUSES; i += stride) {
        int j = clause_index(i), cls = j / CLAUSES;
        const unsigned *ta = clause_state(ptrs, j);
        for (int e = 0; e < rows; ++e) {
            int vote = active[j] && match_clause(ta, x + (size_t)e * CHUNKS, literal) ? weights[j] : 0;
            votes[vote_offset(j, e, rows)] = vote;
            if (vote) atomicAdd(scores + (size_t)cls * rows + e, vote);
        }
    }
}
// A bijective device-only conversion; canonical TMU state stays authoritative.
extern "C" __global__ void async_to_shadow(const unsigned long long *ptrs, unsigned *shadow) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t words = (size_t)CHUNKS * STATE_BITS;
    for (size_t n = index; n < (size_t)CLASSES * CLAUSES * words; n += stride) {
        int cls = n / (CLAUSES * words);
        int clause = (n / words) % CLAUSES, word = n % words;
        shadow[(cls * words + word) * CLAUSES + clause] = reinterpret_cast<unsigned *>(ptrs[cls])[clause * words + word];
    }
}
extern "C" __global__ void async_from_shadow(const unsigned *shadow, const unsigned long long *ptrs) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t words = (size_t)CHUNKS * STATE_BITS;
    for (size_t n = index; n < (size_t)CLASSES * CLAUSES * words; n += stride) {
        int cls = n / (CLAUSES * words);
        int clause = (n / words) % CLAUSES, word = n % words;
        reinterpret_cast<unsigned *>(ptrs[cls])[clause * words + word] = shadow[(cls * words + word) * CLAUSES + clause];
    }
}
extern "C" __global__ void async_update(
    curandState *states, const unsigned long long *ptrs, int *weights,
    const int *active, const unsigned *literal, const unsigned *x,
    Vote *votes, int *scores, const int *order, const int *labels,
    float *probabilities, int rows, int start, int count, int runtime_T,
    double runtime_inv_s, int runtime_boost, int max_included, int weighted, int max_weight,
    float type_i_p, float type_ii_p, int do_i, int do_ii, int confidence) {
#ifdef TMU_ASYNC_T
    const int T = TMU_ASYNC_T;
    const double inv_s = TMU_ASYNC_INV_S;
    const int boost = TMU_ASYNC_BOOST;
#else
    const int T = runtime_T;
    const double inv_s = runtime_inv_s;
    const int boost = runtime_boost;
#endif
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    curandState rng = states[index];
    // A float draw <= a double threshold is exactly equivalent to comparing
    // against that threshold rounded DOWN to float. Convert once per launch,
    // rather than promoting every literal's float draw to double.
    const float cutoff_s = __double2float_rd(inv_s);
#ifdef TMU_ASYNC_LITERAL_RNG_BOUND
    constexpr unsigned long long bound = TMU_ASYNC_LITERAL_RNG_BOUND;
    // Verify the boundary against the compiled cuRAND mapping. All operands
    // are constant for this specialization; other mappings use cuRAND directly.
    const bool integer_rng = (bound == 0 || _curand_uniform((unsigned)(bound - 1)) <= cutoff_s)
        && (bound == (1ull << 32) || _curand_uniform((unsigned)bound) > cutoff_s);
#endif
#ifdef TMU_ASYNC_GROUP_TILE
    __shared__ int tile_rows[TMU_ASYNC_GROUP_TILE];
    unsigned tile_matches = 0;
#endif
    for (int batch = 0; batch < count; ++batch) {
        int p = start + batch, e = order[p];
        const unsigned *sample = x + (size_t)e * CHUNKS;
#ifdef TMU_ASYNC_GROUP_TILE
        int tile_item = batch % TMU_ASYNC_GROUP_TILE;
        if (tile_item == 0) {
            int tile_count = min(TMU_ASYNC_GROUP_TILE, count - batch);
            // Finish this group's previous feedback before publishing new votes.
            for (int item = threadIdx.x; item < tile_count; item += blockDim.x)
                tile_rows[item] = order[p + item];
            __syncthreads();
            if (index < CLASSES * CLAUSES) {
                int j = clause_index(index), cls = j / CLAUSES;
#if !TMU_ASYNC_ALL_CLAUSES
                if (active[j])
#endif
                {
                    tile_matches = match_tile(clause_state(ptrs, j), x, literal, tile_rows, tile_count);
                    int weight = weights[j];
                    for (int item = 0; item < tile_count; ++item) {
                        int row = tile_rows[item];
                        int vote = (tile_matches & (1u << item)) ? weight : 0;
                        publish_vote(votes, scores + (size_t)cls * rows + row,
                                     vote_offset(j, row, rows), vote);
                    }
                }
            }
            // Padded lanes also wait. Other blocks continue independently.
            __syncthreads();
        }
#endif
        for (int i = index; i < CLASSES * CLAUSES; i += stride) {
            int j = clause_index(i), cls = j / CLAUSES;
#if !TMU_ASYNC_ALL_CLAUSES
            if (!active[j]) continue;
#endif
            unsigned *ta = clause_state(ptrs, j);
#ifdef TMU_ASYNC_GROUP_TILE
            int fired = (tile_matches >> tile_item) & 1;
#else
            int fired = match_clause(ta, sample, literal);
#endif
            // One flat patch: upstream draws curand() even when PATCHES == 1.
            if (fired) (void)curand(&rng);
#ifdef TMU_ASYNC_GROUP_TILE
            cuda::atomic_ref<int, cuda::thread_scope_device> tally(scores[(size_t)cls * rows + e]);
            int sum = tally.load(cuda::memory_order_relaxed);
#else
            int vote = fired ? weights[j] : 0;
            publish_vote(votes, scores + (size_t)cls * rows + e, vote_offset(j, e, rows), vote);
            // Upstream uses a relaxed score load. All writes remain atomic;
            // an aligned 32-bit load observes one potentially stale score.
            int sum = *reinterpret_cast<volatile int *>(scores + (size_t)cls * rows + e);
#endif
#if REGRESSION
            sum = max(0, min(T, sum));
            int y = labels[p];
#else
            sum = max(-T, min(T, sum));
            int y = labels[p] == cls ? T : -T;
#endif
            int target = 1 - 2 * (sum > y);
            bool selected = true;
#if !REGRESSION
            if (target == -1) selected = curand_uniform(&rng) <= 1.0 / max(1, CLASSES - 1);
            // Diagnostics still report all clauses' probabilities. Without
            // diagnostics, rejected negatives need no division or feedback.
#if defined(TMU_ASYNC_DIAGNOSTICS) && !TMU_ASYNC_DIAGNOSTICS
            if (!selected) continue;
#else
            if (!selected && !probabilities) continue;
#endif
#endif
#if REGRESSION
            int sign = 1;
#else
            int sign = j % CLAUSES < CLAUSES / 2 ? 1 : -1;
#endif
#if REGRESSION
            float error = (float)(y - sum) / T;
            double probability = error * error;
#else
            // Upstream compares float cuRAND draws against double thresholds.
            // Rounding 1/s or p to float first changes endpoint decisions.
            double probability = confidence ? 1.0 * (T - abs(sum)) / T : 1.0 * abs(y - sum) / (2 * T);
#endif
#if !defined(TMU_ASYNC_DIAGNOSTICS) || TMU_ASYNC_DIAGNOSTICS
            if (probabilities) atomicAdd(probabilities + (size_t)p * CLASSES + cls, probability / CLAUSES);
#endif
            if (!selected) continue;
            // Preserve the reference's draw order for unit feedback ratios.
            if (curand_uniform(&rng) > probability) continue;
            // TMU weights learn independently of the TA enable/ratio gates.
            if (weighted && fired) {
#if REGRESSION
                if (target > 0 && weights[j] < max_weight) ++weights[j];
                if (target < 0 && weights[j] > 1) --weights[j];
#else
                if (target > 0 && weights[j] != -1 && weights[j] < max_weight) ++weights[j];
                if (target < 0 && weights[j] != 1 && weights[j] > -max_weight) --weights[j];
#endif
            }
            int type_i = target * sign > 0;
            if ((type_i && !do_i) || (!type_i && !do_ii)) continue;
            float ratio = type_i ? type_i_p : type_ii_p;
            if (ratio < 1.0f && curand_uniform(&rng) > ratio) continue;
#if !TMU_ASYNC_FULL_BUDGET
            int included = 0;
            if (type_i && max_included < LITERALS) for (int k = 0; k < CHUNKS; ++k) {
                unsigned mask = 0xffffffffu;
                if (k == CHUNKS - 1 && LITERALS % 32) mask >>= (32 - LITERALS % 32) % 32;
                // The budget counts all actions, including dropped literals.
                included += __popc(ta[(k * STATE_BITS + STATE_BITS - 1) * TMU_ASYNC_TA_STRIDE] & mask);
            }
#endif
            if (type_i) {
                for (int k = 0; k < CHUNKS; ++k) {
                    unsigned feedback = 0;
#if TMU_ASYNC_UNROLL_RNG
#pragma unroll 8
#endif
                    for (int b = 0; b < 32; ++b) {
#ifdef TMU_ASYNC_LITERAL_RNG_BOUND
                        bool selected = integer_rng ? curand(&rng) < bound : curand_uniform(&rng) <= cutoff_s;
#else
                        bool selected = curand_uniform(&rng) <= cutoff_s;
#endif
                        if (selected) feedback |= 1u << b;
                    }
                    unsigned valid = valid_word(k, literal);
#if TMU_ASYNC_FULL_BUDGET
                    if (fired) {
#else
                    if (fired && included <= max_included) {
#endif
                        async_inc(ta, k, sample[k] & valid & (boost ? 0xffffffffu : ~feedback));
                        async_dec(ta, k, ~sample[k] & valid & feedback);
                    } else async_dec(ta, k, valid & feedback);
                }
            } else if (fired) {
                for (int k = 0; k < CHUNKS; ++k) {
                    async_inc(ta, k, ~sample[k] & ~ta[(k * STATE_BITS + STATE_BITS - 1) * TMU_ASYNC_TA_STRIDE] & valid_word(k, literal));
                }
            }
        }
    }
    states[index] = rng;
}
