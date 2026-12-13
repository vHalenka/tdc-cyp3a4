/* Packed-bit matching on ordinary CUDA integer lanes. The ABI and partial
   layout match tc_imma/tc_conv_match so resident extraction, feedback, and
   reductions can be shared without changing the learning schedule. */
extern "C" {

__device__ __forceinline__ unsigned native_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16; return x;
}

__device__ __forceinline__ unsigned native_xorshift(unsigned &x) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x;
}

__global__ void native_match_flat(
    const unsigned *X, const unsigned *masks, const int *counts,
    const int *weights, unsigned char *fired, int *partial,
    int n, int clauses, int slots, int chunks, int reject_empty,
    int write_fired, int panel_base)
{
    // Two lanes own one row; each lane checks four clauses. The block's row
    // tile agrees with TensorCoreRuntime.match_launch (blockDim.x / 2).
    int row = (int)blockIdx.x * (blockDim.x / 2) + (int)threadIdx.x / 2;
    int cls = (int)blockIdx.y;
    int lane = (int)threadIdx.x & 1;
    int panel = panel_base + (int)blockIdx.z;
    int score = 0;
    unsigned long long bank = (unsigned long long)cls * clauses;
    if (row < n) {
        const unsigned *x_row = X + (unsigned long long)row * chunks;
        for (int col = lane * 4; col < lane * 4 + 4; ++col) {
            int clause = panel * 8 + col;
            if (clause >= clauses) continue;
            int count = __ldg(counts + bank + clause);
            int hit = count >= 0 && (!reject_empty || count > 0);
            const unsigned *mask_row = masks + (bank + clause) * chunks;
            for (int chunk = 0; hit && chunk < chunks; ++chunk) {
                unsigned mask = __ldg(mask_row + chunk);
                unsigned x = __ldg(x_row + chunk);
                if (mask & ~x) hit = 0;
            }
            if (write_fired)
                fired[(bank + clause) * n + row] = (unsigned char)hit;
            if (hit) score += __ldg(weights + bank + clause);
        }
    }
    score += __shfl_xor_sync(0xffffffffu, score, 1);
    if (lane == 0 && row < n) {
        unsigned long long span = (unsigned long long)n * slots;
        partial[(unsigned long long)blockIdx.z * span +
                (unsigned long long)row * slots + cls] = score;
    }
}

__global__ void native_match_conv(
    const unsigned *X, const unsigned *masks, const int *counts,
    const int *weights, unsigned char *fired, int *patch_index, int *sums,
    int n, int clauses, int slots, int chunks, int patches,
    int reject_empty, int write_fired, unsigned seed,
    int class0, int class1, int image_base)
{
    int cls = class0 < 0 ? (int)blockIdx.y : (blockIdx.y == 0 ? class0 : class1);
    int image = image_base + (int)blockIdx.z;
    if (image >= n || cls < 0 || cls >= slots) return;
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    int clause = (int)blockIdx.x * 8 + warp;
    unsigned long long bank = (unsigned long long)cls * clauses;
    int count = clause < clauses ? __ldg(counts + bank + clause) : -1;
    int eligible = count >= 0 && (!reject_empty || count > 0);
    int hit = 0, chosen = 0, seen = 0;
    unsigned rng = native_hash(seed ^ (unsigned)(bank + clause + 1) * 0x9e3779b9u
                               ^ (unsigned)(image + 1) * 0xc2b2ae35u);
    if (!rng) rng = 1u;
    if (eligible) {
        const unsigned *mask_row = masks + (bank + clause) * chunks;
        const unsigned *x_image = X + (unsigned long long)image * patches * chunks;
        for (unsigned base = 0; base < (unsigned)patches; base += 32u) {
            unsigned patch = base + (unsigned)lane;
            int match = patch < (unsigned)patches;
            if (count > 0 && match) {
                const unsigned *x_patch = x_image + (unsigned long long)patch * chunks;
                for (int chunk = 0; chunk < chunks; ++chunk) {
                    unsigned mask = __ldg(mask_row + chunk);
                    unsigned x = __ldg(x_patch + chunk);
                    if (mask & ~x) { match = 0; break; }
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
                    if (native_xorshift(rng) % (unsigned)seen == 0u)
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
}
