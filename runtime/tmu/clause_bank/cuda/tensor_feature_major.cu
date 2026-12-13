// Score flat, strict clauses with a shared snapshot across the sample tile.
template<int Shift, unsigned Mask>
__device__ __forceinline__ unsigned transpose_step(unsigned value, int lane)
{
    unsigned other = __shfl_xor_sync(0xffffffffu, value, Shift);
    return lane & Shift ? (value & ~Mask) | ((other & ~Mask) >> Shift)
                        : (value & Mask) | ((other & Mask) << Shift);
}

extern "C" __global__ void tc_feature_pack(const unsigned *rows, unsigned *features,
                                            int n, int chunks, int tiles)
{
    // Load contiguous chunk groups, then give each warp all rows of a chunk.
    __shared__ unsigned input[32][17];
    int tile = blockIdx.x % tiles, first_chunk = (blockIdx.x / tiles) * 16;
    int col = threadIdx.x % 16;
    for (int row = threadIdx.x / 16; row < 32; row += blockDim.x / 16) {
        int sample = tile * 32 + row, chunk = first_chunk + col;
        input[row][col] = sample < n && chunk < chunks ? rows[(size_t)sample * chunks + chunk] : 0u;
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    for (int i = threadIdx.x / 32; i < 16 && first_chunk + i < chunks; i += blockDim.x / 32) {
        unsigned value = input[lane][i];
        value = transpose_step<1, 0x55555555u>(value, lane);
        value = transpose_step<2, 0x33333333u>(value, lane);
        value = transpose_step<4, 0x0f0f0f0fu>(value, lane);
        value = transpose_step<8, 0x00ff00ffu>(value, lane);
        value = transpose_step<16, 0x0000ffffu>(value, lane);
        features[((size_t)(first_chunk + i) * 32 + lane) * tiles + tile] = value;
    }
}

extern "C" __global__ void tc_feature_match(const unsigned *features,
    const unsigned *masks, const int *counts, unsigned *hits, int n, int chunks,
    int tiles, int tile_blocks, int reject_empty)
{
    constexpr int list_capacity = 64;
    __shared__ int literals[list_capacity];
    __shared__ unsigned length;
    int clause = blockIdx.x / tile_blocks;
    int tile = (blockIdx.x % tile_blocks) * blockDim.x + threadIdx.x;
    int count = counts[clause];
    if (count < 0 || (reject_empty && count == 0)) {
        if (tile < tiles) hits[(size_t)clause * tiles + tile] = 0u;
        return;
    }
    const unsigned *mask = masks + (size_t)clause * chunks;
    if (count > 0 && count <= list_capacity) {
        if (threadIdx.x == 0) length = 0;
        __syncthreads();
        for (int chunk = threadIdx.x; chunk < chunks; chunk += blockDim.x) {
            unsigned included = mask[chunk];
            if (included) {
                unsigned index = atomicAdd(&length, __popc(included));
                while (included) {
                    literals[index++] = chunk * 32 + __ffs(included) - 1;
                    included &= included - 1u;
                }
            }
        }
        __syncthreads();
    }
    if (tile >= tiles) return;
    int remaining = n - tile * 32;
    unsigned result = remaining >= 32 ? 0xffffffffu : (1u << remaining) - 1u;
    if (count <= list_capacity) {
        for (int i = 0; i < count && result; ++i)
            result &= features[(size_t)literals[i] * tiles + tile];
    } else {
        for (int chunk = 0; chunk < chunks && result; ++chunk) {
            unsigned included = mask[chunk];
            while (included && result) {
                int literal = chunk * 32 + __ffs(included) - 1;
                result &= features[(size_t)literal * tiles + tile];
                included &= included - 1u;
            }
        }
    }
    hits[(size_t)clause * tiles + tile] = result;
}

extern "C" __global__ void tc_feature_scores(const unsigned *hits, const int *weights,
    unsigned char *fired, int *scores, int n, int clauses, int slots, int tiles, int write_fired)
{
    size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= (size_t)n * slots) return;
    int cls = item / n, row = item % n;
    size_t first = (size_t)cls * clauses;
    unsigned score = 0;
    for (int c = 0; c < clauses; ++c) {
        size_t id = first + c;
        unsigned hit = (hits[id * tiles + row / 32] >> (row & 31)) & 1u;
        if (write_fired) fired[id * n + row] = (unsigned char)hit;
        if (hit) score += (unsigned)weights[id];
    }
    scores[(size_t)row * slots + cls] = (int)score;
}
