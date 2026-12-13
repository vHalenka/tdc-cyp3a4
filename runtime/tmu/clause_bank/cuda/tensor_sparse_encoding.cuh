// Sparse flat rows in canonical positive-then-negated literal order.
// Coordinates must be unique. Optional values apply the dense == 1 rule.
__device__ __forceinline__ void tc_encode_csr_impl(
    const int *row_ptr, const int *indices, const unsigned *values, unsigned *output,
    int rows, int features, int chunks)
{
    int row = (int)blockIdx.x;
    if (row >= rows) return;
    unsigned *packed = output + (unsigned long long)row * (unsigned)chunks;

    // Every absent or non-one feature has its negated literal set.
    for (int word = (int)threadIdx.x; word < chunks; word += (int)blockDim.x) {
        unsigned long long first = (unsigned long long)(unsigned)word * 32u;
        int low = (int)((unsigned long long)(unsigned)features > first
                            ? (unsigned long long)(unsigned)features - first : 0u);
        int high = (int)((unsigned long long)(unsigned)features * 2u > first
                             ? (unsigned long long)(unsigned)features * 2u - first : 0u);
        if (low > 32) low = 32;
        if (high > 32) high = 32;
        unsigned lower = low == 32 ? 0u : 0xffffffffu << low;
        unsigned upper = high == 32 ? 0xffffffffu : (1u << high) - 1u;
        packed[word] = lower & upper;
    }
    __syncthreads();

    for (int k = row_ptr[row] + (int)threadIdx.x; k < row_ptr[row + 1];
         k += (int)blockDim.x) {
        if (values && values[k] != 1u) continue;
        int feature = indices[k];
        unsigned positive_bit = 1u << (feature & 31);
        atomicOr(packed + feature / 32, positive_bit);
        int negated = feature + features;
        atomicAnd(packed + negated / 32, ~(1u << (negated & 31)));
    }
}

// Compatibility entry point for host-canonicalized arbitrary numeric inputs.
extern "C" __global__ void tc_encode_csr_rows(
    const int *row_ptr, const int *indices, unsigned *output,
    int rows, int features, int chunks)
{
    tc_encode_csr_impl(row_ptr, indices, (const unsigned *)0, output, rows, features, chunks);
}

// Canonical uint32 CSR can be packed directly without CPU value filtering.
extern "C" __global__ void tc_encode_csr_values(
    const int *row_ptr, const int *indices, const unsigned *values, unsigned *output,
    int rows, int features, int chunks)
{
    tc_encode_csr_impl(row_ptr, indices, values, output, rows, features, chunks);
}
