/* Compact explicit TA inspection, shared with the TensorCore module. */
extern "C" {
__global__ void inspect_words(const unsigned int *bank, unsigned int *output,
                              long long start, int stride, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x)
        output[i] = bank[start + (long long)i * stride];
}

__global__ void inspect_count(const unsigned int *bank, unsigned int *output,
                              long long start, int stride, int count,
                              int chunks, unsigned int tail_filter) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned int total = 0;
    for (int i = 0; i < count; ++i) {
        unsigned int word = bank[start + (long long)i * stride];
        if (i == chunks - 1) word &= tail_filter;
        total += __popc(word);
    }
    output[0] = total;
}

__global__ void inspect_frequency(const unsigned int *bank,
                                  const unsigned int *active,
                                  unsigned int *output, int clauses,
                                  int chunks, int bits, int literals) {
    for (int literal = blockIdx.x * blockDim.x + threadIdx.x; literal < literals;
         literal += blockDim.x * gridDim.x) {
        unsigned int count = 0;
        unsigned int mask = 1u << (literal % 32);
        for (int clause = 0; clause < clauses; ++clause) {
            long long offset = ((long long)clause * chunks + literal / 32) * bits + bits - 1;
            count += active[clause] != 0 && (bank[offset] & mask) != 0;
        }
        output[literal] = count;
    }
}
}
