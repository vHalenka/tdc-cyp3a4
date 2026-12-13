// Compact target-masked prediction for flat Tensor banks.
extern "C" __global__ void tc_ae_hidden_index(
    const unsigned *masks, const int *counts, int *literal_ids,
    int *only_feature, int clauses, int chunks, int features)
{
    int clause = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (clause >= clauses) return;
    int lane = threadIdx.x & 31;
    int count = counts[clause];
    int base = 0;
    for (int group = 0; group < chunks && base < 32; group += 32) {
        int word = group + lane;
        unsigned bits = word < chunks
            ? __ldg(masks + (unsigned long long)clause * (unsigned)chunks + word) : 0u;
        int population = __popc(bits);
        int prefix = population;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            int previous = __shfl_up_sync(0xffffffffu, prefix, offset);
            if (lane >= offset) prefix += previous;
        }
        int position = base + prefix - population;
        while (bits && position < 32) {
            int bit = __ffs(bits) - 1;
            literal_ids[(unsigned long long)clause * 32u + position] = word * 32 + bit;
            bits &= bits - 1;
            ++position;
        }
        base += __shfl_sync(0xffffffffu, prefix, 31);
    }
    __syncwarp();
    if (lane == 0) {
        int feature = -1;
        if (count == 1 || count == 2) {
            int first = literal_ids[(unsigned long long)clause * 32u] % features;
            if (count == 1 ||
                literal_ids[(unsigned long long)clause * 32u + 1] % features == first)
                feature = first;
        }
        only_feature[clause] = feature;
    }
}

extern "C" __global__ void tc_ae_hidden_mismatch(
    const unsigned *X, const unsigned *masks, const int *counts,
    const int *literal_ids, int *mismatch,
    int rows, int clauses, int chunks, int features)
{
    unsigned long long item = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= (unsigned long long)rows * (unsigned)clauses) return;
    int row = (int)(item / (unsigned)clauses);
    int clause = (int)(item % (unsigned)clauses);
    int count = counts[clause];
    if (count <= 0) {
        mismatch[item] = -2;
        return;
    }
    const unsigned *x = X + (unsigned long long)row * (unsigned)chunks;
    int missing = -1;
    if (count <= 32) {
        const int *ids = literal_ids + (unsigned long long)clause * 32u;
        for (int i = 0; i < count; ++i) {
            int literal = ids[i];
            if (!((x[literal >> 5] >> (literal & 31)) & 1u)) {
                if (missing != -1) {
                    missing = -2;
                    break;
                }
                missing = literal % features;
            }
        }
    } else {
        const unsigned *mask = masks + (unsigned long long)clause * (unsigned)chunks;
        for (int word = 0; word < chunks; ++word) {
            unsigned absent = mask[word] & ~x[word];
            if (!absent) continue;
            if (missing != -1 || __popc(absent) > 1) {
                missing = -2;
                break;
            }
            missing = (word * 32 + __ffs(absent) - 1) % features;
        }
    }
    mismatch[item] = missing;
}

extern "C" __global__ void tc_ae_hidden_score(
    const int *mismatch, const int *only_feature, const int *weights,
    const unsigned *head_features, unsigned *scores,
    int rows, int clauses, int heads)
{
    unsigned long long item =
        ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (item >= (unsigned long long)rows * (unsigned)heads) return;
    int lane = threadIdx.x & 31;
    int row = (int)(item / (unsigned)heads);
    int head = (int)(item % (unsigned)heads);
    int feature = (int)head_features[head];
    unsigned total = 0u;
    for (int clause = lane; clause < clauses; clause += 32) {
        int missing = __ldg(mismatch + (unsigned long long)row * (unsigned)clauses + clause);
        int only = __ldg(only_feature + clause);
        if ((missing == -1 || missing == feature) && only != feature) {
            int weight = __ldg(weights + (unsigned long long)head * (unsigned)clauses + clause);
            total += (unsigned)weight;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    if (lane == 0) scores[item] = (int)total >= 0;
}
