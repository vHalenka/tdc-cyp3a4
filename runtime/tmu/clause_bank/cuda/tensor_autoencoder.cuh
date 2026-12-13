// Target-conditioned sparse examples for shared-bank Tensor training.
// One CUDA thread owns each output row; CSR and CSC remain resident.
static __device__ __forceinline__ unsigned tc_ae_negative_word(int word, int features)
{
    const long long start = (long long)word * 32;
    const long long first = features;
    const long long end = (long long)features * 2;
    if (start >= end || start + 32 <= first) return 0u;
    const int lower = start < first ? (int)(first - start) : 0;
    const int upper = start + 32 > end ? (int)(end - start) : 32;
    const unsigned lower_mask = 0xffffffffu << lower; // lower is in [0, 31]
    const unsigned upper_mask = upper == 32 ? 0xffffffffu : ((1u << upper) - 1u);
    return lower_mask & upper_mask;
}

extern "C" __global__ void tc_autoencoder_sample(
    const int *row_ptr, const int *row_index,
    const int *col_ptr, const int *col_index,
    const int *labels, const unsigned int *seeds, unsigned int *output,
    int n_samples, int n_rows, int n_features, int target_feature,
    int accumulation, int chunks)
{
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= n_samples) return;
    unsigned int *encoded = output + sample * chunks;
    for (int k = 0; k < chunks; ++k)
        encoded[k] = tc_ae_negative_word(k, n_features);
    int begin = col_ptr[target_feature];
    int end = col_ptr[target_feature + 1];
    int positives = end - begin;
    int desired = labels[sample] != 0;
    int use_any = positives == 0 || positives == n_rows;
    unsigned int random = seeds[sample] | 1u;
    for (int a = 0; a < accumulation; ++a) {
        int row = 0;
        if (desired && !use_any) {
            random ^= random << 13; random ^= random >> 17; random ^= random << 5;
            row = col_index[begin + random % positives];
        } else {
            // Rejection sampling matches the CPU negative-example path.
            do {
                random ^= random << 13; random ^= random >> 17; random ^= random << 5;
                row = random % n_rows;
                if (desired || use_any) break;
                int left = begin, right = end - 1;
                int found = 0;
                while (left <= right) {
                    int middle = (left + right) / 2;
                    int candidate = col_index[middle];
                    if (candidate == row) { found = 1; break; }
                    if (candidate < row) left = middle + 1;
                    else right = middle - 1;
                }
                if (!found) break;
            } while (true);
        }
        for (int k = row_ptr[row]; k < row_ptr[row + 1]; ++k) {
            int feature = row_index[k];
            encoded[feature / 32] |= 1u << (feature % 32);
            int neg = feature + n_features;
            encoded[neg / 32] &= ~(1u << (neg % 32));
        }
    }
}

// Independent per-head XorShift streams are unchanged from tc_autoencoder_sample.
// One CTA cooperates on sparse row encoding while lane zero selects rows.
extern "C" __global__ void tc_autoencoder_sample_parallel_batch(
    const int *row_ptr, const int *row_index,
    const int *col_ptr, const int *col_index,
    const int *target_features, const int *labels,
    const unsigned *seeds, unsigned *output,
    int samples, int rows, int features, int accumulation, int chunks)
{
    int sample = blockIdx.x;
    if (sample >= samples) return;
    __shared__ int selected;
    unsigned *encoded = output + (unsigned long long)sample * chunks;
    for (int word = threadIdx.x; word < chunks; word += blockDim.x)
        encoded[word] = tc_ae_negative_word(word, features);
    __syncthreads();
    int target = target_features[sample];
    int begin = col_ptr[target];
    int end = col_ptr[target + 1];
    int positives = end - begin;
    bool desired = labels[sample] != 0;
    bool use_any = positives == 0 || positives == rows;
    unsigned random = seeds[sample] | 1u;
    for (int a = 0; a < accumulation; ++a) {
        if (threadIdx.x == 0) {
            if (desired && !use_any) {
                random ^= random << 13; random ^= random >> 17; random ^= random << 5;
                selected = col_index[begin + random % positives];
            } else {
                do {
                    random ^= random << 13; random ^= random >> 17; random ^= random << 5;
                    selected = random % rows;
                    if (desired || use_any) break;
                    int left = begin, right = end - 1;
                    int found = 0;
                    while (left <= right) {
                        int middle = (left + right) / 2;
                        int candidate = col_index[middle];
                        if (candidate == selected) { found = 1; break; }
                        if (candidate < selected) left = middle + 1;
                        else right = middle - 1;
                    }
                    if (!found) break;
                } while (true);
            }
        }
        __syncthreads();
        for (int k = row_ptr[selected] + threadIdx.x; k < row_ptr[selected + 1]; k += blockDim.x) {
            int feature = row_index[k];
            atomicOr(encoded + feature / 32, 1u << (feature % 32));
            int negative = feature + features;
            atomicAnd(encoded + negative / 32, ~(1u << (negative % 32)));
        }
        __syncthreads();
    }
}

extern "C" __global__ void tc_autoencoder_cpu_seed(TCGLibCRand *state, unsigned seed, int algorithm)
{
    if (!blockIdx.x && !threadIdx.x) tc_native_rand_seed(state, seed, algorithm);
}

// Native conditioned rows use a separate libc stream. Only row selection is
// serial; the block encodes the selected sparse rows and ORs their features.
extern "C" __global__ void tc_autoencoder_sample_cpu(
    const int *row_ptr, const int *row_index,
    const int *col_ptr, const int *col_index,
    const int *labels, TCGLibCRand *random, unsigned *output,
    int samples, int rows, int features, int target, int accumulation, int chunks)
{
    __shared__ int selected;
    int positives = col_ptr[target + 1] - col_ptr[target];
    bool any_row = positives == 0 || positives == rows;
    for (int sample = 0; sample < samples; ++sample) {
        unsigned *encoded = output + (unsigned long long)sample * chunks;
        for (int word = threadIdx.x; word < chunks; word += blockDim.x)
            encoded[word] = tc_ae_negative_word(word, features);
        __syncthreads();
        for (int a = 0; a < accumulation; ++a) {
            if (!threadIdx.x) {
                if (any_row) selected = tc_native_rand_next(random) % (unsigned)rows;
                else if (labels[sample])
                    selected = col_index[col_ptr[target] + tc_native_rand_next(random) % (unsigned)positives];
                else {
                    bool found;
                    do {
                        selected = tc_native_rand_next(random) % (unsigned)rows;
                        int left = col_ptr[target], right = col_ptr[target + 1] - 1;
                        found = false;
                        while (left <= right) {
                            int middle = (left + right) / 2;
                            int value = col_index[middle];
                            if (value == selected) { found = true; break; }
                            if (value < selected) left = middle + 1;
                            else right = middle - 1;
                        }
                    } while (found);
                }
            }
            __syncthreads();
            for (int i = row_ptr[selected] + threadIdx.x; i < row_ptr[selected + 1]; i += blockDim.x) {
                int feature = row_index[i];
                atomicOr(encoded + feature / 32, 1u << (feature % 32));
                int negative = feature + features;
                atomicAnd(encoded + negative / 32, ~(1u << (negative % 32)));
            }
            __syncthreads();
        }
    }
}

// Draw all heads for one outer update in their training order. The libc stream
// is independent of feedback, so one block can stage these rows before the
// ordered feedback kernel consumes them without changing any random draws.
extern "C" __global__ void tc_autoencoder_sample_cpu_batch(
    const int *row_ptr, const int *row_index,
    const int *col_ptr, const int *col_index,
    const int *target_features, const int *labels,
    TCGLibCRand *random, unsigned *output,
    int samples, int rows, int features, int accumulation, int chunks)
{
    __shared__ int selected;
    for (int sample = 0; sample < samples; ++sample) {
        int target = target_features[sample];
        int positives = col_ptr[target + 1] - col_ptr[target];
        bool any_row = positives == 0 || positives == rows;
        unsigned *encoded = output + (unsigned long long)sample * chunks;
        for (int word = threadIdx.x; word < chunks; word += blockDim.x)
            encoded[word] = tc_ae_negative_word(word, features);
        __syncthreads();
        for (int a = 0; a < accumulation; ++a) {
            if (!threadIdx.x) {
                if (any_row) selected = tc_native_rand_next(random) % (unsigned)rows;
                else if (labels[sample])
                    selected = col_index[col_ptr[target] + tc_native_rand_next(random) % (unsigned)positives];
                else {
                    bool found;
                    do {
                        selected = tc_native_rand_next(random) % (unsigned)rows;
                        int left = col_ptr[target], right = col_ptr[target + 1] - 1;
                        found = false;
                        while (left <= right) {
                            int middle = (left + right) / 2;
                            int value = col_index[middle];
                            if (value == selected) { found = true; break; }
                            if (value < selected) left = middle + 1;
                            else right = middle - 1;
                        }
                    } while (found);
                }
            }
            __syncthreads();
            for (int i = row_ptr[selected] + threadIdx.x; i < row_ptr[selected + 1]; i += blockDim.x) {
                int feature = row_index[i];
                atomicOr(encoded + feature / 32, 1u << (feature % 32));
                int negative = feature + features;
                atomicAnd(encoded + negative / 32, ~(1u << (negative % 32)));
            }
            __syncthreads();
        }
    }
}

// Target-blind training keeps both target polarities satisfied for scoring.
// Feedback already excludes those literals; each row has one writer here.
extern "C" __global__ void tc_autoencoder_hide_targets(
    unsigned *encoded, const int *heads, const unsigned *active,
    int samples, int chunks, int features, int head_count)
{
    int row = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= samples) return;
    int head = heads[row];
    if (head < 0 || head >= head_count) return;
    unsigned feature = active[head];
    unsigned *words = encoded + (unsigned long long)row * (unsigned)chunks;
    words[feature >> 5] |= 1u << (feature & 31u);
    feature += (unsigned)features;
    words[feature >> 5] |= 1u << (feature & 31u);
}

extern "C" __global__ void tc_autoencoder_hide_target_scalar(
    unsigned *encoded, int samples, int chunks, int features, int target)
{
    int row = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= samples) return;
    unsigned *words = encoded + (unsigned long long)row * (unsigned)chunks;
    unsigned feature = (unsigned)target;
    words[feature >> 5] |= 1u << (feature & 31u);
    feature += (unsigned)features;
    words[feature >> 5] |= 1u << (feature & 31u);
}

// Compute the original TMU update_clause draw once per outer example.
extern "C" __global__ void tc_autoencoder_gate(
    const int *weights, const int *clause_active, const float *draws,
    int *gate, int n_classes, int n_clauses, int threshold)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= n_clauses) return;
    long long total = 0;
    for (int cls = 0; cls < n_classes; ++cls) {
        int weight = weights[(unsigned long long)cls * n_clauses + clause];
        total += weight < 0 ? -(long long)weight : (long long)weight;
    }
    float average = (float)total / (float)n_classes;
    if (average > threshold) average = (float)threshold;
    float probability = ((float)threshold - average) / (float)threshold;
    gate[clause] = clause_active[clause] && draws[clause] <= probability;
}

// Expand the common literal-dropout row directly into target-specific masks.
// Every word has one writer, including when both polarities share a word.
extern "C" __global__ void tc_autoencoder_literal_masks(
    const unsigned *base, const unsigned *active, unsigned *output,
    int heads, int chunks, int features, int negation)
{
    const unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (unsigned long long)heads * chunks) return;
    const int head = index / chunks;
    const int word = index % chunks;
    const unsigned target = active[head];
    unsigned value = base[word];
    if (word == target / 32) value &= ~(1u << (target % 32));
    const unsigned negative = target + features;
    if (negation && word == negative / 32) value &= ~(1u << (negative % 32));
    output[index] = value;
}
