// Device score and feedback gates for ordered sparse/set classifier schedules.
extern "C" {
__device__ unsigned list_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; return x ^ (x >> 16);
}

__global__ void tc_list_gate(const int *active, const float *probability,
                             int *out, int clauses, int polarity,
                             float scale, unsigned seed) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    int positive = clause < clauses / 2;
    int selected = polarity == 1 ? positive : !positive;
    unsigned h = list_hash(seed ^ (unsigned)(clause + 1) * 0x85ebca6bu);
    float draw = (h >> 8) * (1.f / 16777216.f);
    float p = probability[0] * scale;
    out[clause] = active[clause] && selected && (p >= 1.f || draw <= p);
}

__global__ void tc_list_score(const unsigned *fired, const int *weights,
                              int *scores, int slot, int clauses) {
    // Match NumPy/int32 class sums modulo 2^32, including set match counts.
    unsigned score = 0u;
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x)
        score += fired[clause] * (unsigned)weights[clause];
    for (int offset = 16; offset; offset >>= 1)
        score += __shfl_down_sync(0xffffffffu, score, offset);
    if ((threadIdx.x & 31) == 0) atomicAdd((unsigned *)(scores + slot), score);
}

__global__ void tc_list_store_probability(float *history, const float *current,
                                          int index) {
    if (threadIdx.x == 0 && blockIdx.x == 0) history[index] = current[0];
}

__global__ void tc_list_argmax(const int *scores, unsigned *labels,
                               int rows, int slots, int clip, int T) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int best = 0;
    int value = scores[row * slots];
    if (clip) value = value > T ? T : (value < -T ? -T : value);
    for (int slot = 1; slot < slots; ++slot) {
        int candidate = scores[row * slots + slot];
        if (clip) candidate = candidate > T ? T : (candidate < -T ? -T : candidate);
        if (candidate > value) { value = candidate; best = slot; }
    }
    labels[row] = (unsigned)best;
}

// CPU WeightBank uses one process-wide PCG stream in increasing clause order.
// One lane plans random acceptances, then all lanes apply independent weights.
__global__ void tc_list_weight_pcg(const unsigned *fired, int *weights,
                                   const int *active, const float *probability,
                                   int clauses, int is_target,
                                   unsigned long long *pcg_state, int *accept) {
    if (blockIdx.x) return;
    if (threadIdx.x == 0) {
        TCPCG32 rng{*pcg_state};
        for (int clause = 0; clause < clauses; ++clause) {
            int w = weights[clause];
            bool eligible = active[clause] && fired[clause] &&
                (is_target ? w != -1 : w != 1);
            accept[clause] = eligible &&
                (tc_pcg32_uniform(&rng) <= probability[0]);
        }
        *pcg_state = rng.state;
    }
    __syncthreads();
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x)
        if (accept[clause]) weights[clause] += is_target ? 1 : -1;
}
}
