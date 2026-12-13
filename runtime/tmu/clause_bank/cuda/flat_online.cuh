/* Exact single-row training matcher. A warp owns one clause, so packed words
   are read coalesced without padding an online example into a 16-row MMA tile.
   The final panel publishes the class sum; feedback is the next graph node. */
__global__ void tc_flat_online_match(
    const unsigned int *X,
    const unsigned int *masks,
    const int *counts,
    const int *weights,
    unsigned char *fired,
    int *sums,
    int *partial,
    unsigned int *finished,
    const int *steps,
    const int *step_base,
    int step_offset,
    int n_clauses,
    int chunks,
    int launch_slots)
{
    const int *step = steps + (step_base[0] + step_offset) * 8;
    int rank = (int)blockIdx.y;
    if (rank >= step[5]) return;
    int cls = step[3] < 0 ? rank : (rank == 0 ? step[3] : step[4]);
    const unsigned int *row = X + (unsigned long long)(unsigned)step[2] * (unsigned)chunks;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int panel = (int)blockIdx.x;
    int clause = panel * warps + warp;
    int panels = ((int)n_clauses + warps - 1) / warps;
    bool valid = clause < n_clauses;
    unsigned missing = 0;
    if (valid) {
        const unsigned int *mask = masks
            + ((unsigned long long)cls * (unsigned)n_clauses + (unsigned)clause) * (unsigned)chunks;
        for (int word = lane; word < chunks; word += 32) {
            missing |= mask[word] & ~row[word];
        }
    }
    int hit = __all_sync(0xffffffffu, missing == 0);
    int score = 0;
    if (lane == 0 && valid) {
        int id = cls * n_clauses + clause;
        hit &= counts[id] >= 0;
        fired[id] = (unsigned char)hit;
        score = hit ? weights[id] : 0;
    }
    __shared__ int warp_scores[32];
    __shared__ int last;
    if (lane == 0) warp_scores[warp] = score;
    __syncthreads();
    if (warp == 0) {
        int sum = lane < warps ? warp_scores[lane] : 0;
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (lane == 0) {
            // The standard last-block reduction protocol: publish partials
            // before incrementing the completion counter. Volatile loads in
            // the last block observe every earlier panel's device writes.
            volatile int *published = partial;
            published[panel * launch_slots + rank] = sum;
            __threadfence();
            last = atomicInc(finished + rank, (unsigned)panels - 1u) == (unsigned)panels - 1u;
        }
    }
    __syncthreads();
    if (last && warp == 0) {
        volatile const int *published = partial;
        int sum = 0;
        for (int p = lane; p < panels; p += 32) sum += published[p * launch_slots + rank];
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (lane == 0) sums[cls] = sum;
    }
}
