/* Shared-bank fuzzy coalesced head. Append after tensor_fuzzy_feedback.cuh.
 * Default routing precedes weight/state mutation: masks, counts, strengths, scores
 * and weight signs describe one frozen batch. Events replay row then class.
 * Action low bits reuse FP_*, bit 4 means target, bit 5 means negative.
 * Zero weights use the nonnegative polarity. Random streams use the existing
 * flat FPTM hash for (seed,class,clause,row), including its Ib stream salt.
 * Optional live-weight routing keeps only matching/counts frozen between rows.
 * rows <= 32; classes and clauses need not be even. Each word has one writer.
 */

__device__ __forceinline__ unsigned cfptm_random(unsigned seed, int cls, int clause, int row) {
    return tc_hash(seed ^ (unsigned)(cls + 1) * 0x9e3779b9u ^
                   (unsigned)(clause + 3) * 0x85ebca6bu ^
                   (unsigned)(row + 1) * 0xc2b2ae35u);
}

// Four independent, coalesced packed-word matchers per 128-thread block.
extern "C" __global__ void cfptm_match(
        const unsigned *masks, const int *counts, const unsigned *X, int *strengths,
        int rows, int clauses, int chunks, int lf) {
    int pair = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (pair >= rows * clauses) return;
    int lane = threadIdx.x & 31, row = pair / clauses, clause = pair % clauses;
    int initial = tc_fuzzy_vote_start(counts[clause], lf);
    const unsigned *mask = masks + (size_t)clause * chunks;
    const unsigned *x = X + (size_t)row * chunks;
    int failures = 0;
    if (counts[clause]) {
        for (int start = 0; start < chunks && failures < initial; start += 32) {
            int k = start + lane;
            failures += tc_fp_warp_misses(k < chunks ? __popc(mask[k] & ~x[k]) : 0);
        }
    }
    if (!lane) strengths[pair] = tc_fp_vote(counts[clause], failures, lf);
}

// BMMA's single-slot matcher emits [partition,row,clause] matched popcounts.
// The same length-capped fuzzy formula handles empty and short clauses.
extern "C" __global__ void cfptm_reduce_bmma_strengths(
        const int *partial, const int *counts, int *strengths,
        int rows, int clauses, int partitions, int lf) {
    size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)rows * clauses;
    if (item >= stride) return;
    int matches = 0;
    for (int partition = 0; partition < partitions; ++partition)
        matches += partial[(size_t)partition * stride + item];
    strengths[item] = tc_fuzzy_panel_vote(counts[item % clauses], matches, lf);
}

// One block per (row,class). Widen each product before reducing.
extern "C" __global__ void cfptm_class_sums(
        const int *strengths, const int *weights, const int *active, long long *sums,
        int rows, int clauses, int classes) {
    int row = blockIdx.x, cls = blockIdx.y;
    if (row >= rows || cls >= classes) return;
    long long value = 0;
    for (int j = threadIdx.x; j < clauses; j += blockDim.x)
        if (!active || active[j])
            value += (long long)strengths[(size_t)row * clauses + j] * weights[(size_t)cls * clauses + j];
    for (int step = 16; step; step >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, step);
    __shared__ long long partial[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!lane) partial[warp] = value;
    __syncthreads();
    if (!warp) {
        value = lane < (blockDim.x >> 5) ? partial[lane] : 0;
        for (int step = 16; step; step >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, step);
        if (!lane) sums[(size_t)row * classes + cls] = value;
    }
}

__device__ __forceinline__ float cfptm_focused_weight(long long score, int T) {
    int clipped = score < -((long long)T) ? -T : (score > T ? T : (int)score);
    // Widen before adding: 2*T may exceed int32 and a tiny positive weight
    // near -T must survive cancellation before conversion to FP32.
    return (float)((long long)T + clipped);
}

// One thread per row preserves the scalar FP32 class summation order. The
// host's uniform draw remains a valid fallback when every negative has p=0.
extern "C" __global__ void cfptm_select_focused_negative(
        const long long *sums, const int *targets, int *negatives,
        int rows, int classes, int T, unsigned seed) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || classes < 2) return;
    const long long *scores = sums + (size_t)row * classes;
    int target = targets[row];
    float total = 0.f;
    for (int cls = 0; cls < classes; ++cls)
        if (cls != target) total += cfptm_focused_weight(scores[cls], T);
    if (!(total > 0.f)) return;
    unsigned hash = tc_hash(seed ^ 0xF0C05EEDu ^ (unsigned)(row + 1) * 0x9e3779b9u);
    float mark = tc_u01(hash) * total, cumulative = 0.f;
    int last = negatives[row];
    for (int cls = 0; cls < classes; ++cls) {
        if (cls == target) continue;
        float weight = cfptm_focused_weight(scores[cls], T);
        if (weight > 0.f) last = cls;
        cumulative += weight;
        if (cumulative > mark) {
            negatives[row] = cls;
            return;
        }
    }
    negatives[row] = last;
}

// counts/lf are retained in the API to make the frozen snapshot explicit;
// firing is already fully determined by the shared strength matrix.
extern "C" __global__ void cfptm_route(
        const int *strengths, const long long *sums, const int *weights,
        const int *targets, const int *negatives, const int *active,
        unsigned char *actions, const int *counts, int rows, int clauses,
        int classes, int lf, int T, float type_i_p, float type_ii_p,
        int do_i, int do_ii, unsigned seed) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y, cls = blockIdx.z;
    if (clause >= clauses || row >= rows || cls >= classes) return;
    size_t event = (size_t)clause * rows * classes + row * classes + cls;
    actions[event] = FP_SKIP;
    if (active && !active[clause]) return;
    int role = tc_fp_feedback_role(cls, targets[row], negatives[row]);
    if (!role) return;
    bool is_i = (weights[(size_t)cls * clauses + clause] >= 0) == (role == 1);
    if ((is_i && !do_i) || (!is_i && !do_ii)) return;
    long long score = sums[(size_t)row * classes + cls];
    int clipped = score < -((long long)T) ? -T : (score > T ? T : (int)score);
    float probability = (role == 1 ? (float)T - clipped : (float)T + clipped) / (2.f * T);
    probability *= is_i ? type_i_p : type_ii_p;
    unsigned hash = cfptm_random(seed, cls, clause, row);
    if (probability < 1.f && tc_u01(hash) >= probability) return;
    int action = strengths[(size_t)row * clauses + clause] > 0
        ? (is_i ? FP_TYPE_I : FP_TYPE_II) : (is_i ? FP_TYPE_IB : FP_SKIP);
    if (action) actions[event] = (unsigned char)(action | (role == 1 ? 16 : 32));
}

// Separate ownership per class/clause; preserve every intermediate saturation.
extern "C" __global__ void cfptm_update_weights(
        int *weights, const unsigned char *actions, int rows, int clauses,
        int classes, int weight_limit) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x, cls = blockIdx.y;
    if (clause >= clauses || cls >= classes) return;
    int weight = weights[(size_t)cls * clauses + clause];
    const unsigned char *events = actions + (size_t)clause * rows * classes;
    for (int row = 0; row < rows; ++row) {
        unsigned action = events[row * classes + cls];
        unsigned kind = action & 3u;
        if (kind != FP_TYPE_I && kind != FP_TYPE_II) continue;
        if ((action & 16u) && weight < weight_limit) ++weight;
        if ((action & 32u) && weight > -weight_limit) --weight;
    }
    weights[(size_t)cls * clauses + clause] = weight;
}

/* Optional row-sequential class weights. Matching/counts remain frozen, while
 * each class block owns its complete weight row. No class reads another's
 * weights, so only block barriers are needed between score/update phases.
 * Actions retain the frozen path's row/class layout and random streams.
 */
extern "C" __global__ void cfptm_route_live(
        const int *strengths, long long *sums, int *weights,
        const int *targets, const int *negatives, const int *active,
        unsigned char *actions, int rows, int clauses, int classes, int T,
        int weight_limit, float type_i_p, float type_ii_p, unsigned seed) {
    int cls = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (cls >= classes) return;
    __shared__ long long partial[32];
    __shared__ long long score;
    int *weight_row = weights + (size_t)cls * clauses;
    for (int row = 0; row < rows; ++row) {
        long long value = 0;
        for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x)
            if (!active || active[clause])
                value += (long long)strengths[(size_t)row * clauses + clause] * weight_row[clause];
        for (int step = 16; step; step >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, step);
        if (!lane) partial[warp] = value;
        __syncthreads();
        if (!warp) {
            value = lane < (blockDim.x >> 5) ? partial[lane] : 0;
            for (int step = 16; step; step >>= 1)
                value += __shfl_down_sync(0xffffffffu, value, step);
            if (!lane) {
                score = value;
                sums[(size_t)row * classes + cls] = value;
            }
        }
        __syncthreads();
        int role = tc_fp_feedback_role(cls, targets[row], negatives[row]);
        int clipped = score < -((long long)T) ? -T : (score > T ? T : (int)score);
        float probability = (role == 1 ? (float)T - clipped : (float)T + clipped) / (2.f * T);
        for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
            size_t event = (size_t)clause * rows * classes + row * classes + cls;
            actions[event] = FP_SKIP;
            if (!role || (active && !active[clause])) continue;
            int weight = weight_row[clause];
            bool is_i = (weight >= 0) == (role == 1);
            float p = probability * (is_i ? type_i_p : type_ii_p);
            if (p < 1.f && tc_u01(cfptm_random(seed, cls, clause, row)) >= p) continue;
            int action = strengths[(size_t)row * clauses + clause] > 0
                ? (is_i ? FP_TYPE_I : FP_TYPE_II) : (is_i ? FP_TYPE_IB : FP_SKIP);
            if (!action) continue;
            actions[event] = (unsigned char)(action | (role == 1 ? 16 : 32));
            if (action == FP_TYPE_I || action == FP_TYPE_II) {
                if (role == 1 && weight < weight_limit) ++weight;
                if (role == 2 && weight > -weight_limit) --weight;
                weight_row[clause] = weight;
            }
        }
        __syncthreads();
    }
}

// Compact sampled events keep their original class order and hash identity.
__device__ __forceinline__ int cfptm_sampled_class(
        const int *targets, const int *negatives, int row, int slot) {
    int target = targets[row], negative = negatives[row];
    return slot ? max(target, negative) : min(target, negative);
}

extern "C" __global__ void cfptm_route_sampled(
        const int *strengths, const long long *sums, const int *weights,
        const int *targets, const int *negatives, const int *active,
        unsigned char *actions, int rows, int clauses, int classes,
        int T, float type_i_p, float type_ii_p, unsigned seed) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y, slot = blockIdx.z;
    if (clause >= clauses || row >= rows || slot >= 2) return;
    size_t event = (size_t)clause * rows * 2 + row * 2 + slot;
    actions[event] = FP_SKIP;
    if (active && !active[clause]) return;
    int cls = cfptm_sampled_class(targets, negatives, row, slot);
    int role = cls == targets[row] ? 1 : 2;
    bool is_i = (weights[(size_t)cls * clauses + clause] >= 0) == (role == 1);
    long long score = sums[(size_t)row * classes + cls];
    int clipped = score < -((long long)T) ? -T : (score > T ? T : (int)score);
    float probability = (role == 1 ? (float)T - clipped : (float)T + clipped) / (2.f * T);
    probability *= is_i ? type_i_p : type_ii_p;
    if (probability < 1.f && tc_u01(cfptm_random(seed, cls, clause, row)) >= probability) return;
    int action = strengths[(size_t)row * clauses + clause] > 0
        ? (is_i ? FP_TYPE_I : FP_TYPE_II) : (is_i ? FP_TYPE_IB : FP_SKIP);
    if (action) actions[event] = (unsigned char)(action | (role == 1 ? 16 : 32));
}

extern "C" __global__ void cfptm_update_weights_sampled(
        int *weights, const unsigned char *actions, const int *targets,
        const int *negatives, int rows, int clauses, int classes, int weight_limit) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x, cls = blockIdx.y;
    if (clause >= clauses || cls >= classes) return;
    int weight = weights[(size_t)cls * clauses + clause];
    const unsigned char *events = actions + (size_t)clause * rows * 2;
    for (int row = 0; row < rows; ++row) {
        if (cls != targets[row] && cls != negatives[row]) continue;
        int slot = cls == min(targets[row], negatives[row]) ? 0 : 1;
        unsigned action = events[row * 2 + slot], kind = action & 3u;
        if (kind != FP_TYPE_I && kind != FP_TYPE_II) continue;
        if ((action & 16u) && weight < weight_limit) ++weight;
        if ((action & 32u) && weight > -weight_limit) --weight;
    }
    weights[(size_t)cls * clauses + clause] = weight;
}

/* Sparse Ib indexing. heads[clause,word] starts at zero. Each reserved node
 * stores (event*32+bit, next), with one-based global node offsets. The linked
 * list is ordered by its reserved offset, hence by row, class and draw. This
 * preserves duplicates and order without perword draw-list scans or an
 * O(clauses*chunks*rows*classes) event table. Nodes need 8*2*draws*events bytes;
 * heads need 4*clauses*chunks bytes. No TA copies or classwise TA replicas.
 * Publication fences ensure that concurrent insertion sees initialized nodes.
 */
__device__ __forceinline__ void cfptm_insert(
        unsigned *head, uint2 *nodes, unsigned node, unsigned event_bit) {
    unsigned *link = head;
    unsigned next = atomicAdd(link, 0u);
    for (;;) {
        while (next && next < node) {
            link = &nodes[next - 1].y;
            next = atomicAdd(link, 0u);
        }
        nodes[node - 1] = make_uint2(event_bit, next);
        __threadfence();
        unsigned observed = atomicCAS(link, next, node);
        if (observed == next) return;
        next = observed;
    }
}

extern "C" __global__ void cfptm_index_ib(
        const unsigned char *actions, unsigned *heads, uint2 *nodes,
        int rows, int clauses, int classes, int features, int chunks, int draws,
        unsigned seed) {
    int clause = blockIdx.x;
    int item = blockIdx.y * blockDim.x + threadIdx.x;
    int row = item / classes, cls = item % classes;
    if (clause >= clauses || row >= rows || draws <= 0) return;
    size_t event = (size_t)clause * rows * classes + row * classes + cls;
    if ((actions[event] & 3u) != FP_TYPE_IB) return;
    // A thread owns one complete RNG stream; adjacent threads own adjacent
    // events. Only sparse word-list insertion requires atomics.
    unsigned random = tc_hash(cfptm_random(seed, cls, clause, row) ^ 0xF1A5EED5u);
    if (!random) random = 1u;
    for (int draw = 0; draw < draws; ++draw) {
        for (int polarity = 0; polarity < 2; ++polarity) {
            unsigned address = polarity * features + tc_xorshift(random) % (unsigned)features;
            unsigned node = (unsigned)(event * (2 * draws) + 2 * draw + polarity + 1);
            unsigned event_bit = (row * classes + cls) * 32u + (address & 31u);
            cfptm_insert(heads + (size_t)clause * chunks + (address >> 5), nodes, node, event_bit);
        }
    }
}

extern "C" __global__ void cfptm_index_ib_sampled(
        const unsigned char *actions, unsigned *heads, uint2 *nodes,
        const int *targets, const int *negatives, int rows, int clauses,
        int features, int chunks, int draws, unsigned seed) {
    int clause = blockIdx.x;
    int item = blockIdx.y * blockDim.x + threadIdx.x;
    int row = item / 2, slot = item % 2;
    if (clause >= clauses || row >= rows || draws <= 0) return;
    size_t event = (size_t)clause * rows * 2 + row * 2 + slot;
    if ((actions[event] & 3u) != FP_TYPE_IB) return;
    int cls = cfptm_sampled_class(targets, negatives, row, slot);
    unsigned random = tc_hash(cfptm_random(seed, cls, clause, row) ^ 0xF1A5EED5u);
    if (!random) random = 1u;
    for (int draw = 0; draw < draws; ++draw) {
        for (int polarity = 0; polarity < 2; ++polarity) {
            unsigned address = polarity * features + tc_xorshift(random) % (unsigned)features;
            unsigned node = (unsigned)(event * (2 * draws) + 2 * draw + polarity + 1);
            unsigned event_bit = (row * 2 + slot) * 32u + (address & 31u);
            cfptm_insert(heads + (size_t)clause * chunks + (address >> 5), nodes, node, event_bit);
        }
    }
}

extern "C" __global__ void cfptm_apply8(
        unsigned *ta, const unsigned *X, const int *counts, const int *active,
        const unsigned *literal_active, const unsigned char *actions,
        const unsigned *heads, const uint2 *nodes, int rows, int clauses,
        int classes, int chunks, int limit, int draws, unsigned filter,
        unsigned *masks, int *next_counts) {
    int clause = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses || (active && !active[clause])) return;
    const unsigned char *events = actions + (size_t)clause * rows * classes;
    int lane = threadIdx.x & 31, event_count = rows * classes;
    unsigned valid = k < chunks ? literal_active[k] & (k == chunks - 1 ? filter : 0xffffffffu) : 0u;
    unsigned node = valid && draws ? heads[(size_t)clause * chunks + k] : 0u;
    uint4 *base = reinterpret_cast<uint4 *>(ta) + 2 * ((size_t)clause * chunks + k);
    uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
    bool loaded = false, changed = false, reinforce = counts[clause] <= limit;
    unsigned previous = 0;
    for (int tile = 0; tile < (event_count + 31) / 32; ++tile) {
        int event = tile * 32 + lane;
        unsigned action = event < event_count ? events[event] & 3u : FP_SKIP;
        // The perwarp ballot uses constant space even for large class counts.
        unsigned pending = __ballot_sync(0xffffffffu, action == FP_TYPE_I || action == FP_TYPE_II);
        if (!valid) continue;
        if (!loaded && (pending || node)) {
            lo = base[0];
            hi = base[1];
            previous = hi.w & valid;
            loaded = true;
        }
        // Merge the sorted sparse sequence with dense events. Ib and firing
        // feedback are mutually exclusive for the same event.
        while (pending || (node && (int)(nodes[node - 1].x >> 5) < (tile + 1) * 32)) {
            int dense_event = pending ? tile * 32 + __ffs(pending) - 1 : event_count;
            int random_event = node ? (int)(nodes[node - 1].x >> 5) : event_count;
            unsigned inc = 0, dec = 0;
            if (dense_event <= random_event) {
                pending &= pending - 1;
                unsigned word = X[(size_t)(dense_event / classes) * chunks + k];
                unsigned excluded_miss = valid & ~word & ~hi.w;
                if ((events[dense_event] & 3u) == FP_TYPE_I) {
                    inc = reinforce ? valid & word : 0u;
                    dec = excluded_miss;
                } else inc = excluded_miss;
            } else {
                // Coalesce independent decrements and replay duplicate hits.
                while (node && (int)(nodes[node - 1].x >> 5) == random_event) {
                    uint2 item = nodes[node - 1];
                    unsigned bit = valid & (1u << (item.x & 31u));
                    if (dec & bit) tc_dec8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, bit);
                    dec |= bit;
                    node = item.y;
                }
            }
            if (inc) tc_inc8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, inc);
            if (dec) tc_dec8(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, dec);
            changed |= (inc | dec) != 0;
        }
    }
    int delta = 0;
    if (changed) {
        base[0] = lo;
        base[1] = hi;
        unsigned current = hi.w & valid;
        if (current != previous) {
            masks[(size_t)clause * chunks + k] = current;
            delta = __popc(current) - __popc(previous);
        }
    }
    for (int offset = 16; offset; offset >>= 1)
        delta += __shfl_down_sync(0xffffffffu, delta, offset);
    if (!lane && delta) atomicAdd(next_counts + clause, delta);
}
