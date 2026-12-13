// Ordered, single-sample resident classifier primitives. Appended after
// tensor_core.cu and tensor_feedback.cuh for the shared packed-state helpers.
extern "C" {
__global__ void tc_ordered_match(const unsigned *ta, const unsigned *X,
                                 const unsigned *literal, unsigned *fired,
                                 int clauses, int chunks, int bits, int patches,
                                 unsigned filter) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    const unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
    int hit = 0;
    for (int patch = 0; patch < patches && !hit; ++patch) {
        hit = 1;
        for (int k = 0; k < chunks; ++k) {
            unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
            unsigned include = plane[k * bits + bits - 1] & literal[k] & valid;
            if (include & ~X[(unsigned long long)patch * chunks + k]) {
                hit = 0; break;
            }
        }
    }
    fired[clause] = (unsigned)hit;
}

__global__ void tc_ordered_decide(const unsigned *fired, const int *weights,
                                  const int *active, float *probability,
                                  int clauses, int T, int is_target,
                                  int confidence_driven) {
    __shared__ unsigned sums[256];
    unsigned total = 0u;
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x)
        if (active[clause] && fired[clause])
            total += (unsigned)weights[clause] * fired[clause];
    sums[threadIdx.x] = total;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step >>= 1) {
        if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int score = (int)sums[0];
        score = score > T ? T : (score < -T ? -T : score);
        probability[0] = confidence_driven
            ? (float)(T - (score < 0 ? -score : score)) / (float)T
            : (float)(is_target ? T - score : T + score) / (float)(2 * T);
    }
}

__global__ void tc_ordered_weight(const unsigned *fired, int *weights,
                                  const int *active, const float *probability,
                                  int clauses, int is_target, unsigned seed) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses || !active[clause] || !fired[clause]) return;
    unsigned h = tc_hash(seed ^ (unsigned)(clause + 1) * 0x85ebca6bu);
    if (tc_u01(h) > probability[0]) return;
    int w = weights[clause];
    if (is_target) {
        if (w != -1) weights[clause] = w + 1;
    } else if (w != 1) weights[clause] = w - 1;
}

__global__ void tc_ordered_feedback(
    unsigned *ta, unsigned *ind, unsigned *clause_target,
    const unsigned *X, const int *active, const unsigned *literal,
    const unsigned *fired, const float *probability,
    int clauses, int chunks, int bits_ta, int bits_ind, int patches,
    int max_included, int boost, float inv_s, float type_i_p,
    float type_ii_p, float d, int is_target, int do_type_i,
    int do_type_ii, unsigned seed, unsigned filter) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses || !active[clause]) return;
    unsigned *plane = ta + (unsigned long long)clause * chunks * bits_ta;
    unsigned *ind_plane = ind + (unsigned long long)clause * chunks * bits_ind;
    unsigned *target_plane = clause_target + (unsigned long long)clause * chunks;
    int type_i = (clause < clauses / 2) == bool(is_target);
    unsigned rng = tc_hash(seed ^ (unsigned)(clause + 1) * 0x9e3779b9u);
    if (!rng) rng = 1u;
    float p = probability[0];
    float scalar_p = p * (type_i ? type_i_p : type_ii_p);
    if (((type_i && do_type_i) || (!type_i && do_type_ii)) &&
        tc_u01(tc_xorshift(rng)) <= scalar_p) {
        int matched = 0, chosen = -1, included = 0;
        for (int k = 0; k < chunks; ++k)
            included += __popc(plane[k * bits_ta + bits_ta - 1] &
                                (k == chunks - 1 ? filter : 0xffffffffu));
        for (int patch = 0; patch < patches; ++patch) {
            int hit = 1;
            for (int k = 0; k < chunks; ++k) {
                unsigned include = plane[k * bits_ta + bits_ta - 1] & literal[k] &
                    (k == chunks - 1 ? filter : 0xffffffffu);
                if (include & ~X[(unsigned long long)patch * chunks + k]) {
                    hit = 0; break;
                }
            }
            if (hit) {
                ++matched;
                if (tc_xorshift(rng) % (unsigned)matched == 0) chosen = patch;
            }
        }
        if (type_i || matched) for (int k = 0; k < chunks; ++k) {
            unsigned lit = literal[k] & (k == chunks - 1 ? filter : 0xffffffffu);
            unsigned x = chosen < 0 ? 0u : X[(unsigned long long)chosen * chunks + k];
            unsigned *word = plane + k * bits_ta;
            if (!type_i) tc_inc(word, lit & ~x, bits_ta);
            else if (matched && included <= max_included) {
                unsigned random = inv_s >= 1.f ? 0xffffffffu : tc_fb(seed, 0, clause, 0, k, inv_s);
                tc_inc(word, lit & x & (boost ? 0xffffffffu : ~random), bits_ta);
                tc_dec(word, lit & ~x & random, bits_ta);
            } else {
                unsigned random = inv_s >= 1.f ? 0xffffffffu : tc_fb(seed, 0, clause, 0, k, inv_s);
                tc_dec(word, lit & random, bits_ta);
            }
        }
    }
    // Native Type III acts on the currently updated TA state. The two polarity
    // calls touch disjoint clauses, so one block per clause preserves their order.
    rng = tc_hash(seed ^ 0xa24baed5u ^ (unsigned)(clause + 1) * 0x85ebca6bu);
    if (!rng) rng = 1u;
    int matched = 0, matching_patch = -1, near_count = 0, offending = -1;
    for (int patch = 0; patch < patches; ++patch) {
        int misses = 0, miss_literal = -1;
        for (int k = 0; k < chunks; ++k) {
            unsigned false_bits = plane[k * bits_ta + bits_ta - 1] & literal[k] &
                (k == chunks - 1 ? filter : 0xffffffffu) &
                ~X[(unsigned long long)patch * chunks + k];
            misses += __popc(false_bits);
            if (false_bits && miss_literal < 0) miss_literal = k * 32 + __ffs(false_bits) - 1;
            if (misses > 1) break;
        }
        rng = tc_xorshift(rng);
        if (misses == 0) {
            ++matched;
            if (rng % (unsigned)matched == 0) matching_patch = patch;
        } else if (misses == 1) {
            ++near_count;
            if (rng % (unsigned)near_count == 0) offending = miss_literal;
        }
    }
    if (matched) {
        if (type_i) {
            rng = tc_xorshift(rng);
            if (tc_u01(rng) <= 1.f - 1.f / d)
                for (int k = 0; k < chunks; ++k)
                    tc_inc(ind_plane + k * bits_ind,
                           literal[k] & (k == chunks - 1 ? filter : 0xffffffffu) & target_plane[k] &
                           X[(unsigned long long)matching_patch * chunks + k], bits_ind);
        }
        for (int k = 0; k < chunks; ++k) {
            unsigned x = X[(unsigned long long)matching_patch * chunks + k];
            tc_dec(ind_plane + k * bits_ind,
                   literal[k] & (k == chunks - 1 ? filter : 0xffffffffu) & ~target_plane[k] & x,
                   bits_ind);
            target_plane[k] = type_i ? ~target_plane[k] : 0xffffffffu;
        }
    } else if (near_count && offending >= 0) {
        int k = offending / 32;
        unsigned mask = 1u << (offending % 32);
        if (!(target_plane[k] & mask)) target_plane[k] |= mask;
        else if (type_i) target_plane[k] &= ~mask;
    }
    rng = tc_xorshift(rng);
    if (tc_u01(rng) <= p)
        for (int k = 0; k < chunks; ++k)
            tc_dec(plane + k * bits_ta,
                   literal[k] & (k == chunks - 1 ? filter : 0xffffffffu) &
                   ~ind_plane[k * bits_ind + bits_ind - 1], bits_ta);
}
}
