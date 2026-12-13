// Type III feedback for the Tensor clause bank. Appended after tensor_core.cu.
// One block owns one clause; thread zero processes its patches and bitplanes.
extern "C" __global__ void tc_type_iii_feedback(
    unsigned *ta, unsigned *ind, unsigned *clause_target,
    const unsigned *X, const int *clause_active, const unsigned *literal_active,
    int clauses, int chunks, int bits_ta, int bits_ind, int patches,
    float update_p, float d, unsigned filter, unsigned seed, int target)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses || !clause_active[clause]) return;
    unsigned rng = tc_hash(seed ^ (unsigned)(clause + 1) * 0x9e3779b9u);
    if (!rng) rng = 1u;
    unsigned *ta_clause = ta + (unsigned long long)clause * chunks * bits_ta;
    unsigned *ind_clause = ind + (unsigned long long)clause * chunks * bits_ind;
    unsigned *target_clause = clause_target + (unsigned long long)clause * chunks;

    // Reservoir sample a matching patch and, if none match, a patch with
    // exactly one false active include literal. The native helper samples
    // from all such patches, so both choices are made after scanning.
    int matched = 0, matching_patch = -1, near_count = 0, offending = -1;
    for (int patch = 0; patch < patches; ++patch) {
        int misses = 0, miss_literal = -1;
        for (int k = 0; k < chunks; ++k) {
            unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
            unsigned include = ta_clause[k * bits_ta + bits_ta - 1];
            unsigned false_bits = include & literal_active[k] & valid &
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
        if (target) {
            rng = tc_xorshift(rng);
            float gate = 1.f - 1.f / d;
            if (tc_u01(rng) <= gate) {
                for (int k = 0; k < chunks; ++k) {
                    unsigned active = literal_active[k] & target_clause[k] &
                        X[(unsigned long long)matching_patch * chunks + k];
                    if (k == chunks - 1) active &= filter;
                    tc_inc(ind_clause + k * bits_ind, active, bits_ind);
                }
            }
        }
        for (int k = 0; k < chunks; ++k) {
            unsigned active = literal_active[k] & ~target_clause[k] &
                X[(unsigned long long)matching_patch * chunks + k];
            if (k == chunks - 1) active &= filter;
            tc_dec(ind_clause + k * bits_ind, active, bits_ind);
            // Native code sets all target bits for a false target and inverts
            // every bit for a true target, including masked literal positions.
            target_clause[k] = target ? ~target_clause[k] : 0xffffffffu;
        }
    } else if (near_count && offending >= 0) {
        int k = offending / 32, bit = offending % 32;
        unsigned mask = 1u << bit;
        if (!(target_clause[k] & mask)) target_clause[k] |= mask;
        else if (target) target_clause[k] &= ~mask;
    }

    rng = tc_xorshift(rng);
    if (tc_u01(rng) > update_p) return;
    for (int k = 0; k < chunks; ++k) {
        unsigned active = literal_active[k] &
            ~ind_clause[k * bits_ind + bits_ind - 1];
        if (k == chunks - 1) active &= filter;
        tc_dec(ta_clause + k * bits_ta, active, bits_ta);
    }
}

__device__ __forceinline__ void tc_scalar_feedback_clause(
    unsigned *plane, const unsigned *X, const unsigned *literal_active,
    int clause, int chunks, int bits,
    int patches, int max_included, int boost, float update_p, float inv_s,
    unsigned filter, unsigned seed, int mode)
{
    unsigned rng = tc_hash(seed ^ (unsigned)(clause + 1) * 0x85ebca6bu);
    if (tc_u01(tc_xorshift(rng)) > update_p) return;
    int match_count = 0, chosen = -1, included = 0;
    for (int k = 0; k < chunks; ++k) {
        unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
        included += __popc(plane[k * bits + bits - 1] & valid);
    }
    for (int patch = 0; patch < patches; ++patch) {
        bool matches = true;
        for (int k = 0; k < chunks; ++k) {
            unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
            unsigned false_bits = plane[k * bits + bits - 1] & literal_active[k] & valid &
                ~X[(unsigned long long)patch * chunks + k];
            if (false_bits) { matches = false; break; }
        }
        if (matches) {
            ++match_count;
            if (tc_xorshift(rng) % (unsigned)match_count == 0) chosen = patch;
        }
    }
    bool type_i = mode == 1;
    if (!type_i && !match_count) return;
    bool reinforce = type_i && match_count && included <= max_included;
    for (int k = 0; k < chunks; ++k) {
        unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
        unsigned lit = literal_active[k] & valid;
        unsigned x = chosen < 0 ? 0u : X[(unsigned long long)chosen * chunks + k];
        unsigned *word = plane + k * bits;
        if (!type_i) {
            tc_inc(word, lit & ~x, bits);
        } else if (reinforce) {
            unsigned random = inv_s >= 1.f ? 0xffffffffu :
                tc_fb(seed, 0, clause, 0, k, inv_s);
            tc_inc(word, lit & x & (boost ? 0xffffffffu : ~random), bits);
            tc_dec(word, lit & ~x & random, bits);
        } else {
            unsigned random = inv_s >= 1.f ? 0xffffffffu :
                tc_fb(seed, 0, clause, 0, k, inv_s);
            tc_dec(word, lit & random, bits);
        }
    }
}

extern "C" __global__ void tc_scalar_feedback(
    unsigned *ta, const unsigned *X, const int *clause_active,
    const unsigned *literal_active, int clauses, int chunks, int bits,
    int patches, int max_included, int boost, float update_p, float inv_s,
    unsigned filter, unsigned seed, int mode)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses || !clause_active[clause]) return;
    unsigned *plane = ta + (size_t)clause * chunks * bits;
    tc_scalar_feedback_clause(plane, X, literal_active, clause,
        chunks, bits, patches, max_included, boost, update_p, inv_s, filter, seed, mode);
}

// Each lane owns its clause, so previous-row feedback can precede next-row
// matching in the same kernel without an inter-clause synchronization.
extern "C" __global__ void tc_ordered_private_loss_step(
    unsigned *const *banks, const unsigned *previous, const unsigned *next,
    const unsigned *literals, const int *feedback, unsigned char *firing,
    int clauses, int chunks, int bits, int patches, int max_included, int boost,
    float inv_s, unsigned filter)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    unsigned *plane = banks[blockIdx.y] + (size_t)clause * chunks * bits;
    if (previous) {
        const int *row = feedback + (size_t)blockIdx.y * (clauses + 2);
        const int decision = row[clause + 2];
        if (decision) {
            unsigned seed = row[decision < 0];
            tc_scalar_feedback_clause(plane, previous, literals, clause,
                chunks, bits, patches, max_included, boost, 1.f, inv_s, filter,
                seed, decision > 0 ? 1 : 2);
        }
    }
    if (!next) return;
    bool fired = false;
    for (int patch = 0; patch < patches && !fired; ++patch) {
        bool matches = true;
        for (int k = 0; k < chunks; ++k) {
            unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
            if (plane[k * bits + bits - 1] & literals[k] & valid &
                    ~next[(size_t)patch * chunks + k]) {
                matches = false;
                break;
            }
        }
        fired = matches;
    }
    firing[(size_t)blockIdx.y * clauses + clause] = fired;
}
