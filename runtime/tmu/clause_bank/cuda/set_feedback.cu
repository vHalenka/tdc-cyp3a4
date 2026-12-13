// Concept-set intersection clauses. One CUDA lane owns one clause's lists.
__device__ unsigned set_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; return x ^ (x >> 16);
}
__device__ float set_draw(unsigned *state) {
    *state = set_hash(*state + 0x9e3779b9u);
    return (*state >> 8) * (1.f / 16777216.f);
}
__device__ bool set_member(const unsigned *concepts, int words, int concept, int element) {
    return (concepts[(unsigned long long)concept * words + (element >> 5)] &
            (1u << (element & 31))) != 0;
}
// Separate kernel instantiations keep mask lookups out of the unmasked loops.
template<bool Masked>
__device__ bool set_active(const unsigned *literal_active, int concept) {
    return !Masked || (literal_active[concept >> 5] & (1u << (concept & 31)));
}
template<bool Masked = false>
__device__ bool set_overlap_element(const unsigned *concepts, int words,
                                    const unsigned *inc, int il, int element,
                                    const unsigned *literal_active = nullptr) {
    for (int k = 0; k < il; ++k) {
        int concept = inc[k * 2];
        if (set_active<Masked>(literal_active, concept) &&
            !set_member(concepts, words, concept, element)) return false;
    }
    return true;
}
__device__ void set_move(unsigned *dst, unsigned *dl, unsigned *src, unsigned *sl, int k) {
    int out = (*dl)++;
    dst[2 * out] = src[2 * k]; dst[2 * out + 1] = src[2 * k + 1];
    int end = --(*sl);
    src[2 * k] = src[2 * end]; src[2 * k + 1] = src[2 * end + 1];
}

template<bool Masked>
__device__ void set_match(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    const unsigned *included, const unsigned *included_length,
    unsigned *output, int clauses, int n_concepts, int reject_empty, int match_count,
    const unsigned *literal_active) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    const unsigned *inc = included + (unsigned long long)clause * n_concepts * 2;
    int il = included_length[clause];
    if (reject_empty && !il) { output[clause] = 0; return; }
    int matches = 0;
    for (int i = 0; i < count; ++i)
        matches += set_overlap_element<Masked>(concepts, words, inc, il, indices[i],
                                              literal_active);
    output[clause] = match_count ? matches : (matches > 0);
}

extern "C" __global__ void tc_set_match(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    const unsigned *included, const unsigned *included_length,
    unsigned *output, int clauses, int n_concepts, int reject_empty, int match_count) {
    set_match<false>(indices, count, concepts, words, included, included_length,
                     output, clauses, n_concepts, reject_empty, match_count, nullptr);
}

extern "C" __global__ void tc_set_match_masked(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    const unsigned *included, const unsigned *included_length,
    unsigned *output, int clauses, int n_concepts, int reject_empty, int match_count,
    const unsigned *literal_active) {
    set_match<true>(indices, count, concepts, words, included, included_length,
                    output, clauses, n_concepts, reject_empty, match_count, literal_active);
}

template<bool Masked>
__device__ void set_feedback(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, float update_p, float inv_s, unsigned seed, int mode,
    const unsigned *literal_active) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses || !clause_active[clause]) return;
    unsigned rng = set_hash(seed ^ (unsigned)(clause + 1) * 0x85ebca6bu);
    if (set_draw(&rng) > update_p) return;
    unsigned *inc = included + (unsigned long long)clause * n_concepts * 2;
    unsigned *exc = excluded + (unsigned long long)clause * n_concepts * 2;
    unsigned *il = included_length + clause, *el = excluded_length + clause;
    int matches = 0;
    for (int i = 0; i < count; ++i)
        matches += set_overlap_element<Masked>(concepts, words, inc, *il, indices[i],
                                              literal_active);
    bool fire = matches > 0;
    if (mode == 2) {
        if (!fire) return;
        for (int k = (int)*el - 1; k >= 0; --k) {
            int concept = exc[k * 2];
            if (!set_active<Masked>(literal_active, concept)) continue;
            bool differs = false;
            for (int i = 0; i < count; ++i) {
                int element = indices[i];
                if (set_overlap_element<Masked>(concepts, words, inc, *il, element,
                                                literal_active) &&
                    !set_member(concepts, words, concept, element)) { differs = true; break; }
            }
            if (differs) {
                exc[k * 2 + 1]++;
            }
        }
        // Preserve the intersection from before Type II feedback while
        // deciding which excluded concepts advance. Move them afterward.
        for (int k = (int)*el - 1; k >= 0; --k)
            if (exc[k * 2 + 1] >= (unsigned)(states / 2))
                set_move(inc, il, exc, el, k);
        return;
    }
    if (fire && *il <= (unsigned)max_included) {
        for (int k = 0; k < (int)*il; ++k)
            if (set_active<Masked>(literal_active, inc[k * 2]) &&
                inc[k * 2 + 1] < (unsigned)states - 1 &&
                (boost || set_draw(&rng) > inv_s)) inc[k * 2 + 1]++;
        for (int k = 0; k < (int)*el; ++k) {
            int concept = exc[k * 2];
            if (!set_active<Masked>(literal_active, concept)) continue;
            bool overlaps = false;
            for (int i = 0; i < count; ++i) {
                int element = indices[i];
                if (set_overlap_element<Masked>(concepts, words, inc, *il, element,
                                                literal_active) &&
                    set_member(concepts, words, concept, element)) { overlaps = true; break; }
            }
            if (overlaps) {
                if (boost || set_draw(&rng) > inv_s) exc[k * 2 + 1]++;
            } else if (exc[k * 2 + 1] > 1 && set_draw(&rng) <= inv_s) {
                exc[k * 2 + 1]--;
            }
        }
    } else {
        for (int k = 0; k < (int)*il; ++k)
            if (set_active<Masked>(literal_active, inc[k * 2]) &&
                set_draw(&rng) <= inv_s) inc[k * 2 + 1]--;
        for (int k = 0; k < (int)*el; ++k)
            if (set_active<Masked>(literal_active, exc[k * 2]) &&
                exc[k * 2 + 1] > 1 && set_draw(&rng) <= inv_s) exc[k * 2 + 1]--;
    }
    for (int k = (int)*il - 1; k >= 0; --k)
        if (inc[k * 2 + 1] < (unsigned)(states / 2))
            set_move(exc, el, inc, il, k);
    for (int k = (int)*el - 1; k >= 0; --k)
        if (exc[k * 2 + 1] >= (unsigned)(states / 2))
            set_move(inc, il, exc, el, k);
}

extern "C" __global__ void tc_set_feedback(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, float update_p, float inv_s, unsigned seed, int mode) {
    set_feedback<false>(indices, count, concepts, words, included, included_length,
        excluded, excluded_length, clause_active, clauses, n_concepts, states,
        max_included, boost, update_p, inv_s, seed, mode, nullptr);
}

extern "C" __global__ void tc_set_feedback_masked(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, float update_p, float inv_s, unsigned seed, int mode,
    const unsigned *literal_active) {
    set_feedback<true>(indices, count, concepts, words, included, included_length,
        excluded, excluded_length, clause_active, clauses, n_concepts, states,
        max_included, boost, update_p, inv_s, seed, mode, literal_active);
}

// NumPy RandomState is a single ordered stream for each CPU clause bank.
// Keep only its random control path serial; the ordinary hash-based kernel
// above remains available for explicitly selected parallel feedback.
__device__ void set_feedback_mt_ordered(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, double update_p, double inv_s,
    unsigned *mt_keys, int *mt_position, int mode, int polarity) {
    TCMT19937 rng{mt_keys, mt_position};
    for (int clause = 0; clause < clauses; ++clause) {
        if (!clause_active[clause] ||
            (polarity && ((clause < clauses / 2) != (polarity == 1)))) continue;
        if (tc_mt19937_uniform(&rng) > update_p) continue;
        unsigned *inc = included + (unsigned long long)clause * n_concepts * 2;
        unsigned *exc = excluded + (unsigned long long)clause * n_concepts * 2;
        unsigned *il = included_length + clause, *el = excluded_length + clause;
        int matches = 0;
        for (int i = 0; i < count; ++i)
            matches += set_overlap_element(concepts, words, inc, *il, indices[i]);
        bool fire = matches > 0;
        if (mode == 2) {
            if (!fire) continue;
            for (int k = (int)*el - 1; k >= 0; --k) {
                int concept = exc[k * 2];
                bool differs = false;
                for (int i = 0; i < count; ++i) {
                    int element = indices[i];
                    if (set_overlap_element(concepts, words, inc, *il, element) &&
                        !set_member(concepts, words, concept, element)) {
                        differs = true; break;
                    }
                }
                if (differs) exc[k * 2 + 1]++;
            }
            for (int k = (int)*el - 1; k >= 0; --k)
                if (exc[k * 2 + 1] >= (unsigned)(states / 2))
                    set_move(inc, il, exc, el, k);
            continue;
        }
        if (fire && *il <= (unsigned)max_included) {
            for (int k = 0; k < (int)*il; ++k)
                if (inc[k * 2 + 1] < (unsigned)states - 1 &&
                    (boost || tc_mt19937_uniform(&rng) > inv_s))
                    inc[k * 2 + 1]++;
            for (int k = 0; k < (int)*el; ++k) {
                int concept = exc[k * 2];
                bool overlaps = false;
                for (int i = 0; i < count; ++i) {
                    int element = indices[i];
                    if (set_overlap_element(concepts, words, inc, *il, element) &&
                        set_member(concepts, words, concept, element)) {
                        overlaps = true; break;
                    }
                }
                if (overlaps) {
                    if (boost || tc_mt19937_uniform(&rng) > inv_s)
                        exc[k * 2 + 1]++;
                } else if (exc[k * 2 + 1] > 1 && tc_mt19937_uniform(&rng) <= inv_s) {
                    exc[k * 2 + 1]--;
                }
            }
        } else {
            for (int k = 0; k < (int)*il; ++k)
                if (tc_mt19937_uniform(&rng) <= inv_s) inc[k * 2 + 1]--;
            for (int k = 0; k < (int)*el; ++k)
                if (exc[k * 2 + 1] > 1 && tc_mt19937_uniform(&rng) <= inv_s)
                    exc[k * 2 + 1]--;
        }
        for (int k = (int)*il - 1; k >= 0; --k)
            if (inc[k * 2 + 1] < (unsigned)(states / 2))
                set_move(exc, el, inc, il, k);
        for (int k = (int)*el - 1; k >= 0; --k)
            if (exc[k * 2 + 1] >= (unsigned)(states / 2))
                set_move(inc, il, exc, el, k);
    }
}

extern "C" __global__ void tc_set_feedback_mt(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, double update_p, double inv_s,
    unsigned *mt_keys, int *mt_position, int mode) {
    if (blockIdx.x || threadIdx.x) return;
    set_feedback_mt_ordered(indices, count, concepts, words, included,
        included_length, excluded, excluded_length, clause_active, clauses,
        n_concepts, states, max_included, boost, update_p, inv_s,
        mt_keys, mt_position, mode, 0);
}

extern "C" __global__ void tc_set_feedback_mt_resident(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, const float *probability, double scale,
    double inv_s, unsigned *mt_keys, int *mt_position, int mode, int polarity) {
    if (blockIdx.x || threadIdx.x) return;
    set_feedback_mt_ordered(indices, count, concepts, words, included,
        included_length, excluded, excluded_length, clause_active, clauses,
        n_concepts, states, max_included, boost, (double)probability[0] * scale,
        inv_s, mt_keys, mt_position, mode, polarity);
}

// Cooperative version: clause lanes describe intersections, lane zero makes
// all MT decisions in NumPy's order, then clause lanes apply independent edits.
template<bool Masked>
__device__ void set_feedback_mt_cooperative(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, double update_p, double inv_s,
    unsigned *mt_keys, int *mt_position, int mode, int polarity,
    int *fires, int *member_flags, int *accepted,
    int *included_delta, int *excluded_delta, const unsigned *literal_active) {
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        if (!clause_active[clause] ||
            (polarity && ((clause < clauses / 2) != (polarity == 1)))) {
            fires[clause] = 0;
            continue;
        }
        const unsigned *inc = included + (unsigned long long)clause * n_concepts * 2;
        const unsigned *exc = excluded + (unsigned long long)clause * n_concepts * 2;
        int il = included_length[clause], el = excluded_length[clause];
        int *flags = member_flags + (unsigned long long)clause * n_concepts;
        for (int k = 0; k < el; ++k) flags[k] = 0;
        int matched = 0;
        for (int i = 0; i < count; ++i) {
            int element = indices[i];
            if (!set_overlap_element<Masked>(concepts, words, inc, il, element,
                                             literal_active)) continue;
            ++matched;
            for (int k = 0; k < el; ++k)
                if (set_active<Masked>(literal_active, exc[k * 2]))
                    flags[k] |= set_member(concepts, words, exc[k * 2], element) ? 1 : 2;
        }
        fires[clause] = matched > 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        TCMT19937 rng{mt_keys, mt_position};
        for (int clause = 0; clause < clauses; ++clause) {
            accepted[clause] = 0;
            if (!clause_active[clause] ||
                (polarity && ((clause < clauses / 2) != (polarity == 1)))) continue;
            if (tc_mt19937_uniform(&rng) > update_p) continue;
            if (mode == 2 && !fires[clause]) continue;
            accepted[clause] = 1;
            unsigned *inc = included + (unsigned long long)clause * n_concepts * 2;
            unsigned *exc = excluded + (unsigned long long)clause * n_concepts * 2;
            int il = included_length[clause], el = excluded_length[clause];
            int *flags = member_flags + (unsigned long long)clause * n_concepts;
            int *di = included_delta + (unsigned long long)clause * n_concepts;
            int *de = excluded_delta + (unsigned long long)clause * n_concepts;
            if (mode == 2) {
                for (int k = el - 1; k >= 0; --k)
                    de[k] = (flags[k] & 2) ? 1 : 0;
                continue;
            }
            if (fires[clause] && il <= max_included) {
                for (int k = 0; k < il; ++k)
                    di[k] = (set_active<Masked>(literal_active, inc[k * 2]) &&
                             inc[k * 2 + 1] < (unsigned)states - 1 &&
                             (boost || tc_mt19937_uniform(&rng) > inv_s)) ? 1 : 0;
                for (int k = 0; k < el; ++k) {
                    if (!set_active<Masked>(literal_active, exc[k * 2]))
                        de[k] = 0;
                    else if (flags[k] & 1)
                        de[k] = (boost || tc_mt19937_uniform(&rng) > inv_s) ? 1 : 0;
                    else
                        de[k] = (exc[k * 2 + 1] > 1 &&
                                 tc_mt19937_uniform(&rng) <= inv_s) ? -1 : 0;
                }
            } else {
                for (int k = 0; k < il; ++k)
                    di[k] = (set_active<Masked>(literal_active, inc[k * 2]) &&
                             tc_mt19937_uniform(&rng) <= inv_s) ? -1 : 0;
                for (int k = 0; k < el; ++k)
                    de[k] = (set_active<Masked>(literal_active, exc[k * 2]) &&
                             exc[k * 2 + 1] > 1 &&
                             tc_mt19937_uniform(&rng) <= inv_s) ? -1 : 0;
            }
        }
    }
    __syncthreads();
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        if (!accepted[clause]) continue;
        unsigned *inc = included + (unsigned long long)clause * n_concepts * 2;
        unsigned *exc = excluded + (unsigned long long)clause * n_concepts * 2;
        unsigned *il = included_length + clause, *el = excluded_length + clause;
        int *di = included_delta + (unsigned long long)clause * n_concepts;
        int *de = excluded_delta + (unsigned long long)clause * n_concepts;
        if (mode == 2) {
            for (int k = (int)*el - 1; k >= 0; --k)
                exc[k * 2 + 1] += de[k];
            for (int k = (int)*el - 1; k >= 0; --k)
                if (exc[k * 2 + 1] >= (unsigned)(states / 2))
                    set_move(inc, il, exc, el, k);
            continue;
        }
        for (int k = 0; k < (int)*il; ++k) inc[k * 2 + 1] += di[k];
        for (int k = 0; k < (int)*el; ++k) exc[k * 2 + 1] += de[k];
        for (int k = (int)*il - 1; k >= 0; --k)
            if (inc[k * 2 + 1] < (unsigned)(states / 2))
                set_move(exc, el, inc, il, k);
        for (int k = (int)*el - 1; k >= 0; --k)
            if (exc[k * 2 + 1] >= (unsigned)(states / 2))
                set_move(inc, il, exc, el, k);
    }
}

extern "C" __global__ void tc_set_feedback_mt_coop(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, double update_p, double inv_s,
    unsigned *mt_keys, int *mt_position, int mode,
    int *fires, int *member_flags, int *accepted,
    int *included_delta, int *excluded_delta) {
    if (blockIdx.x) return;
    set_feedback_mt_cooperative<false>(indices, count, concepts, words, included,
        included_length, excluded, excluded_length, clause_active, clauses,
        n_concepts, states, max_included, boost, update_p, inv_s,
        mt_keys, mt_position, mode, 0, fires, member_flags, accepted,
        included_delta, excluded_delta, nullptr);
}

extern "C" __global__ void tc_set_feedback_mt_coop_masked(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, double update_p, double inv_s,
    unsigned *mt_keys, int *mt_position, int mode,
    int *fires, int *member_flags, int *accepted,
    int *included_delta, int *excluded_delta, const unsigned *literal_active) {
    if (blockIdx.x) return;
    set_feedback_mt_cooperative<true>(indices, count, concepts, words, included,
        included_length, excluded, excluded_length, clause_active, clauses,
        n_concepts, states, max_included, boost, update_p, inv_s,
        mt_keys, mt_position, mode, 0, fires, member_flags, accepted,
        included_delta, excluded_delta, literal_active);
}

extern "C" __global__ void tc_set_feedback_mt_coop_resident(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, const float *probability, double scale,
    double inv_s, unsigned *mt_keys, int *mt_position, int mode, int polarity,
    int *fires, int *member_flags, int *accepted,
    int *included_delta, int *excluded_delta) {
    if (blockIdx.x) return;
    set_feedback_mt_cooperative<false>(indices, count, concepts, words, included,
        included_length, excluded, excluded_length, clause_active, clauses,
        n_concepts, states, max_included, boost, (double)probability[0] * scale,
        inv_s, mt_keys, mt_position, mode, polarity, fires, member_flags,
        accepted, included_delta, excluded_delta, nullptr);
}

extern "C" __global__ void tc_set_feedback_mt_coop_resident_masked(
    const unsigned *indices, int count, const unsigned *concepts, int words,
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const int *clause_active, int clauses, int n_concepts, int states,
    int max_included, int boost, const float *probability, double scale,
    double inv_s, unsigned *mt_keys, int *mt_position, int mode, int polarity,
    int *fires, int *member_flags, int *accepted,
    int *included_delta, int *excluded_delta, const unsigned *literal_active) {
    if (blockIdx.x) return;
    set_feedback_mt_cooperative<true>(indices, count, concepts, words, included,
        included_length, excluded, excluded_length, clause_active, clauses,
        n_concepts, states, max_included, boost, (double)probability[0] * scale,
        inv_s, mt_keys, mt_position, mode, polarity, fires, member_flags,
        accepted, included_delta, excluded_delta, literal_active);
}
