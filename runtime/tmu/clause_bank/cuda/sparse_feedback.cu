// Native sparse-list transitions on CUDA. One lane owns each clause's lists.
// Each clause has its own reproducible hash stream; CPU fast_rand streams differ.
extern "C" {
__device__ unsigned sp_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; return x ^ (x >> 16);
}
__device__ float sp_draw(unsigned *state) {
    *state = sp_hash(*state + 0x9e3779b9u);
    return (*state >> 8) * (1.f / 16777216.f);
}
__device__ bool sp_bit(const unsigned *bits, unsigned literal) {
    return (bits[literal >> 5] & (1u << (literal & 31))) != 0;
}
__device__ void sp_move(unsigned *dst, unsigned *dst_length,
                        unsigned *src, unsigned *src_length, int index) {
    int out = (*dst_length)++;
    dst[out * 2] = src[index * 2];
    dst[out * 2 + 1] = src[index * 2 + 1];
    int end = --(*src_length);
    src[index * 2] = src[end * 2];
    src[index * 2 + 1] = src[end * 2 + 1];
}

__global__ void cbs_cuda_match(const unsigned *Xi, const unsigned *active,
                               const unsigned *included, const unsigned *included_length,
                               unsigned *output, int clauses, int literals, int reject_empty) {
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    const unsigned *inc = included + (unsigned long long)clause * literals * 2;
    unsigned len = included_length[clause];
    unsigned result = (!reject_empty || len) ? 1u : 0u;
    for (unsigned i = 0; i < len && result; ++i) {
        unsigned literal = inc[i * 2];
        if (sp_bit(active, literal) && !sp_bit(Xi, literal)) result = 0;
    }
    output[clause] = result;
}

__global__ void cbs_cuda_feedback(
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const unsigned *unallocated, unsigned *unallocated_length,
    const unsigned *Xi, const unsigned *literal_active, const int *clause_active,
    int clauses, int literals, int states, int max_included, int absorbing,
    int rate, int insertion_state, int boost, float s, float update_p,
    unsigned seed, int mode)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    unsigned rng = sp_hash(seed ^ (unsigned)(clause + 1) * 0x85ebca6bu);
    if (sp_draw(&rng) > update_p || !clause_active[clause]) return;
    unsigned *inc = included + (unsigned long long)clause * literals * 2;
    unsigned *exc = excluded + (unsigned long long)clause * literals * 2;
    const unsigned *unused = unallocated + (unsigned long long)clause * literals;
    unsigned *il = included_length + clause, *el = excluded_length + clause;
    unsigned *ul = unallocated_length + clause;
    bool fire = true;
    for (unsigned i = 0; i < *il; ++i) {
        unsigned literal = inc[i * 2];
        if (sp_bit(literal_active, literal) && !sp_bit(Xi, literal)) {
            fire = false; break;
        }
    }
    float inv_s = s > 0.f ? 1.f / s : 1.f;
    float inv_rate = 1.f / (float)rate;
    int midpoint = states / 2;
    if (mode == 2) {
        if (!fire || sp_draw(&rng) > inv_rate) return;
        for (int i = (int)*el - 1; i >= 0; --i) {
            unsigned literal = exc[i * 2];
            if (sp_bit(literal_active, literal) && !sp_bit(Xi, literal)) {
                exc[i * 2 + 1] += rate;
                if (exc[i * 2 + 1] >= (unsigned)midpoint) sp_move(inc, il, exc, el, i);
            }
        }
        return;
    }
    if (fire && *il <= (unsigned)max_included) {
        for (int i = (int)*il - 1; i >= 0; --i) {
            unsigned literal = inc[i * 2];
            if (!sp_bit(literal_active, literal)) continue;
            if (sp_bit(Xi, literal)) {
                if (inc[i * 2 + 1] < (unsigned)states - 1 &&
                    (boost || sp_draw(&rng) > inv_s)) inc[i * 2 + 1]++;
            } else if (sp_draw(&rng) <= inv_s) {
                inc[i * 2 + 1]--;
                if (inc[i * 2 + 1] < (unsigned)midpoint) sp_move(exc, el, inc, il, i);
            }
        }
        if (sp_draw(&rng) <= inv_rate) {
            for (int i = (int)*el - 1; i >= 0; --i) {
                unsigned literal = exc[i * 2];
                if (!sp_bit(literal_active, literal)) continue;
                if (sp_bit(Xi, literal)) {
                    if (boost || sp_draw(&rng) > inv_s) {
                        exc[i * 2 + 1] += rate;
                        if (exc[i * 2 + 1] >= (unsigned)midpoint) sp_move(inc, il, exc, el, i);
                    }
                } else if (exc[i * 2 + 1] > (unsigned)rate && sp_draw(&rng) <= inv_s) {
                    exc[i * 2 + 1] -= rate;
                    if ((int)exc[i * 2 + 1] <= absorbing) {
                        if (*ul == 0 || insertion_state == -1) {
                            int end = --(*el);
                            exc[i * 2] = exc[end * 2];
                            exc[i * 2 + 1] = exc[end * 2 + 1];
                        } else {
                            int end = --(*ul);
                            exc[i * 2] = unused[end];
                            exc[i * 2 + 1] = (unsigned)insertion_state;
                        }
                    }
                }
            }
        }
    } else {
        if (sp_draw(&rng) <= inv_rate) {
            for (int i = (int)*el - 1; i >= 0; --i) {
                unsigned literal = exc[i * 2];
                if (!sp_bit(literal_active, literal)) continue;
                if (exc[i * 2 + 1] > (unsigned)rate && sp_draw(&rng) <= inv_s) {
                    exc[i * 2 + 1] -= rate;
                    if ((int)exc[i * 2 + 1] <= absorbing) {
                        if (*ul == 0 || insertion_state == -1) {
                            int end = --(*el);
                            exc[i * 2] = exc[end * 2];
                            exc[i * 2 + 1] = exc[end * 2 + 1];
                        } else {
                            int end = --(*ul);
                            exc[i * 2] = unused[end];
                            exc[i * 2 + 1] = (unsigned)insertion_state;
                        }
                    }
                }
            }
        }
        for (int i = (int)*il - 1; i >= 0; --i) {
            unsigned literal = inc[i * 2];
            if (sp_bit(literal_active, literal) && sp_draw(&rng) <= inv_s) {
                inc[i * 2 + 1]--;
                if (inc[i * 2 + 1] < (unsigned)midpoint) sp_move(exc, el, inc, il, i);
            }
        }
    }
}

// Native sparse feedback has one PCG stream shared by weight changes and all
// clauses. Clause lanes match and apply lists; lane zero plans variable-length
// random draws in the exact order of cbs_type_i/ii_feedback.
__global__ void cbs_cuda_feedback_pcg(
    unsigned *included, unsigned *included_length,
    unsigned *excluded, unsigned *excluded_length,
    const unsigned *unallocated, unsigned *unallocated_length,
    const unsigned *Xi, const unsigned *literal_active, const int *clause_active,
    const float *probability, TCPCG32 *pcg_state,
    int clauses, int literals, int states, int max_included, int absorbing,
    int rate, int insertion_state, int boost, float s, double scale,
    int mode, int polarity, int *fires, int *branches,
    int *included_delta, int *excluded_delta,
    unsigned *virtual_literal, unsigned *virtual_state)
{
    if (blockIdx.x) return;
    const int midpoint = states / 2;
    const double inv_s = 1.0 / (double)s;
    const double inv_rate = 1.0 / (double)rate;
    const float update_p = (float)((double)probability[0] * scale);
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        const unsigned *inc = included + (unsigned long long)clause * literals * 2;
        int il = included_length[clause];
        int fire = 1;
        for (int k = 0; k < il; ++k) {
            unsigned literal = inc[k * 2];
            if (sp_bit(literal_active, literal) && !sp_bit(Xi, literal)) {
                fire = 0; break;
            }
        }
        fires[clause] = fire;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        TCPCG32 rng = *pcg_state;
        for (int clause = 0; clause < clauses; ++clause) {
            branches[clause] = 0;
            // Native C draws before testing clause_active or its polarity mask.
            float draw = tc_pcg32_uniform(&rng);
            if (draw > update_p || !clause_active[clause] ||
                (polarity && ((clause < clauses / 2) != (polarity == 1))))
                continue;
            unsigned *inc = included + (unsigned long long)clause * literals * 2;
            unsigned *exc = excluded + (unsigned long long)clause * literals * 2;
            int il = included_length[clause], el = excluded_length[clause];
            int *di = included_delta + (unsigned long long)clause * literals;
            int *de = excluded_delta + (unsigned long long)clause * literals;
            unsigned *vl = virtual_literal + (unsigned long long)clause * literals;
            unsigned *vs = virtual_state + (unsigned long long)clause * literals;
            if (mode == 2) {
                if (!fires[clause] || tc_pcg32_uniform(&rng) > inv_rate)
                    continue;
                branches[clause] = 3;
                for (int k = el - 1; k >= 0; --k) {
                    unsigned literal = exc[k * 2];
                    de[k] = (sp_bit(literal_active, literal) &&
                             !sp_bit(Xi, literal)) ? rate : 0;
                }
                continue;
            }
            if (fires[clause] && il <= max_included) {
                branches[clause] = 1;
                int new_excluded = el;
                for (int k = il - 1; k >= 0; --k) {
                    unsigned literal = inc[k * 2];
                    unsigned state = inc[k * 2 + 1];
                    int delta = 0;
                    if (sp_bit(literal_active, literal)) {
                        if (sp_bit(Xi, literal)) {
                            if (state < (unsigned)states - 1 &&
                                (boost || tc_pcg32_uniform(&rng) > inv_s)) delta = 1;
                        } else if (tc_pcg32_uniform(&rng) <= inv_s) {
                            delta = -1;
                        }
                    }
                    di[k] = delta;
                    if (delta < 0 && state == (unsigned)midpoint) {
                        vl[new_excluded] = literal;
                        vs[new_excluded] = state - 1;
                        ++new_excluded;
                    }
                }
                bool rate_selected = tc_pcg32_uniform(&rng) <= inv_rate;
                for (int k = new_excluded - 1; k >= 0; --k) {
                    unsigned literal = k < el ? exc[k * 2] : vl[k];
                    unsigned state = k < el ? exc[k * 2 + 1] : vs[k];
                    int delta = 0;
                    if (rate_selected && sp_bit(literal_active, literal)) {
                        if (sp_bit(Xi, literal)) {
                            if (boost || tc_pcg32_uniform(&rng) > inv_s)
                                delta = rate;
                        } else if (state > (unsigned)rate &&
                                   tc_pcg32_uniform(&rng) <= inv_s) {
                            delta = -rate;
                        }
                    }
                    de[k] = delta;
                }
            } else {
                branches[clause] = 2;
                bool rate_selected = tc_pcg32_uniform(&rng) <= inv_rate;
                for (int k = el - 1; k >= 0; --k) {
                    unsigned literal = exc[k * 2];
                    unsigned state = exc[k * 2 + 1];
                    de[k] = (rate_selected && sp_bit(literal_active, literal) &&
                             state > (unsigned)rate &&
                             tc_pcg32_uniform(&rng) <= inv_s) ? -rate : 0;
                }
                for (int k = il - 1; k >= 0; --k) {
                    unsigned literal = inc[k * 2];
                    di[k] = (sp_bit(literal_active, literal) &&
                             tc_pcg32_uniform(&rng) <= inv_s) ? -1 : 0;
                }
            }
        }
        *pcg_state = rng;
    }
    __syncthreads();
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        int branch = branches[clause];
        if (!branch) continue;
        unsigned *inc = included + (unsigned long long)clause * literals * 2;
        unsigned *exc = excluded + (unsigned long long)clause * literals * 2;
        const unsigned *unused = unallocated + (unsigned long long)clause * literals;
        unsigned *il = included_length + clause, *el = excluded_length + clause;
        unsigned *ul = unallocated_length + clause;
        int *di = included_delta + (unsigned long long)clause * literals;
        int *de = excluded_delta + (unsigned long long)clause * literals;
        if (branch == 1) {
            for (int k = (int)*il - 1; k >= 0; --k) {
                inc[k * 2 + 1] += di[k];
                if (di[k] < 0 && inc[k * 2 + 1] < (unsigned)midpoint)
                    sp_move(exc, el, inc, il, k);
            }
        }
        if (branch == 1 || branch == 2 || branch == 3) {
            for (int k = (int)*el - 1; k >= 0; --k) {
                int delta = de[k];
                if (!delta) continue;
                exc[k * 2 + 1] += delta;
                if (delta > 0) {
                    if (exc[k * 2 + 1] >= (unsigned)midpoint)
                        sp_move(inc, il, exc, el, k);
                } else if ((int)exc[k * 2 + 1] <= absorbing) {
                    if (*ul == 0 || insertion_state == -1) {
                        int end = --(*el);
                        exc[k * 2] = exc[end * 2];
                        exc[k * 2 + 1] = exc[end * 2 + 1];
                    } else {
                        int end = --(*ul);
                        exc[k * 2] = unused[end];
                        exc[k * 2 + 1] = (unsigned)insertion_state;
                    }
                }
            }
        }
        if (branch == 2) {
            for (int k = (int)*il - 1; k >= 0; --k) {
                inc[k * 2 + 1] += di[k];
                if (di[k] < 0 && inc[k * 2 + 1] < (unsigned)midpoint)
                    sp_move(exc, el, inc, il, k);
            }
        }
    }
}
}
