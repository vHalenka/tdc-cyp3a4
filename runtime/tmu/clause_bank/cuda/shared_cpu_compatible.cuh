// Ordered shared-output training. One CTA keeps the CPU random stream in
// thread zero; clause matching and state changes run across its threads.
// cpu_random.cuh must precede this file in the concatenated CUDA source.

__device__ __forceinline__ int tc_cpu_clip(int value, int low, int high)
{
    return value < low ? low : (value > high ? high : value);
}

__device__ bool tc_cpu_clause_match(
    const unsigned *ta, const unsigned *x, const unsigned *literal_active,
    int clause, int chunks, int bits, unsigned filter)
{
    const unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
    for (int k = 0; k < chunks; ++k) {
        unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
        unsigned active = literal_active ? literal_active[k] : valid;
        if (plane[k * bits + bits - 1] & active & valid & ~x[k]) return false;
    }
    return true;
}

__device__ int tc_cpu_included_count(
    const unsigned *ta, int clause, int chunks, int bits, unsigned filter)
{
    const unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
    int included = 0;
    for (int k = 0; k < chunks; ++k) {
        unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
        included += __popc(plane[k * bits + bits - 1] & valid);
    }
    return included;
}

__device__ void tc_cpu_feedback_mask(
    unsigned *mask, int chunks, int literals, float s, TCPCG32 *rng)
{
    for (int k = 0; k < chunks; ++k) mask[k] = 0u;
    float p = (float)(1.0 / (double)s);
    float mean = (float)literals * p;
    float variance = (float)literals * p * (1.0f - p);
    int active = tc_pcg32_normal(rng, (double)mean, (double)variance);
    active = tc_cpu_clip(active, 0, literals);
    while (active-- > 0) {
        int literal;
        do {
            literal = (int)(tc_pcg32_next(rng) % (unsigned)literals);
        } while (mask[literal >> 5] & (1u << (literal & 31)));
        mask[literal >> 5] |= 1u << (literal & 31);
    }
}

__device__ void tc_cpu_feedback_pass(
    unsigned *ta, const unsigned *x, const int *clause_active,
    const unsigned *literal_active, const int *weight_row,
    unsigned char *decisions, unsigned *feedback_masks, unsigned *reuse_mask,
    TCPCG32 *rng, int clauses, int chunks, int literals, int bits,
    unsigned filter, int boost, int max_included, int reuse, float s,
    float probability, int type_i, int reinforce)
{
    if (threadIdx.x == 0) {
        if (type_i && reuse && s > 1.0f)
            tc_cpu_feedback_mask(reuse_mask, chunks, literals, s, rng);
        for (int clause = 0; clause < clauses; ++clause) {
            decisions[clause] = 0;
            // Native cb_type_i/ii_feedback draws before testing clause_active.
            float draw = tc_pcg32_uniform(rng);
            int correct_sign = type_i
                ? (reinforce ? weight_row[clause] >= 0 : weight_row[clause] < 0)
                : (reinforce ? weight_row[clause] < 0 : weight_row[clause] >= 0);
            if (draw > probability || !clause_active[clause] || !correct_sign)
                continue;
            bool fired = tc_cpu_clause_match(ta, x, literal_active,
                                             clause, chunks, bits, filter);
            if (fired) (void)tc_pcg32_next(rng); // Native patch draw, even for one patch.
            if (type_i) {
                unsigned *mask = feedback_masks + (unsigned long long)clause * chunks;
                if (s > 1.0f) {
                    if (reuse) {
                        for (int k = 0; k < chunks; ++k) mask[k] = reuse_mask[k];
                    } else {
                        tc_cpu_feedback_mask(mask, chunks, literals, s, rng);
                    }
                }
                decisions[clause] = fired && tc_cpu_included_count(
                    ta, clause, chunks, bits, filter) <= max_included ? 1 : 2;
            } else if (fired) {
                decisions[clause] = 3;
            }
        }
    }
    __syncthreads();
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x) {
        int decision = decisions[clause];
        if (!decision) continue;
        unsigned *plane = ta + (unsigned long long)clause * chunks * bits;
        const unsigned *mask = feedback_masks + (unsigned long long)clause * chunks;
        for (int k = 0; k < chunks; ++k) {
            unsigned valid = k == chunks - 1 ? filter : 0xffffffffu;
            unsigned lit = literal_active[k] & valid;
            unsigned *word = plane + k * bits;
            if (decision == 1) {
                unsigned inc = lit & x[k];
                if (boost != 1 && s > 1.0f) inc &= ~mask[k];
                tc_inc(word, inc, bits);
                unsigned dec = lit & ~x[k];
                if (s > 1.0f) dec &= mask[k];
                tc_dec(word, dec, bits);
            } else if (decision == 2) {
                unsigned dec = lit;
                if (s > 1.0f) dec &= mask[k];
                tc_dec(word, dec, bits);
            } else {
                tc_inc(word, lit & ~x[k], bits);
            }
        }
    }
    __syncthreads();
}

__device__ void tc_cpu_weight_pass(
    int *weight_row, const unsigned char *votes, const int *clause_active,
    unsigned char *decisions, TCPCG32 *rng, int clauses, float probability,
    int reinforce, int enabled)
{
    if (!enabled) return;
    if (threadIdx.x == 0) {
        for (int clause = 0; clause < clauses; ++clause) {
            decisions[clause] = 0;
            if (clause_active[clause] && votes[clause] &&
                tc_pcg32_uniform(rng) <= probability)
                decisions[clause] = 1;
        }
    }
    __syncthreads();
    for (int clause = threadIdx.x; clause < clauses; clause += blockDim.x)
        if (decisions[clause]) weight_row[clause] += reinforce ? 1 : -1;
    __syncthreads();
}

__device__ void tc_cpu_class_step(
    unsigned *ta, const unsigned *x, int *weight_row,
    const unsigned char *votes, const int *clause_active,
    const unsigned *literal_active, unsigned char *decisions,
    unsigned *feedback_masks, unsigned *reuse_mask, TCPCG32 *rng,
    int clauses, int chunks, int literals, int bits, unsigned filter,
    int boost, int max_included, int reuse, float s,
    double type_i_p, double type_ii_p, double update_p, int reinforce,
    int weight_enabled)
{
    // CPU model calls Type I, then Type II, then WeightBank; each native
    // feedback call draws for every clause before testing its active flag.
    tc_cpu_feedback_pass(ta, x, clause_active, literal_active, weight_row,
                         decisions, feedback_masks, reuse_mask, rng,
                         clauses, chunks, literals, bits, filter, boost,
                         max_included, reuse, s,
                         (float)(update_p * type_i_p), 1, reinforce);
    tc_cpu_feedback_pass(ta, x, clause_active, literal_active, weight_row,
                         decisions, feedback_masks, reuse_mask, rng,
                         clauses, chunks, literals, bits, filter, boost,
                         max_included, reuse, s,
                         (float)(update_p * type_ii_p), 0, reinforce);
    tc_cpu_weight_pass(weight_row, votes, clause_active, decisions, rng,
                       clauses, (float)update_p, reinforce, weight_enabled);
}

__device__ int tc_cpu_vote_sum(
    const int *weights, const unsigned char *votes, const int *active, int clauses)
{
    int sum = 0;
    for (int clause = 0; clause < clauses; ++clause)
        if (active[clause] && votes[clause]) sum += weights[clause];
    return sum;
}

extern "C" __global__ void tc_shared_cpu_train(
    unsigned *ta, const unsigned *X, int *weights,
    const int *clause_active, const unsigned *literal_active,
    const int *targets, const int *aux, const int *labels,
    const int *bounds, const int *Y,
    unsigned char *votes, int *local_sums, int *negative_order,
    double *draws, unsigned char *decisions, unsigned *feedback_masks,
    unsigned *reuse_mask, uint64_t *pcg_state,
    uint32_t *mt_keys, int *mt_position,
    int samples, int clauses, int chunks, int literals,
    int classes, int groups, int T, int max_positive,
    int bits, int boost, int max_included, int reuse,
    int mode, int option, unsigned filter,
    float s, double type_i_p, double type_ii_p, double q)
{
    if (blockIdx.x != 0) return;
    TCPCG32 pcg{0};
    if (threadIdx.x == 0) pcg.state = *pcg_state;
    TCMT19937 mt{mt_keys, mt_position};
    __shared__ int step_class;
    __shared__ int weight_enabled;
    __shared__ int proceed;
    __shared__ int negative_count;
    __shared__ double step_p;
    for (int sample = 0; sample < samples; ++sample) {
        // Sample votes are frozen before any feedback in this sample, as in
        // calculate_clause_outputs_update. The next sample sees updated TA.
        for (int row = threadIdx.x; row < groups * clauses; row += blockDim.x) {
            int group = row / clauses;
            int clause = row % clauses;
            const unsigned *x = X + ((unsigned long long)sample * groups + group) * chunks;
            votes[row] = tc_cpu_clause_match(ta, x, mode == 6 ? nullptr : literal_active,
                                             clause, chunks, bits, filter);
        }
        __syncthreads();
        if (mode == 1) {
            if (threadIdx.x == 0) {
                step_class = targets[sample];
                int *target_row = weights + (unsigned long long)step_class * clauses;
                int sum = tc_cpu_clip(tc_cpu_vote_sum(
                    target_row, votes, clause_active, clauses), -T, T);
                step_p = (double)(T - sum) / (2 * T);
                int positive = 0;
                for (int clause = 0; clause < clauses; ++clause)
                    positive += target_row[clause] >= 0;
                weight_enabled = positive < max_positive;
                // Native update() draws the Type III selection even when
                // Type III feedback is disabled for this model.
                (void)tc_mt19937_interval(&mt, 1u);
            }
            __syncthreads();
            tc_cpu_class_step(ta, X + (unsigned long long)sample * chunks,
                weights + (unsigned long long)step_class * clauses, votes,
                clause_active, literal_active, decisions, feedback_masks,
                reuse_mask, &pcg, clauses, chunks, literals, bits, filter,
                boost, max_included, reuse, s, type_i_p, type_ii_p,
                step_p, 1, weight_enabled);
            if (threadIdx.x == 0) {
                int target = targets[sample];
                double total = 0.0;
                for (int cls = 0; cls < classes; ++cls) {
                    if (cls == target) {
                        draws[cls] = 0.0;
                    } else {
                        int sum = tc_cpu_clip(tc_cpu_vote_sum(
                            weights + (unsigned long long)cls * clauses,
                            votes, clause_active, clauses), -T, T);
                        draws[cls] = (double)(T + sum) / (2 * T);
                    }
                    total += draws[cls];
                }
                proceed = total != 0.0;
                if (proceed) {
                    int chosen = -1;
                    if (option) {
                        // RandomState.choice(p=...) normalizes the supplied
                        // probabilities once more after building its CDF.
                        double cdf_total = 0.0;
                        for (int cls = 0; cls < classes; ++cls)
                            cdf_total += draws[cls] / total;
                        double mark = tc_mt19937_uniform(&mt);
                        double running = 0.0;
                        for (int cls = 0; cls < classes; ++cls) {
                            running += draws[cls] / total;
                            if (chosen < 0 && running / cdf_total > mark)
                                chosen = cls;
                        }
                        if (chosen < 0) chosen = classes - 1;
                    } else {
                        do {
                            chosen = (int)tc_mt19937_interval(&mt, (unsigned)(classes - 1));
                        } while (chosen == target);
                    }
                    step_class = chosen;
                    step_p = draws[chosen];
                }
            }
            __syncthreads();
            if (proceed) {
                tc_cpu_class_step(ta, X + (unsigned long long)sample * chunks,
                    weights + (unsigned long long)step_class * clauses, votes,
                    clause_active, literal_active, decisions, feedback_masks,
                    reuse_mask, &pcg, clauses, chunks, literals, bits, filter,
                    boost, max_included, reuse, s, type_i_p, type_ii_p,
                    step_p, 0, 1);
            }
        } else if (mode == 5) {
            for (int phase = 0; phase < 2; ++phase) {
                if (threadIdx.x == 0) {
                    step_class = phase == 0 ? targets[sample] : aux[sample];
                    int *row = weights + (unsigned long long)step_class * clauses;
                    int global_sum = 0;
                    for (int group = 0; group < groups; ++group) {
                        int local = tc_cpu_vote_sum(row, votes + group * clauses,
                                                    clause_active, clauses);
                        local_sums[group] = tc_cpu_clip(local, -T, T);
                        global_sum += local_sums[group];
                    }
                    int low = bounds[step_class * 2];
                    int high = bounds[step_class * 2 + 1];
                    global_sum = tc_cpu_clip(global_sum, -low, high);
                    draws[0] = phase == 0
                        ? (double)(high - global_sum) / (low + high)
                        : (double)(low + global_sum) / (low + high);
                }
                __syncthreads();
                for (int group = 0; group < groups; ++group) {
                    if (threadIdx.x == 0) {
                        double local = phase == 0
                            ? (double)(T - local_sums[group]) / (2 * T)
                            : (double)(T + local_sums[group]) / (2 * T);
                        step_p = local < draws[0] ? local : draws[0];
                    }
                    __syncthreads();
                    int *weight_row = weights + (unsigned long long)step_class * clauses;
                    const unsigned *x = X + ((unsigned long long)sample * groups + group) * chunks;
                    tc_cpu_class_step(ta, x, weight_row, votes + group * clauses,
                        clause_active, literal_active, decisions, feedback_masks,
                        reuse_mask, &pcg, clauses, chunks, literals, bits, filter,
                        boost, max_included, reuse, s, type_i_p, type_ii_p,
                        step_p, phase == 0, 1);
                }
            }
        } else if (mode == 3) {
            if (threadIdx.x == 0) {
                proceed = 0;
                negative_count = 0;
                for (int cls = 0; cls < classes; ++cls) {
                    int label = Y[sample * classes + cls];
                    if (label == 0) {
                        negative_order[negative_count++] = cls;
                        int sum = tc_cpu_clip(tc_cpu_vote_sum(
                            weights + (unsigned long long)cls * clauses,
                            votes, clause_active, clauses), -T, T);
                        if (sum != -T) proceed = 1;
                    }
                }
            }
            __syncthreads();
            for (int cls = 0; cls < classes; ++cls) {
                if (Y[sample * classes + cls] != 1) continue;
                if (threadIdx.x == 0) {
                    step_class = cls;
                    int *weight_row = weights + (unsigned long long)cls * clauses;
                    int sum = tc_cpu_clip(tc_cpu_vote_sum(
                        weight_row, votes, clause_active, clauses), -T, T);
                    step_p = (double)(T - sum) / (2 * T);
                    int positive = 0;
                    for (int clause = 0; clause < clauses; ++clause)
                        positive += weight_row[clause] >= 0;
                    weight_enabled = positive < max_positive;
                }
                __syncthreads();
                tc_cpu_class_step(ta, X + (unsigned long long)sample * chunks,
                    weights + (unsigned long long)step_class * clauses, votes,
                    clause_active, literal_active, decisions, feedback_masks,
                    reuse_mask, &pcg, clauses, chunks, literals, bits, filter,
                    boost, max_included, reuse, s, type_i_p, type_ii_p,
                    step_p, 1, weight_enabled);
            }
            if (proceed) {
                if (threadIdx.x == 0) {
                    for (int cls = 0; cls < classes; ++cls)
                        draws[cls] = tc_mt19937_uniform(&mt);
                    for (int i = negative_count - 1; i > 0; --i) {
                        int j = (int)tc_mt19937_interval(&mt, (unsigned)i);
                        int tmp = negative_order[i];
                        negative_order[i] = negative_order[j];
                        negative_order[j] = tmp;
                    }
                }
                __syncthreads();
                for (int slot = 0; slot < negative_count; ++slot) {
                    int cls = negative_order[slot];
                    if (draws[cls] > q / (classes > 1 ? classes - 1 : 1)) continue;
                    if (threadIdx.x == 0) {
                        step_class = cls;
                        int sum = tc_cpu_clip(tc_cpu_vote_sum(
                            weights + (unsigned long long)cls * clauses,
                            votes, clause_active, clauses), -T, T);
                        step_p = (double)(T + sum) / (2 * T);
                    }
                    __syncthreads();
                    tc_cpu_class_step(ta, X + (unsigned long long)sample * chunks,
                        weights + (unsigned long long)step_class * clauses, votes,
                        clause_active, literal_active, decisions, feedback_masks,
                        reuse_mask, &pcg, clauses, chunks, literals, bits, filter,
                        boost, max_included, reuse, s, type_i_p, type_ii_p,
                        step_p, 0, 1);
                }
            }
        } else if (mode == 6) {
            if (threadIdx.x == 0) {
                step_class = targets[sample];
                int sum = tc_cpu_clip(tc_cpu_vote_sum(
                    weights + (unsigned long long)step_class * clauses,
                    votes, clause_active, clauses), -T, T);
                double p = labels[sample] ? (double)(T - sum) / (2 * T)
                                           : (double)(T + sum) / (2 * T);
                step_p = option ? p * p : p;
            }
            __syncthreads();
            const unsigned *feedback_literal = literal_active +
                (classes > 1 ? (unsigned long long)step_class * chunks : 0);
            tc_cpu_class_step(ta, X + (unsigned long long)sample * chunks,
                weights + (unsigned long long)step_class * clauses, votes,
                clause_active, feedback_literal, decisions, feedback_masks,
                reuse_mask, &pcg, clauses, chunks, literals, bits, filter,
                boost, max_included, reuse, s, type_i_p, type_ii_p,
                step_p, labels[sample] != 0, 1);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *pcg_state = pcg.state;
}
