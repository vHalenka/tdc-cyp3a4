/* Scalar-compatible regression feedback. The planner owns the PCG stream and
   consumes draws in the same clause/sample order as ClauseBank.c. The packed
   automata update remains parallel over clauses. The source loader prepends
   cpu_random.cuh before this file. */
extern "C" {
__global__ void tc_regression_cpu_weights(const int *weights, const int *active,
                                          int *scores, int clauses)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause < clauses)
        scores[clause] = (int)((unsigned)active[clause] * (unsigned)weights[clause]);
}

__global__ void tc_regression_cpu_plan(
    TCPCG32 *rng_state, const unsigned *ta, int *weights, int *score_weights,
    const unsigned *X, const unsigned char *fired, const int *sums,
    const int *targets, const int *indices, const int *active,
    const unsigned *literal, unsigned *decisions, int *includes,
    unsigned *feedback_masks, const int *steps, const int *step_base,
    int step_offset, int sample, int n, int clauses, int chunks, int bits,
    int T, int literals, int weighted, unsigned filter, float s)
{
    if (blockIdx.x || threadIdx.x) return;
    TCPCG32 rng = *rng_state;
    const int *step = steps + (step_base[0] + step_offset) * 8;
    int row_id = indices[step[0] + sample];
    const unsigned *row = X + (unsigned long long)(unsigned)row_id * chunks;
    int prediction = max(0, min(T, sums[sample]));
    int target = targets[row_id];
    int type = prediction < target ? 1 : prediction > target ? 2 : 0;
    double relative_error = ((double)prediction - (double)target) / (double)T;
    float probability = (float)(relative_error * relative_error);
    float p = (float)(1.0 / (double)s);
    for (int clause = 0; clause < clauses; ++clause) {
        decisions[clause] = 0u;
        if (!type) continue;
        // The scalar feedback gate consumes a draw even for a dropped clause.
        if (tc_pcg32_uniform(&rng) > probability || !active[clause]) continue;
        bool hit = true;
        int count = 0;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            unsigned valid = chunk == chunks - 1 ? filter : 0xffffffffu;
            unsigned action = ta[((unsigned long long)clause * chunks + chunk) * bits + bits - 1] & valid;
            count += __popc(action);
            if (action & literal[chunk] & ~row[chunk]) hit = false;
        }
        // A firing single-patch clause consumes one patch-selection draw.
        if (hit) (void)tc_pcg32_next(&rng);
        if (type == 1) {
            if (s > 1.0f) {
                unsigned *mask = feedback_masks + (unsigned long long)clause * chunks;
                for (int chunk = 0; chunk < chunks; ++chunk) mask[chunk] = 0u;
                float mean = (float)literals * p;
                float variance = (float)literals * p * (1.0f - p);
                int selected = tc_pcg32_normal(&rng, (double)mean, (double)variance);
                selected = max(0, min(literals, selected));
                while (selected--) {
                    unsigned position = tc_pcg32_next(&rng) % (unsigned)literals;
                    while (mask[position >> 5] & (1u << (position & 31)))
                        position = tc_pcg32_next(&rng) % (unsigned)literals;
                    mask[position >> 5] |= 1u << (position & 31);
                }
            }
            includes[clause] = count;
            decisions[clause] = 1u | (hit ? 4u : 0u) | (s <= 1.0f ? 8u : 0u);
        } else if (hit) {
            decisions[clause] = 2u;
        }
    }
    // Scalar WeightBank consumes its draws after every clause's TA feedback.
    // Eligibility is based on the frozen scored output, not the live TA hit.
    if (weighted && type) {
        for (int clause = 0; clause < clauses; ++clause) {
            if (!active[clause] || !fired[(unsigned long long)clause * n + sample]) continue;
            int weight = weights[clause];
            if ((type == 1 && weight == -1) || (type == 2 && weight == 1)) continue;
            if (tc_pcg32_uniform(&rng) <= probability) {
                weight = type == 1 ? (int)((unsigned)weight + 1u) : (int)((unsigned)weight - 1u);
                weights[clause] = weight;
                score_weights[clause] = weight;
            }
        }
    }
    *rng_state = rng;
}

__global__ void tc_regression_cpu_apply(
    unsigned *ta, const unsigned *X, const int *indices,
    const unsigned *literal, unsigned *masks, int *counts, int *included,
    const unsigned *decisions, const int *includes,
    const unsigned *feedback_masks, const int *steps, const int *step_base,
    int step_offset, int sample, int clauses, int chunks, int bits,
    int boost, int max_included, unsigned filter)
{
    int clause = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (clause >= clauses) return;
    unsigned decision = decisions[clause];
    if (!decision) return;
    const int *step = steps + (step_base[0] + step_offset) * 8;
    int row_id = indices[step[0] + sample];
    const unsigned *row = X + (unsigned long long)(unsigned)row_id * chunks;
    int raw_count = 0, masked_count = 0;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        unsigned valid = chunk == chunks - 1 ? filter : 0xffffffffu;
        unsigned lit = literal[chunk] & valid;
        unsigned *word = ta + ((unsigned long long)clause * chunks + chunk) * bits;
        if (lit) {
            if (decision & 1u) {
                unsigned fb = (decision & 8u) ? 0xffffffffu
                    : feedback_masks[(unsigned long long)clause * chunks + chunk];
                if ((decision & 4u) && includes[clause] <= max_included) {
                    tc_inc(word, lit & row[chunk] & (boost == 1 ? 0xffffffffu : ~fb), bits);
                    tc_dec(word, lit & ~row[chunk] & fb, bits);
                } else {
                    tc_dec(word, lit & fb, bits);
                }
            } else if (decision & 2u) {
                tc_inc(word, lit & ~row[chunk], bits);
            }
        }
        unsigned action = word[bits - 1] & valid;
        raw_count += __popc(action);
        unsigned masked = action & lit;
        masked_count += __popc(masked);
        masks[(unsigned long long)clause * chunks + chunk] = masked;
    }
    included[clause] = raw_count;
    counts[clause] = masked_count;
}
}

/* One CTA keeps small online banks' automata in registers for the full epoch.
   Thread zero advances the scalar PCG stream; all clause threads score and
   apply their own packed automata in parallel between block barriers. */
template<int Capacity>
__device__ void tc_regression_cpu_fused_impl(
    unsigned *ta, int *weights, const unsigned *X, const int *indices,
    const int *targets, const int *active, const unsigned *literal,
    TCPCG32 *rng_state, int rows, int clauses, int chunks, int T,
    int literals, int boost, int max_included, int weighted,
    unsigned filter, float s)
{
    int clause = threadIdx.x;
    bool valid = clause < clauses;
    unsigned plane[Capacity][8];
    unsigned lit[Capacity];
    __shared__ unsigned char hit[1024];
    __shared__ int includes[1024];
    __shared__ unsigned decisions[1024];
    __shared__ unsigned feedback[1024 * Capacity];
    __shared__ int reduction[32];
    TCPCG32 rng;
    if (clause == 0) rng = *rng_state;
    #pragma unroll
    for (int chunk = 0; chunk < Capacity; ++chunk) {
        lit[chunk] = chunk < chunks
            ? literal[chunk] & (chunk == chunks - 1 ? filter : 0xffffffffu) : 0u;
        #pragma unroll
        for (int bit = 0; bit < 8; ++bit)
            plane[chunk][bit] = valid && chunk < chunks
                ? ta[((unsigned long long)clause * chunks + chunk) * 8 + bit] : 0u;
    }
    float p = (float)(1.0 / (double)s);
    for (int sample = 0; sample < rows; ++sample) {
        int row_id = indices[sample];
        const unsigned *row = X + (unsigned long long)(unsigned)row_id * chunks;
        unsigned missing = 0u;
        int count = 0;
        #pragma unroll
        for (int chunk = 0; chunk < Capacity; ++chunk) {
            if (chunk < chunks) {
                unsigned valid_bits = chunk == chunks - 1 ? filter : 0xffffffffu;
                unsigned action = plane[chunk][7] & valid_bits;
                count += __popc(action);
                missing |= action & lit[chunk] & ~row[chunk];
            }
        }
        bool fired = missing == 0u;
        if (valid) {
            hit[clause] = fired;
            includes[clause] = count;
        }
        unsigned score = valid && fired
            ? (unsigned)active[clause] * (unsigned)weights[clause] : 0u;
        int sum = tc_online2_block_sum<true>((int)score, reduction);
        if (clause == 0) {
            int prediction = max(0, min(T, sum));
            int target = targets[row_id];
            int type = prediction < target ? 1 : prediction > target ? 2 : 0;
            double relative_error = ((double)prediction - (double)target) / (double)T;
            float probability = (float)(relative_error * relative_error);
            for (int j = 0; j < clauses; ++j) {
                decisions[j] = 0u;
                if (!type) continue;
                if (tc_pcg32_uniform(&rng) > probability || !active[j]) continue;
                if (hit[j]) (void)tc_pcg32_next(&rng);
                if (type == 1) {
                    if (s > 1.0f) {
                        unsigned *mask = feedback + j * Capacity;
                        #pragma unroll
                        for (int chunk = 0; chunk < Capacity; ++chunk) mask[chunk] = 0u;
                        float mean = (float)literals * p;
                        float variance = (float)literals * p * (1.0f - p);
                        int selected = tc_pcg32_normal(&rng, (double)mean, (double)variance);
                        selected = max(0, min(literals, selected));
                        while (selected--) {
                            unsigned position = tc_pcg32_next(&rng) % (unsigned)literals;
                            while (mask[position >> 5] & (1u << (position & 31)))
                                position = tc_pcg32_next(&rng) % (unsigned)literals;
                            mask[position >> 5] |= 1u << (position & 31);
                        }
                    }
                    decisions[j] = 1u | (hit[j] ? 4u : 0u) | (s <= 1.0f ? 8u : 0u);
                } else if (hit[j]) {
                    decisions[j] = 2u;
                }
            }
            if (weighted && type) {
                for (int j = 0; j < clauses; ++j) {
                    if (!active[j] || !hit[j]) continue;
                    int weight = weights[j];
                    if ((type == 1 && weight == -1) || (type == 2 && weight == 1)) continue;
                    if (tc_pcg32_uniform(&rng) <= probability)
                        weights[j] = type == 1
                            ? (int)((unsigned)weight + 1u) : (int)((unsigned)weight - 1u);
                }
            }
        }
        __syncthreads();
        if (valid && decisions[clause]) {
            unsigned decision = decisions[clause];
            #pragma unroll
            for (int chunk = 0; chunk < Capacity; ++chunk) {
                if (chunk >= chunks || !lit[chunk]) continue;
                unsigned p0=plane[chunk][0], p1=plane[chunk][1], p2=plane[chunk][2], p3=plane[chunk][3];
                unsigned p4=plane[chunk][4], p5=plane[chunk][5], p6=plane[chunk][6], p7=plane[chunk][7];
                if (decision & 1u) {
                    unsigned fb = (decision & 8u) ? 0xffffffffu : feedback[clause * Capacity + chunk];
                    if ((decision & 4u) && includes[clause] <= max_included) {
                        tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,
                                lit[chunk] & row[chunk] & (boost == 1 ? 0xffffffffu : ~fb));
                        tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,lit[chunk] & ~row[chunk] & fb);
                    } else tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,lit[chunk] & fb);
                } else tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit[chunk] & ~row[chunk]);
                plane[chunk][0]=p0; plane[chunk][1]=p1; plane[chunk][2]=p2; plane[chunk][3]=p3;
                plane[chunk][4]=p4; plane[chunk][5]=p5; plane[chunk][6]=p6; plane[chunk][7]=p7;
            }
        }
        __syncthreads();
    }
    if (clause == 0) *rng_state = rng;
    if (valid) {
        #pragma unroll
        for (int chunk = 0; chunk < Capacity; ++chunk) {
            if (chunk >= chunks) continue;
            #pragma unroll
            for (int bit = 0; bit < 8; ++bit)
                ta[((unsigned long long)clause * chunks + chunk) * 8 + bit] = plane[chunk][bit];
        }
    }
}

#define TC_REGRESSION_CPU_FUSED_ARGS \
    unsigned *ta,int *weights,const unsigned *X,const int *indices, \
    const int *targets,const int *active,const unsigned *literal,TCPCG32 *rng_state, \
    int rows,int clauses,int chunks,int T,int literals,int boost, \
    int max_included,int weighted,unsigned filter,float s
#define TC_REGRESSION_CPU_FUSED_VALUES \
    ta,weights,X,indices,targets,active,literal,rng_state,rows,clauses,chunks,T, \
    literals,boost,max_included,weighted,filter,s
extern "C" __global__ void tc_regression_cpu_fused1(TC_REGRESSION_CPU_FUSED_ARGS) {
    tc_regression_cpu_fused_impl<1>(TC_REGRESSION_CPU_FUSED_VALUES);
}
extern "C" __global__ void tc_regression_cpu_fused2(TC_REGRESSION_CPU_FUSED_ARGS) {
    tc_regression_cpu_fused_impl<2>(TC_REGRESSION_CPU_FUSED_VALUES);
}
extern "C" __global__ void tc_regression_cpu_fused4(TC_REGRESSION_CPU_FUSED_ARGS) {
    tc_regression_cpu_fused_impl<4>(TC_REGRESSION_CPU_FUSED_VALUES);
}
#undef TC_REGRESSION_CPU_FUSED_ARGS
#undef TC_REGRESSION_CPU_FUSED_VALUES
