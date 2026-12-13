/* Small-feature online regression keeps one clause per thread in registers.
   A single block synchronizes scores while automata stay resident throughout
   the ordered sample loop. This avoids grid barriers and repeated TA loads. */
template<int Capacity, int PerThread=1>
__device__ void tc_regression_small_impl(
    unsigned *ta, int *weights, const unsigned *X, const int *indices,
    const int *targets, const unsigned *seeds, const int *active,
    const unsigned *literal, int start, int rows, int clauses, int chunks,
    int T, int boost, int max_included, int weighted, unsigned filter, float inv_s)
{
    int clause_ids[PerThread];
    bool enabled[PerThread];
    int weights_local[PerThread];
    unsigned plane[PerThread][Capacity][8];
    unsigned lit[Capacity];
    __shared__ int scratch[32];
    #pragma unroll
    for (int chunk = 0; chunk < Capacity; ++chunk)
        lit[chunk] = chunk < chunks ? literal[chunk] & (chunk == chunks - 1 ? filter : 0xffffffffu) : 0u;
    #pragma unroll
    for (int slot = 0; slot < PerThread; ++slot) {
        int clause = threadIdx.x + slot * blockDim.x;
        clause_ids[slot] = clause;
        bool valid = clause < clauses;
        enabled[slot] = valid && active[clause];
        weights_local[slot] = valid ? weights[clause] : 0;
        #pragma unroll
        for (int chunk = 0; chunk < Capacity; ++chunk) {
            #pragma unroll
            for (int bit = 0; bit < 8; ++bit)
                plane[slot][chunk][bit] = valid && chunk < chunks
                    ? ta[((unsigned long long)clause * chunks + chunk) * 8 + bit] : 0u;
        }
    }
    for (int sample = start; sample < start + rows; ++sample) {
        const unsigned *row = X + (unsigned long long)(unsigned)indices[sample] * chunks;
        bool hits[PerThread];
        int include_counts[PerThread];
        unsigned score = 0;
        #pragma unroll
        for (int slot = 0; slot < PerThread; ++slot) {
            unsigned missing = 0;
            int includes = 0;
            #pragma unroll
            for (int chunk = 0; chunk < Capacity; ++chunk) {
                if (chunk < chunks) {
                    unsigned action = plane[slot][chunk][7] & (chunk == chunks - 1 ? filter : 0xffffffffu);
                    includes += __popc(action);
                    missing |= action & lit[chunk] & ~row[chunk];
                }
            }
            hits[slot] = missing == 0;
            include_counts[slot] = includes;
            if (enabled[slot] && hits[slot]) score += (unsigned)weights_local[slot];
        }
        int sum = tc_online2_block_sum<true>((int)score, scratch);
        int prediction = max(0, min(T, sum));
        int error = prediction - targets[indices[sample]];
        #pragma unroll
        for (int slot = 0; slot < PerThread; ++slot) {
            int clause = clause_ids[slot];
            bool hit = hits[slot];
            int includes = include_counts[slot];
            int weight = weights_local[slot];
            if (enabled[slot] && error) {
                float fraction = (float)error / (float)T;
                float probability = fraction * fraction;
                unsigned seed = seeds[sample];
                unsigned key = seed ^ (unsigned)(clause + 3) * 0x85ebca6bu;
                bool pass = tc_u01(tc_hash(key)) < probability || probability >= 1.f;
                if (weighted && hit &&
                        (tc_u01(tc_hash(key ^ 0xB5297A4Du)) < probability || probability >= 1.f)) {
                    if (error < 0) {
                        if (weight != -1) weight = (int)((unsigned)weight + 1u);
                    } else if (weight != 1) weight = (int)((unsigned)weight - 1u);
                }
                if (pass && (error < 0 || hit)) {
                    #pragma unroll
                    for (int chunk = 0; chunk < Capacity; ++chunk) {
                        if (chunk >= chunks || !lit[chunk]) continue;
                        unsigned x = row[chunk];
                        unsigned p0=plane[slot][chunk][0], p1=plane[slot][chunk][1], p2=plane[slot][chunk][2], p3=plane[slot][chunk][3];
                        unsigned p4=plane[slot][chunk][4], p5=plane[slot][chunk][5], p6=plane[slot][chunk][6], p7=plane[slot][chunk][7];
                        if (error < 0) {
                            if (hit && includes <= max_included) {
                                if (boost) {
                                    tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit[chunk] & x);
                                    unsigned false_literals = lit[chunk] & ~x;
                                    if (false_literals)
                                        tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,
                                            false_literals & tc_fb(seed,0,clause,0,chunk,inv_s));
                                } else {
                                    unsigned fb = tc_fb(seed,0,clause,0,chunk,inv_s);
                                    tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit[chunk] & x & ~fb);
                                    tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,lit[chunk] & ~x & fb);
                                }
                            } else {
                                unsigned fb = tc_fb(seed,0,clause,0,chunk,inv_s);
                                tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,lit[chunk] & fb);
                            }
                        } else tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit[chunk] & ~x);
                        plane[slot][chunk][0]=p0; plane[slot][chunk][1]=p1; plane[slot][chunk][2]=p2; plane[slot][chunk][3]=p3;
                        plane[slot][chunk][4]=p4; plane[slot][chunk][5]=p5; plane[slot][chunk][6]=p6; plane[slot][chunk][7]=p7;
                    }
                }
            }
            weights_local[slot] = weight;
        }
        // All threads finish consuming the previous block sum before scratch
        // can be reused on the next iteration, including disabled clauses.
        __syncthreads();
    }
    #pragma unroll
    for (int slot = 0; slot < PerThread; ++slot) {
        int clause = clause_ids[slot];
        if (clause >= clauses) continue;
        weights[clause] = weights_local[slot];
        #pragma unroll
        for (int chunk = 0; chunk < Capacity; ++chunk) {
            if (chunk >= chunks) continue;
            #pragma unroll
            for (int bit = 0; bit < 8; ++bit)
                ta[((unsigned long long)clause * chunks + chunk) * 8 + bit] = plane[slot][chunk][bit];
        }
    }

}
#define TC_REGRESSION_SMALL_ARGS \
    unsigned *ta, int *weights, const unsigned *X, const int *indices, \
    const int *targets, const unsigned *seeds, const int *active, \
    const unsigned *literal, int start, int rows, int clauses, int chunks, \
    int T, int boost, int max_included, int weighted, unsigned filter, float inv_s
#define TC_REGRESSION_SMALL_VALUES \
    ta, weights, X, indices, targets, seeds, active, literal, start, rows, clauses, chunks, \
    T, boost, max_included, weighted, filter, inv_s
extern "C" __global__ void tc_regression_small1(TC_REGRESSION_SMALL_ARGS) {
    tc_regression_small_impl<1>(TC_REGRESSION_SMALL_VALUES);
}
extern "C" __global__ void tc_regression_small2(TC_REGRESSION_SMALL_ARGS) {
    tc_regression_small_impl<2>(TC_REGRESSION_SMALL_VALUES);
}
extern "C" __global__ void tc_regression_small4(TC_REGRESSION_SMALL_ARGS) {
    tc_regression_small_impl<4>(TC_REGRESSION_SMALL_VALUES);
}
extern "C" __global__ void tc_regression_small1x2(TC_REGRESSION_SMALL_ARGS) {
    tc_regression_small_impl<1, 2>(TC_REGRESSION_SMALL_VALUES);
}
extern "C" __global__ __launch_bounds__(1024, 1) void tc_regression_small2x2(TC_REGRESSION_SMALL_ARGS) {
    tc_regression_small_impl<2, 2>(TC_REGRESSION_SMALL_VALUES);
}
extern "C" __global__ void tc_regression_small4x2(TC_REGRESSION_SMALL_ARGS) {
    tc_regression_small_impl<4, 2>(TC_REGRESSION_SMALL_VALUES);
}
#undef TC_REGRESSION_SMALL_ARGS
#undef TC_REGRESSION_SMALL_VALUES

/* Resident online regression. One warp retains one or more
   clauses, with packed TA words split over its lanes. A double-buffered score
   reduction permits one grid barrier per ordered sample. */
template<int Words, int Slots, int Group>
__device__ void tc_regression_resident_impl(
    unsigned *ta, int *weights, const unsigned *X, const int *indices,
    const int *targets, const unsigned *seeds, const int *active,
    const unsigned *literal, int *partial, int start, int rows, int clauses,
    int chunks, int T, int boost, int max_included, int weighted,
    unsigned filter, float inv_s)
{
    auto grid = cooperative_groups::this_grid();
    const int lane = threadIdx.x & (Group - 1), lane32 = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned group_mask = (0xffffffffu >> (32 - Group)) << (lane32 & ~(Group - 1));
    int ids[Slots], w[Slots];
    bool enabled[Slots];
    unsigned plane[Slots][Words][8];
    unsigned lit[Words];
    __shared__ int scratch[32];
    __shared__ int broadcast_sum;
    #pragma unroll
    for (int word = 0; word < Words; ++word) {
        int chunk = lane + word * Group;
        lit[word] = chunk < chunks ? literal[chunk] & (chunk == chunks - 1 ? filter : 0xffffffffu) : 0u;
    }
    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        int clause = ((int)blockIdx.x * (blockDim.x / Group) + threadIdx.x / Group) * Slots + slot;
        ids[slot] = clause;
        bool valid = clause < clauses;
        enabled[slot] = valid && active[clause];
        w[slot] = valid && !lane ? weights[clause] : 0;
        #pragma unroll
        for (int word = 0; word < Words; ++word) {
            int chunk = lane + word * Group;
            #pragma unroll
            for (int bit = 0; bit < 8; ++bit)
                plane[slot][word][bit] = valid && chunk < chunks
                    ? ta[((unsigned long long)clause * chunks + chunk) * 8 + bit] : 0u;
        }
    }
    for (int sample = start; sample < start + rows; ++sample) {
        const unsigned *row = X + (unsigned long long)(unsigned)indices[sample] * chunks;
        bool hits[Slots];
        unsigned score = 0;
        #pragma unroll
        for (int slot = 0; slot < Slots; ++slot) {
            unsigned missing = 0;
            #pragma unroll
            for (int word = 0; word < Words; ++word) {
                int chunk = lane + word * Group;
                unsigned value = chunk < chunks ? row[chunk] : 0u;
                missing |= plane[slot][word][7] & lit[word] & ~value;
            }
            hits[slot] = __all_sync(group_mask, missing == 0u);
            if (!lane && enabled[slot] && hits[slot]) score += (unsigned)w[slot];
        }
        int block_score = tc_online2_block_sum<true>((int)score, scratch);
        volatile int *published = partial + (sample & 1) * gridDim.x;
        if (!threadIdx.x) published[blockIdx.x] = block_score;
        grid.sync();
        if (!warp) {
            unsigned total = 0;
            for (int panel = lane32; panel < gridDim.x; panel += 32)
                total += (unsigned)published[panel];
            int sum = tc_online2_warp_sum<true>((int)total);
            if (!lane32) broadcast_sum = sum;
        }
        __syncthreads();
        int prediction = max(0, min(T, broadcast_sum));
        int error = prediction - targets[indices[sample]];
        unsigned seed = seeds[sample];
        #pragma unroll
        for (int slot = 0; slot < Slots; ++slot) {
            int clause = ids[slot];
            bool hit = hits[slot];
            unsigned decision = 0;
            if (!lane && enabled[slot] && error) {
                float fraction = (float)error / (float)T;
                float probability = fraction * fraction;
                unsigned key = seed ^ (unsigned)(clause + 3) * 0x85ebca6bu;
                bool pass = tc_u01(tc_hash(key)) < probability || probability >= 1.f;
                if (weighted && hit &&
                    (tc_u01(tc_hash(key ^ 0xB5297A4Du)) < probability || probability >= 1.f)) {
                    if (error < 0) {
                        if (w[slot] != -1) w[slot] = (int)((unsigned)w[slot] + 1u);
                    } else if (w[slot] != 1) w[slot] = (int)((unsigned)w[slot] - 1u);
                }
                if (pass && (error < 0 || hit)) decision = 1u | (error < 0 ? 2u : 0u);
            }
            decision = __shfl_sync(group_mask, decision, 0, Group);
            if (!(decision & 1u)) continue;
            int local_includes = 0;
            #pragma unroll
            for (int word = 0; word < Words; ++word)
                local_includes += __popc(plane[slot][word][7] & (lane + word * Group == chunks - 1 ? filter : 0xffffffffu));
            int includes = __reduce_add_sync(group_mask, local_includes);
            #pragma unroll
            for (int word = 0; word < Words; ++word) {
                int chunk = lane + word * Group;
                if (!lit[word]) continue;
                unsigned value = row[chunk];
                unsigned p0=plane[slot][word][0], p1=plane[slot][word][1], p2=plane[slot][word][2], p3=plane[slot][word][3];
                unsigned p4=plane[slot][word][4], p5=plane[slot][word][5], p6=plane[slot][word][6], p7=plane[slot][word][7];
                if (decision & 2u) {
                    if (hit && includes <= max_included) {
                        if (boost) {
                            tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit[word] & value);
                            unsigned false_literals = lit[word] & ~value;
                            if (false_literals) tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,
                                false_literals & tc_fb(seed,0,clause,0,chunk,inv_s));
                        } else {
                            unsigned fb = tc_fb(seed,0,clause,0,chunk,inv_s);
                            tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit[word] & value & ~fb);
                            tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,lit[word] & ~value & fb);
                        }
                    } else tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,
                        lit[word] & tc_fb(seed,0,clause,0,chunk,inv_s));
                } else tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit[word] & ~value);
                plane[slot][word][0]=p0; plane[slot][word][1]=p1; plane[slot][word][2]=p2; plane[slot][word][3]=p3;
                plane[slot][word][4]=p4; plane[slot][word][5]=p5; plane[slot][word][6]=p6; plane[slot][word][7]=p7;
            }
        }
        // Each CTA's next publication uses the other score buffer. The next
        // grid barrier completes every current read before this buffer recurs.
    }
    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        int clause = ids[slot];
        if (clause >= clauses) continue;
        if (!lane) weights[clause] = w[slot];
        #pragma unroll
        for (int word = 0; word < Words; ++word) {
            int chunk = lane + word * Group;
            if (chunk >= chunks) continue;
            #pragma unroll
            for (int bit = 0; bit < 8; ++bit)
                ta[((unsigned long long)clause * chunks + chunk) * 8 + bit] = plane[slot][word][bit];
        }
    }
}
#define TC_REG_RES_ARGS unsigned *ta,int *weights,const unsigned *X,const int *indices,const int *targets,const unsigned *seeds,const int *active,const unsigned *literal,int *partial,int start,int rows,int clauses,int chunks,int T,int boost,int max_included,int weighted,unsigned filter,float inv_s
#define TC_REG_RES_VALUES ta,weights,X,indices,targets,seeds,active,literal,partial,start,rows,clauses,chunks,T,boost,max_included,weighted,filter,inv_s
extern "C" __global__ void tc_regression_resident4w2(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<2,1,4>(TC_REG_RES_VALUES);
}
extern "C" __global__ void tc_regression_resident8w1(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<1,1,8>(TC_REG_RES_VALUES);
}
extern "C" __global__ void tc_regression_resident8w2(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<2,1,8>(TC_REG_RES_VALUES);
}
extern "C" __global__ void tc_regression_resident8w4(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<4,1,8>(TC_REG_RES_VALUES);
}
extern "C" __global__ __launch_bounds__(256, 2) void tc_regression_resident8w7(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<7,1,8>(TC_REG_RES_VALUES);
}
extern "C" __global__ __launch_bounds__(256, 2) void tc_regression_resident8w8(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<8,1,8>(TC_REG_RES_VALUES);
}
extern "C" __global__ void tc_regression_resident16w1(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<1,1,16>(TC_REG_RES_VALUES);
}
extern "C" __global__ void tc_regression_resident16w2(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<2,1,16>(TC_REG_RES_VALUES);
}
extern "C" __global__ void tc_regression_resident16w4(TC_REG_RES_ARGS) {
    tc_regression_resident_impl<4,1,16>(TC_REG_RES_VALUES);
}
#undef TC_REG_RES_ARGS
#undef TC_REG_RES_VALUES
