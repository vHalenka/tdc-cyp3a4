/* Exact ordered online training for resident cooperative grids. The runtime
   checks actual compiled occupancy and bounds the number of examples per
   launch. All automata, weights and RNG keys keep their original class IDs. */
#include <cooperative_groups.h>

template<bool HardwareReduce>
__device__ __forceinline__ int tc_online2_warp_sum(int value)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (HardwareReduce) return __reduce_add_sync(0xffffffffu,value);
#endif
    for (int d = 16; d; d >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, d);
    return value;
}

template<bool HardwareReduce=false>
__device__ __forceinline__ int tc_online2_sum_to_leader(int value, int *scratch)
{
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    value=tc_online2_warp_sum<HardwareReduce>(value);
    if (!lane) scratch[warp] = value;
    __syncthreads();
    value = threadIdx.x < (blockDim.x >> 5) ? scratch[lane] : 0;
    if (!warp) {
        value=tc_online2_warp_sum<HardwareReduce>(value);
    }
    return value; // The caller consumes only thread zero's result.
}

// Regression consumers use the result in every lane.
template<bool HardwareReduce=false>
__device__ __forceinline__ int tc_online2_block_sum(int value, int *scratch)
{
    int sum = tc_online2_sum_to_leader<HardwareReduce>(value, scratch);
    if (threadIdx.x == 0) scratch[0] = sum;
    __syncthreads();
    return scratch[0];
}

template<int StaticBits>
__device__ __forceinline__ unsigned tc_online2_update_word(
    unsigned *base, int bits, unsigned lit, unsigned x, int type_i,
    int fired, int includes, int max_included, int boost,
    unsigned seed, int cls, int clause, int chunk, float inv_s)
{
    if (StaticBits == 8) {
        uint4 lo = *reinterpret_cast<uint4 *>(base);
        uint4 hi = *reinterpret_cast<uint4 *>(base + 4);
        unsigned p0=lo.x, p1=lo.y, p2=lo.z, p3=lo.w;
        unsigned p4=hi.x, p5=hi.y, p6=hi.z, p7=hi.w;
        if (type_i) {
            if (fired && includes <= max_included) {
                if (boost) {
                    unsigned false_literals = lit & ~x;
                    tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit & x);
                    if (false_literals) {
                        unsigned fb = tc_fb(seed,cls,clause,0,chunk,inv_s);
                        tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,false_literals & fb);
                    }
                } else {
                    unsigned fb = tc_fb(seed,cls,clause,0,chunk,inv_s);
                    tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit & x & ~fb);
                    tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,lit & ~x & fb);
                }
            } else {
                unsigned fb = tc_fb(seed,cls,clause,0,chunk,inv_s);
                tc_dec8(p0,p1,p2,p3,p4,p5,p6,p7,lit & fb);
            }
        } else {
            tc_inc8(p0,p1,p2,p3,p4,p5,p6,p7,lit & ~x);
        }
        // Explicit vector stores preserve the existing eight-bit layout.
        *reinterpret_cast<uint4 *>(base) = make_uint4(p0,p1,p2,p3);
        *reinterpret_cast<uint4 *>(base + 4) = make_uint4(p4,p5,p6,p7);
        return p7;
    } else {
        unsigned plane[16];
        for (int b=0; b<bits; ++b) plane[b]=base[b];
        if (type_i) {
            if (fired && includes <= max_included) {
                if (boost) {
                    unsigned false_literals = lit & ~x;
                    tc_inc(plane,lit & x,bits);
                    if (false_literals)
                        tc_dec(plane,false_literals & tc_fb(seed,cls,clause,0,chunk,inv_s),bits);
                } else {
                    unsigned fb=tc_fb(seed,cls,clause,0,chunk,inv_s);
                    tc_inc(plane,lit & x & ~fb,bits);
                    tc_dec(plane,lit & ~x & fb,bits);
                }
            } else {
                tc_dec(plane,lit & tc_fb(seed,cls,clause,0,chunk,inv_s),bits);
            }
        } else {
            tc_inc(plane,lit & ~x,bits);
        }
        for (int b=0; b<bits; ++b) base[b]=plane[b];
        return plane[bits-1];
    }
}

#define TC_ONLINE_PARAMETERS \
    const unsigned long long *ta_ptrs, int *weights, const unsigned *X, \
    const int *indices, const int *targets, const int *negatives, \
    const unsigned *seeds, const int *active, const unsigned *literal, \
    unsigned *masks, int *match_counts, int *included_counts, \
    unsigned char *fired, int *partial, int *sums, int *selected, \
    int rows, int clauses, int slots, int chunks, int bits, int T, \
    int blocks_per_class, int boost, int max_included, int weighted, \
    float inv_s, float type_i_p, float type_ii_p, \
    int do_type_i, int do_type_ii, int confidence, unsigned filter

#define TC_ONLINE_ARGUMENTS \
    ta_ptrs,weights,X,indices,targets,negatives,seeds,active,literal, \
    masks,match_counts,included_counts,fired,partial,sums,selected, \
    rows,clauses,slots,chunks,bits,T,blocks_per_class,boost,max_included,weighted, \
    inv_s,type_i_p,type_ii_p,do_type_i,do_type_ii,confidence,filter

__device__ __forceinline__ unsigned tc_online_clause_failed(unsigned failed)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_or_sync(0xffffffffu,failed);
#else
    for (int d=16; d; d>>=1) failed |= __shfl_xor_sync(0xffffffffu,failed,d);
    return failed;
#endif
}

template<int Shift, unsigned Mask>
__device__ __forceinline__ unsigned tc_online_clause_transpose(unsigned value, int lane)
{
    unsigned other=__shfl_xor_sync(0xffffffffu,value,Shift);
    return lane & Shift ? (value & ~Mask) | ((other & ~Mask) >> Shift)
                        : (value & Mask) | ((other & Mask) << Shift);
}

extern "C" __global__ void tc_online_clause_pack(const unsigned *masks,
    unsigned *packed, int clauses, int slots, int chunks)
{
    size_t tile=(size_t)blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    int groups=(clauses+31)/32;
    size_t group=tile/chunks;
    if (group >= (size_t)slots*groups) return;
    int lane=threadIdx.x&31, chunk=tile%chunks;
    int clause=(group%groups)*32+lane;
    size_t id=(group/groups)*clauses+clause;
    unsigned value=clause<clauses ? masks[id*chunks+chunk] : 0u;
    unsigned included=tc_online_clause_failed(value);
    value=tc_online_clause_transpose<1,0x55555555u>(value,lane);
    value=tc_online_clause_transpose<2,0x33333333u>(value,lane);
    value=tc_online_clause_transpose<4,0x0f0f0f0fu>(value,lane);
    value=tc_online_clause_transpose<8,0x00ff00ffu>(value,lane);
    value=tc_online_clause_transpose<16,0x0000ffffu>(value,lane);
    unsigned *table=packed+group*chunks*33;
    table[(size_t)chunk*32+lane]=value;
    if (!lane) table[(size_t)chunks*32+chunk]=included;
}

__device__ __forceinline__ unsigned tc_online_clause_missing(const unsigned *table,
    const unsigned *x, int chunks, int lane, int stride, unsigned valid)
{
    unsigned failed=0;
    for (int k=lane; k<chunks && failed!=valid; k+=stride) {
        const unsigned *words=table+(size_t)k*32;
        unsigned missing=table[(size_t)chunks*32+k] & ~x[k];
        while (missing && failed!=valid) {
            failed |= words[__ffs(missing)-1];
            missing &= missing-1u;
        }
    }
    return failed;
}

template<int StaticBits, bool CacheInput=false, bool FixedClauses=CacheInput, bool ClausePacked=false,
         bool PrefetchWeight=false, bool RegisterHits=false>
__device__ __forceinline__ void tc_online2_pair_epoch_impl(TC_ONLINE_PARAMETERS)
{
    __shared__ int scratch[32];
    __shared__ unsigned rejected[ClausePacked ? 32 : 1];
    const int lane=threadIdx.x & 31, warp=threadIdx.x >> 5;
    const int warps=blockDim.x >> 5;
    const int pair_slot=blockIdx.x / blocks_per_class;
    const int group=blockIdx.x % blocks_per_class;
    const int clause0=group * warps + warp;
    const int stride=blocks_per_class * warps;
    const int clause_groups=(clauses+31)/32;
    const int groups_per_block=(clause_groups+blocks_per_class-1)/blocks_per_class;
    const unsigned group_warps=groups_per_block<=warps
        ? 1u<<(31-__clz(warps/groups_per_block)) : 1u;
    // Cooperative matching owns its index in the otherwise unused count slot.
    unsigned *index=ClausePacked ? reinterpret_cast<unsigned *>(match_counts) : nullptr;
    unsigned literal0=0, literal1=0, active_classes=0;
    if (CacheInput) {
        // The register cache covers only immutable literal and input words.
        // Only the fixed-clause variant also caches per-class activity.
        if (chunks>64 || (FixedClauses && (slots>32 || clauses>stride))) return;
        literal0=lane<chunks ? literal[lane] : 0;
        literal1=lane+32<chunks ? literal[lane+32] : 0;
        if (lane==chunks-1) literal0 &= filter;
        if (lane+32==chunks-1) literal1 &= filter;
        if (FixedClauses)
            active_classes=__ballot_sync(0xffffffffu,
                lane<slots && clause0<clauses && active[lane*clauses+clause0]);
    }
    if (StaticBits) bits=StaticBits;
    const bool limited=max_included<(chunks-1)*32+__popc(filter);
    // Tagged clause-major schedules keep a class on the same block group
    // across adjacent samples, even when its feedback role changes.
    const bool planned_slots=!ClausePacked && rows>0 && slots<=(1<<30)
        && ((unsigned)targets[0] & 0x40000000u);
    auto grid=cooperative_groups::this_grid();
    for (int step=0; step<rows; ++step) {
        const unsigned scheduled=(unsigned)targets[step];
        int target=planned_slots ? (int)(scheduled & 0x3fffffffu) : (int)scheduled;
        int negative=negatives[step];
        int logical_slot=pair_slot ^ (planned_slots ? (int)(scheduled >> 31) : 0);
        int cls=logical_slot ? negative : target;
        bool present=cls >= 0 && cls < slots && (!logical_slot || negative != target);
        if (present && ta_ptrs[cls] == 0ull) present=false;
        const unsigned *x=X + (unsigned long long)(unsigned)indices[step] * chunks;
        unsigned x0=0, x1=0;
        if (CacheInput) {
            x0=lane<chunks ? x[lane] : 0;
            x1=lane+32<chunks ? x[lane+32] : 0;
        }
        int local_score=0;
        // Clause-major feedback walks the same ordered clauses as matching.
        const bool keep_hits=RegisterHits && (clauses+stride-1)/stride<=32;
        unsigned hit_mask=0;
        int position=0;
        if (ClausePacked && group_warps>1) {
            // Spread each live group across spare warps before combining its
            // rejected clauses. The feedback work keeps its existing mapping.
            int tile=group+(warp/group_warps)*blocks_per_class;
            int first=tile*32, remaining=clauses-first;
            unsigned failed=0;
            if (present && remaining>0) {
                unsigned valid=remaining>=32 ? 0xffffffffu : (1u<<remaining)-1u;
                const unsigned *table=index+((size_t)cls*clause_groups+tile)*chunks*33;
                failed=tc_online_clause_missing(table,x,chunks,(warp%group_warps)*32+lane,
                                                group_warps*32,valid);
            }
            unsigned local_fail=tc_online_clause_failed(failed);
            if (!lane) rejected[warp]=local_fail;
            __syncthreads();
            if (present && remaining>0 && warp%group_warps==0) {
                failed=tc_online_clause_failed((unsigned)lane<group_warps ? rejected[warp+lane] : 0u);
                if (lane<remaining) {
                    int id=cls*clauses+first+lane;
                    bool hit=((failed>>lane)&1u)==0;
                    fired[id]=(unsigned char)hit;
                    if (hit && active[id]) local_score=weights[id];
                }
                local_score=tc_online2_warp_sum<true>(local_score);
            }
        } else if (ClausePacked) {
            for (int tile=group+warp*blocks_per_class; present && tile<clause_groups; tile+=stride) {
                int first=tile*32;
                int remaining=clauses-first;
                unsigned valid=remaining>=32 ? 0xffffffffu : (1u<<remaining)-1u;
                const unsigned *table=index+((size_t)cls*clause_groups+tile)*chunks*33;
                unsigned failed=tc_online_clause_missing(table,x,chunks,lane,32,valid);
                failed=tc_online_clause_failed(failed);
                if (lane<remaining) {
                    int id=cls*clauses+first+lane;
                    bool hit=((failed>>lane)&1u)==0;
                    fired[id]=(unsigned char)hit;
                    if (hit && active[id]) local_score+=weights[id];
                }
            }
            local_score=tc_online2_warp_sum<true>(local_score);
        } else {
            for (int clause=clause0; present && clause<clauses; clause+=stride,++position) {
                int id=cls*clauses+clause;
                const unsigned *mask=masks+(unsigned long long)(unsigned)id*chunks;
                int weight=0;
                if (PrefetchWeight && !lane)
                    asm volatile ("ld.global.u32 %0, [%1];"
                                  : "=r"(weight) : "l"(weights+id) : "memory");
                unsigned mismatch=0;
                if (CacheInput) {
                    if (lane<chunks) mismatch |= mask[lane] & ~x0;
                    if (lane+32<chunks) mismatch |= mask[lane+32] & ~x1;
                } else {
                    for (int k=lane; k<chunks; k+=32)
                        mismatch |= mask[k] & ~x[k];
                }
                // Missing class banks were already excluded by present.
                int hit=__all_sync(0xffffffffu,mismatch == 0);
                if (!lane) {
                    if (keep_hits) hit_mask |= (unsigned)hit << position;
                    else fired[id]=(unsigned char)hit;
                    if (hit) local_score += PrefetchWeight ? weight : weights[id];
                }
            }
        }
        // Matching has already accumulated each warp's votes in lane zero.
        if (!lane) scratch[warp]=local_score;
        __syncthreads();
        int block_score=0;
        if (!warp) block_score=tc_online2_warp_sum<CacheInput>(lane<warps ? scratch[lane] : 0);
        if (!threadIdx.x) {
            // The low word counts arriving blocks. Every add contributes
            // exactly one arrival and adds a signed score modulo 2^32 in
            // the high word. The low word cannot overflow within a grid.
            auto *accumulator=reinterpret_cast<unsigned long long *>(sums)+pair_slot;
            unsigned long long contribution=(static_cast<unsigned long long>(
                static_cast<unsigned>(block_score))<<32) | 1ull;
            unsigned long long previous=atomicAdd(accumulator,contribution);
            if (static_cast<unsigned>(previous)+1u==static_cast<unsigned>(blocks_per_class)) {
                int score=static_cast<int>(static_cast<unsigned>((previous+contribution)>>32));
                float up=tc_feedback_probability(score,T,cls==target ? 1 : 2,confidence);
                partial[pair_slot]=__float_as_int(up);
                if (selected) selected[2*step+logical_slot]=score;
                atomicExch(accumulator,0ull);
            }
        }
        grid.sync();

        if (selected && negative == target && !blockIdx.x && !threadIdx.x)
            selected[2*step+1]=selected[2*step];

        const unsigned seed=seeds[step];
        const int role=cls==target ? 1 : 2;
        const float up=__int_as_float(partial[pair_slot]);
        position=0;
        for (int clause=clause0; present && up!=0.f && clause<clauses; clause+=stride,++position) {
            int id=cls*clauses+clause;
            if (FixedClauses ? !(active_classes & (1u << cls)) : !active[id]) continue;
            unsigned packed=0;
            if (!lane) {
                int hit=keep_hits ? (hit_mask >> position) & 1 : fired[id] != 0;
                if (weighted && hit) {
                    unsigned wh=tc_hash(seed ^ 0xB5297A4Du ^ (unsigned)(cls+1)*0x9e3779b9u ^
                        (unsigned)(clause+1)*0x85ebca6bu ^ 0xc2b2ae35u);
                    if (up>=1.f || tc_u01(wh)<up) {
                        int w=weights[id];
                        if (role == 1) { if (w != -1) ++w; }
                        else { if (w != 1) --w; }
                        weights[id]=w;
                    }
                }
                int positive=clause<(clauses>>1);
                int type_i=role == 1 ? positive : !positive;
                if (type_i ? do_type_i : (do_type_ii && hit)) {
                    float gate=up*(type_i ? type_i_p : type_ii_p);
                    unsigned h=tc_hash(seed ^ (unsigned)(cls+1)*0x9e3779b9u ^
                        (unsigned)(clause+3)*0x85ebca6bu ^ 0xc2b2ae35u);
                    if (gate>=1.f || tc_u01(h)<gate)
                        packed=1u | (type_i ? 2u : 0u) | (hit ? 4u : 0u);
                }
            }
            packed=__shfl_sync(0xffffffffu,packed,0);
            if (!(packed & 1u)) continue;
            unsigned *ta=(unsigned *)ta_ptrs[cls];
            int includes=limited ? included_counts[id] : 0, inc=0;
            // Cached geometry has at most two chunks per lane.
            #pragma unroll (CacheInput ? 2 : 1)
            for (int k=lane; k<(CacheInput ? 64 : chunks); k+=32) {
                if (CacheInput && k>=chunks) continue;
                unsigned lit=CacheInput ? (k<32 ? literal0 : literal1) : literal[k];
                if (!CacheInput && k == chunks-1) lit &= filter;
                unsigned *base=ta+((unsigned long long)(unsigned)clause*chunks+k)*bits;
                if (ClausePacked) {
                    unsigned old=base[bits-1];
                    unsigned action=lit ? tc_online2_update_word<(StaticBits)>(
                        base,bits,lit,CacheInput ? (k<32 ? x0 : x1) : x[k],
                        (packed & 2u)!=0,(packed & 4u)!=0,includes,max_included,boost,
                        seed,cls,clause,k,inv_s) : old;
                    if (k==chunks-1) action &= filter;
                    if (limited) inc += __popc(action);
                    unsigned added=(action & ~old) & lit;
                    unsigned changed=(old ^ action) & lit;
                    if (changed) {
                        unsigned *table=index+((size_t)cls*clause_groups+clause/32)*chunks*33;
                        // The summary is conservative. Stale set bits can only add work.
                        if (added) atomicOr(table+(size_t)chunks*32+k,added);
                        unsigned *words=table+(size_t)k*32;
                        const unsigned bit=1u<<(clause&31);
                        while (changed) {
                            atomicXor(words+__ffs(changed)-1,bit);
                            changed &= changed-1u;
                        }
                    }
                    continue;
                }
                unsigned action=lit ? tc_online2_update_word<StaticBits>(
                    base,bits,lit,CacheInput ? (k<32 ? x0 : x1) : x[k],
                    (packed & 2u)!=0,(packed & 4u)!=0,includes,max_included,boost,
                    seed,cls,clause,k,inv_s) : base[bits-1];
                if (k == chunks-1) action &= filter;
                if (limited) inc += __popc(action);
                action &= CacheInput ? lit : literal[k];
                masks[(unsigned long long)(unsigned)id*chunks+k]=action;
            }
            if (limited) {
                inc=tc_online2_warp_sum<CacheInput>(inc);
                if (!lane) included_counts[id]=inc;
            }
        }
        // A planned match reads untouched state or words written by the same
        // threads. The next score barrier separates it from earlier updates.
        // Untagged and packed launches still need the post-feedback barrier.
        if (!planned_slots) grid.sync();
    }
}

extern "C" __global__ void tc_online_pair_epoch8_2barriers(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<8>(TC_ONLINE_ARGUMENTS); }

extern "C" __global__ void tc_online_pair_epoch_2barriers(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<0>(TC_ONLINE_ARGUMENTS); }

extern "C" __global__ void tc_online_pair_epoch8_input_cache(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<8,true>(TC_ONLINE_ARGUMENTS); }

extern "C" __global__ void tc_online_pair_epoch8_strided_input_cache(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<8,true,false>(TC_ONLINE_ARGUMENTS); }

extern "C" __global__ void tc_online_pair_epoch8_strided_prefetch(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<8,true,false,false,true>(TC_ONLINE_ARGUMENTS); }

extern "C" __global__ void tc_online_pair_epoch8_strided_register_hits(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<8,true,false,false,true,true>(TC_ONLINE_ARGUMENTS); }

extern "C" __global__ void tc_online_pair_epoch8_clause_packed(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<8,false,false,true>(TC_ONLINE_ARGUMENTS); }

extern "C" __global__ void tc_online_pair_epoch8_clause_packed_cache(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<8,true,false,true>(TC_ONLINE_ARGUMENTS); }

extern "C" __global__ void tc_online_pair_epoch_clause_packed(TC_ONLINE_PARAMETERS)
{ tc_online2_pair_epoch_impl<0,false,false,true>(TC_ONLINE_ARGUMENTS); }

#undef TC_ONLINE_ARGUMENTS
#undef TC_ONLINE_PARAMETERS
