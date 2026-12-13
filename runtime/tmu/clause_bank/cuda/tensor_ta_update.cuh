/* Generic saturating updates of 32 packed automata with disjoint directions.
 * Layout is [word][state bit]. For Bits divisible by four, words must have the
 * natural 16-byte vector alignment provided by flat packed Tensor-bank storage.
 * increment & decrement must be zero: each automaton moves in one direction.
 */
#ifndef TMU_TENSOR_TA_UPDATE_CUH
#define TMU_TENSOR_TA_UPDATE_CUH
#ifdef __CUDACC__
#include <vector_types.h>
#include <vector_functions.h>
#endif

template<int Bits>
__device__ __forceinline__ void tc_update_disjoint(unsigned *words,unsigned increment,unsigned decrement)
{
    static_assert(Bits>=1&&Bits<=16,"Packed TA state width must be in [1,16]");
    unsigned values[Bits];
    if(Bits%4==0){
        const uint4 *vectors=(const uint4*)words;
        #pragma unroll
        for(int i=0;i<Bits/4;++i){
            uint4 value=vectors[i];
            values[i*4]=value.x;values[i*4+1]=value.y;values[i*4+2]=value.z;values[i*4+3]=value.w;
        }
    }else{
        #pragma unroll
        for(int bit=0;bit<Bits;++bit)values[bit]=words[bit];
    }
    unsigned up=increment,down=decrement;
    #pragma unroll
    for(int bit=0;bit<Bits;++bit){
        unsigned value=values[bit];values[bit]=value^up^down;
        up&=value;down&=~value;
    }
    #pragma unroll
    for(int bit=0;bit<Bits;++bit)values[bit]=(values[bit]|up)&~down;
    if(Bits%4==0){
        uint4 *vectors=(uint4*)words;
        #pragma unroll
        for(int i=0;i<Bits/4;++i)vectors[i]=make_uint4(values[i*4],values[i*4+1],values[i*4+2],values[i*4+3]);
    }else{
        #pragma unroll
        for(int bit=0;bit<Bits;++bit)words[bit]=values[bit];
    }
}
#endif
