// Packed Type I masks. This header is prepended to the Tensor CUDA module.
#ifndef TMU_TENSOR_PREFIX_RNG_CUH
#define TMU_TENSOR_PREFIX_RNG_CUH

extern "C" __device__ __forceinline__ unsigned tc_hash(unsigned);

namespace tmu_tensor_rng {

// MWC64X/32 multiplier and output scrambler by Sebastiano Vigna.
struct Mwc32 {
    unsigned digit, carry;
    static constexpr unsigned multiplier = 0xfff145f8u;

    __device__ __forceinline__ unsigned next()
    {
        unsigned result = digit ^ carry;
        unsigned long long product = (unsigned long long)multiplier * digit + carry;
        digit = (unsigned)product;
        carry = (unsigned)(product >> 32);
        return result;
    }
};

__device__ __forceinline__ Mwc32 seed_mwc(
    unsigned seed, unsigned cls, unsigned clause, unsigned sample, unsigned chunk)
{
    unsigned word = tc_hash(seed ^ cls * 0x9e3779b9u ^ clause * 0x85ebca6bu
                           ^ sample * 0xc2b2ae35u ^ chunk * 0x27d4eb2fu);
    unsigned carry = tc_hash(seed + cls * 0xbb67ae85u + clause * 0xd1b54a35u
                             + sample * 0x94d049bbu + chunk * 0x7f4a7c15u);
    return {word, 1u + __umulhi(carry, Mwc32::multiplier - 2u)};
}

// Each random word supplies the next comparison bit for all 32 literals.
__device__ __forceinline__ void mask_plane(
    unsigned word, unsigned &threshold, unsigned &equal, unsigned &below)
{
    unsigned target = 0u - (threshold >> 31);
    below |= equal & target & ~word;
    equal &= ~(target ^ word);
    threshold <<= 1;
}

template<typename Rng>
__device__ __forceinline__ unsigned mask_refine(
    Rng &rng, unsigned threshold, unsigned equal, unsigned below)
{
    if (threshold) {
        while (equal) {
            unsigned first = equal & (0u - equal);
            if (rng.next() < threshold) below |= first;
            equal ^= first;
        }
    }
    return below;
}

template<int Prefix, typename Rng>
__device__ __forceinline__ unsigned mask_sliced_tail(Rng rng, unsigned threshold)
{
    unsigned equal = 0xffffffffu, below = 0;
    #pragma unroll
    for (int plane = 0; plane < Prefix; ++plane)
        mask_plane(rng.next(), threshold, equal, below);
    return mask_refine(rng, threshold, equal, below);
}

template<typename Rng>
__device__ __forceinline__ unsigned mask_sliced_tail_s10(Rng rng, unsigned threshold)
{
    constexpr unsigned Cutoff = 0x199999a0u;
    if (threshold != Cutoff)
        return mask_sliced_tail<6>(rng, threshold);
    // The cutoff begins with 000110. The first three bits must be zero
    // to reach the cutoff, and both following bits must be set to tie.
    unsigned first = rng.next();
    unsigned second = rng.next();
    unsigned third = rng.next();
    unsigned fourth = rng.next();
    unsigned fifth = rng.next();
    unsigned sixth = rng.next();
    unsigned low = ~(first | second | third);
    unsigned high = fourth & fifth;
    return mask_refine(rng, Cutoff << 6, low & high & ~sixth, low & ~high);
}

}  // namespace tmu_tensor_rng

#endif
