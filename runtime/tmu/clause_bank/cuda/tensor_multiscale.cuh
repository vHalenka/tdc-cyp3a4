extern "C" {
__global__ void tc_ms_mask_weights(
        const int *weights, const int *active, int *masked, int count) {
    int index = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (index < count) masked[index] = active[index] ? weights[index] : 0;
}

__global__ void tc_ms_add_sums(int *dst, const int *src, int count) {
    int index = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (index < count) dst[index] += src[index];
}
}
