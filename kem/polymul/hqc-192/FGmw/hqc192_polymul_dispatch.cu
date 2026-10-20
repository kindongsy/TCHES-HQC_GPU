#include "hqc192_polymul_cross2warp.cu"
#include "hqc192_polymul_4warp.cu"

#ifndef DUAL_PATH_THRESHOLD_V2
#define DUAL_PATH_THRESHOLD_V2 256
#endif

static inline cudaError_t hqc192_polymul_dispatch(uint8_t *d_c, const uint8_t *d_a,
                                                     const uint8_t *d_b, int N, cudaStream_t s)
{
    if (N <= DUAL_PATH_THRESHOLD_V2) return launch_4warp(d_c, d_a, d_b, N, s);
    return launch_cross2warp(d_c, d_a, d_b, N, s);
}

static inline void hqc192_polymul_dispatch_init(void)
{
    cudaFuncSetAttribute((const void *)hqc192_polymul_mw_kernel<4>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
    cudaFuncSetAttribute((const void *)hqc192_polymul_mw_kernel<2>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
}
