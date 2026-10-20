
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "hqc128_polymul_cross2warp.cu"
#include "hqc128_polymul_4warp.cu"

#define DUAL_PATH_THRESHOLD_V2  256

static inline cudaError_t hqc128_polymul_dispatch(
    uint8_t       *d_c,
    const uint8_t *d_a,
    const uint8_t *d_b,
    int            N,
    cudaStream_t   stream = 0)
{
    if (N <= DUAL_PATH_THRESHOLD_V2) {
        const int grid  = N;
        const int block = 128;
        hqc128_polymul_4warp_kernel<<<grid, block, HQC_4W_BLK_WS_BYTES, stream>>>(
            d_c, d_a, d_b);
    } else {
        const int grid  = N;
        const int block = 64;
        hqc128_polymul_cross2warp_kernel<<<grid, block, HQC_BLK_WS_BYTES, stream>>>(
            d_c, d_a, d_b);
    }
    return cudaGetLastError();
}

static inline void hqc128_polymul_dispatch_init(void)
{
    cudaDeviceSetLimit(cudaLimitStackSize, 65536);
    cudaFuncSetAttribute(hqc128_polymul_4warp_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    cudaFuncSetAttribute(hqc128_polymul_cross2warp_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
}
