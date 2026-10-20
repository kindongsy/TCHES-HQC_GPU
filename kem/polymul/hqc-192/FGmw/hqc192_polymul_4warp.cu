
#include <cuda_runtime.h>
#include <stdint.h>

static inline cudaError_t launch_4warp(uint8_t *d_c, const uint8_t *d_a,
                                       const uint8_t *d_b, int N, cudaStream_t s)
{
    hqc192_polymul_mw_kernel<4><<<N, 128, HQC_4W_BLK_WS_BYTES, s>>>(d_c, d_a, d_b);
    return cudaGetLastError();
}
