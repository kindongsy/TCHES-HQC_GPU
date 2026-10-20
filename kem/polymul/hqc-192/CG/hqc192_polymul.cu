
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "gft_mul_vi.cu"
#include "btfy_ffft.cu"
#include "bitconversion.cu"
#include "encode.cu"
#include "gfmul_fft.cu"

#include "karat_mult.cuh"
#include "karat_mult_r16.cuh"

#define HQC_PARAM_N      35851
#define HQC_VEC_N_64     ((HQC_PARAM_N + 63) / 64)
#define HQC_INPUT_U64    576
#define HQC_INPUT_BYTES  (HQC_INPUT_U64 * 8)
#define HQC_OUTPUT_U64   576
#define HQC_OUTPUT_BYTES (HQC_OUTPUT_U64 * 8)

static __device__ __forceinline__
void karat_mult_4096_r16(uint64_t *C, const uint64_t *A, const uint64_t *B)
{
    uint64_t A_sw[64], B_sw[64];
    poly_swap((uint32_t *)A_sw, (const uint32_t *)A, 128);
    poly_swap((uint32_t *)B_sw, (const uint32_t *)B, 128);
    karat_mult_4096_r16_ns(C, A_sw, B_sw);
    poly_invswap((uint32_t *)C, 256);
}

__global__ void hqc192_polymul_kernel(uint8_t       *d_c,
                                      const uint8_t *d_a,
                                      const uint8_t *d_b)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    const uint64_t *a = (const uint64_t *)(d_a + (size_t)tid * HQC_INPUT_BYTES);
    const uint64_t *b = (const uint64_t *)(d_b + (size_t)tid * HQC_INPUT_BYTES);
    uint8_t  *c_out   = d_c + (size_t)tid * HQC_OUTPUT_BYTES;

    uint64_t c_unreduced[1152];
    memset(c_unreduced, 0, sizeof(c_unreduced));

    bmul2_4096_to_8192((uint8_t *)c_unreduced,
                       (const uint8_t *)a,
                       (const uint8_t *)b);

    const uint64_t *a_poly = a, *b_poly = b;
    const uint64_t *a_rem  = a + 512, *b_rem = b + 512;

    uint64_t tmp[128];

    karat_mult_4096_r16(tmp, a_rem, b_rem);
    for (int j = 0; j < 128; j++) c_unreduced[1024 + j] ^= tmp[j];

    for (int i = 0; i < 512; i += 64) {
        karat_mult_4096_r16(tmp, a_poly + i, b_rem);
        for (int j = 0; j < 128; j++) c_unreduced[512 + i + j] ^= tmp[j];

        karat_mult_4096_r16(tmp, b_poly + i, a_rem);
        for (int j = 0; j < 128; j++) c_unreduced[512 + i + j] ^= tmp[j];
    }

    reduce_gpu((uint64_t *)c_out, c_unreduced);
}
