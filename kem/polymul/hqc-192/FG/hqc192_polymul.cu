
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

#include "bc_warp_hqc3.cuh"
#include "bmul_warp_hqc3.cuh"
#include "karat_mult_r16.cuh"

#define HQC_PARAM_N      35851
#define HQC_VEC_N_64     ((HQC_PARAM_N + 63) / 64)
#define HQC_INPUT_U64    576
#define HQC_INPUT_BYTES  (HQC_INPUT_U64 * 8)
#define HQC_OUTPUT_U64   576
#define HQC_OUTPUT_BYTES (HQC_OUTPUT_U64 * 8)

#define HQC_WARP_WS_U64    4224
#define HQC_WARP_WS_BYTES  (HQC_WARP_WS_U64 * 8)

__global__ void hqc192_polymul_kernel(uint8_t       *d_c,
                                      const uint8_t *d_a,
                                      const uint8_t *d_b)
{
    extern __shared__ uint64_t s_workspace[];
    const unsigned lane          = threadIdx.x & 31u;
    const unsigned warp_in_block = threadIdx.x >> 5;
    const unsigned warps_per_blk = blockDim.x  >> 5;
    const unsigned warp_id       = blockIdx.x * warps_per_blk + warp_in_block;

    uint64_t *ws          = s_workspace + warp_in_block * HQC_WARP_WS_U64;
    uint64_t *c_unreduced = ws;
    uint32_t *a_u32       = (uint32_t *)(ws + 1152);
    uint32_t *b_u32       = (uint32_t *)(ws + 2176);
    uint32_t *d_scratch   = (uint32_t *)(ws + 3200);

    const uint64_t *a     = (const uint64_t *)(d_a + (size_t)warp_id * HQC_INPUT_BYTES);
    const uint64_t *b     = (const uint64_t *)(d_b + (size_t)warp_id * HQC_INPUT_BYTES);
    uint8_t        *c_out = d_c + (size_t)warp_id * HQC_OUTPUT_BYTES;

    for (int i = 1024 + (int)lane; i < 1152; i += 32) c_unreduced[i] = 0ULL;
    __syncwarp();

    bmul2_4096_to_8192_warp((uint8_t *)c_unreduced,
                            (const uint8_t *)a, (const uint8_t *)b,
                            a_u32, b_u32, d_scratch);
    __syncwarp();

    const uint64_t *a_poly = a, *b_poly = b;
    const uint64_t *a_rem  = a + 512, *b_rem = b + 512;
    uint64_t *kws  = (uint64_t *)a_u32;
    uint64_t *ktmp = (uint64_t *)b_u32;

    karat_mult_4096_r16_warp(ktmp, a_rem, b_rem, kws);
    for (int j = (int)lane; j < 128; j += 32) c_unreduced[1024 + j] ^= ktmp[j];
    __syncwarp();

    for (int i = 0; i < 512; i += 64) {
        karat_mult_4096_r16_warp(ktmp, a_poly + i, b_rem, kws);
        for (int j = (int)lane; j < 128; j += 32) c_unreduced[512 + i + j] ^= ktmp[j];
        __syncwarp();
        karat_mult_4096_r16_warp(ktmp, b_poly + i, a_rem, kws);
        for (int j = (int)lane; j < 128; j += 32) c_unreduced[512 + i + j] ^= ktmp[j];
        __syncwarp();
    }

    {
        const int vec_n = 561;
        const int shift = 35851 & 0x3F;
        const int inv_shift = 64 - shift;
        uint64_t *o = (uint64_t *)c_out;
        for (int i = (int)lane; i < vec_n; i += 32) {
            int hi = i + vec_n - 1;
            uint64_t r     = c_unreduced[hi] >> shift;
            uint64_t carry = c_unreduced[hi + 1] << inv_shift;
            uint64_t v = c_unreduced[i] ^ r ^ carry;
            if (i == vec_n - 1) v &= (1ULL << (35851 % 64)) - 1;
            o[i] = v;
        }
    }
    __syncwarp();
}
