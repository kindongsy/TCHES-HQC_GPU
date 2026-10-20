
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

#define HQC_PARAM_N      17669
#define HQC_VEC_N_64     ((HQC_PARAM_N + 63) / 64)
#define HQC_INPUT_U64    280
#define HQC_INPUT_BYTES  (HQC_INPUT_U64 * 8)
#define HQC_OUTPUT_U64   280
#define HQC_OUTPUT_BYTES (HQC_OUTPUT_U64 * 8)

#define HQC_WARP_WS_U64    2192
#define HQC_WARP_WS_BYTES  (HQC_WARP_WS_U64 * 8)

__global__ void hqc128_polymul_kernel(uint8_t       *d_c,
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
    uint64_t *tmp0        = ws + 560;
    uint64_t *tmp1        = ws + 608;
    uint32_t *a_u32       = (uint32_t *)(ws + 656);
    uint32_t *b_u32       = (uint32_t *)(ws + 1168);
    uint32_t *d_scratch   = (uint32_t *)(ws + 1680);

    const uint64_t *a     = (const uint64_t *)(d_a + (size_t)warp_id * HQC_INPUT_BYTES);
    const uint64_t *b     = (const uint64_t *)(d_b + (size_t)warp_id * HQC_INPUT_BYTES);
    uint8_t        *c_out = d_c + (size_t)warp_id * HQC_OUTPUT_BYTES;

    for (int i = (int)lane; i < 560; i += 32) c_unreduced[i] = 0ULL;
    __syncwarp();

    bmul2_2048_to_4096_warp((uint8_t *)c_unreduced,
                            (const uint8_t *)a,
                            (const uint8_t *)b,
                            a_u32, b_u32, d_scratch);

    const uint64_t *a_poly = a, *b_poly = b;
    const uint64_t *a_rem  = a + 256, *b_rem = b + 256;
    uint64_t *karat_ws     = (uint64_t *)d_scratch;

    karat_mult_1536_r16_warp(c_unreduced + 512, a_rem, b_rem, karat_ws);

    for (int i = 0; i < 240; i += 24) {
        karat_mult_1536_r16_dual_warp(
            tmp0, a_poly + i, b_rem,
            tmp1, b_poly + i, a_rem,
            karat_ws);
        for (unsigned j = lane; j < 48; j += 32) {
            c_unreduced[256 + i + j] ^= tmp0[j] ^ tmp1[j];
        }
        __syncwarp();
    }

    {
        const int i = 240;
        karat_mult_1024_r16_pair_warp(
            tmp0, a_poly + i, b_rem,
            tmp1, b_poly + i, a_rem,
            karat_ws);
        if (lane < 32) {
            c_unreduced[256 + i + lane] ^= tmp0[lane] ^ tmp1[lane];
        }
        __syncwarp();
    }

    {
        const uint64_t *a_h    = a_poly + 240, *b_h    = b_poly + 240;
        const uint64_t *a_rem2 = a_rem  + 16,  *b_rem2 = b_rem  + 16;
        uint64_t *out_a0 = tmp0;
        uint64_t *out_b0 = tmp0 + 16;
        uint64_t *out_a1 = tmp0 + 32;
        uint64_t *out_b1 = tmp1;
        karat_mult_512_r16_quad_warp(
            out_a0, a_h + 0, b_rem2,
            out_b0, b_h + 0, a_rem2,
            out_a1, a_h + 8, b_rem2,
            out_b1, b_h + 8, a_rem2,
            karat_ws);
        if (lane < 24) {
            uint64_t v = 0;
            if (lane < 16) {
                v ^= out_a0[lane] ^ out_b0[lane];
            }
            if (lane >= 8) {
                int l2 = lane - 8;
                v ^= out_a1[l2] ^ out_b1[l2];
            }
            c_unreduced[512 + lane] ^= v;
        }
        __syncwarp();
    }

    {
        const int vec_n = 277;
        const int shift = 17669 & 0x3F;
        const int inv_shift = 64 - shift;
        uint64_t *o_out = (uint64_t *)c_out;
        for (int i = (int)lane; i < vec_n; i += 32) {
            int high_idx = i + vec_n - 1;
            uint64_t r     = c_unreduced[high_idx] >> shift;
            uint64_t carry = c_unreduced[high_idx + 1] << inv_shift;
            uint64_t v = c_unreduced[i] ^ r ^ carry;
            if (i == vec_n - 1) {
                v &= (1ULL << (17669 % 64)) - 1;
            }
            o_out[i] = v;
        }
    }
    __syncwarp();
}
