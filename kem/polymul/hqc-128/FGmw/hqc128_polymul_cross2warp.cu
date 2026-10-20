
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
#define HQC_INPUT_U64    280
#define HQC_INPUT_BYTES  (HQC_INPUT_U64 * 8)
#define HQC_OUTPUT_U64   280
#define HQC_OUTPUT_BYTES (HQC_OUTPUT_U64 * 8)

#define HQC_W0_WS_U64    2192
#define HQC_W1_HELP_U64  384
#define HQC_EDGE_U64     24
#define HQC_BLK_WS_U64   (HQC_W0_WS_U64 + HQC_W1_HELP_U64 + HQC_EDGE_U64)
#define HQC_BLK_WS_BYTES (HQC_BLK_WS_U64 * 8)

#define CROSS_ITER_TOTAL  10
#define CROSS_ITER_PER_W  5

__global__ void hqc128_polymul_cross2warp_kernel(uint8_t       *d_c,
                                                 const uint8_t *d_a,
                                                 const uint8_t *d_b)
{
    extern __shared__ uint64_t s_workspace[];
    const unsigned lane          = threadIdx.x & 31u;
    const unsigned warp_in_block = threadIdx.x >> 5;
    const unsigned polymul_id    = blockIdx.x;

    uint64_t *ws_w0       = s_workspace;
    uint64_t *c_unreduced = ws_w0;
    uint64_t *tmp0_w0     = ws_w0 + 560;
    uint64_t *tmp1_w0     = ws_w0 + 608;
    uint32_t *a_u32       = (uint32_t *)(ws_w0 + 656);
    uint32_t *b_u32       = (uint32_t *)(ws_w0 + 1168);
    uint32_t *d_scratch_w0 = (uint32_t *)(ws_w0 + 1680);

    uint64_t *helper      = s_workspace + HQC_W0_WS_U64;
    uint64_t *tmp0_w1     = helper + 0;
    uint64_t *tmp1_w1     = helper + 48;
    uint64_t *karat_ws_w1 = helper + 96;
    uint64_t *edge_buf    = helper + HQC_W1_HELP_U64;

    const uint64_t *a     = (const uint64_t *)(d_a + (size_t)polymul_id * HQC_INPUT_BYTES);
    const uint64_t *b     = (const uint64_t *)(d_b + (size_t)polymul_id * HQC_INPUT_BYTES);
    uint8_t        *c_out = d_c + (size_t)polymul_id * HQC_OUTPUT_BYTES;

    if (warp_in_block == 0) {
        for (int i = (int)lane; i < 560; i += 32) c_unreduced[i] = 0ULL;
    }
    __syncthreads();

    if (warp_in_block == 0) {
        bmul2_2048_to_4096_warp((uint8_t *)c_unreduced,
                                (const uint8_t *)a,
                                (const uint8_t *)b,
                                a_u32, b_u32, d_scratch_w0);

        const uint64_t *a_rem = a + 256, *b_rem = b + 256;
        uint64_t *karat_ws_w0 = (uint64_t *)d_scratch_w0;
        karat_mult_1536_r16_warp(c_unreduced + 512, a_rem, b_rem, karat_ws_w0);
    }

    __syncthreads();
    {
        const uint64_t *a_poly = a, *b_poly = b;
        const uint64_t *a_rem  = a + 256, *b_rem = b + 256;

        const unsigned my_w     = warp_in_block;
        const int iter_start    = my_w * CROSS_ITER_PER_W;
        const int iter_end      = iter_start + CROSS_ITER_PER_W;

        uint64_t *my_tmp0 = (my_w == 0) ? tmp0_w0 : tmp0_w1;
        uint64_t *my_tmp1 = (my_w == 0) ? tmp1_w0 : tmp1_w1;
        uint64_t *my_karat_ws = (my_w == 0) ? (uint64_t *)d_scratch_w0 : karat_ws_w1;

        for (int it = iter_start; it < iter_end; it++) {
            int i = it * 24;
            karat_mult_1536_r16_dual_warp(
                my_tmp0, a_poly + i, b_rem,
                my_tmp1, b_poly + i, a_rem,
                my_karat_ws);

            const bool is_warp1_first_iter = (my_w == 1) && (it == iter_start);
            for (unsigned j = lane; j < 48; j += 32) {
                uint64_t v = my_tmp0[j] ^ my_tmp1[j];
                if (is_warp1_first_iter && j < 24) {
                    edge_buf[j] = v;
                } else {
                    c_unreduced[256 + i + j] ^= v;
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();

    if (warp_in_block == 0) {
        for (unsigned j = lane; j < 24; j += 32) {
            c_unreduced[256 + 120 + j] ^= edge_buf[j];
        }
    }
    __syncthreads();

    if (warp_in_block == 0) {
        const uint64_t *a_poly = a, *b_poly = b;
        const uint64_t *a_rem  = a + 256, *b_rem = b + 256;
        uint64_t *karat_ws_w0  = (uint64_t *)d_scratch_w0;

        {
            const int i = 240;
            karat_mult_1024_r16_pair_warp(
                tmp0_w0, a_poly + i, b_rem,
                tmp1_w0, b_poly + i, a_rem,
                karat_ws_w0);
            if (lane < 32) {
                c_unreduced[256 + i + lane] ^= tmp0_w0[lane] ^ tmp1_w0[lane];
            }
            __syncwarp();
        }

        {
            const uint64_t *a_h    = a_poly + 240, *b_h    = b_poly + 240;
            const uint64_t *a_rem2 = a_rem  + 16,  *b_rem2 = b_rem  + 16;
            uint64_t *out_a0 = tmp0_w0;
            uint64_t *out_b0 = tmp0_w0 + 16;
            uint64_t *out_a1 = tmp0_w0 + 32;
            uint64_t *out_b1 = tmp1_w0;
            karat_mult_512_r16_quad_warp(
                out_a0, a_h + 0, b_rem2,
                out_b0, b_h + 0, a_rem2,
                out_a1, a_h + 8, b_rem2,
                out_b1, b_h + 8, a_rem2,
                karat_ws_w0);
            if (lane < 24) {
                uint64_t v = 0;
                if (lane < 16) v ^= out_a0[lane] ^ out_b0[lane];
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
}
