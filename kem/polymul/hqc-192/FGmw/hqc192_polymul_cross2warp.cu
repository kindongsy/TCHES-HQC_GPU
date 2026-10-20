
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

#ifndef HQC192_MW_DEFS
#define HQC192_MW_DEFS
#define HQC_PARAM_N      35851
#define HQC_INPUT_U64    576
#define HQC_INPUT_BYTES  (HQC_INPUT_U64 * 8)
#define HQC_OUTPUT_U64   576
#define HQC_OUTPUT_BYTES (HQC_OUTPUT_U64 * 8)

#define HQC_BLK_WS_U64   (1152 + 1024 + 1024 + 1024)
#define HQC_BLK_WS_BYTES (HQC_BLK_WS_U64 * 8)
#define HQC_4W_BLK_WS_U64   (1152 + 1024 * 6)
#define HQC_4W_BLK_WS_BYTES (HQC_4W_BLK_WS_U64 * 8)

template<int NW>
__global__ void hqc192_polymul_mw_kernel(uint8_t       *d_c,
                                         const uint8_t *d_a,
                                         const uint8_t *d_b)
{
    extern __shared__ uint64_t s_workspace[];
    const unsigned lane       = threadIdx.x & 31u;
    const unsigned warp       = threadIdx.x >> 5;
    const unsigned polymul_id = blockIdx.x;

    uint64_t *c_unreduced = s_workspace;
    uint32_t *a_u32       = (uint32_t *)(s_workspace + 1152);
    uint32_t *b_u32       = (uint32_t *)(s_workspace + 2176);
    uint32_t *d_scratch   = (uint32_t *)(s_workspace + 3200);
    uint32_t *prep_a_tmp2 = (uint32_t *)(s_workspace + 4224);
    uint32_t *d_scratch_b = (uint32_t *)(s_workspace + 5248);
    uint32_t *prep_b_tmp2 = (uint32_t *)(s_workspace + 6272);

    const uint64_t *a     = (const uint64_t *)(d_a + (size_t)polymul_id * HQC_INPUT_BYTES);
    const uint64_t *b     = (const uint64_t *)(d_b + (size_t)polymul_id * HQC_INPUT_BYTES);
    uint8_t        *c_out = d_c + (size_t)polymul_id * HQC_OUTPUT_BYTES;

    for (int i = (int)threadIdx.x; i < 1152; i += NW * 32) c_unreduced[i] = 0ULL;
    __syncthreads();

    const uint64_t *a_poly = a, *b_poly = b;
    const uint64_t *a_rem  = a + 512, *b_rem = b + 512;

    if (NW == 4) {
        if (warp == 0)
            bmul2_4096_to_8192_prepare_warp(a_u32, (const uint8_t *)a, d_scratch, prep_a_tmp2);
        else if (warp == 2)
            bmul2_4096_to_8192_prepare_warp(b_u32, (const uint8_t *)b, d_scratch_b, prep_b_tmp2);
        __syncthreads();
        if (warp == 0)
            bmul2_4096_to_8192_mul_warp((uint8_t *)c_unreduced, a_u32, b_u32, d_scratch);
    } else {
        if (warp == 0)
            bmul2_4096_to_8192_warp((uint8_t *)c_unreduced,
                                    (const uint8_t *)a, (const uint8_t *)b,
                                    a_u32, b_u32, d_scratch);
    }
    uint64_t *my_ws   = s_workspace + 1152 + (size_t)warp * 1024;
    uint64_t *my_ktmp = my_ws + 768;

    if (warp == 0) {
        karat_mult_4096_r16_warp(my_ktmp, a_rem, b_rem, my_ws);
        for (int j = (int)lane; j < 128; j += 32) c_unreduced[1024 + j] ^= my_ktmp[j];
    }
    __syncthreads();

    for (int phase = 0; phase < 2; phase++) {
        for (int e = (int)warp; e < 4; e += NW) {
            int blk = 2 * e + phase;
            int i   = blk * 64;
            karat_mult_4096_r16_warp(my_ktmp, a_poly + i, b_rem, my_ws);
            for (int j = (int)lane; j < 128; j += 32) c_unreduced[512 + i + j] ^= my_ktmp[j];
            __syncwarp();
            karat_mult_4096_r16_warp(my_ktmp, b_poly + i, a_rem, my_ws);
            for (int j = (int)lane; j < 128; j += 32) c_unreduced[512 + i + j] ^= my_ktmp[j];
            __syncwarp();
        }
        __syncthreads();
    }

    if (warp == 0) {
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
    __syncthreads();
}
#endif

/* 2-warp launch (throughput corner: 2 warps/block = more blocks/SM). */
static inline cudaError_t launch_cross2warp(uint8_t *d_c, const uint8_t *d_a,
                                            const uint8_t *d_b, int N, cudaStream_t s)
{
    hqc192_polymul_mw_kernel<2><<<N, 64, HQC_BLK_WS_BYTES, s>>>(d_c, d_a, d_b);
    return cudaGetLastError();
}
