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

#define HQC_PARAM_N      57637
#define HQC_VEC_N_64     901
#define HQC_INPUT_U64    1024
#define HQC_INPUT_BYTES  (HQC_INPUT_U64 * 8)
#define HQC_OUTPUT_U64   1024
#define HQC_OUTPUT_BYTES (HQC_OUTPUT_U64 * 8)
#define HQC_HALF_U64     451

#define HQC_MWB_WS_U64   (3072 + 3072 + 3072 + 3072)
#define HQC_MWB_WS_BYTES (HQC_MWB_WS_U64 * 8)

__device__ __forceinline__ void reduce_57637_warp(uint64_t *o, const uint64_t *a, unsigned lane)
{
    const int vec_n = 901, shift = 57637 & 0x3F, inv_shift = 64 - shift;
    for (int i = (int)lane; i < vec_n; i += 32) {
        int hi = i + vec_n - 1;
        uint64_t r = a[hi] >> shift, carry = a[hi + 1] << inv_shift;
        uint64_t v = a[i] ^ r ^ carry;
        if (i == vec_n - 1) v &= (1ULL << (57637 % 64)) - 1;
        o[i] = v;
    }
}

__global__ void hqc5_mw_B_kernel(uint8_t *d_c, const uint8_t *d_a, const uint8_t *d_b)
{
    extern __shared__ uint64_t s_ws[];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned polymul_id = blockIdx.x;

    uint32_t *a0 = (uint32_t *)(s_ws + 0);
    uint32_t *b0 = (uint32_t *)(s_ws + 1024);
    uint32_t *d0 = (uint32_t *)(s_ws + 2048);
    uint32_t *a1 = (uint32_t *)(s_ws + 3072);
    uint32_t *b1 = (uint32_t *)(s_ws + 4096);
    uint32_t *d1 = (uint32_t *)(s_ws + 5120);
    uint64_t *P0   = s_ws + 6144;
    uint64_t *P1   = s_ws + 7168;
    uint64_t *Pmid = s_ws + 8192;
    uint64_t *alo  = s_ws + 9216,  *ahi = s_ws + 9728,  *amid = s_ws + 10240;
    uint64_t *blo  = s_ws + 10752, *bhi = s_ws + 11264, *bmid = s_ws + 11776;
    uint64_t *c_unreduced = s_ws + 0;

    const uint64_t *a = (const uint64_t *)(d_a + (size_t)polymul_id * HQC_INPUT_BYTES);
    const uint64_t *b = (const uint64_t *)(d_b + (size_t)polymul_id * HQC_INPUT_BYTES);
    uint8_t *c_out    = d_c + (size_t)polymul_id * HQC_OUTPUT_BYTES;

    for (int i = (int)threadIdx.x; i < 512; i += 64) {
        alo[i] = (i < HQC_HALF_U64) ? a[i] : 0;
        blo[i] = (i < HQC_HALF_U64) ? b[i] : 0;
        ahi[i] = a[HQC_HALF_U64 + i];
        bhi[i] = b[HQC_HALF_U64 + i];
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < 512; i += 64) { amid[i] = alo[i] ^ ahi[i]; bmid[i] = blo[i] ^ bhi[i]; }
    __syncthreads();

    if (warp == 0) {
        bmul2_4096_to_8192_warp((uint8_t *)P0,   (const uint8_t *)alo,  (const uint8_t *)blo,  a0, b0, d0);
        bmul2_4096_to_8192_warp((uint8_t *)Pmid, (const uint8_t *)amid, (const uint8_t *)bmid, a0, b0, d0);
    } else if (warp == 1) {
        bmul2_4096_to_8192_warp((uint8_t *)P1,   (const uint8_t *)ahi,  (const uint8_t *)bhi,  a1, b1, d1);
    }
    __syncthreads();

    for (int k = (int)threadIdx.x; k < 2048; k += 64) {
        uint64_t v = 0;
        if (k < 1024) v ^= P0[k];
        if (k >= HQC_HALF_U64 && k < HQC_HALF_U64 + 1024) {
            int j = k - HQC_HALF_U64;
            v ^= Pmid[j] ^ P0[j] ^ P1[j];
        }
        if (k >= 2 * HQC_HALF_U64 && k < 2 * HQC_HALF_U64 + 1024) v ^= P1[k - 2 * HQC_HALF_U64];
        c_unreduced[k] = v;
    }
    __syncthreads();

    if (warp == 0) reduce_57637_warp((uint64_t *)c_out, c_unreduced, lane);
    __syncthreads();
}

#define HQC_MWA_WS_U64   (6 * 2048)
#define HQC_MWA_WS_BYTES (HQC_MWA_WS_U64 * 8)

__global__ void hqc5_mw_A_kernel(uint8_t *d_c, const uint8_t *d_a, const uint8_t *d_b)
{
    extern __shared__ uint64_t s_ws[];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned polymul_id = blockIdx.x;

    uint32_t *a_u32   = (uint32_t *)(s_ws + 0);
    uint32_t *b_u32   = (uint32_t *)(s_ws + 2048);
    uint32_t *d_scr_a = (uint32_t *)(s_ws + 4096);
    uint32_t *tmp2_a  = (uint32_t *)(s_ws + 6144);
    uint32_t *d_scr_b = (uint32_t *)(s_ws + 8192);
    uint32_t *tmp2_b  = (uint32_t *)(s_ws + 10240);
    uint64_t *c_unreduced = s_ws + 8192;

    const uint64_t *a = (const uint64_t *)(d_a + (size_t)polymul_id * HQC_INPUT_BYTES);
    const uint64_t *b = (const uint64_t *)(d_b + (size_t)polymul_id * HQC_INPUT_BYTES);
    uint8_t *c_out    = d_c + (size_t)polymul_id * HQC_OUTPUT_BYTES;

    if (warp == 0)
        bmul2_8192_to_16384_prepare_warp(a_u32, (const uint8_t *)a, d_scr_a, tmp2_a);
    else if (warp == 1)
        bmul2_8192_to_16384_prepare_warp(b_u32, (const uint8_t *)b, d_scr_b, tmp2_b);
    __syncthreads();

    if (warp == 0)
        bmul2_8192_to_16384_mul_warp((uint8_t *)c_unreduced, a_u32, b_u32, d_scr_a);
    __syncthreads();

    if (warp == 0) reduce_57637_warp((uint64_t *)c_out, c_unreduced, lane);
    __syncthreads();
}
