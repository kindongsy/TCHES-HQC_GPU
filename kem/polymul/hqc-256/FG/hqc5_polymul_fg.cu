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

#define HQC_FGB_WS_U64   (2048 + 6*512 + 3*1024 + 1024)
#define HQC_FGB_WS_BYTES (HQC_FGB_WS_U64 * 8)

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

__global__ void hqc5_fg_B_kernel(uint8_t *d_c, const uint8_t *d_a, const uint8_t *d_b)
{
    extern __shared__ uint64_t s_ws[];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps_per_blk = blockDim.x >> 5;
    const unsigned wid = blockIdx.x * warps_per_blk + warp;

    uint64_t *ws = s_ws + (size_t)warp * HQC_FGB_WS_U64;
    uint64_t *c_unreduced = ws;
    uint64_t *alo = ws + 2048,  *ahi = ws + 2560, *amid = ws + 3072;
    uint64_t *blo = ws + 3584,  *bhi = ws + 4096, *bmid = ws + 4608;
    uint32_t *a_u32 = (uint32_t *)(ws + 5120);
    uint32_t *b_u32 = (uint32_t *)(ws + 6144);
    uint32_t *d_scr = (uint32_t *)(ws + 7168);
    uint64_t *P = ws + 8192;

    const uint64_t *a = (const uint64_t *)(d_a + (size_t)wid * HQC_INPUT_BYTES);
    const uint64_t *b = (const uint64_t *)(d_b + (size_t)wid * HQC_INPUT_BYTES);
    uint8_t *c_out    = d_c + (size_t)wid * HQC_OUTPUT_BYTES;

    for (int i = (int)lane; i < 2048; i += 32) c_unreduced[i] = 0;
    for (int i = (int)lane; i < 512; i += 32) {
        alo[i]  = (i < HQC_HALF_U64) ? a[i] : 0;
        blo[i]  = (i < HQC_HALF_U64) ? b[i] : 0;
        ahi[i]  = a[HQC_HALF_U64 + i];
        bhi[i]  = b[HQC_HALF_U64 + i];
    }
    __syncwarp();
    for (int i = (int)lane; i < 512; i += 32) { amid[i] = alo[i] ^ ahi[i]; bmid[i] = blo[i] ^ bhi[i]; }
    __syncwarp();

    bmul2_4096_to_8192_warp((uint8_t *)P, (const uint8_t *)alo, (const uint8_t *)blo, a_u32, b_u32, d_scr);
    for (int i = (int)lane; i < 1024; i += 32) { c_unreduced[i] ^= P[i]; c_unreduced[HQC_HALF_U64 + i] ^= P[i]; }
    __syncwarp();
    bmul2_4096_to_8192_warp((uint8_t *)P, (const uint8_t *)ahi, (const uint8_t *)bhi, a_u32, b_u32, d_scr);
    for (int i = (int)lane; i < 1024; i += 32) { c_unreduced[2 * HQC_HALF_U64 + i] ^= P[i]; c_unreduced[HQC_HALF_U64 + i] ^= P[i]; }
    __syncwarp();
    bmul2_4096_to_8192_warp((uint8_t *)P, (const uint8_t *)amid, (const uint8_t *)bmid, a_u32, b_u32, d_scr);
    for (int i = (int)lane; i < 1024; i += 32) c_unreduced[HQC_HALF_U64 + i] ^= P[i];
    __syncwarp();

    reduce_57637_warp((uint64_t *)c_out, c_unreduced, lane);
    __syncwarp();
}

#define HQC_FGA_WS_U64   (2048 + 3 * 2048)
#define HQC_FGA_WS_BYTES (HQC_FGA_WS_U64 * 8)

__global__ void hqc5_fg_A_kernel(uint8_t *d_c, const uint8_t *d_a, const uint8_t *d_b)
{
    extern __shared__ uint64_t s_ws[];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps_per_blk = blockDim.x >> 5;
    const unsigned wid = blockIdx.x * warps_per_blk + warp;

    uint64_t *ws = s_ws + (size_t)warp * HQC_FGA_WS_U64;
    uint64_t *c_unreduced = ws;
    uint32_t *a_u32 = (uint32_t *)(ws + 2048);
    uint32_t *b_u32 = (uint32_t *)(ws + 4096);
    uint32_t *d_scr = (uint32_t *)(ws + 6144);

    const uint64_t *a = (const uint64_t *)(d_a + (size_t)wid * HQC_INPUT_BYTES);
    const uint64_t *b = (const uint64_t *)(d_b + (size_t)wid * HQC_INPUT_BYTES);
    uint8_t *c_out    = d_c + (size_t)wid * HQC_OUTPUT_BYTES;

    bmul2_8192_to_16384_warp((uint8_t *)c_unreduced,
                             (const uint8_t *)a, (const uint8_t *)b,
                             a_u32, b_u32, d_scr);
    __syncwarp();
    reduce_57637_warp((uint64_t *)c_out, c_unreduced, lane);
    __syncwarp();
}
