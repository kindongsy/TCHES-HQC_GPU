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

#define HQC_PARAM_N      57637
#define HQC_VEC_N_64     901
#define HQC_INPUT_U64    1024
#define HQC_INPUT_BYTES  (HQC_INPUT_U64 * 8)
#define HQC_OUTPUT_U64   1024
#define HQC_OUTPUT_BYTES (HQC_OUTPUT_U64 * 8)
#define HQC_HALF_U64     451

__device__ __forceinline__ void reduce_57637(uint64_t *o, const uint64_t *a)
{
    const int vec_n = HQC_VEC_N_64;
    const int shift = HQC_PARAM_N & 0x3F;
    const int inv_shift = 64 - shift;
    for (int i = 0; i < vec_n; i++) {
        int hi = i + vec_n - 1;
        uint64_t r     = a[hi] >> shift;
        uint64_t carry = a[hi + 1] << inv_shift;
        uint64_t v = a[i] ^ r ^ carry;
        if (i == vec_n - 1) v &= (1ULL << (HQC_PARAM_N % 64)) - 1;
        o[i] = v;
    }
}

/* ---- strategy A: single 131072-point FAFFT ---- */
__global__ void hqc5_cg_A_kernel(uint8_t *d_c, const uint8_t *d_a, const uint8_t *d_b)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t *a = (const uint64_t *)(d_a + (size_t)tid * HQC_INPUT_BYTES);
    const uint64_t *b = (const uint64_t *)(d_b + (size_t)tid * HQC_INPUT_BYTES);
    uint8_t *c_out    = d_c + (size_t)tid * HQC_OUTPUT_BYTES;

    uint64_t c_unreduced[2048];
    bmul2_8192_to_16384((uint8_t *)c_unreduced, (const uint8_t *)a, (const uint8_t *)b);
    reduce_57637((uint64_t *)c_out, c_unreduced);
}

/* ---- strategy B: 2-way Karatsuba (451-u64 halves) over 65536-pt FAFFT ---- */
__global__ void hqc5_cg_B_kernel(uint8_t *d_c, const uint8_t *d_a, const uint8_t *d_b)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t *a = (const uint64_t *)(d_a + (size_t)tid * HQC_INPUT_BYTES);
    const uint64_t *b = (const uint64_t *)(d_b + (size_t)tid * HQC_INPUT_BYTES);
    uint8_t *c_out    = d_c + (size_t)tid * HQC_OUTPUT_BYTES;

    uint64_t c_unreduced[2048];
    for (int i = 0; i < 2048; i++) c_unreduced[i] = 0;

    uint64_t alo[512] = {0}, ahi[512] = {0}, amid[512] = {0};
    uint64_t blo[512] = {0}, bhi[512] = {0}, bmid[512] = {0};
    for (int i = 0; i < HQC_HALF_U64; i++) { alo[i] = a[i];           blo[i] = b[i]; }
    for (int i = 0; i < 512; i++)          { ahi[i] = a[HQC_HALF_U64 + i]; bhi[i] = b[HQC_HALF_U64 + i]; }
    for (int i = 0; i < 512; i++)          { amid[i] = alo[i] ^ ahi[i];    bmid[i] = blo[i] ^ bhi[i]; }

    uint64_t P[1024];
    bmul2_4096_to_8192((uint8_t *)P, (const uint8_t *)alo, (const uint8_t *)blo);
    for (int i = 0; i < 1024; i++) { c_unreduced[i] ^= P[i]; c_unreduced[HQC_HALF_U64 + i] ^= P[i]; }
    bmul2_4096_to_8192((uint8_t *)P, (const uint8_t *)ahi, (const uint8_t *)bhi);
    for (int i = 0; i < 1024; i++) { c_unreduced[2 * HQC_HALF_U64 + i] ^= P[i]; c_unreduced[HQC_HALF_U64 + i] ^= P[i]; }
    bmul2_4096_to_8192((uint8_t *)P, (const uint8_t *)amid, (const uint8_t *)bmid);
    for (int i = 0; i < 1024; i++) c_unreduced[HQC_HALF_U64 + i] ^= P[i];

    reduce_57637((uint64_t *)c_out, c_unreduced);
}
