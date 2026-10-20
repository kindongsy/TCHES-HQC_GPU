
#ifndef HQC5_MUL_BLOCK_CUH
#define HQC5_MUL_BLOCK_CUH

#include "gft_mul_vi.cu"
#include "btfy_ffft.cu"
#include "bitconversion.cu"
#include "encode.cu"
#include "gfmul_fft.cu"
#include "bc_warp_hqc3.cuh"
#include "bmul_warp_hqc3.cuh"

#define HQC5_MUL_INPUT_U64    1024
#define HQC5_MUL_HALF_U64     451
#define HQC5_MUL_BLK_WS_U64   12288

/* Block-cooperative  c = a * b mod (X^57637 - 1). */
__device__ inline void hqc5_vect_mul_block(uint64_t *s_ws, uint64_t *c,
                                           const uint64_t *a, const uint64_t *b) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;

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

    for (int i = (int)threadIdx.x; i < 512; i += 64) {
        alo[i] = (i < HQC5_MUL_HALF_U64) ? a[i] : 0;
        blo[i] = (i < HQC5_MUL_HALF_U64) ? b[i] : 0;
        ahi[i] = a[HQC5_MUL_HALF_U64 + i];
        bhi[i] = b[HQC5_MUL_HALF_U64 + i];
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
        if (k >= HQC5_MUL_HALF_U64 && k < HQC5_MUL_HALF_U64 + 1024) {
            int j = k - HQC5_MUL_HALF_U64;
            v ^= Pmid[j] ^ P0[j] ^ P1[j];
        }
        if (k >= 2 * HQC5_MUL_HALF_U64 && k < 2 * HQC5_MUL_HALF_U64 + 1024) v ^= P1[k - 2 * HQC5_MUL_HALF_U64];
        c_unreduced[k] = v;
    }
    __syncthreads();

    if (warp == 0) {
        const int vec_n = 901, shift = 57637 & 0x3F, inv_shift = 64 - shift;
        for (int i = (int)lane; i < vec_n; i += 32) {
            int hi = i + vec_n - 1;
            uint64_t r = c_unreduced[hi] >> shift, carry = c_unreduced[hi + 1] << inv_shift;
            uint64_t v = c_unreduced[i] ^ r ^ carry;
            if (i == vec_n - 1) v &= (1ULL << (57637 % 64)) - 1;
            c[i] = v;
        }
    }
    __syncthreads();
}

#endif
