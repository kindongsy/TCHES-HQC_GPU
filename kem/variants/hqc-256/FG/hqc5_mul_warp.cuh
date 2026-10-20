
#ifndef HQC5_MUL_WARP_CUH
#define HQC5_MUL_WARP_CUH

#include "gft_mul_vi.cu"
#include "btfy_ffft.cu"
#include "bitconversion.cu"
#include "encode.cu"
#include "gfmul_fft.cu"
#include "bc_warp_hqc3.cuh"
#include "bmul_warp_hqc3.cuh"

#define HQC5_MUL_INPUT_U64  1024
#define HQC5_MUL_HALF_U64   451
#define HQC5_MUL_WS_U64     9216

/* Warp-cooperative  c = a * b mod (X^57637 - 1). */
__device__ inline void hqc5_vect_mul_warp(uint64_t *ws, uint64_t *c,
                                          const uint64_t *a, const uint64_t *b) {
    const unsigned lane = threadIdx.x & 31u;

    uint64_t *c_unreduced = ws;
    uint64_t *alo  = ws + 2048, *ahi = ws + 2560, *amid = ws + 3072;
    uint64_t *blo  = ws + 3584, *bhi = ws + 4096, *bmid = ws + 4608;
    uint32_t *a_u32 = (uint32_t *)(ws + 5120);
    uint32_t *b_u32 = (uint32_t *)(ws + 6144);
    uint32_t *d_scr = (uint32_t *)(ws + 7168);
    uint64_t *P    = ws + 8192;

    for (int i = (int)lane; i < 2048; i += 32) c_unreduced[i] = 0;
    for (int i = (int)lane; i < 512; i += 32) {
        alo[i]  = (i < HQC5_MUL_HALF_U64) ? a[i] : 0;
        blo[i]  = (i < HQC5_MUL_HALF_U64) ? b[i] : 0;
        ahi[i]  = a[HQC5_MUL_HALF_U64 + i];
        bhi[i]  = b[HQC5_MUL_HALF_U64 + i];
    }
    __syncwarp();
    for (int i = (int)lane; i < 512; i += 32) { amid[i] = alo[i] ^ ahi[i]; bmid[i] = blo[i] ^ bhi[i]; }
    __syncwarp();

    bmul2_4096_to_8192_warp((uint8_t *)P, (const uint8_t *)alo, (const uint8_t *)blo, a_u32, b_u32, d_scr);
    for (int i = (int)lane; i < 1024; i += 32) { c_unreduced[i] ^= P[i]; c_unreduced[HQC5_MUL_HALF_U64 + i] ^= P[i]; }
    __syncwarp();
    bmul2_4096_to_8192_warp((uint8_t *)P, (const uint8_t *)ahi, (const uint8_t *)bhi, a_u32, b_u32, d_scr);
    for (int i = (int)lane; i < 1024; i += 32) { c_unreduced[2 * HQC5_MUL_HALF_U64 + i] ^= P[i]; c_unreduced[HQC5_MUL_HALF_U64 + i] ^= P[i]; }
    __syncwarp();
    bmul2_4096_to_8192_warp((uint8_t *)P, (const uint8_t *)amid, (const uint8_t *)bmid, a_u32, b_u32, d_scr);
    for (int i = (int)lane; i < 1024; i += 32) c_unreduced[HQC5_MUL_HALF_U64 + i] ^= P[i];
    __syncwarp();

    {
        const int vec_n = 901, shift = 57637 & 0x3F, inv_shift = 64 - shift;
        for (int i = (int)lane; i < vec_n; i += 32) {
            int hi = i + vec_n - 1;
            uint64_t r = c_unreduced[hi] >> shift, carry = c_unreduced[hi + 1] << inv_shift;
            uint64_t v = c_unreduced[i] ^ r ^ carry;
            if (i == vec_n - 1) v &= (1ULL << (57637 % 64)) - 1;
            c[i] = v;
        }
    }
    __syncwarp();
}

#endif
