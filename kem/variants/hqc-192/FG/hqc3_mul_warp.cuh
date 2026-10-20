
#ifndef HQC3_MUL_WARP_CUH
#define HQC3_MUL_WARP_CUH

#include "gft_mul_vi.cu"
#include "btfy_ffft.cu"
#include "bitconversion.cu"
#include "encode.cu"
#include "gfmul_fft.cu"
#include "bc_warp_hqc3.cuh"
#include "bmul_warp_hqc3.cuh"
#include "karat_mult_r16.cuh"

#define HQC3_MUL_INPUT_U64  576
#define HQC3_MUL_WS_U64     4224

/* Warp-cooperative  c = a * b mod (X^35851 - 1). */
__device__ inline void hqc3_vect_mul_warp(uint64_t *ws, uint64_t *c,
                                          const uint64_t *a, const uint64_t *b) {
    const unsigned lane = threadIdx.x & 31u;

    uint64_t *c_unreduced = ws;
    uint32_t *a_u32       = (uint32_t *)(ws + 1152);
    uint32_t *b_u32       = (uint32_t *)(ws + 2176);
    uint32_t *d_scratch   = (uint32_t *)(ws + 3200);

    for (int i = 1024 + (int)lane; i < 1152; i += 32) c_unreduced[i] = 0ULL;
    __syncwarp();

    bmul2_4096_to_8192_warp((uint8_t *)c_unreduced, (const uint8_t *)a,
                            (const uint8_t *)b, a_u32, b_u32, d_scratch);
    __syncwarp();

    const uint64_t *a_poly = a, *b_poly = b;
    const uint64_t *a_rem  = a + 512, *b_rem = b + 512;
    uint64_t *kws  = (uint64_t *)a_u32;
    uint64_t *ktmp = (uint64_t *)b_u32;

    karat_mult_4096_r16_warp(ktmp, a_rem, b_rem, kws);
    for (int j = (int)lane; j < 128; j += 32) c_unreduced[1024 + j] ^= ktmp[j];
    __syncwarp();

    uint64_t *tkws  = ws + 1152;
    uint64_t *ttmp0 = ws + 3456;
    uint64_t *ttmp1 = ws + 3584;
    uint64_t *ttmp2 = ws + 3712;
    #define KT_A(p)    (((p)&1) ? (b_poly + 64*((p)>>1)) : (a_poly + 64*((p)>>1)))
    #define KT_B(p)    (((p)&1) ? a_rem : b_rem)
    #define KT_BASE(p) (512 + 64*((p)>>1))
    for (int g = 0; g < 15; g += 3) {
        karat_mult_4096_r16_triple_warp(ttmp0, ttmp1, ttmp2,
            KT_A(g),   KT_B(g),
            KT_A(g+1), KT_B(g+1),
            KT_A(g+2), KT_B(g+2), tkws);
        for (int j = (int)lane; j < 128; j += 32) c_unreduced[KT_BASE(g)   + j] ^= ttmp0[j];
        __syncwarp();
        for (int j = (int)lane; j < 128; j += 32) c_unreduced[KT_BASE(g+1) + j] ^= ttmp1[j];
        __syncwarp();
        for (int j = (int)lane; j < 128; j += 32) c_unreduced[KT_BASE(g+2) + j] ^= ttmp2[j];
        __syncwarp();
    }
    karat_mult_4096_r16_warp(ttmp0, KT_A(15), KT_B(15), tkws);
    for (int j = (int)lane; j < 128; j += 32) c_unreduced[KT_BASE(15) + j] ^= ttmp0[j];
    __syncwarp();
    #undef KT_A
    #undef KT_B
    #undef KT_BASE

    {
        const int vec_n = 561, shift = 35851 & 0x3F, inv_shift = 64 - shift;
        for (int i = (int)lane; i < vec_n; i += 32) {
            int hi = i + vec_n - 1;
            uint64_t r     = c_unreduced[hi] >> shift;
            uint64_t carry = c_unreduced[hi + 1] << inv_shift;
            uint64_t v = c_unreduced[i] ^ r ^ carry;
            if (i == vec_n - 1) v &= (1ULL << (35851 % 64)) - 1;
            c[i] = v;
        }
    }
    __syncwarp();
}

#endif
