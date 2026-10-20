
#ifndef HQC3_MUL_BLOCK_CUH
#define HQC3_MUL_BLOCK_CUH

#include "gft_mul_vi.cu"
#include "btfy_ffft.cu"
#include "bitconversion.cu"
#include "encode.cu"
#include "gfmul_fft.cu"
#include "bc_warp_hqc3.cuh"
#include "bmul_warp_hqc3.cuh"
#include "karat_mult_r16.cuh"

#define HQC3_MUL_INPUT_U64    576

#define HQC3B_CROSS_SLOT_U64  896
#define HQC3_MUL_BLK_WS_U64   (1152 + 4 * HQC3B_CROSS_SLOT_U64)

/* Block-cooperative  c_out = a * b mod (X^35851 - 1). */
__device__ inline void hqc3_vect_mul_block(uint64_t *s_workspace, uint64_t *c_out,
                                           const uint64_t *a, const uint64_t *b) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;

    uint64_t *c_unreduced = s_workspace;
    uint32_t *a_u32       = (uint32_t *)(s_workspace + 1152);
    uint32_t *b_u32       = (uint32_t *)(s_workspace + 2176);
    uint32_t *d_scratch   = (uint32_t *)(s_workspace + 3200);

    const uint64_t *a_poly = a, *b_poly = b;
    const uint64_t *a_rem  = a + 512, *b_rem = b + 512;

    for (int i = (int)threadIdx.x; i < 1152; i += 128) c_unreduced[i] = 0ULL;
    __syncthreads();

    if (warp == 0)
        bmul2_4096_to_8192_warp((uint8_t *)c_unreduced,
                                (const uint8_t *)a, (const uint8_t *)b,
                                a_u32, b_u32, d_scratch);
    __syncthreads();

    uint64_t *my_ws   = s_workspace + 1152 + (size_t)warp * HQC3B_CROSS_SLOT_U64;
    uint64_t *my_ktmp = my_ws + 768;

    if (warp == 0) {
        karat_mult_4096_r16_warp(my_ktmp, a_rem, b_rem, my_ws);
        for (int j = (int)lane; j < 128; j += 32) c_unreduced[1024 + j] ^= my_ktmp[j];
    }
    __syncthreads();

    for (int phase = 0; phase < 2; phase++) {
        for (int e = (int)warp; e < 4; e += 4) {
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
        const int vec_n = 561, shift = 35851 & 0x3F, inv_shift = 64 - shift;
        for (int i = (int)lane; i < vec_n; i += 32) {
            int hi = i + vec_n - 1;
            uint64_t r     = c_unreduced[hi] >> shift;
            uint64_t carry = c_unreduced[hi + 1] << inv_shift;
            uint64_t v = c_unreduced[i] ^ r ^ carry;
            if (i == vec_n - 1) v &= (1ULL << (35851 % 64)) - 1;
            c_out[i] = v;
        }
    }
    __syncthreads();
}

#endif
