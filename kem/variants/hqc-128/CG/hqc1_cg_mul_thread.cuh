
#ifndef HQC1_CG_MUL_THREAD_CUH
#define HQC1_CG_MUL_THREAD_CUH

#include "gft_mul_vi.cu"
#include "btfy_ffft.cu"
#include "bitconversion.cu"
#include "encode.cu"
#include "gfmul_fft.cu"
#include "karat_mult.cuh"
#include "karat_mult_r16.cuh"

#define HQC1_CG_MUL_INPUT_U64  280

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 12)
__device__ __noinline__ void hqc1_vect_mul_thread(uint64_t *c,
                                            const uint64_t *a, const uint64_t *b) {
#else
__device__ inline void hqc1_vect_mul_thread(uint64_t *c,
                                            const uint64_t *a, const uint64_t *b) {
#endif
    uint64_t c_unreduced[560];
    memset(c_unreduced, 0, sizeof(c_unreduced));

    bmul2_2048_to_4096((uint8_t *)c_unreduced,
                       (const uint8_t *)a,
                       (const uint8_t *)b);

    const uint64_t *a_poly = a, *b_poly = b;
    const uint64_t *a_rem  = a + 256, *b_rem = b + 256;

    poly_swap((uint32_t *)(c_unreduced + 256),
              (const uint32_t *)(c_unreduced + 256), 512);

    uint64_t a_rem_sw[24], b_rem_sw[24];
    poly_swap((uint32_t *)a_rem_sw, (const uint32_t *)a_rem, 48);
    poly_swap((uint32_t *)b_rem_sw, (const uint32_t *)b_rem, 48);

    karat_mult_1536_r16_ns(c_unreduced + 512, a_rem_sw, b_rem_sw);

    {
        uint64_t tmp0[48];
        uint64_t a_sw[24], b_sw[24];
        for (int i = 0; i < 240; i += 24) {
            poly_swap((uint32_t *)a_sw, (const uint32_t *)(a_poly + i), 48);
            poly_swap((uint32_t *)b_sw, (const uint32_t *)(b_poly + i), 48);

            karat_mult_1536_r16_ns(tmp0, a_sw, b_rem_sw);
            for (int j = 0; j < 48; j++) c_unreduced[256 + i + j] ^= tmp0[j];

            karat_mult_1536_r16_ns(tmp0, b_sw, a_rem_sw);
            for (int j = 0; j < 48; j++) c_unreduced[256 + i + j] ^= tmp0[j];
        }
    }

    {
        uint64_t a_tail_sw[16], b_tail_sw[16];
        poly_swap((uint32_t *)a_tail_sw, (const uint32_t *)(a_poly + 240), 32);
        poly_swap((uint32_t *)b_tail_sw, (const uint32_t *)(b_poly + 240), 32);

        {
            uint64_t t0[32];
            karat_mult_1024_r16_ns(t0, a_tail_sw, b_rem_sw);
            for (int j = 0; j < 32; j++) c_unreduced[496 + j] ^= t0[j];

            karat_mult_1024_r16_ns(t0, b_tail_sw, a_rem_sw);
            for (int j = 0; j < 32; j++) c_unreduced[496 + j] ^= t0[j];
        }

        {
            uint64_t t0[16];
            for (int k = 0; k < 16; k += 8) {
                karat_mult_512_r16_ns(t0, a_tail_sw + k, b_rem_sw + 16);
                for (int j = 0; j < 16; j++) c_unreduced[512 + k + j] ^= t0[j];

                karat_mult_512_r16_ns(t0, b_tail_sw + k, a_rem_sw + 16);
                for (int j = 0; j < 16; j++) c_unreduced[512 + k + j] ^= t0[j];
            }
        }
    }

    poly_invswap((uint32_t *)(c_unreduced + 256), 304 * 2);

    reduce_gpu(c, c_unreduced);
}

#endif
