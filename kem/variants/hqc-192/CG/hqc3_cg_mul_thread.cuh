#ifndef HQC3_CG_MUL_THREAD_CUH
#define HQC3_CG_MUL_THREAD_CUH

#include "gft_mul_vi.cu"
#include "btfy_ffft.cu"
#include "bitconversion.cu"
#include "encode.cu"
#include "gfmul_fft.cu"
#include "karat_mult.cuh"
#include "karat_mult_r16.cuh"

#define HQC3_CG_MUL_INPUT_U64  576

static __device__ __forceinline__
void hqc3_cg_karat_mult_4096_r16(uint64_t *C, const uint64_t *A, const uint64_t *B) {
    uint64_t A_sw[64], B_sw[64];
    poly_swap((uint32_t *)A_sw, (const uint32_t *)A, 128);
    poly_swap((uint32_t *)B_sw, (const uint32_t *)B, 128);
    karat_mult_4096_r16_ns(C, A_sw, B_sw);
    poly_invswap((uint32_t *)C, 256);
}

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 12)
__device__ __noinline__ void hqc3_vect_mul_thread(uint64_t *c,
                                            const uint64_t *a, const uint64_t *b) {
#else
__device__ inline void hqc3_vect_mul_thread(uint64_t *c,
                                            const uint64_t *a, const uint64_t *b) {
#endif
    uint64_t c_unreduced[1152];
    memset(c_unreduced, 0, sizeof(c_unreduced));

    bmul2_4096_to_8192((uint8_t *)c_unreduced, (const uint8_t *)a, (const uint8_t *)b);

    const uint64_t *a_poly = a, *b_poly = b;
    const uint64_t *a_rem  = a + 512, *b_rem = b + 512;
    uint64_t tmp[128];

    hqc3_cg_karat_mult_4096_r16(tmp, a_rem, b_rem);
    for (int j = 0; j < 128; j++) c_unreduced[1024 + j] ^= tmp[j];

    for (int i = 0; i < 512; i += 64) {
        hqc3_cg_karat_mult_4096_r16(tmp, a_poly + i, b_rem);
        for (int j = 0; j < 128; j++) c_unreduced[512 + i + j] ^= tmp[j];
        hqc3_cg_karat_mult_4096_r16(tmp, b_poly + i, a_rem);
        for (int j = 0; j < 128; j++) c_unreduced[512 + i + j] ^= tmp[j];
    }

    reduce_gpu(c, c_unreduced);
}

#endif
