#ifndef HQC5_CG_MUL_THREAD_CUH
#define HQC5_CG_MUL_THREAD_CUH

#include "hqc5_polymul.cu"

#define HQC5_CG_MUL_INPUT_U64  1024

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 12)
__device__ __noinline__ void hqc5_vect_mul_thread(uint64_t *c,
                                            const uint64_t *a, const uint64_t *b) {
#else
__device__ inline void hqc5_vect_mul_thread(uint64_t *c,
                                            const uint64_t *a, const uint64_t *b) {
#endif
    uint64_t c_unreduced[2048];
    bmul2_8192_to_16384((uint8_t *)c_unreduced, (const uint8_t *)a, (const uint8_t *)b);
    reduce_57637(c, c_unreduced);
}

#endif
