#ifndef _KARAT_MULT_CUH_
#define _KARAT_MULT_CUH_

#include <stdint.h>

#ifndef KARAT_PARAM_N
#define KARAT_PARAM_N 35851
#endif
#ifndef KARAT_VEC_N_U64
#define KARAT_VEC_N_U64 561
#endif

__device__ __forceinline__ void reduce_gpu(uint64_t *o, const uint64_t *a) {
    int vec_n = KARAT_VEC_N_U64;
    int shift = KARAT_PARAM_N & 0x3F;
    int inv_shift = 64 - shift;

    for (int i = 0; i < vec_n; i++) {
        int high_idx = i + vec_n - 1;
        uint64_t r     = a[high_idx] >> shift;
        uint64_t carry = a[high_idx + 1] << inv_shift;
        o[i] = a[i] ^ r ^ carry;
        if (i == vec_n - 1) {
            o[i] &= (1ULL << (KARAT_PARAM_N % 64)) - 1;
        }
    }
}

#endif
