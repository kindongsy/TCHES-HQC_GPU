#ifndef _KARAT_MULT_CUH_
#define _KARAT_MULT_CUH_

#include <stdint.h>

__device__ __forceinline__ void _mull_64( uint64_t * c0 , uint64_t * c1 , uint64_t a , uint64_t b )
{
    uint64_t r0 = a & (-(b&1));
    uint64_t r1 = 0;
    for(int i=1;i<64;i++){
        uint64_t mask = -((b>>i)&1);
        uint64_t t0 = a<<i;
        uint64_t t1 = a>>(64-i);
        r0 ^= (t0&mask);
        r1 ^= (t1&mask);
    }
    c0[0] = r0;
    c1[0] = r1;
}

__device__ __noinline__ void karat_mult_128( uint64_t *C, const uint64_t *A, const uint64_t *B) {
    uint64_t a0 = A[0];
    uint64_t a1 = A[1];
    uint64_t b0 = B[0];
    uint64_t b1 = B[1];

    uint64_t a0a1 = a0^a1;
    uint64_t b0b1 = b0^b1;

    uint64_t t0,t1;
    _mull_64(&t0, &t1, a0a1, b0b1);

    uint64_t c0, c1, c2, c3;
    _mull_64(&c0, &c1, a0, b0);
    _mull_64(&c2, &c3, a1, b1);
    t0 ^= c0 ^ c2;
    t1 ^= c1 ^ c3;
    c1 ^= t0;
    c2 ^= t1;

    C[0] = c0;
    C[1] = c1;
    C[2] = c2;
    C[3] = c3;
}

__device__ __noinline__ void karat_mult_256( uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM256_LEN  (4)
#define KM256_HALF (KM256_LEN/2)
    uint64_t t0[KM256_LEN], a0a1[KM256_HALF], b0b1[KM256_HALF];

    for(int i=0;i<KM256_HALF;i++) { a0a1[i] = A[i]^A[KM256_HALF+i]; }
    for(int i=0;i<KM256_HALF;i++) { b0b1[i] = B[i]^B[KM256_HALF+i]; }

    karat_mult_128(t0, a0a1, b0b1);

    karat_mult_128(C, A, B);
    karat_mult_128(C+KM256_LEN, A+KM256_HALF, B+KM256_HALF);

    for(int i=0;i<KM256_LEN;i++) { t0[i] ^= C[i] ^ C[KM256_LEN+i]; }
    for(int i=0;i<KM256_LEN;i++) { C[i+KM256_HALF] ^= t0[i]; }
#undef KM256_LEN
#undef KM256_HALF
}

__device__ __noinline__ void karat_mult_512( uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM512_LEN  (8)
#define KM512_HALF (KM512_LEN/2)
    uint64_t t0[KM512_LEN], a0a1[KM512_HALF], b0b1[KM512_HALF];

    for(int i=0;i<KM512_HALF;i++) { a0a1[i] = A[i]^A[KM512_HALF+i]; }
    for(int i=0;i<KM512_HALF;i++) { b0b1[i] = B[i]^B[KM512_HALF+i]; }

    karat_mult_256(t0, a0a1, b0b1);

    karat_mult_256(C, A, B);
    karat_mult_256(C+KM512_LEN, A+KM512_HALF, B+KM512_HALF);

    for(int i=0;i<KM512_LEN;i++) { t0[i] ^= C[i] ^ C[KM512_LEN+i]; }
    for(int i=0;i<KM512_LEN;i++) { C[i+KM512_HALF] ^= t0[i]; }
#undef KM512_LEN
#undef KM512_HALF
}

__device__ __noinline__ void karat_mult_1024( uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM1024_LEN  (16)
#define KM1024_HALF (KM1024_LEN/2)
    uint64_t t0[KM1024_LEN], a0a1[KM1024_HALF], b0b1[KM1024_HALF];

    for(int i=0;i<KM1024_HALF;i++) { a0a1[i] = A[i]^A[KM1024_HALF+i]; }
    for(int i=0;i<KM1024_HALF;i++) { b0b1[i] = B[i]^B[KM1024_HALF+i]; }

    karat_mult_512(t0, a0a1, b0b1);

    karat_mult_512(C, A, B);
    karat_mult_512(C+KM1024_LEN, A+KM1024_HALF, B+KM1024_HALF);

    for(int i=0;i<KM1024_LEN;i++) { t0[i] ^= C[i] ^ C[KM1024_LEN+i]; }
    for(int i=0;i<KM1024_LEN;i++) { C[i+KM1024_HALF] ^= t0[i]; }
#undef KM1024_LEN
#undef KM1024_HALF
}

__device__ __noinline__ void karat_mult_1536( uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM1536_LEN  (24)
#define KM1536_HALF (8)
    uint64_t a0a1[KM1536_HALF], a1a2[KM1536_HALF], a0a2[KM1536_HALF];
    uint64_t b0b1[KM1536_HALF], b1b2[KM1536_HALF], b0b2[KM1536_HALF];

    for(int i=0;i<KM1536_HALF;i++) { a0a1[i] = A[i]^A[KM1536_HALF+i]; }
    for(int i=0;i<KM1536_HALF;i++) { a1a2[i] = A[i+KM1536_HALF]^A[2*KM1536_HALF+i]; }
    for(int i=0;i<KM1536_HALF;i++) { a0a2[i] = A[i]^A[2*KM1536_HALF+i]; }

    for(int i=0;i<KM1536_HALF;i++) { b0b1[i] = B[i]^B[KM1536_HALF+i]; }
    for(int i=0;i<KM1536_HALF;i++) { b1b2[i] = B[i+KM1536_HALF]^B[2*KM1536_HALF+i]; }
    for(int i=0;i<KM1536_HALF;i++) { b0b2[i] = B[i]^B[2*KM1536_HALF+i]; }

    uint64_t D0[2*KM1536_HALF], D1[2*KM1536_HALF], D2[2*KM1536_HALF];
    uint64_t D3[2*KM1536_HALF], D4[2*KM1536_HALF], D5[2*KM1536_HALF];

    karat_mult_512(D0, A, B);
    karat_mult_512(D1, A+KM1536_HALF, B+KM1536_HALF);
    karat_mult_512(D2, A+2*KM1536_HALF, B+2*KM1536_HALF);

    karat_mult_512(D3, a0a1, b0b1);
    karat_mult_512(D4, a0a2, b0b2);
    karat_mult_512(D5, a1a2, b1b2);

    for(int i=0;i<KM1536_HALF;i++) {
        int j = i + KM1536_HALF;
        uint64_t middle0 = D0[i] ^ D1[i] ^ D0[j];
        C[i] = D0[i];
        C[j] = D3[i] ^ middle0;
        C[j + KM1536_HALF] = D4[i] ^ D2[i] ^ D3[j] ^ D1[j] ^ middle0;
        middle0 = D1[j] ^ D2[i] ^ D2[j];
        C[j + KM1536_HALF*2] = D5[i] ^ D4[j] ^ D0[j] ^ D1[i] ^ middle0;
        C[i + KM1536_HALF*4] = D5[j] ^ middle0;
        C[j + KM1536_HALF*4] = D2[j];
    }
#undef KM1536_LEN
#undef KM1536_HALF
}

__device__ __noinline__ void karat_mult_2048( uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM2048_LEN  (32)
#define KM2048_HALF (KM2048_LEN/2)
    uint64_t t0[KM2048_LEN], a0a1[KM2048_HALF], b0b1[KM2048_HALF];

    for(int i=0;i<KM2048_HALF;i++) { a0a1[i] = A[i]^A[KM2048_HALF+i]; }
    for(int i=0;i<KM2048_HALF;i++) { b0b1[i] = B[i]^B[KM2048_HALF+i]; }

    karat_mult_1024(t0, a0a1, b0b1);

    karat_mult_1024(C, A, B);
    karat_mult_1024(C+KM2048_LEN, A+KM2048_HALF, B+KM2048_HALF);

    for(int i=0;i<KM2048_LEN;i++) { t0[i] ^= C[i] ^ C[KM2048_LEN+i]; }
    for(int i=0;i<KM2048_LEN;i++) { C[i+KM2048_HALF] ^= t0[i]; }
#undef KM2048_LEN
#undef KM2048_HALF
}

__device__ __noinline__ void karat_mult_4096( uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM4096_LEN  (64)
#define KM4096_HALF (KM4096_LEN/2)
    uint64_t t0[KM4096_LEN], a0a1[KM4096_HALF], b0b1[KM4096_HALF];

    for(int i=0;i<KM4096_HALF;i++) { a0a1[i] = A[i]^A[KM4096_HALF+i]; }
    for(int i=0;i<KM4096_HALF;i++) { b0b1[i] = B[i]^B[KM4096_HALF+i]; }

    karat_mult_2048(t0, a0a1, b0b1);

    karat_mult_2048(C, A, B);
    karat_mult_2048(C+KM4096_LEN, A+KM4096_HALF, B+KM4096_HALF);

    for(int i=0;i<KM4096_LEN;i++) { t0[i] ^= C[i] ^ C[KM4096_LEN+i]; }
    for(int i=0;i<KM4096_LEN;i++) { C[i+KM4096_HALF] ^= t0[i]; }
#undef KM4096_LEN
#undef KM4096_HALF
}

#ifndef KARAT_PARAM_N
#define KARAT_PARAM_N 17669
#endif
#ifndef KARAT_VEC_N_U64
#define KARAT_VEC_N_U64 277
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
