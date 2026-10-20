#ifndef _KARAT_MULT_R16_CUH_
#define _KARAT_MULT_R16_CUH_

#include <stdint.h>

#define SWAPMOVE_R16(A, B, mask, n, tmp) \
do { \
    (tmp) = (((uint32_t)(B) ^ ((uint32_t)(A) >> (n))) & (uint32_t)(mask)); \
    (B) ^= (tmp); \
    (A) ^= ((tmp) << (n)); \
} while (0)

#define SWAPMOVE_CONST_R16(RES, A, mask, n, tmp) \
do { \
    (tmp) = (((uint32_t)(A) ^ ((uint32_t)(A) >> (n))) & (uint32_t)(mask)); \
    (RES) = ((uint32_t)(A) ^ (tmp)); \
    (RES) ^= ((tmp) << (n)); \
} while (0)

static __device__ __forceinline__ void radix_16_basemul_r16(uint32_t out[2], uint32_t a, uint32_t b) {
    uint32_t mask32 = 0x11111111;
    uint32_t a0 = a & mask32;
    uint32_t b0 = b & mask32;
    uint32_t b1 = (b >> 2) & mask32;
    uint32_t b2 = (b >> 1) & mask32;
    uint32_t b3 = (b >> 3) & mask32;
    uint64_t mult;
    uint32_t tmp[8] = {0};
    mult = (uint64_t)a0 * b0;
    out[0] = (uint32_t)mult & mask32;
    tmp[1] = (uint32_t)(mult >> 32);
    mult = (uint64_t)a0 * b2;
    tmp[2] = (uint32_t)mult;
    tmp[3] = (uint32_t)(mult >> 32);
    mult = (uint64_t)a0 * b1 + (((uint64_t)tmp[2] << 32) | tmp[1]);
    tmp[1] = (uint32_t)mult & mask32;
    tmp[2] = (uint32_t)(mult >> 32);
    uint32_t a1 = (a >> 2) & mask32;
    mult = (uint64_t)a1 * b0 + (((uint64_t)tmp[2] << 32) | tmp[1]);
    tmp[1] = (uint32_t)mult & mask32;
    tmp[2] = (uint32_t)(mult >> 32) & mask32;
    out[0] ^= (tmp[1] << 2);
    mult = (uint64_t)a1 * b3;
    tmp[4] = (uint32_t)mult;
    tmp[5] = (uint32_t)(mult >> 32);
    mult = (uint64_t)a0 * b3 + (((uint64_t)tmp[4] << 32) | tmp[3]);
    tmp[3] = (uint32_t)mult;
    tmp[4] = (uint32_t)(mult >> 32);
    mult = (uint64_t)a1 * b1 + (((uint64_t)tmp[3] << 32) | tmp[2]);
    tmp[2] = (uint32_t)mult & mask32;
    tmp[3] = (uint32_t)(mult >> 32) & mask32;
    mult = (uint64_t)a1 * b2 + (((uint64_t)tmp[4] << 32) | tmp[3]);
    tmp[3] = (uint32_t)mult;
    tmp[4] = (uint32_t)(mult >> 32) & mask32;
    uint32_t a2 = (a >> 1) & mask32;
    mult = (uint64_t)a2 * b0 + (((uint64_t)tmp[3] << 32) | tmp[2]);
    tmp[2] = (uint32_t)mult & mask32;
    tmp[3] = (uint32_t)(mult >> 32) & mask32;
    out[0] ^= (tmp[2] << 1);
    mult = (uint64_t)a2 * b1 + (((uint64_t)tmp[4] << 32) | tmp[3]);
    tmp[3] = (uint32_t)mult & mask32;
    tmp[4] = (uint32_t)(mult >> 32);
    mult = (uint64_t)a2 * b2 + (((uint64_t)tmp[5] << 32) | tmp[4]);
    tmp[4] = (uint32_t)mult & mask32;
    tmp[5] = (uint32_t)(mult >> 32);
    uint32_t a3 = (a >> 3) & mask32;
    mult = (uint64_t)a3 * b0 + (((uint64_t)tmp[4] << 32) | tmp[3]);
    tmp[3] = (uint32_t)mult & mask32;
    tmp[4] = (uint32_t)(mult >> 32);
    out[0] ^= (tmp[3] << 3);
    mult = (uint64_t)a3 * b3;
    tmp[6] = (uint32_t)mult;
    tmp[7] = (uint32_t)(mult >> 32) & mask32;
    mult = (uint64_t)a2 * b3 + (((uint64_t)tmp[6] << 32) | tmp[5]);
    tmp[5] = (uint32_t)mult & mask32;
    tmp[6] = (uint32_t)(mult >> 32);
    mult = (uint64_t)a3 * b1 + (((uint64_t)tmp[5] << 32) | tmp[4]);
    tmp[4] = (uint32_t)mult & mask32;
    tmp[5] = (uint32_t)(mult >> 32);
    mult = (uint64_t)a3 * b2 + (((uint64_t)tmp[6] << 32) | tmp[5]);
    tmp[5] = (uint32_t)mult & mask32;
    tmp[6] = (uint32_t)(mult >> 32) & mask32;
    out[1] = tmp[4] ^ (tmp[5] << 2);
    out[1] ^= (tmp[6] << 1);
    out[1] ^= (tmp[7] << 3);
}

__device__ __forceinline__ void swap32(uint32_t *res, const uint32_t *x) {
    uint32_t tmp;
    SWAPMOVE_CONST_R16(res[0], x[0], 0x0000F0F0u, 12, tmp);
    SWAPMOVE_R16(res[0], res[0], 0x00cc00ccu, 6, tmp);
    SWAPMOVE_R16(res[0], res[0], 0x0a0a0a0au, 3, tmp);
}

__device__ __forceinline__ void inv_swap32(uint32_t *x) {
    uint32_t tmp;
    SWAPMOVE_R16(x[0], x[0], 0x0a0a0a0au, 3, tmp);
    SWAPMOVE_R16(x[0], x[0], 0x00cc00ccu, 6, tmp);
    SWAPMOVE_R16(x[0], x[0], 0x0000F0F0u, 12, tmp);
}

__device__ __forceinline__ void poly_swap(uint32_t *res, const uint32_t *x, uint32_t len) {
    for (uint32_t i = 0; i < len; i++) {
        swap32(&res[i], &x[i]);
    }
}

__device__ __forceinline__ void poly_invswap(uint32_t *x, uint32_t len) {
    for (uint32_t i = 0; i < len; i++) {
        inv_swap32(&x[i]);
    }
}

__device__ __forceinline__ void _mull_64_r16_ns(uint64_t *c0, uint64_t *c1, uint64_t a, uint64_t b)
{
    uint32_t sa_lo = (uint32_t)a,        sa_hi = (uint32_t)(a >> 32);
    uint32_t sb_lo = (uint32_t)b,        sb_hi = (uint32_t)(b >> 32);

    uint32_t d0[2], d2[2], d1[2];
    radix_16_basemul_r16(d0, sa_lo, sb_lo);
    radix_16_basemul_r16(d2, sa_hi, sb_hi);
    radix_16_basemul_r16(d1, sa_lo ^ sa_hi, sb_lo ^ sb_hi);

    d1[0] ^= d0[0] ^ d2[0];
    d1[1] ^= d0[1] ^ d2[1];

    uint32_t r0 = d0[0];
    uint32_t r1 = d0[1] ^ d1[0];
    uint32_t r2 = d2[0] ^ d1[1];
    uint32_t r3 = d2[1];

    *c0 = (uint64_t)r0 | ((uint64_t)r1 << 32);
    *c1 = (uint64_t)r2 | ((uint64_t)r3 << 32);
}

__device__ __noinline__ void karat_mult_128_r16_ns(uint64_t *C, const uint64_t *A, const uint64_t *B) {
    uint64_t a0 = A[0], a1 = A[1];
    uint64_t b0 = B[0], b1 = B[1];
    uint64_t a0a1 = a0^a1, b0b1 = b0^b1;

    uint64_t t0,t1;
    _mull_64_r16_ns(&t0, &t1, a0a1, b0b1);

    uint64_t c0, c1, c2, c3;
    _mull_64_r16_ns(&c0, &c1, a0, b0);
    _mull_64_r16_ns(&c2, &c3, a1, b1);
    t0 ^= c0 ^ c2;
    t1 ^= c1 ^ c3;
    c1 ^= t0;
    c2 ^= t1;

    C[0] = c0;
    C[1] = c1;
    C[2] = c2;
    C[3] = c3;
}

__device__ __noinline__ void karat_mult_256_r16_ns(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM256NS_HALF 2
#define KM256NS_LEN  4
    uint64_t t0[KM256NS_LEN], a0a1[KM256NS_HALF], b0b1[KM256NS_HALF];
    for(int i=0;i<KM256NS_HALF;i++) { a0a1[i] = A[i]^A[KM256NS_HALF+i]; }
    for(int i=0;i<KM256NS_HALF;i++) { b0b1[i] = B[i]^B[KM256NS_HALF+i]; }
    karat_mult_128_r16_ns(t0, a0a1, b0b1);
    karat_mult_128_r16_ns(C, A, B);
    karat_mult_128_r16_ns(C+KM256NS_LEN, A+KM256NS_HALF, B+KM256NS_HALF);
    for(int i=0;i<KM256NS_LEN;i++) { t0[i] ^= C[i] ^ C[KM256NS_LEN+i]; }
    for(int i=0;i<KM256NS_LEN;i++) { C[i+KM256NS_HALF] ^= t0[i]; }
#undef KM256NS_HALF
#undef KM256NS_LEN
}

__device__ __noinline__ void karat_mult_512_r16_ns(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM512NS_HALF 4
#define KM512NS_LEN  8
    uint64_t t0[KM512NS_LEN], a0a1[KM512NS_HALF], b0b1[KM512NS_HALF];
    for(int i=0;i<KM512NS_HALF;i++) { a0a1[i] = A[i]^A[KM512NS_HALF+i]; }
    for(int i=0;i<KM512NS_HALF;i++) { b0b1[i] = B[i]^B[KM512NS_HALF+i]; }
    karat_mult_256_r16_ns(t0, a0a1, b0b1);
    karat_mult_256_r16_ns(C, A, B);
    karat_mult_256_r16_ns(C+KM512NS_LEN, A+KM512NS_HALF, B+KM512NS_HALF);
    for(int i=0;i<KM512NS_LEN;i++) { t0[i] ^= C[i] ^ C[KM512NS_LEN+i]; }
    for(int i=0;i<KM512NS_LEN;i++) { C[i+KM512NS_HALF] ^= t0[i]; }
#undef KM512NS_HALF
#undef KM512NS_LEN
}

__device__ __noinline__ void karat_mult_1024_r16_ns(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM1024NS_HALF 8
#define KM1024NS_LEN  16
    uint64_t t0[KM1024NS_LEN], a0a1[KM1024NS_HALF], b0b1[KM1024NS_HALF];
    for(int i=0;i<KM1024NS_HALF;i++) { a0a1[i] = A[i]^A[KM1024NS_HALF+i]; }
    for(int i=0;i<KM1024NS_HALF;i++) { b0b1[i] = B[i]^B[KM1024NS_HALF+i]; }
    karat_mult_512_r16_ns(t0, a0a1, b0b1);
    karat_mult_512_r16_ns(C, A, B);
    karat_mult_512_r16_ns(C+KM1024NS_LEN, A+KM1024NS_HALF, B+KM1024NS_HALF);
    for(int i=0;i<KM1024NS_LEN;i++) { t0[i] ^= C[i] ^ C[KM1024NS_LEN+i]; }
    for(int i=0;i<KM1024NS_LEN;i++) { C[i+KM1024NS_HALF] ^= t0[i]; }
#undef KM1024NS_HALF
#undef KM1024NS_LEN
}

__device__ __noinline__ void karat_mult_1536_r16_ns(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM1536NS_LEN  24
#define KM1536NS_HALF 8
    uint64_t a0a1[KM1536NS_HALF], a1a2[KM1536NS_HALF], a0a2[KM1536NS_HALF];
    uint64_t b0b1[KM1536NS_HALF], b1b2[KM1536NS_HALF], b0b2[KM1536NS_HALF];

    for(int i=0;i<KM1536NS_HALF;i++) { a0a1[i] = A[i]^A[KM1536NS_HALF+i]; }
    for(int i=0;i<KM1536NS_HALF;i++) { a1a2[i] = A[i+KM1536NS_HALF]^A[2*KM1536NS_HALF+i]; }
    for(int i=0;i<KM1536NS_HALF;i++) { a0a2[i] = A[i]^A[2*KM1536NS_HALF+i]; }
    for(int i=0;i<KM1536NS_HALF;i++) { b0b1[i] = B[i]^B[KM1536NS_HALF+i]; }
    for(int i=0;i<KM1536NS_HALF;i++) { b1b2[i] = B[i+KM1536NS_HALF]^B[2*KM1536NS_HALF+i]; }
    for(int i=0;i<KM1536NS_HALF;i++) { b0b2[i] = B[i]^B[2*KM1536NS_HALF+i]; }

    uint64_t D0[2*KM1536NS_HALF], D1[2*KM1536NS_HALF], D2[2*KM1536NS_HALF];
    uint64_t D3[2*KM1536NS_HALF], D4[2*KM1536NS_HALF], D5[2*KM1536NS_HALF];

    karat_mult_512_r16_ns(D0, A, B);
    karat_mult_512_r16_ns(D1, A+KM1536NS_HALF, B+KM1536NS_HALF);
    karat_mult_512_r16_ns(D2, A+2*KM1536NS_HALF, B+2*KM1536NS_HALF);
    karat_mult_512_r16_ns(D3, a0a1, b0b1);
    karat_mult_512_r16_ns(D4, a0a2, b0b2);
    karat_mult_512_r16_ns(D5, a1a2, b1b2);

    for(int i=0;i<KM1536NS_HALF;i++) {
        int j = i + KM1536NS_HALF;
        uint64_t middle0 = D0[i] ^ D1[i] ^ D0[j];
        C[i] = D0[i];
        C[j] = D3[i] ^ middle0;
        C[j + KM1536NS_HALF] = D4[i] ^ D2[i] ^ D3[j] ^ D1[j] ^ middle0;
        middle0 = D1[j] ^ D2[i] ^ D2[j];
        C[j + KM1536NS_HALF*2] = D5[i] ^ D4[j] ^ D0[j] ^ D1[i] ^ middle0;
        C[i + KM1536NS_HALF*4] = D5[j] ^ middle0;
        C[j + KM1536NS_HALF*4] = D2[j];
    }
#undef KM1536NS_LEN
#undef KM1536NS_HALF
}

__device__ __noinline__ void karat_mult_2048_r16_ns(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM2048NS_HALF 16
#define KM2048NS_LEN  32
    uint64_t t0[KM2048NS_LEN], a0a1[KM2048NS_HALF], b0b1[KM2048NS_HALF];
    for(int i=0;i<KM2048NS_HALF;i++) { a0a1[i] = A[i]^A[KM2048NS_HALF+i]; }
    for(int i=0;i<KM2048NS_HALF;i++) { b0b1[i] = B[i]^B[KM2048NS_HALF+i]; }
    karat_mult_1024_r16_ns(t0, a0a1, b0b1);
    karat_mult_1024_r16_ns(C, A, B);
    karat_mult_1024_r16_ns(C+KM2048NS_LEN, A+KM2048NS_HALF, B+KM2048NS_HALF);
    for(int i=0;i<KM2048NS_LEN;i++) { t0[i] ^= C[i] ^ C[KM2048NS_LEN+i]; }
    for(int i=0;i<KM2048NS_LEN;i++) { C[i+KM2048NS_HALF] ^= t0[i]; }
#undef KM2048NS_HALF
#undef KM2048NS_LEN
}

__device__ __noinline__ void karat_mult_4096_r16_ns(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM4096NS_HALF 32
#define KM4096NS_LEN  64
    uint64_t t0[KM4096NS_LEN], a0a1[KM4096NS_HALF], b0b1[KM4096NS_HALF];
    for(int i=0;i<KM4096NS_HALF;i++) { a0a1[i] = A[i]^A[KM4096NS_HALF+i]; }
    for(int i=0;i<KM4096NS_HALF;i++) { b0b1[i] = B[i]^B[KM4096NS_HALF+i]; }
    karat_mult_2048_r16_ns(t0, a0a1, b0b1);
    karat_mult_2048_r16_ns(C, A, B);
    karat_mult_2048_r16_ns(C+KM4096NS_LEN, A+KM4096NS_HALF, B+KM4096NS_HALF);
    for(int i=0;i<KM4096NS_LEN;i++) { t0[i] ^= C[i] ^ C[KM4096NS_LEN+i]; }
    for(int i=0;i<KM4096NS_LEN;i++) { C[i+KM4096NS_HALF] ^= t0[i]; }
#undef KM4096NS_HALF
#undef KM4096NS_LEN
}

#endif
