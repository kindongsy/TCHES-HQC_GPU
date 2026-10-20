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

/* 32×32 GF(2)[x] multiply via 16 hardware IMULs on 4-bit interleaved lanes. */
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

/* 64×64 GF(2)[x]: 3-way Karatsuba in radix-16-swapped u32 representation. */
__device__ __forceinline__ void _mull_64_r16(uint64_t *c0, uint64_t *c1, uint64_t a, uint64_t b)
{
    uint32_t a_lo = (uint32_t)a, a_hi = (uint32_t)(a >> 32);
    uint32_t b_lo = (uint32_t)b, b_hi = (uint32_t)(b >> 32);

    uint32_t sa_lo, sa_hi, sb_lo, sb_hi, stmp;
    SWAPMOVE_CONST_R16(sa_lo, a_lo, 0x0000F0F0u, 12, stmp);
    SWAPMOVE_R16(sa_lo, sa_lo, 0x00cc00ccu, 6, stmp);
    SWAPMOVE_R16(sa_lo, sa_lo, 0x0a0a0a0au, 3, stmp);

    SWAPMOVE_CONST_R16(sa_hi, a_hi, 0x0000F0F0u, 12, stmp);
    SWAPMOVE_R16(sa_hi, sa_hi, 0x00cc00ccu, 6, stmp);
    SWAPMOVE_R16(sa_hi, sa_hi, 0x0a0a0a0au, 3, stmp);

    SWAPMOVE_CONST_R16(sb_lo, b_lo, 0x0000F0F0u, 12, stmp);
    SWAPMOVE_R16(sb_lo, sb_lo, 0x00cc00ccu, 6, stmp);
    SWAPMOVE_R16(sb_lo, sb_lo, 0x0a0a0a0au, 3, stmp);

    SWAPMOVE_CONST_R16(sb_hi, b_hi, 0x0000F0F0u, 12, stmp);
    SWAPMOVE_R16(sb_hi, sb_hi, 0x00cc00ccu, 6, stmp);
    SWAPMOVE_R16(sb_hi, sb_hi, 0x0a0a0a0au, 3, stmp);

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

    SWAPMOVE_R16(r0, r0, 0x0a0a0a0au, 3, stmp);
    SWAPMOVE_R16(r0, r0, 0x00cc00ccu, 6, stmp);
    SWAPMOVE_R16(r0, r0, 0x0000F0F0u, 12, stmp);

    SWAPMOVE_R16(r1, r1, 0x0a0a0a0au, 3, stmp);
    SWAPMOVE_R16(r1, r1, 0x00cc00ccu, 6, stmp);
    SWAPMOVE_R16(r1, r1, 0x0000F0F0u, 12, stmp);

    SWAPMOVE_R16(r2, r2, 0x0a0a0a0au, 3, stmp);
    SWAPMOVE_R16(r2, r2, 0x00cc00ccu, 6, stmp);
    SWAPMOVE_R16(r2, r2, 0x0000F0F0u, 12, stmp);

    SWAPMOVE_R16(r3, r3, 0x0a0a0a0au, 3, stmp);
    SWAPMOVE_R16(r3, r3, 0x00cc00ccu, 6, stmp);
    SWAPMOVE_R16(r3, r3, 0x0000F0F0u, 12, stmp);

    *c0 = (uint64_t)r0 | ((uint64_t)r1 << 32);
    *c1 = (uint64_t)r2 | ((uint64_t)r3 << 32);
}

__device__ __noinline__ void karat_mult_128_r16(uint64_t *C, const uint64_t *A, const uint64_t *B) {
    uint64_t a0 = A[0], a1 = A[1];
    uint64_t b0 = B[0], b1 = B[1];
    uint64_t a0a1 = a0^a1, b0b1 = b0^b1;

    uint64_t t0,t1;
    _mull_64_r16(&t0, &t1, a0a1, b0b1);

    uint64_t c0, c1, c2, c3;
    _mull_64_r16(&c0, &c1, a0, b0);
    _mull_64_r16(&c2, &c3, a1, b1);
    t0 ^= c0 ^ c2;
    t1 ^= c1 ^ c3;
    c1 ^= t0;
    c2 ^= t1;

    C[0] = c0;
    C[1] = c1;
    C[2] = c2;
    C[3] = c3;
}

__device__ __noinline__ void karat_mult_256_r16(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM256R_HALF 2
#define KM256R_LEN  4
    uint64_t t0[KM256R_LEN], a0a1[KM256R_HALF], b0b1[KM256R_HALF];
    for(int i=0;i<KM256R_HALF;i++) { a0a1[i] = A[i]^A[KM256R_HALF+i]; }
    for(int i=0;i<KM256R_HALF;i++) { b0b1[i] = B[i]^B[KM256R_HALF+i]; }
    karat_mult_128_r16(t0, a0a1, b0b1);
    karat_mult_128_r16(C, A, B);
    karat_mult_128_r16(C+KM256R_LEN, A+KM256R_HALF, B+KM256R_HALF);
    for(int i=0;i<KM256R_LEN;i++) { t0[i] ^= C[i] ^ C[KM256R_LEN+i]; }
    for(int i=0;i<KM256R_LEN;i++) { C[i+KM256R_HALF] ^= t0[i]; }
#undef KM256R_HALF
#undef KM256R_LEN
}

__device__ __noinline__ void karat_mult_512_r16(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM512R_HALF 4
#define KM512R_LEN  8
    uint64_t t0[KM512R_LEN], a0a1[KM512R_HALF], b0b1[KM512R_HALF];
    for(int i=0;i<KM512R_HALF;i++) { a0a1[i] = A[i]^A[KM512R_HALF+i]; }
    for(int i=0;i<KM512R_HALF;i++) { b0b1[i] = B[i]^B[KM512R_HALF+i]; }
    karat_mult_256_r16(t0, a0a1, b0b1);
    karat_mult_256_r16(C, A, B);
    karat_mult_256_r16(C+KM512R_LEN, A+KM512R_HALF, B+KM512R_HALF);
    for(int i=0;i<KM512R_LEN;i++) { t0[i] ^= C[i] ^ C[KM512R_LEN+i]; }
    for(int i=0;i<KM512R_LEN;i++) { C[i+KM512R_HALF] ^= t0[i]; }
#undef KM512R_HALF
#undef KM512R_LEN
}

__device__ __noinline__ void karat_mult_1024_r16(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM1024R_HALF 8
#define KM1024R_LEN  16
    uint64_t t0[KM1024R_LEN], a0a1[KM1024R_HALF], b0b1[KM1024R_HALF];
    for(int i=0;i<KM1024R_HALF;i++) { a0a1[i] = A[i]^A[KM1024R_HALF+i]; }
    for(int i=0;i<KM1024R_HALF;i++) { b0b1[i] = B[i]^B[KM1024R_HALF+i]; }
    karat_mult_512_r16(t0, a0a1, b0b1);
    karat_mult_512_r16(C, A, B);
    karat_mult_512_r16(C+KM1024R_LEN, A+KM1024R_HALF, B+KM1024R_HALF);
    for(int i=0;i<KM1024R_LEN;i++) { t0[i] ^= C[i] ^ C[KM1024R_LEN+i]; }
    for(int i=0;i<KM1024R_LEN;i++) { C[i+KM1024R_HALF] ^= t0[i]; }
#undef KM1024R_HALF
#undef KM1024R_LEN
}

__device__ __noinline__ void karat_mult_1536_r16(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM1536R_LEN  24
#define KM1536R_HALF 8
    uint64_t a0a1[KM1536R_HALF], a1a2[KM1536R_HALF], a0a2[KM1536R_HALF];
    uint64_t b0b1[KM1536R_HALF], b1b2[KM1536R_HALF], b0b2[KM1536R_HALF];

    for(int i=0;i<KM1536R_HALF;i++) { a0a1[i] = A[i]^A[KM1536R_HALF+i]; }
    for(int i=0;i<KM1536R_HALF;i++) { a1a2[i] = A[i+KM1536R_HALF]^A[2*KM1536R_HALF+i]; }
    for(int i=0;i<KM1536R_HALF;i++) { a0a2[i] = A[i]^A[2*KM1536R_HALF+i]; }
    for(int i=0;i<KM1536R_HALF;i++) { b0b1[i] = B[i]^B[KM1536R_HALF+i]; }
    for(int i=0;i<KM1536R_HALF;i++) { b1b2[i] = B[i+KM1536R_HALF]^B[2*KM1536R_HALF+i]; }
    for(int i=0;i<KM1536R_HALF;i++) { b0b2[i] = B[i]^B[2*KM1536R_HALF+i]; }

    uint64_t D0[2*KM1536R_HALF], D1[2*KM1536R_HALF], D2[2*KM1536R_HALF];
    uint64_t D3[2*KM1536R_HALF], D4[2*KM1536R_HALF], D5[2*KM1536R_HALF];

    karat_mult_512_r16(D0, A, B);
    karat_mult_512_r16(D1, A+KM1536R_HALF, B+KM1536R_HALF);
    karat_mult_512_r16(D2, A+2*KM1536R_HALF, B+2*KM1536R_HALF);
    karat_mult_512_r16(D3, a0a1, b0b1);
    karat_mult_512_r16(D4, a0a2, b0b2);
    karat_mult_512_r16(D5, a1a2, b1b2);

    for(int i=0;i<KM1536R_HALF;i++) {
        int j = i + KM1536R_HALF;
        uint64_t middle0 = D0[i] ^ D1[i] ^ D0[j];
        C[i] = D0[i];
        C[j] = D3[i] ^ middle0;
        C[j + KM1536R_HALF] = D4[i] ^ D2[i] ^ D3[j] ^ D1[j] ^ middle0;
        middle0 = D1[j] ^ D2[i] ^ D2[j];
        C[j + KM1536R_HALF*2] = D5[i] ^ D4[j] ^ D0[j] ^ D1[i] ^ middle0;
        C[i + KM1536R_HALF*4] = D5[j] ^ middle0;
        C[j + KM1536R_HALF*4] = D2[j];
    }
#undef KM1536R_LEN
#undef KM1536R_HALF
}

__device__ __noinline__ void karat_mult_2048_r16(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM2048R_HALF 16
#define KM2048R_LEN  32
    uint64_t t0[KM2048R_LEN], a0a1[KM2048R_HALF], b0b1[KM2048R_HALF];
    for(int i=0;i<KM2048R_HALF;i++) { a0a1[i] = A[i]^A[KM2048R_HALF+i]; }
    for(int i=0;i<KM2048R_HALF;i++) { b0b1[i] = B[i]^B[KM2048R_HALF+i]; }
    karat_mult_1024_r16(t0, a0a1, b0b1);
    karat_mult_1024_r16(C, A, B);
    karat_mult_1024_r16(C+KM2048R_LEN, A+KM2048R_HALF, B+KM2048R_HALF);
    for(int i=0;i<KM2048R_LEN;i++) { t0[i] ^= C[i] ^ C[KM2048R_LEN+i]; }
    for(int i=0;i<KM2048R_LEN;i++) { C[i+KM2048R_HALF] ^= t0[i]; }
#undef KM2048R_HALF
#undef KM2048R_LEN
}

__device__ __noinline__ void karat_mult_4096_r16(uint64_t *C, const uint64_t *A, const uint64_t *B) {
#define KM4096R_HALF 32
#define KM4096R_LEN  64
    uint64_t t0[KM4096R_LEN], a0a1[KM4096R_HALF], b0b1[KM4096R_HALF];
    for(int i=0;i<KM4096R_HALF;i++) { a0a1[i] = A[i]^A[KM4096R_HALF+i]; }
    for(int i=0;i<KM4096R_HALF;i++) { b0b1[i] = B[i]^B[KM4096R_HALF+i]; }
    karat_mult_2048_r16(t0, a0a1, b0b1);
    karat_mult_2048_r16(C, A, B);
    karat_mult_2048_r16(C+KM4096R_LEN, A+KM4096R_HALF, B+KM4096R_HALF);
    for(int i=0;i<KM4096R_LEN;i++) { t0[i] ^= C[i] ^ C[KM4096R_LEN+i]; }
    for(int i=0;i<KM4096R_LEN;i++) { C[i+KM4096R_HALF] ^= t0[i]; }
#undef KM4096R_HALF
#undef KM4096R_LEN
}

__device__ __noinline__ void karat_mult_1536_r16_warp(uint64_t *C,
                                                      const uint64_t *A,
                                                      const uint64_t *B,
                                                      uint64_t *ws)
{
#define KM1536R_HALF 8
    const unsigned lane = threadIdx.x & 31u;

    uint64_t *D    = ws;
    uint64_t *aXaY = ws + 96;
    uint64_t *bXbY = ws + 120;

    for (int t = (int)lane; t < 48; t += 32) {
        const int slot     = t >> 3;
        const int k        = t & 7;
        const int slot_mod = slot - (slot >= 3 ? 3 : 0);
        const uint64_t *src = (slot < 3) ? A : B;
        uint64_t       *dst = (slot < 3) ? aXaY : bXbY;
        const int o0 = (slot_mod == 2) ? 8  : 0;
        const int o1 = (slot_mod == 0) ? 8  : 16;
        dst[slot_mod * 8 + k] = src[o0 + k] ^ src[o1 + k];
    }
    __syncwarp();

    const uint64_t *A_tbl[6] = {
        A,
        A + 1 * KM1536R_HALF,
        A + 2 * KM1536R_HALF,
        aXaY + 0 * KM1536R_HALF,
        aXaY + 1 * KM1536R_HALF,
        aXaY + 2 * KM1536R_HALF,
    };
    const uint64_t *B_tbl[6] = {
        B,
        B + 1 * KM1536R_HALF,
        B + 2 * KM1536R_HALF,
        bXbY + 0 * KM1536R_HALF,
        bXbY + 1 * KM1536R_HALF,
        bXbY + 2 * KM1536R_HALF,
    };

    if (lane < 6) {
        karat_mult_512_r16(D + lane * (2 * KM1536R_HALF),
                           A_tbl[lane],
                           B_tbl[lane]);
    }
    __syncwarp();

    const uint64_t *D0 = D + 0  * (2 * KM1536R_HALF);
    const uint64_t *D1 = D + 1  * (2 * KM1536R_HALF);
    const uint64_t *D2 = D + 2  * (2 * KM1536R_HALF);
    const uint64_t *D3 = D + 3  * (2 * KM1536R_HALF);
    const uint64_t *D4 = D + 4  * (2 * KM1536R_HALF);
    const uint64_t *D5 = D + 5  * (2 * KM1536R_HALF);

    for (int i = (int)lane; i < KM1536R_HALF; i += 32) {
        const int j = i + KM1536R_HALF;
        uint64_t middle0 = D0[i] ^ D1[i] ^ D0[j];
        C[i]                       = D0[i];
        C[j]                       = D3[i] ^ middle0;
        C[j + KM1536R_HALF]        = D4[i] ^ D2[i] ^ D3[j] ^ D1[j] ^ middle0;
        middle0                    = D1[j] ^ D2[i] ^ D2[j];
        C[j + KM1536R_HALF * 2]    = D5[i] ^ D4[j] ^ D0[j] ^ D1[i] ^ middle0;
        C[i + KM1536R_HALF * 4]    = D5[j] ^ middle0;
        C[j + KM1536R_HALF * 4]    = D2[j];
    }
    __syncwarp();
#undef KM1536R_HALF
}

__device__ __noinline__ void karat_mult_1024_r16_pair_warp(
    uint64_t *C0, const uint64_t *A0, const uint64_t *B0,
    uint64_t *C1, const uint64_t *A1, const uint64_t *B1,
    uint64_t *ws)
{
#define KM1024R_HALF 8
    const unsigned lane = threadIdx.x & 31u;

    uint64_t *D       = ws;
    uint64_t *a0a1_0  = ws + 96;
    uint64_t *b0b1_0  = ws + 104;
    uint64_t *a0a1_1  = ws + 112;
    uint64_t *b0b1_1  = ws + 120;

    for (int t = (int)lane; t < 32; t += 32) {
        const int slot = t >> 3;
        const int k    = t & 7;
        const uint64_t *src;
        uint64_t       *dst;
        switch (slot) {
            case 0: src = A0;
            dst = a0a1_0;
            break;
            case 1: src = B0;
            dst = b0b1_0;
            break;
            case 2: src = A1;
            dst = a0a1_1;
            break;
            default:src = B1;
            dst = b0b1_1;
            break;
        }
        dst[k] = src[k] ^ src[KM1024R_HALF + k];
    }
    __syncwarp();

    const uint64_t *A_tbl[6] = {
        A0,
        A0 + KM1024R_HALF,
        a0a1_0,
        A1,
        A1 + KM1024R_HALF,
        a0a1_1,
    };
    const uint64_t *B_tbl[6] = {
        B0, B0 + KM1024R_HALF, b0b1_0,
        B1, B1 + KM1024R_HALF, b0b1_1,
    };
    if (lane < 6) {
        karat_mult_512_r16(D + lane * (2 * KM1024R_HALF),
                           A_tbl[lane],
                           B_tbl[lane]);
    }
    __syncwarp();

    for (int t = (int)lane; t < 64; t += 32) {
        const int p = t >> 5;
        const int i = t & 31;
        uint64_t       *Cp  = (p == 0) ? C0 : C1;
        const uint64_t *D0p = D + p * 48 + 0;
        const uint64_t *D1p = D + p * 48 + 16;
        const uint64_t *D2p = D + p * 48 + 32;
        uint64_t v;
        if (i < 8) {
            v = D0p[i];
        } else if (i < 16) {
            v = D0p[i] ^ D2p[i - 8] ^ D0p[i - 8] ^ D1p[i - 8];
        } else if (i < 24) {
            v = D1p[i - 16] ^ D2p[i - 8] ^ D0p[i - 8] ^ D1p[i - 8];
        } else {
            v = D1p[i - 16];
        }
        Cp[i] = v;
    }
    __syncwarp();
#undef KM1024R_HALF
}

__device__ __noinline__ void karat_mult_512_r16_quad_warp(
    uint64_t *C0, const uint64_t *A0, const uint64_t *B0,
    uint64_t *C1, const uint64_t *A1, const uint64_t *B1,
    uint64_t *C2, const uint64_t *A2, const uint64_t *B2,
    uint64_t *C3, const uint64_t *A3, const uint64_t *B3,
    uint64_t *ws)
{
#define KM512R_HALF 4
    const unsigned lane = threadIdx.x & 31u;

    uint64_t *D    = ws;
    uint64_t *aXaY = ws + 96;
    uint64_t *bXbY = ws + 112;

    const uint64_t *A_outer[4] = { A0, A1, A2, A3 };
    const uint64_t *B_outer[4] = { B0, B1, B2, B3 };
    uint64_t       *C_outer[4] = { C0, C1, C2, C3 };

    for (int t = (int)lane; t < 32; t += 32) {
        const int slot   = t >> 2;
        const int k      = t & 3;
        const int outer  = slot >> 1;
        const int is_b   = slot & 1;
        const uint64_t *src = is_b ? B_outer[outer] : A_outer[outer];
        uint64_t       *dst = (is_b ? bXbY : aXaY) + outer * KM512R_HALF;
        dst[k] = src[k] ^ src[KM512R_HALF + k];
    }
    __syncwarp();

    if (lane < 12) {
        const int outer = lane / 3;
        const int phase = lane - outer * 3;
        const uint64_t *Aout = A_outer[outer];
        const uint64_t *Bout = B_outer[outer];
        const uint64_t *Asub;
        const uint64_t *Bsub;
        if (phase == 0) {
            Asub = Aout;
            Bsub = Bout;
        } else if (phase == 1) {
            Asub = Aout + KM512R_HALF;
            Bsub = Bout + KM512R_HALF;
        } else {
            Asub = aXaY + outer * KM512R_HALF;
            Bsub = bXbY + outer * KM512R_HALF;
        }
        karat_mult_256_r16(D + lane * (2 * KM512R_HALF), Asub, Bsub);
    }
    __syncwarp();

    for (int t = (int)lane; t < 64; t += 32) {
        const int o = t >> 4;
        const int i = t & 15;
        uint64_t       *Co  = C_outer[o];
        const uint64_t *D0o = D + (3 * o + 0) * (2 * KM512R_HALF);
        const uint64_t *D1o = D + (3 * o + 1) * (2 * KM512R_HALF);
        const uint64_t *D2o = D + (3 * o + 2) * (2 * KM512R_HALF);
        uint64_t v;
        if (i < 4) {
            v = D0o[i];
        } else if (i < 8) {
            v = D0o[i] ^ D2o[i - 4] ^ D0o[i - 4] ^ D1o[i - 4];
        } else if (i < 12) {
            v = D1o[i - 8] ^ D2o[i - 4] ^ D0o[i - 4] ^ D1o[i - 4];
        } else {
            v = D1o[i - 8];
        }
        Co[i] = v;
    }
    __syncwarp();
#undef KM512R_HALF
}

__device__ __noinline__ void karat_mult_1536_r16_dual_warp(
    uint64_t *C0, const uint64_t *A0, const uint64_t *B0,
    uint64_t *C1, const uint64_t *A1, const uint64_t *B1,
    uint64_t *ws)
{
#define KM1536RD_HALF 8
    const unsigned lane = threadIdx.x & 31u;

    uint64_t *D    = ws;
    uint64_t *aXaY = ws + 192;
    uint64_t *bXbY = ws + 240;

    const uint64_t *A_tbl_outer[2] = { A0, A1 };
    const uint64_t *B_tbl_outer[2] = { B0, B1 };
    for (int t = (int)lane; t < 96; t += 32) {
        const int outer    = t / 48;
        const int in_outer = t - outer * 48;
        const int is_b     = in_outer / 24;
        const int slot_mod = (in_outer - is_b * 24) >> 3;
        const int k        = in_outer & 7;
        const uint64_t *src = is_b ? B_tbl_outer[outer] : A_tbl_outer[outer];
        uint64_t       *dst = (is_b ? bXbY : aXaY) + (outer * 3 + slot_mod) * KM1536RD_HALF;
        const int o0 = (slot_mod == 2) ? 8  : 0;
        const int o1 = (slot_mod == 0) ? 8  : 16;
        dst[k] = src[o0 + k] ^ src[o1 + k];
    }
    __syncwarp();

    const uint64_t *A_sub[12] = {
        A0,
        A0 + 1 * KM1536RD_HALF,
        A0 + 2 * KM1536RD_HALF,
        aXaY + 0 * KM1536RD_HALF,
        aXaY + 1 * KM1536RD_HALF,
        aXaY + 2 * KM1536RD_HALF,
        A1,
        A1 + 1 * KM1536RD_HALF,
        A1 + 2 * KM1536RD_HALF,
        aXaY + 3 * KM1536RD_HALF,
        aXaY + 4 * KM1536RD_HALF,
        aXaY + 5 * KM1536RD_HALF,
    };
    const uint64_t *B_sub[12] = {
        B0,
        B0 + 1 * KM1536RD_HALF,
        B0 + 2 * KM1536RD_HALF,
        bXbY + 0 * KM1536RD_HALF,
        bXbY + 1 * KM1536RD_HALF,
        bXbY + 2 * KM1536RD_HALF,
        B1,
        B1 + 1 * KM1536RD_HALF,
        B1 + 2 * KM1536RD_HALF,
        bXbY + 3 * KM1536RD_HALF,
        bXbY + 4 * KM1536RD_HALF,
        bXbY + 5 * KM1536RD_HALF,
    };

    if (lane < 12) {
        karat_mult_512_r16(D + lane * (2 * KM1536RD_HALF),
                           A_sub[lane],
                           B_sub[lane]);
    }
    __syncwarp();

    uint64_t       *C_outer[2] = { C0, C1 };
    for (int t = (int)lane; t < 96; t += 32) {
        const int outer = t / 48;
        const int slot  = t - outer * 48;
        const int bucket = slot >> 3;
        const int k      = slot & 7;
        uint64_t *Cp = C_outer[outer];
        const uint64_t *Dp = D + outer * 6 * (2 * KM1536RD_HALF);
        const uint64_t *D0 = Dp + 0 * (2 * KM1536RD_HALF);
        const uint64_t *D1 = Dp + 1 * (2 * KM1536RD_HALF);
        const uint64_t *D2 = Dp + 2 * (2 * KM1536RD_HALF);
        const uint64_t *D3 = Dp + 3 * (2 * KM1536RD_HALF);
        const uint64_t *D4 = Dp + 4 * (2 * KM1536RD_HALF);
        const uint64_t *D5 = Dp + 5 * (2 * KM1536RD_HALF);
        uint64_t v;
        if      (bucket == 0) v = D0[k];
        else if (bucket == 1) v = D3[k]   ^ D0[k] ^ D1[k] ^ D0[k + 8];
        else if (bucket == 2) v = D4[k]   ^ D2[k] ^ D3[k + 8] ^ D1[k + 8]
                                ^ D0[k]   ^ D1[k] ^ D0[k + 8];
        else if (bucket == 3) v = D5[k]   ^ D4[k + 8] ^ D0[k + 8] ^ D1[k]
                                ^ D1[k+8] ^ D2[k]     ^ D2[k + 8];
        else if (bucket == 4) v = D5[k+8] ^ D1[k + 8] ^ D2[k] ^ D2[k + 8];
        else                  v = D2[k + 8];
        Cp[slot] = v;
    }
    __syncwarp();
#undef KM1536RD_HALF
}

__device__ __noinline__ void karat_mult_4096_r16_warp(uint64_t *C,
                                                      const uint64_t *A,
                                                      const uint64_t *B,
                                                      uint64_t *ws)
{
    const unsigned lane = threadIdx.x & 31u;
    uint64_t *a_op    = ws;
    uint64_t *b_op    = ws + 144;
    uint64_t *leafout = ws + 288;
    uint64_t *D       = ws + 576;

    const int qmask[9] = {0x1, 0x2, 0x3, 0x4, 0x8, 0xC, 0x5, 0xA, 0xF};
    for (int t = (int)lane; t < 144; t += 32) {
        int o = t >> 4, k = t & 15, m = qmask[o];
        uint64_t av = 0, bv = 0;
        if (m & 1) { av ^= A[k];      bv ^= B[k];      }
        if (m & 2) { av ^= A[16 + k]; bv ^= B[16 + k]; }
        if (m & 4) { av ^= A[32 + k]; bv ^= B[32 + k]; }
        if (m & 8) { av ^= A[48 + k]; bv ^= B[48 + k]; }
        a_op[t] = av;
        b_op[t] = bv;
    }
    __syncwarp();

    if (lane < 9)
        karat_mult_1024_r16(leafout + lane * 32, a_op + lane * 16, b_op + lane * 16);
    __syncwarp();

    for (int t = (int)lane; t < 192; t += 32) {
        int p = t / 64, i = t % 64;
        const uint64_t *E0 = leafout + (3 * p + 0) * 32;
        const uint64_t *E1 = leafout + (3 * p + 1) * 32;
        const uint64_t *E2 = leafout + (3 * p + 2) * 32;
        uint64_t v = 0;
        if (i < 32)            v ^= E0[i];
        if (i >= 32)           v ^= E1[i - 32];
        if (i >= 16 && i < 48) { int m = i - 16; v ^= E0[m] ^ E1[m] ^ E2[m]; }
        D[t] = v;
    }
    __syncwarp();

    const uint64_t *D0 = D, *D1 = D + 64, *D2 = D + 128;
    for (int i = (int)lane; i < 128; i += 32) {
        uint64_t v = 0;
        if (i < 64)            v ^= D0[i];
        if (i >= 64)           v ^= D1[i - 64];
        if (i >= 32 && i < 96) { int m = i - 32; v ^= D0[m] ^ D1[m] ^ D2[m]; }
        C[i] = v;
    }
    __syncwarp();
}

__device__ __noinline__ void karat_mult_4096_r16_dual_warp(
        uint64_t *C0, uint64_t *C1,
        const uint64_t *A0, const uint64_t *B0,
        const uint64_t *A1, const uint64_t *B1,
        uint64_t *ws)
{
    const unsigned lane = threadIdx.x & 31u;
    uint64_t *a_op    = ws;
    uint64_t *b_op    = ws + 288;
    uint64_t *leafout = ws + 576;
    uint64_t *D       = ws + 1152;
    const int qmask[9] = {0x1, 0x2, 0x3, 0x4, 0x8, 0xC, 0x5, 0xA, 0xF};

    for (int t = (int)lane; t < 288; t += 32) {
        int leaf = t >> 4, k = t & 15;
        int o = (leaf < 9) ? leaf : leaf - 9;
        const uint64_t *A = (leaf < 9) ? A0 : A1;
        const uint64_t *B = (leaf < 9) ? B0 : B1;
        int m = qmask[o];
        uint64_t av = 0, bv = 0;
        if (m & 1) { av ^= A[k];      bv ^= B[k];      }
        if (m & 2) { av ^= A[16 + k]; bv ^= B[16 + k]; }
        if (m & 4) { av ^= A[32 + k]; bv ^= B[32 + k]; }
        if (m & 8) { av ^= A[48 + k]; bv ^= B[48 + k]; }
        a_op[t] = av;
        b_op[t] = bv;
    }
    __syncwarp();

    if (lane < 18)
        karat_mult_1024_r16(leafout + lane * 32, a_op + lane * 16, b_op + lane * 16);
    __syncwarp();

    for (int t = (int)lane; t < 384; t += 32) {
        int mul = t / 192, tt = t - mul * 192;
        int p = tt / 64, i = tt % 64;
        const uint64_t *base = leafout + mul * 9 * 32;
        const uint64_t *E0 = base + (3 * p + 0) * 32;
        const uint64_t *E1 = base + (3 * p + 1) * 32;
        const uint64_t *E2 = base + (3 * p + 2) * 32;
        uint64_t v = 0;
        if (i < 32)             v ^= E0[i];
        if (i >= 32)            v ^= E1[i - 32];
        if (i >= 16 && i < 48) { int m = i - 16; v ^= E0[m] ^ E1[m] ^ E2[m]; }
        D[mul * 192 + tt] = v;
    }
    __syncwarp();

    for (int t = (int)lane; t < 256; t += 32) {
        int mul = t / 128, i = t - mul * 128;
        const uint64_t *Dm = D + mul * 192;
        const uint64_t *D0 = Dm, *D1 = Dm + 64, *D2 = Dm + 128;
        uint64_t *C = (mul == 0) ? C0 : C1;
        uint64_t v = 0;
        if (i < 64)             v ^= D0[i];
        if (i >= 64)            v ^= D1[i - 64];
        if (i >= 32 && i < 96) { int m = i - 32; v ^= D0[m] ^ D1[m] ^ D2[m]; }
        C[i] = v;
    }
    __syncwarp();
}

__device__ __noinline__ void karat_mult_4096_r16_triple_warp(
        uint64_t *C0, uint64_t *C1, uint64_t *C2,
        const uint64_t *A0, const uint64_t *B0,
        const uint64_t *A1, const uint64_t *B1,
        const uint64_t *A2, const uint64_t *B2,
        uint64_t *ws)
{
    const unsigned lane = threadIdx.x & 31u;
    uint64_t *a_op    = ws;
    uint64_t *b_op    = ws + 432;
    uint64_t *leafout = ws + 864;
    uint64_t *D       = ws + 1728;
    const int qmask[9] = {0x1, 0x2, 0x3, 0x4, 0x8, 0xC, 0x5, 0xA, 0xF};

    for (int t = (int)lane; t < 432; t += 32) {
        int leaf = t >> 4, k = t & 15;
        int mul = leaf / 9, o = leaf - mul * 9;
        const uint64_t *A = (mul == 0) ? A0 : (mul == 1) ? A1 : A2;
        const uint64_t *B = (mul == 0) ? B0 : (mul == 1) ? B1 : B2;
        int m = qmask[o];
        uint64_t av = 0, bv = 0;
        if (m & 1) { av ^= A[k];      bv ^= B[k];      }
        if (m & 2) { av ^= A[16 + k]; bv ^= B[16 + k]; }
        if (m & 4) { av ^= A[32 + k]; bv ^= B[32 + k]; }
        if (m & 8) { av ^= A[48 + k]; bv ^= B[48 + k]; }
        a_op[t] = av;
        b_op[t] = bv;
    }
    __syncwarp();

    if (lane < 27)
        karat_mult_1024_r16(leafout + lane * 32, a_op + lane * 16, b_op + lane * 16);
    __syncwarp();

    for (int t = (int)lane; t < 576; t += 32) {
        int mul = t / 192, tt = t - mul * 192;
        int p = tt / 64, i = tt % 64;
        const uint64_t *base = leafout + mul * 9 * 32;
        const uint64_t *E0 = base + (3 * p + 0) * 32;
        const uint64_t *E1 = base + (3 * p + 1) * 32;
        const uint64_t *E2 = base + (3 * p + 2) * 32;
        uint64_t v = 0;
        if (i < 32)             v ^= E0[i];
        if (i >= 32)            v ^= E1[i - 32];
        if (i >= 16 && i < 48) { int m = i - 16; v ^= E0[m] ^ E1[m] ^ E2[m]; }
        D[mul * 192 + tt] = v;
    }
    __syncwarp();

    for (int t = (int)lane; t < 384; t += 32) {
        int mul = t / 128, i = t - mul * 128;
        const uint64_t *Dm = D + mul * 192;
        const uint64_t *D0 = Dm, *D1 = Dm + 64, *D2 = Dm + 128;
        uint64_t *C = (mul == 0) ? C0 : (mul == 1) ? C1 : C2;
        uint64_t v = 0;
        if (i < 64)             v ^= D0[i];
        if (i >= 64)            v ^= D1[i - 64];
        if (i >= 32 && i < 96) { int m = i - 32; v ^= D0[m] ^ D1[m] ^ D2[m]; }
        C[i] = v;
    }
    __syncwarp();
}

#endif
