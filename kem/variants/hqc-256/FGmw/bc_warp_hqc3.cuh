#ifndef BC_WARP_HQC3_CUH
#define BC_WARP_HQC3_CUH

/* ---- forward cvt_to_fft for w=32768 (layer params from scalar) ---- */
__device__ void cvt_to_fft_256_32768_warp(uint32_t *poly)
{
    cvt_layer_warp<512, 32, 1>(poly);
    cvt_layer_warp<256, 16, 2>(poly);
    cvt_layer_warp<128, 8, 4>(poly);
    cvt_layer_warp<512, 128, 1>(poly);
    cvt_layer_warp<256, 128, 2>(poly);
    cvt_layer_warp<64, 16, 8>(poly);
    cvt_layer_warp<32, 8, 16>(poly);
    cvt_layer_warp<64, 32, 8>(poly);
    cvt_layer_warp<16, 8, 32>(poly);
}

/* ---- forward repr_s8 for w=32768 (block-per-lane) ---- */
__device__ void repr_s8_1_32768_warp(uint32_t *poly)
{
    const unsigned lane = threadIdx.x & 31u;

    for (int b = (int)lane; b < 1; b += 32) {
        uint32_t *ptr = poly + b * 1024;
        for (int i = (16384 / 32) - 4; i >= 0; i -= 4) {
            uint32_t p0 = ptr[i + (16384 / 32)];
            uint32_t p1 = ptr[i + (16384 / 32) + 1];
            uint32_t p2 = ptr[i + (16384 / 32) + 2];
            uint32_t p3 = ptr[i + (16384 / 32) + 3];
            uint32_t q0 = ptr[i + (64 / 32)];
            uint32_t q1 = ptr[i + (64 / 32) + 1];
            uint32_t q2 = ptr[i + (64 / 32) + 2];
            uint32_t q3 = ptr[i + (64 / 32) + 3];
            ptr[i + (64 / 32)]     = q0 ^ p0;
            ptr[i + (64 / 32) + 1] = q1 ^ p1;
            ptr[i + (64 / 32) + 2] = q2 ^ p2;
            ptr[i + (64 / 32) + 3] = q3 ^ p3;
        }
    }
    __syncwarp();

    for (int b = (int)lane; b < 2; b += 32) {
        uint32_t *ptr = poly + b * 512;
        for (int i = (8192 / 32) - 4; i >= 0; i -= 4) {
            uint32_t p0 = ptr[i + (8192 / 32)];
            uint32_t p1 = ptr[i + (8192 / 32) + 1];
            uint32_t p2 = ptr[i + (8192 / 32) + 2];
            uint32_t p3 = ptr[i + (8192 / 32) + 3];
            uint32_t q0 = ptr[i + 1];
            uint32_t q1 = ptr[i + 1 + 1];
            uint32_t q2 = ptr[i + 1 + 2];
            uint32_t q3 = ptr[i + 1 + 3];
            ptr[i + 1]     = q0 ^ p0;
            ptr[i + 1 + 1] = q1 ^ p1;
            ptr[i + 1 + 2] = q2 ^ p2;
            ptr[i + 1 + 3] = q3 ^ p3;
        }
    }
    __syncwarp();

    for (int b = (int)lane; b < 4; b += 32) {
        uint32_t *ptr = poly + b * 256;
        uint32_t leftover = 0;
        for (int i = (4096 / 32) - 4; i >= 0; i -= 4) {
            uint32_t p3 = ptr[i + (4096 / 32) + 3];
            uint32_t p2 = ptr[i + (4096 / 32) + 2];
            uint32_t p1 = ptr[i + (4096 / 32) + 1];
            uint32_t p0 = ptr[i + (4096 / 32)];
            uint32_t q3 = ptr[i + 1 + 3];
            uint32_t q2 = ptr[i + 1 + 2];
            uint32_t q1 = ptr[i + 1 + 1];
            uint32_t q0 = ptr[i + 1];
            ptr[i + 1 + 3] = q3 ^ (p3 >> 16) ^ (leftover << 16);
            ptr[i + 1 + 2] = q2 ^ (p2 >> 16) ^ (p3 << 16);
            ptr[i + 1 + 1] = q1 ^ (p1 >> 16) ^ (p2 << 16);
            ptr[i + 1]     = q0 ^ (p0 >> 16) ^ (p1 << 16);
            leftover = p0;
        }
        ptr[0] ^= (leftover << 16);
    }
    __syncwarp();

    for (int b = (int)lane; b < 8; b += 32) {
        uint32_t *ptr = poly + b * 128;
        uint32_t leftover = 0;
        for (int i = (2048 / 32) - 4; i >= 0; i -= 4) {
            uint32_t p3 = ptr[i + (2048 / 32) + 3];
            uint32_t p2 = ptr[i + (2048 / 32) + 2];
            uint32_t p1 = ptr[i + (2048 / 32) + 1];
            uint32_t p0 = ptr[i + (2048 / 32)];
            uint32_t q3 = ptr[i + 1 + 3];
            uint32_t q2 = ptr[i + 1 + 2];
            uint32_t q1 = ptr[i + 1 + 1];
            uint32_t q0 = ptr[i + 1];
            ptr[i + 1 + 3] = q3 ^ (p3 >> 24) ^ (leftover << 8);
            ptr[i + 1 + 2] = q2 ^ (p2 >> 24) ^ (p3 << 8);
            ptr[i + 1 + 1] = q1 ^ (p1 >> 24) ^ (p2 << 8);
            ptr[i + 1]     = q0 ^ (p0 >> 24) ^ (p1 << 8);
            leftover = p0;
        }
        ptr[0] ^= (leftover << 8);
    }
    __syncwarp();

    for (int b = (int)lane; b < 16; b += 32) {
        uint32_t *ptr = poly + b * 64;
        uint32_t leftover = 0;
        for (int i = (1024 / 32) - 4; i >= 0; i -= 4) {
            uint32_t p3 = ptr[i + (1024 / 32) + 3];
            uint32_t p2 = ptr[i + (1024 / 32) + 2];
            uint32_t p1 = ptr[i + (1024 / 32) + 1];
            uint32_t p0 = ptr[i + (1024 / 32)];
            uint32_t q3 = ptr[i + 1 + 3];
            uint32_t q2 = ptr[i + 1 + 2];
            uint32_t q1 = ptr[i + 1 + 1];
            uint32_t q0 = ptr[i + 1];
            ptr[i + 1 + 3] = q3 ^ (p3 >> 28) ^ (leftover << 4);
            ptr[i + 1 + 2] = q2 ^ (p2 >> 28) ^ (p3 << 4);
            ptr[i + 1 + 1] = q1 ^ (p1 >> 28) ^ (p2 << 4);
            ptr[i + 1]     = q0 ^ (p0 >> 28) ^ (p1 << 4);
            leftover = p0;
        }
        ptr[0] ^= (leftover << 4);
    }
    __syncwarp();

    for (int b = (int)lane; b < 32; b += 32) {
        uint32_t *ptr = poly + b * 32;
        uint32_t leftover = 0;
        for (int i = (512 / 32) - 4; i >= 0; i -= 4) {
            uint32_t p3 = ptr[i + (512 / 32) + 3];
            uint32_t p2 = ptr[i + (512 / 32) + 2];
            uint32_t p1 = ptr[i + (512 / 32) + 1];
            uint32_t p0 = ptr[i + (512 / 32)];
            uint32_t q3 = ptr[i + 1 + 3];
            uint32_t q2 = ptr[i + 1 + 2];
            uint32_t q1 = ptr[i + 1 + 1];
            uint32_t q0 = ptr[i + 1];
            ptr[i + 1 + 3] = q3 ^ (p3 >> 30) ^ (leftover << 2);
            ptr[i + 1 + 2] = q2 ^ (p2 >> 30) ^ (p3 << 2);
            ptr[i + 1 + 1] = q1 ^ (p1 >> 30) ^ (p2 << 2);
            ptr[i + 1]     = q0 ^ (p0 >> 30) ^ (p1 << 2);
            leftover = p0;
        }
        ptr[0] ^= (leftover << 2);
    }
    __syncwarp();

    for (int b = (int)lane; b < 64; b += 32) {
        uint32_t *ptr = poly + b * 16;
        uint32_t leftover = 0;
        for (int i = (256 / 32) - 4; i >= 0; i -= 4) {
            uint32_t p3 = ptr[i + (256 / 32) + 3];
            uint32_t p2 = ptr[i + (256 / 32) + 2];
            uint32_t p1 = ptr[i + (256 / 32) + 1];
            uint32_t p0 = ptr[i + (256 / 32)];
            uint32_t q3 = ptr[i + 1 + 3];
            uint32_t q2 = ptr[i + 1 + 2];
            uint32_t q1 = ptr[i + 1 + 1];
            uint32_t q0 = ptr[i + 1];
            ptr[i + 1 + 3] = q3 ^ (p3 >> 31) ^ (leftover << 1);
            ptr[i + 1 + 2] = q2 ^ (p2 >> 31) ^ (p3 << 1);
            ptr[i + 1 + 1] = q1 ^ (p1 >> 31) ^ (p2 << 1);
            ptr[i + 1]     = q0 ^ (p0 >> 31) ^ (p1 << 1);
            leftover = p0;
        }
        ptr[0] ^= (leftover << 1);
    }
    __syncwarp();
}

/* forward basis conversion on a 32768-bit block (HQC-3 main FFT prepare). */
__device__ void bc_1_32768_warp(uint32_t *poly)
{
    repr_s8_1_32768_warp(poly);
    cvt_to_fft_256_32768_warp(poly);
    bc_1_256_warp(poly, 32768 / 256);
}

/* ---- inverse icvt_to_poly for w=65536 (layer params from scalar) ---- */
__device__ void icvt_to_poly_256_65536_warp(uint32_t *poly)
{
    icvt_layer_warp<16, 8, 64>(poly);
    icvt_layer_warp<64, 32, 16>(poly);
    icvt_layer_warp<32, 8, 32>(poly);
    icvt_layer_warp<64, 16, 16>(poly);
    icvt_layer_warp<256, 128, 4>(poly);
    icvt_layer_warp<1024, 512, 1>(poly);
    icvt_layer_warp<512, 128, 2>(poly);
    icvt_layer_warp<1024, 256, 1>(poly);
    icvt_layer_warp<128, 8, 8>(poly);
    icvt_layer_warp<256, 16, 4>(poly);
    icvt_layer_warp<512, 32, 2>(poly);
    icvt_layer_warp<1024, 64, 1>(poly);
}

#define IREPR_SHIFT_LAYER(JC, STRIDE, SZ, S, IS)                              \
    for (int b = (int)lane; b < (JC); b += 32) {                              \
        uint32_t *ptr = poly + b * (STRIDE);                                  \
        uint32_t leftover = 0;                                                \
        for (int i = 0; i < (SZ); i += 4) {                                   \
            uint32_t p3 = ptr[i + (SZ) + 3];                                  \
            uint32_t p2 = ptr[i + (SZ) + 2];                                  \
            uint32_t p1 = ptr[i + (SZ) + 1];                                  \
            uint32_t p0 = ptr[i + (SZ)];                                      \
            uint32_t q3 = ptr[i + 3];                                         \
            uint32_t q2 = ptr[i + 2];                                         \
            uint32_t q1 = ptr[i + 1];                                         \
            uint32_t q0 = ptr[i];                                             \
            ptr[i + 3] = q3 ^ (p2 >> (S)) ^ (p3 << (IS));                     \
            ptr[i + 2] = q2 ^ (p1 >> (S)) ^ (p2 << (IS));                     \
            ptr[i + 1] = q1 ^ (p0 >> (S)) ^ (p1 << (IS));                     \
            ptr[i]     = q0 ^ (leftover >> (S)) ^ (p0 << (IS));               \
            leftover = p3;                                                    \
        }                                                                     \
        ptr[(SZ)] ^= (leftover >> (S));                                       \
    }                                                                         \
    __syncwarp();

#define IREPR_PLAIN_LAYER(JC, STRIDE, SZ, OFF)                                \
    for (int b = (int)lane; b < (JC); b += 32) {                              \
        uint32_t *ptr = poly + b * (STRIDE);                                  \
        for (int i = 0; i < (SZ); i += 4) {                                   \
            uint32_t p0 = ptr[i + (SZ)];                                      \
            uint32_t p1 = ptr[i + (SZ) + 1];                                  \
            uint32_t p2 = ptr[i + (SZ) + 2];                                  \
            uint32_t p3 = ptr[i + (SZ) + 3];                                  \
            ptr[i + (OFF)]     ^= p0;                                         \
            ptr[i + (OFF) + 1] ^= p1;                                         \
            ptr[i + (OFF) + 2] ^= p2;                                         \
            ptr[i + (OFF) + 3] ^= p3;                                         \
        }                                                                     \
    }                                                                         \
    __syncwarp();

__device__ void irepr_s8_1_65536_warp(uint32_t *poly)
{
    const unsigned lane = threadIdx.x & 31u;
    IREPR_SHIFT_LAYER(128, 16,  8,  31, 1);
    IREPR_SHIFT_LAYER(64,  32,  16, 30, 2);
    IREPR_SHIFT_LAYER(32,  64,  32, 28, 4);
    IREPR_SHIFT_LAYER(16,  128, 64, 24, 8);
    IREPR_SHIFT_LAYER(8,   256, 128, 16, 16);
    IREPR_PLAIN_LAYER(4,   512,  256, 1);
    IREPR_PLAIN_LAYER(2,   1024, 512, 2);
    IREPR_PLAIN_LAYER(1,   2048, 1024, 4);
}
#undef IREPR_SHIFT_LAYER
#undef IREPR_PLAIN_LAYER

/* inverse basis conversion on a 65536-bit product (HQC-3 main FFT mul). */
__device__ void ibc_1_65536_warp(uint32_t *poly)
{
    ibc_1_256_warp(poly, 65536 / 256);
    icvt_to_poly_256_65536_warp(poly);
    irepr_s8_1_65536_warp(poly);
}

#define REPRF_SHIFT(JC, STRIDE, SZ, S, IS)                                       \
    for (int b = (int)lane; b < (JC); b += 32) {                                 \
        uint32_t *ptr = poly + b * (STRIDE); uint32_t leftover = 0;              \
        for (int i = (SZ) - 4; i >= 0; i -= 4) {                                 \
            uint32_t p3=ptr[i+(SZ)+3],p2=ptr[i+(SZ)+2],p1=ptr[i+(SZ)+1],p0=ptr[i+(SZ)]; \
            uint32_t q3=ptr[i+1+3],q2=ptr[i+1+2],q1=ptr[i+1+1],q0=ptr[i+1];      \
            ptr[i+1+3]=q3^(p3>>(S))^(leftover<<(IS));                            \
            ptr[i+1+2]=q2^(p2>>(S))^(p3<<(IS));                                  \
            ptr[i+1+1]=q1^(p1>>(S))^(p2<<(IS));                                  \
            ptr[i+1]  =q0^(p0>>(S))^(p1<<(IS));                                  \
            leftover=p0;                                                         \
        }                                                                        \
        ptr[0]^=(leftover<<(IS));                                                \
    } __syncwarp();
#define REPRF_PLAIN(JC, STRIDE, SZ, OFF)                                         \
    for (int b = (int)lane; b < (JC); b += 32) {                                 \
        uint32_t *ptr = poly + b * (STRIDE);                                     \
        for (int i = (SZ) - 4; i >= 0; i -= 4) {                                 \
            ptr[i+(OFF)]  ^= ptr[i+(SZ)];   ptr[i+(OFF)+1] ^= ptr[i+(SZ)+1];     \
            ptr[i+(OFF)+2]^= ptr[i+(SZ)+2]; ptr[i+(OFF)+3] ^= ptr[i+(SZ)+3];     \
        }                                                                        \
    } __syncwarp();

__device__ void repr_s8_1_65536_warp(uint32_t *poly)
{
    const unsigned lane = threadIdx.x & 31u;
    REPRF_PLAIN(1,   2048, 1024, 4);
    REPRF_PLAIN(2,   1024, 512,  2);
    REPRF_PLAIN(4,   512,  256,  1);
    REPRF_SHIFT(8,   256,  128, 16, 16);
    REPRF_SHIFT(16,  128,  64,  24, 8);
    REPRF_SHIFT(32,  64,   32,  28, 4);
    REPRF_SHIFT(64,  32,   16,  30, 2);
    REPRF_SHIFT(128, 16,   8,   31, 1);
}
#undef REPRF_SHIFT
#undef REPRF_PLAIN

__device__ void cvt_to_fft_256_65536_warp(uint32_t *poly)
{
    cvt_layer_warp<1024, 64, 1>(poly);
    cvt_layer_warp<512, 32, 2>(poly);
    cvt_layer_warp<256, 16, 4>(poly);
    cvt_layer_warp<128, 8, 8>(poly);
    cvt_layer_warp<1024, 256, 1>(poly);
    cvt_layer_warp<512, 128, 2>(poly);
    cvt_layer_warp<1024, 512, 1>(poly);
    cvt_layer_warp<256, 128, 4>(poly);
    cvt_layer_warp<64, 16, 16>(poly);
    cvt_layer_warp<32, 8, 32>(poly);
    cvt_layer_warp<64, 32, 16>(poly);
    cvt_layer_warp<16, 8, 64>(poly);
}

__device__ void bc_1_65536_warp(uint32_t *poly)
{
    repr_s8_1_65536_warp(poly);
    cvt_to_fft_256_65536_warp(poly);
    bc_1_256_warp(poly, 65536 / 256);
}

__device__ void irepr_s16_1_131072_warp(uint32_t *poly)
{
    const unsigned lane = threadIdx.x & 31u;
    if (lane == 0) {
        uint32_t *ptr = poly;
        uint32_t tmp = 0;
        for (int i = 0; i < 2048; i += 4) {
            uint32_t p3=ptr[i+2048+3],p2=ptr[i+2048+2],p1=ptr[i+2048+1],p0=ptr[i+2048];
            uint32_t q3=ptr[i+3],q2=ptr[i+2],q1=ptr[i+1],q0=ptr[i];
            ptr[i+3]=q3^(p3<<1)^(p2>>31);
            ptr[i+2]=q2^(p2<<1)^(p1>>31);
            ptr[i+1]=q1^(p1<<1)^(p0>>31);
            ptr[i]  =q0^(p0<<1)^(tmp>>31);
            tmp=p3;
        }
        ptr[2048]^=(tmp>>31);
    }
    __syncwarp();
}

__device__ void ibc_1_131072_warp(uint32_t *poly)
{
    ibc_1_65536_warp(poly);
    ibc_1_65536_warp(poly + 2048);
    irepr_s16_1_131072_warp(poly);
}

#endif
