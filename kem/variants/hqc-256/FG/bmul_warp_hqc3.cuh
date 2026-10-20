#ifndef BMUL_WARP_HQC3_CUH
#define BMUL_WARP_HQC3_CUH
/* HQC-3 warp-parallel 65536-point main multiply (two 32768-bit blocks -> 65536-bit product). */

__device__ void bmul2_4096_to_8192_prepare_warp(uint32_t *a_out, const uint8_t *a_in,
                                               uint32_t *d_tmp1, uint32_t *d_tmp2)
{
    const unsigned lane = threadIdx.x & 31u;

    {
        uint32_t *a0 = d_tmp1;
        const uint32_t *src = (const uint32_t *)a_in;
        for (int i = (int)lane; i < (32768 / 32); i += 32) a0[i] = src[i];
    }
    __syncwarp();
    bc_1_32768_warp(d_tmp1);
    __syncwarp();

    {
        uint32_t *a0 = d_tmp1;
        for (int blk = (int)lane; blk < ((65536 / 32) / 32); blk += 32) {
            uint32_t temp[16];
            #pragma unroll
            for (int j = 0; j < 16; j++) temp[j] = a0[((65536 / 32) / 32) * j + blk];
            encode_trunc_fft(a_out + blk * 32, temp);
        }
    }
    __syncwarp();

    btfy_65536_warp(a_out, d_tmp1, d_tmp2);
    __syncwarp();
}

__device__ void bmul2_4096_to_8192_mul_warp(uint8_t *c, const uint32_t *a, const uint32_t *b,
                                           uint32_t *d_scratch)
{
    const unsigned lane = threadIdx.x & 31u;
    uint32_t *c32 = (uint32_t *)c;

    for (int blk = (int)lane; blk < (65536 / 32) / 32; blk += 32) {
        int i = blk * 32;
        gf232v_mul(d_scratch + i, a + i, b + i);
    }
    __syncwarp();

    ibtfy_65536_warp(d_scratch, (uint32_t *)a, (uint32_t *)b);
    __syncwarp();

    for (int blk = (int)lane; blk < (65536 / 32) / 32; blk += 32) {
        uint32_t temp[32];
        int i = blk * 32;
        decode_trunc_fft(temp, d_scratch + i);
        #pragma unroll
        for (int j = 0; j < 32; j++) c32[((65536 / 32) / 32) * j + i / 32] = temp[j];
    }
    __syncwarp();

    ibc_1_65536_warp(c32);
}

/* a,b: 32768-bit blocks (1024 u32 each). */
__device__ void bmul2_4096_to_8192_warp(uint8_t *c, const uint8_t *a, const uint8_t *b,
                                        uint32_t *a_u32, uint32_t *b_u32, uint32_t *d_scratch)
{
    bmul2_4096_to_8192_prepare_warp(a_u32, a, d_scratch, b_u32);
    bmul2_4096_to_8192_prepare_warp(b_u32, b, d_scratch, (uint32_t *)c);
    bmul2_4096_to_8192_mul_warp(c, a_u32, b_u32, d_scratch);
}

/* ===== HQC-5 strategy A: warp 131072-point main multiply (full 57637-bit poly) ===== Scratch a_u32/b_u32/d_scratch each >= 4096 u32 (= 2048 u64). */
__device__ void bmul2_8192_to_16384_prepare_warp(uint32_t *a_out, const uint8_t *a_in,
                                                 uint32_t *d_tmp1, uint32_t *d_tmp2)
{
    const unsigned lane = threadIdx.x & 31u;
    {
        uint32_t *a0 = d_tmp1;
        const uint32_t *src = (const uint32_t *)a_in;
        for (int i = (int)lane; i < 1802; i += 32) a0[i] = src[i];
        for (int i = 1802 + (int)lane; i < (65536 / 32); i += 32) a0[i] = 0;
    }
    __syncwarp();
    bc_1_65536_warp(d_tmp1);
    __syncwarp();
    {
        uint32_t *a0 = d_tmp1;
        for (int blk = (int)lane; blk < ((131072 / 32) / 32); blk += 32) {
            uint32_t temp[16];
            #pragma unroll
            for (int j = 0; j < 16; j++) temp[j] = a0[((131072 / 32) / 32) * j + blk];
            encode_trunc_fft(a_out + blk * 32, temp);
        }
    }
    __syncwarp();
    btfy_131072_warp(a_out, d_tmp1, d_tmp2);
    __syncwarp();
}

__device__ void bmul2_8192_to_16384_mul_warp(uint8_t *c, const uint32_t *a, const uint32_t *b,
                                             uint32_t *d_scratch)
{
    const unsigned lane = threadIdx.x & 31u;
    uint32_t *c32 = (uint32_t *)c;
    for (int blk = (int)lane; blk < (131072 / 32) / 32; blk += 32) {
        int i = blk * 32;
        gf232v_mul(d_scratch + i, a + i, b + i);
    }
    __syncwarp();
    ibtfy_131072_warp(d_scratch, (uint32_t *)a, (uint32_t *)b);
    __syncwarp();
    for (int blk = (int)lane; blk < (131072 / 32) / 32; blk += 32) {
        uint32_t temp[32];
        int i = blk * 32;
        decode_trunc_fft(temp, d_scratch + i);
        #pragma unroll
        for (int j = 0; j < 32; j++) c32[((131072 / 32) / 32) * j + i / 32] = temp[j];
    }
    __syncwarp();
    ibc_1_131072_warp(c32);
}

/* a,b: full polys (901 u64, zero-padded). */
__device__ void bmul2_8192_to_16384_warp(uint8_t *c, const uint8_t *a, const uint8_t *b,
                                         uint32_t *a_u32, uint32_t *b_u32, uint32_t *d_scratch)
{
    bmul2_8192_to_16384_prepare_warp(a_u32, a, d_scratch, b_u32);
    bmul2_8192_to_16384_prepare_warp(b_u32, b, d_scratch, (uint32_t *)c);
    bmul2_8192_to_16384_mul_warp(c, a_u32, b_u32, d_scratch);
}

#endif
