
#include <stdint.h>
#include <string.h>
#include <cuda_runtime.h>

#ifndef HQC3_KEM_BODIES_ONLY
#include "kem_dev/hqc3_kem_device.cuh"
#include "hqc3_mul_warp.cuh"
#include "hqc3_rm_warp.cuh"
#include "keccak_warp.cuh"
#endif

#define EN_VEC_U64     576
#define EN_PERWARP_U64 (HQC3_MUL_WS_U64 + 8 * EN_VEC_U64)

extern __shared__ uint64_t en_smem[];

__global__ void hqc3_kem_encaps_kernel(uint8_t *c_kem, uint8_t *K_out,
                                       const uint8_t *ek_in, const uint8_t *m_in,
                                       const uint8_t *salt_in, int n) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wib  = threadIdx.x >> 5;
    const unsigned wpb  = blockDim.x  >> 5;
    const unsigned wid  = blockIdx.x * wpb + wib;
    if (wid >= (unsigned)n) return;

    uint64_t *base = en_smem + (size_t)wib * EN_PERWARP_U64;
    uint64_t *ws  = base;
    uint64_t *h   = base + HQC3_MUL_WS_U64;
    uint64_t *s   = h   + EN_VEC_U64;
    uint64_t *r1  = s   + EN_VEC_U64;
    uint64_t *r2  = r1  + EN_VEC_U64;
    uint64_t *e   = r2  + EN_VEC_U64;
    uint64_t *u   = e   + EN_VEC_U64;
    uint64_t *tmp = u   + EN_VEC_U64;
    uint64_t *v   = tmp + EN_VEC_U64;

    const uint8_t *ek   = ek_in   + (size_t)wid * PUBLIC_KEY_BYTES;
    const uint8_t *m    = m_in    + (size_t)wid * PARAM_SECURITY_BYTES;
    const uint8_t *salt = salt_in + (size_t)wid * SALT_BYTES;

    if (lane == 0)
        for (int i = 0; i < EN_VEC_U64; i++) { h[i]=s[i]=r1[i]=r2[i]=e[i]=v[i]=0; }
    __syncwarp();

#ifdef HQC_SERIAL_KECCAK
    if (lane == 0) hqc3_hash_h((uint8_t *)ws, ek);
#else
    keccak_warp_hash((uint8_t *)ws, SEED_BYTES, ek, PUBLIC_KEY_BYTES, HQC_H_FCT_DOMAIN, SHA3_256_RATE, 0x06, lane);
#endif
    __syncwarp();
    if (lane == 0) {
        uint8_t hash_ek[SEED_BYTES];
        memcpy(hash_ek, ws, SEED_BYTES);
        uint8_t K_theta[SHARED_SECRET_BYTES + SEED_BYTES];
        hqc3_hash_g(K_theta, hash_ek, m, salt);
        memcpy(K_out + (size_t)wid * SHARED_SECRET_BYTES, K_theta, SHARED_SECRET_BYTES);
        memcpy(s, ek + SEED_BYTES, VEC_N_SIZE_BYTES);
        memcpy(ws, K_theta + SEED_BYTES, SEED_BYTES);
    }
    __syncwarp();
#ifdef HQC_SERIAL_KECCAK
    if (lane == 0) {
        shake256_xof_ctx xc;
        hqc3_xof_init(&xc, ek, SEED_BYTES);
        hqc3_xof_get_bytes(&xc, (uint8_t *)h, VEC_N_SIZE_BYTES);
        hqc3_xof_init(&xc, (const uint8_t *)ws, SEED_BYTES);
        hqc3_xof_get_bytes(&xc, (uint8_t *)(ws + 8), 4 * (2 * PARAM_OMEGA_R + PARAM_OMEGA_E));
    }
#else
    shake256_expand_warp((uint8_t *)h, ek, SEED_BYTES, HQC_XOF_DOMAIN, VEC_N_SIZE_BYTES, lane);
    shake256_expand_warp((uint8_t *)(ws + 8), (const uint8_t *)ws, SEED_BYTES, HQC_XOF_DOMAIN,
                         4 * (2 * PARAM_OMEGA_R + PARAM_OMEGA_E), lane);
#endif
    __syncwarp();
    if (lane == 0) {
        h[VEC_N_SIZE_64 - 1] &= BITMASK(PARAM_N, 64);
    }
    __syncwarp();
    const uint32_t *rb = (const uint32_t *)(ws + 8);
    {
        uint32_t *sup=(uint32_t*)(ws+512);
        hqc3_vect_sample_fixed_weight2_buf_warp(r2, PARAM_OMEGA_R, rb, sup, lane);
        hqc3_vect_sample_fixed_weight2_buf_warp(e,  PARAM_OMEGA_E, rb + PARAM_OMEGA_R, sup, lane);
        hqc3_vect_sample_fixed_weight2_buf_warp(r1, PARAM_OMEGA_R, rb + PARAM_OMEGA_R + PARAM_OMEGA_E, sup, lane);
    }
    __syncwarp();

    hqc3_vect_mul_warp(ws, u, r2, h);
    __syncwarp();
    if (lane == 0)
        hqc3_vect_add(u, r1, u, VEC_N_SIZE_64);
#ifdef HQC_SERIAL_RMRS
    if (lane == 0) hqc3_code_encode(v, (const uint64_t *)m);
#else
    hqc3_code_encode_warp(v, (const uint64_t *)m, ws, lane);
#endif
    __syncwarp();

    hqc3_vect_mul_warp(ws, tmp, r2, s);
    __syncwarp();
    if (lane == 0) {
        hqc3_vect_add(tmp, e, tmp, VEC_N_SIZE_64);
        hqc3_vect_truncate(tmp);
        hqc3_vect_add(v, v, tmp, VEC_N1N2_SIZE_64);
    }
    __syncwarp();
    {
        uint8_t *ct = c_kem + (size_t)wid * CIPHERTEXT_BYTES;
        const uint8_t *ub = (const uint8_t *)u, *vb = (const uint8_t *)v;
        for (int i = (int)lane; i < VEC_N_SIZE_BYTES;   i += 32) ct[i] = ub[i];
        for (int i = (int)lane; i < VEC_N1N2_SIZE_BYTES; i += 32) ct[VEC_N_SIZE_BYTES + i] = vb[i];
        if (lane == 0) memcpy(ct + VEC_N_SIZE_BYTES + VEC_N1N2_SIZE_BYTES, salt, SALT_BYTES);
        __syncwarp();
    }
}

extern "C" void hqc3_encaps_batch(uint8_t *c_kem, uint8_t *K, const uint8_t *ek,
                                  const uint8_t *m, const uint8_t *salt, int B) {
    static int init = 0;
    if (!init) {
        cudaDeviceSetLimit(cudaLimitStackSize, 65536);
        cudaFuncSetAttribute(hqc3_kem_encaps_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        init = 1;
    }
    const int wpb = 1;
    int grid = (B + wpb - 1) / wpb;
    size_t smem = (size_t)wpb * EN_PERWARP_U64 * sizeof(uint64_t);

    uint8_t *d_ek, *d_m, *d_salt, *d_ck, *d_K;
    cudaMalloc(&d_ek,   (size_t)B * PUBLIC_KEY_BYTES);
    cudaMalloc(&d_m,    (size_t)B * PARAM_SECURITY_BYTES);
    cudaMalloc(&d_salt, (size_t)B * SALT_BYTES);
    cudaMalloc(&d_ck,   (size_t)B * CIPHERTEXT_BYTES);
    cudaMalloc(&d_K,    (size_t)B * SHARED_SECRET_BYTES);
    cudaMemcpy(d_ek,   ek,   (size_t)B * PUBLIC_KEY_BYTES,    cudaMemcpyHostToDevice);
    cudaMemcpy(d_m,    m,    (size_t)B * PARAM_SECURITY_BYTES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_salt, salt, (size_t)B * SALT_BYTES,          cudaMemcpyHostToDevice);

    hqc3_kem_encaps_kernel<<<grid, wpb * 32, smem>>>(d_ck, d_K, d_ek, d_m, d_salt, B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc3_encaps_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(c_kem, d_ck, (size_t)B * CIPHERTEXT_BYTES,    cudaMemcpyDeviceToHost);
    cudaMemcpy(K,     d_K,  (size_t)B * SHARED_SECRET_BYTES, cudaMemcpyDeviceToHost);
    cudaFree(d_ek);
    cudaFree(d_m);
    cudaFree(d_salt);
    cudaFree(d_ck);
    cudaFree(d_K);
}
