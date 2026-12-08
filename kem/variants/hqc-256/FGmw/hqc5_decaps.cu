
#include <stdint.h>
#include <string.h>
#include <cuda_runtime.h>

#ifndef HQC5_KEM_BODIES_ONLY
#include "kem_dev/hqc5_kem_device.cuh"
#include "hqc5_mul_block.cuh"
#include "hqc5_rm_block.cuh"
#include "keccak_warp.cuh"
#endif

#define DC_VEC_U64   1024
#define DC_NVEC      12
#define DC_GVEC_U64  (DC_NVEC * DC_VEC_U64)

extern __shared__ uint64_t dc_smem[];

__global__ void hqc5_kem_decaps_kernel(uint8_t *K_out, const uint8_t *ck_in,
                                       const uint8_t *dk_in, uint64_t *g_scratch, int n) {
    const unsigned bid = blockIdx.x;
    if (bid >= (unsigned)n) return;

    uint64_t *ws  = dc_smem;
    uint64_t *vec = g_scratch + (size_t)bid * DC_GVEC_U64;
    uint64_t *y   = vec;
    uint64_t *u0  = y   + DC_VEC_U64;
    uint64_t *v0  = u0  + DC_VEC_U64;
    uint64_t *t1  = v0  + DC_VEC_U64;
    uint64_t *h   = t1  + DC_VEC_U64;
    uint64_t *s   = h   + DC_VEC_U64;
    uint64_t *r1  = s   + DC_VEC_U64;
    uint64_t *r2  = r1  + DC_VEC_U64;
    uint64_t *e   = r2  + DC_VEC_U64;
    uint64_t *ure = e   + DC_VEC_U64;
    uint64_t *tre = ure + DC_VEC_U64;
    uint64_t *vre = tre + DC_VEC_U64;

    const uint8_t *ct = ck_in + (size_t)bid * CIPHERTEXT_BYTES;
    const uint8_t *dk = dk_in + (size_t)bid * SECRET_KEY_BYTES;
    const uint8_t *ek_pke = dk;
    const uint8_t *dk_pke = dk + PUBLIC_KEY_BYTES;
    const uint8_t *sigma  = dk + PUBLIC_KEY_BYTES + SEED_BYTES;

    for (int i = threadIdx.x; i < DC_NVEC * DC_VEC_U64; i += blockDim.x) vec[i] = 0;
    __syncthreads();

    uint8_t salt[SALT_BYTES];
    uint64_t m_prime[ (PARAM_SECURITY_BYTES + 7) / 8 ];
    uint8_t  K_theta[SHARED_SECRET_BYTES + SEED_BYTES];
    uint8_t  K_bar[SHARED_SECRET_BYTES];
    uint8_t  hash_ek[SEED_BYTES];
    uint8_t  result = 0;

    {
        for (int i = (int)threadIdx.x; i < VEC_N_SIZE_BYTES;   i += (int)blockDim.x) ((uint8_t *)u0)[i] = ct[i];
        for (int i = (int)threadIdx.x; i < VEC_N1N2_SIZE_BYTES; i += (int)blockDim.x) ((uint8_t *)v0)[i] = ct[VEC_N_SIZE_BYTES + i];
        if (threadIdx.x == 0) {
            memcpy(salt, ct + VEC_N_SIZE_BYTES + VEC_N1N2_SIZE_BYTES, SALT_BYTES);
            hqc5_hqc_dk_pke_from_string(y, dk_pke);
        }
        __syncthreads();
    }
    __syncthreads();

    hqc5_vect_mul_block(ws, t1, y, u0);
    __syncthreads();

    if (threadIdx.x == 0) {
        hqc5_vect_truncate(t1);
        hqc5_vect_add(t1, v0, t1, VEC_N1N2_SIZE_64);
    }
    __syncthreads();
    hqc5_code_decode_block(m_prime, t1, ws);

    if (threadIdx.x < 32)
        keccak_warp_hash((uint8_t *)ws, SEED_BYTES, ek_pke, PUBLIC_KEY_BYTES, HQC_H_FCT_DOMAIN, SHA3_256_RATE, 0x06, threadIdx.x);
    __syncthreads();
    if (threadIdx.x == 0) {
        memcpy(hash_ek, ws, SEED_BYTES);
        hqc5_hash_g(K_theta, hash_ek, (const uint8_t *)m_prime, salt);
        memcpy(s, ek_pke + SEED_BYTES, VEC_N_SIZE_BYTES);
        memcpy(ws, K_theta + SHARED_SECRET_BYTES, SEED_BYTES);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        shake256_expand_warp((uint8_t *)h, ek_pke, SEED_BYTES, HQC_XOF_DOMAIN, VEC_N_SIZE_BYTES, threadIdx.x);
        shake256_expand_warp((uint8_t *)(ws + 8), (const uint8_t *)ws, SEED_BYTES, HQC_XOF_DOMAIN,
                             4 * (2 * PARAM_OMEGA_R + PARAM_OMEGA_E), threadIdx.x);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (threadIdx.x == 0) h[VEC_N_SIZE_64 - 1] &= BITMASK(PARAM_N, 64);
        const uint32_t *rb = (const uint32_t *)(ws + 8);
        uint32_t *sup = (uint32_t *)(ws + 512);
        __syncwarp();
        hqc5_vect_sample_fixed_weight2_buf_warp(r2, PARAM_OMEGA_R, rb, sup, threadIdx.x);
        hqc5_vect_sample_fixed_weight2_buf_warp(e,  PARAM_OMEGA_E, rb + PARAM_OMEGA_R, sup, threadIdx.x);
        hqc5_vect_sample_fixed_weight2_buf_warp(r1, PARAM_OMEGA_R, rb + PARAM_OMEGA_R + PARAM_OMEGA_E, sup, threadIdx.x);
    }
    __syncthreads();

    hqc5_vect_mul_block(ws, ure, r2, h);
    __syncthreads();
    if (threadIdx.x == 0)
        hqc5_vect_add(ure, r1, ure, VEC_N_SIZE_64);
    hqc5_code_encode_block(vre, m_prime, ws);
    __syncthreads();

    hqc5_vect_mul_block(ws, tre, r2, s);
    __syncthreads();

    if (threadIdx.x == 0) {
        hqc5_vect_add(tre, e, tre, VEC_N_SIZE_64);
        hqc5_vect_truncate(tre);
        hqc5_vect_add(vre, vre, tre, VEC_N1N2_SIZE_64);
        memcpy((uint8_t *)ws, hash_ek, SEED_BYTES);
        memcpy((uint8_t *)ws + SEED_BYTES, salt, SALT_BYTES);
        ((uint8_t *)ws)[SEED_BYTES + SALT_BYTES] = HQC_J_FCT_DOMAIN;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        kw_piece pc[6] = {
            { (const uint8_t *)ws, SEED_BYTES },
            { sigma, PARAM_SECURITY_BYTES },
            { (const uint8_t *)u0, VEC_N_SIZE_BYTES },
            { (const uint8_t *)v0, VEC_N1N2_SIZE_BYTES },
            { (const uint8_t *)ws + SEED_BYTES, SALT_BYTES },
            { (const uint8_t *)ws + SEED_BYTES + SALT_BYTES, 1 }
        };
        keccak_warp_hash_pieces((uint8_t *)ws + 64, SHARED_SECRET_BYTES, pc, 6, SHA3_256_RATE, 0x06, threadIdx.x);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        memcpy(K_bar, (uint8_t *)ws + 64, SHARED_SECRET_BYTES);
        result |= hqc5_vect_compare((uint8_t *)u0, (uint8_t *)ure, VEC_N_SIZE_BYTES);
        result |= hqc5_vect_compare((uint8_t *)v0, (uint8_t *)vre, VEC_N1N2_SIZE_BYTES);
        result -= 1;

        uint8_t *K_prime = K_out + (size_t)bid * SHARED_SECRET_BYTES;
        for (size_t i = 0; i < SHARED_SECRET_BYTES; i++)
            K_prime[i] = (K_theta[i] & result) ^ (K_bar[i] & ~result);
    }
}

extern "C" void hqc5_decaps_batch(uint8_t *K, const uint8_t *c_kem, const uint8_t *dk, int B) {
    static int init = 0;
    if (!init) {
        cudaDeviceSetLimit(cudaLimitStackSize, 65536);
        cudaFuncSetAttribute(hqc5_kem_decaps_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
        init = 1;
    }
    int grid = B, block = 64;
    size_t smem = (size_t)HQC5_MUL_BLK_WS_U64 * sizeof(uint64_t);

    uint8_t *d_ck, *d_dk, *d_K;
    uint64_t *d_scratch;
    cudaMalloc(&d_ck, (size_t)B * CIPHERTEXT_BYTES);
    cudaMalloc(&d_dk, (size_t)B * SECRET_KEY_BYTES);
    cudaMalloc(&d_K,  (size_t)B * SHARED_SECRET_BYTES);
    cudaMalloc(&d_scratch, (size_t)B * DC_GVEC_U64 * sizeof(uint64_t));
    cudaMemcpy(d_ck, c_kem, (size_t)B * CIPHERTEXT_BYTES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dk, dk,    (size_t)B * SECRET_KEY_BYTES, cudaMemcpyHostToDevice);

    hqc5_kem_decaps_kernel<<<grid, block, smem>>>(d_K, d_ck, d_dk, d_scratch, B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc5_decaps_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(K, d_K, (size_t)B * SHARED_SECRET_BYTES, cudaMemcpyDeviceToHost);
    cudaFree(d_ck);
    cudaFree(d_dk);
    cudaFree(d_K);
    cudaFree(d_scratch);
}
