
#include <stdint.h>
#include <string.h>
#include <cuda_runtime.h>

#ifndef HQC5_CG_KEM_BODIES_ONLY
#include "kem_dev/hqc5_kem_device.cuh"
#include "hqc5_cg_mul_thread.cuh"
#endif

#define CG_DC_VEC_U64 1024

#ifndef CG_KEM_BLOCK
#define CG_KEM_BLOCK 64
#endif

__global__ void hqc5_cg_decaps_kernel(uint8_t *K_out, const uint8_t *ck_in,
                                      const uint8_t *dk_in, int n) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    uint64_t y[CG_DC_VEC_U64], u0[CG_DC_VEC_U64], v0[CG_DC_VEC_U64], t1[CG_DC_VEC_U64];
    uint64_t h[CG_DC_VEC_U64], s[CG_DC_VEC_U64], r1[CG_DC_VEC_U64], r2[CG_DC_VEC_U64];
    uint64_t e[CG_DC_VEC_U64], ure[CG_DC_VEC_U64], tre[CG_DC_VEC_U64], vre[CG_DC_VEC_U64];
    for (int i = 0; i < CG_DC_VEC_U64; i++) {
        y[i]=u0[i]=v0[i]=t1[i]=h[i]=s[i]=r1[i]=r2[i]=e[i]=ure[i]=tre[i]=vre[i]=0;
    }

    const uint8_t *ct = ck_in + (size_t)gid * CIPHERTEXT_BYTES;
    const uint8_t *dk = dk_in + (size_t)gid * SECRET_KEY_BYTES;
    const uint8_t *ek_pke = dk;
    const uint8_t *dk_pke = dk + PUBLIC_KEY_BYTES;
    const uint8_t *sigma  = dk + PUBLIC_KEY_BYTES + SEED_BYTES;

    uint8_t salt[SALT_BYTES];
    uint64_t m_prime[(PARAM_SECURITY_BYTES + 7) / 8];
    uint8_t  K_theta[SHARED_SECRET_BYTES + SEED_BYTES];
    uint8_t  K_bar[SHARED_SECRET_BYTES];
    uint8_t  hash_ek[SEED_BYTES];
    uint8_t  result = 0;

    memcpy(u0, ct, VEC_N_SIZE_BYTES);
    memcpy(v0, ct + VEC_N_SIZE_BYTES, VEC_N1N2_SIZE_BYTES);
    memcpy(salt, ct + VEC_N_SIZE_BYTES + VEC_N1N2_SIZE_BYTES, SALT_BYTES);
    hqc5_hqc_dk_pke_from_string(y, dk_pke);

    hqc5_vect_mul_thread(t1, y, u0);
    hqc5_vect_truncate(t1);
    hqc5_vect_add(t1, v0, t1, VEC_N1N2_SIZE_64);
    hqc5_code_decode(m_prime, t1);

    hqc5_hash_h(hash_ek, ek_pke);
    hqc5_hash_g(K_theta, hash_ek, (const uint8_t *)m_prime, salt);

    shake256_xof_ctx theta_xof;
    hqc5_xof_init(&theta_xof, K_theta + SHARED_SECRET_BYTES, SEED_BYTES);
    hqc5_hqc_ek_pke_from_string(h, s, ek_pke);
    hqc5_vect_sample_fixed_weight2(&theta_xof, r2, PARAM_OMEGA_R);
    hqc5_vect_sample_fixed_weight2(&theta_xof, e,  PARAM_OMEGA_E);
    hqc5_vect_sample_fixed_weight2(&theta_xof, r1, PARAM_OMEGA_R);

    hqc5_vect_mul_thread(ure, r2, h);
    hqc5_vect_add(ure, r1, ure, VEC_N_SIZE_64);
    hqc5_code_encode(vre, m_prime);

    hqc5_vect_mul_thread(tre, r2, s);
    hqc5_vect_add(tre, e, tre, VEC_N_SIZE_64);
    hqc5_vect_truncate(tre);
    hqc5_vect_add(vre, vre, tre, VEC_N1N2_SIZE_64);

    uint8_t k_domain = HQC_J_FCT_DOMAIN;
    sha3_256incctx kctx;
    hqc5_sha3_256_inc_init(&kctx);
    hqc5_sha3_256_inc_absorb(&kctx, hash_ek, SEED_BYTES);
    hqc5_sha3_256_inc_absorb(&kctx, sigma, PARAM_SECURITY_BYTES);
    hqc5_sha3_256_inc_absorb(&kctx, (uint8_t *)u0, VEC_N_SIZE_BYTES);
    hqc5_sha3_256_inc_absorb(&kctx, (uint8_t *)v0, VEC_N1N2_SIZE_BYTES);
    hqc5_sha3_256_inc_absorb(&kctx, salt, SALT_BYTES);
    hqc5_sha3_256_inc_absorb(&kctx, &k_domain, 1);
    hqc5_sha3_256_inc_finalize(K_bar, &kctx);

    result |= hqc5_vect_compare((uint8_t *)u0, (uint8_t *)ure, VEC_N_SIZE_BYTES);
    result |= hqc5_vect_compare((uint8_t *)v0, (uint8_t *)vre, VEC_N1N2_SIZE_BYTES);
    result -= 1;

    uint8_t *K_prime = K_out + (size_t)gid * SHARED_SECRET_BYTES;
    for (size_t i = 0; i < SHARED_SECRET_BYTES; i++)
        K_prime[i] = (K_theta[i] & result) ^ (K_bar[i] & ~result);
}

extern "C" void hqc5_decaps_batch(uint8_t *K, const uint8_t *c_kem, const uint8_t *dk, int B) {
    static int init = 0;
    if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 196608); init = 1; }
    const int block = CG_KEM_BLOCK;
    const int grid  = (B + block - 1) / block;

    uint8_t *d_ck, *d_dk, *d_K;
    cudaMalloc(&d_ck, (size_t)B * CIPHERTEXT_BYTES);
    cudaMalloc(&d_dk, (size_t)B * SECRET_KEY_BYTES);
    cudaMalloc(&d_K,  (size_t)B * SHARED_SECRET_BYTES);
    cudaMemcpy(d_ck, c_kem, (size_t)B * CIPHERTEXT_BYTES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dk, dk,    (size_t)B * SECRET_KEY_BYTES, cudaMemcpyHostToDevice);

    hqc5_cg_decaps_kernel<<<grid, block>>>(d_K, d_ck, d_dk, B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc5_decaps_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(K, d_K, (size_t)B * SHARED_SECRET_BYTES, cudaMemcpyDeviceToHost);
    cudaFree(d_ck);
    cudaFree(d_dk);
    cudaFree(d_K);
}
