
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <cuda_runtime.h>
#include "kem_dev/hqc5_kem_device.cuh"
#include "hqc5_bmma_mul_dev.cuh"

#define BV   VEC_N_SIZE_64
#ifndef KEM_BLOCK
#define KEM_BLOCK 64
#endif
#ifndef BMMA_KEM_S
#define BMMA_KEM_S 2
#endif
#ifndef BMMA_KEM_TB
#define BMMA_KEM_TB 8
#endif
#define GRID(n) (((n) + KEM_BLOCK - 1) / KEM_BLOCK)

/* ======================================================================= KEYGEN */
__global__ void hqc5_bmma_kg_p0(uint64_t *d_y, uint64_t *d_h, uint64_t *d_x,
                                uint8_t *d_kpseed, uint8_t *d_sigma,
                                const uint8_t *seeds, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    uint64_t y[BV], h[BV], x[BV];
    for (int i = 0; i < BV; i++) { y[i] = 0; h[i] = 0; x[i] = 0; }

    const uint8_t *seed_kem = seeds + (size_t)gid * SEED_BYTES;
    uint8_t sigma[PARAM_SECURITY_BYTES];
    uint8_t keypair_seed[2 * SEED_BYTES];
    shake256_xof_ctx ctx;
    uint8_t seed_pke[SEED_BYTES];
    hqc5_xof_init(&ctx, seed_kem, SEED_BYTES);
    hqc5_xof_get_bytes(&ctx, seed_pke, SEED_BYTES);
    hqc5_xof_get_bytes(&ctx, sigma, PARAM_SECURITY_BYTES);
    hqc5_hash_i(keypair_seed, seed_pke);
    shake256_xof_ctx dk_xof, ek_xof;
    hqc5_xof_init(&dk_xof, keypair_seed, SEED_BYTES);
    hqc5_vect_sample_fixed_weight1(&dk_xof, y, PARAM_OMEGA);
    hqc5_vect_sample_fixed_weight1(&dk_xof, x, PARAM_OMEGA);
    hqc5_xof_init(&ek_xof, keypair_seed + SEED_BYTES, SEED_BYTES);
    hqc5_vect_set_random(&ek_xof, h);

    for (int i = 0; i < BV; i++) {
        d_y[(size_t)gid*BV+i] = y[i];
        d_h[(size_t)gid*BV+i] = h[i];
        d_x[(size_t)gid*BV+i] = x[i];
    }
    memcpy(d_kpseed + (size_t)gid * 2 * SEED_BYTES, keypair_seed, 2 * SEED_BYTES);
    memcpy(d_sigma  + (size_t)gid * PARAM_SECURITY_BYTES, sigma, PARAM_SECURITY_BYTES);
}

__global__ void hqc5_bmma_kg_p1(uint8_t *pk, uint8_t *sk, const uint64_t *d_s, const uint64_t *d_x,
                                const uint8_t *d_kpseed, const uint8_t *d_sigma,
                                const uint8_t *seeds, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    uint64_t s[BV], x[BV];
    for (int i = 0; i < BV; i++) { s[i] = d_s[(size_t)gid*BV+i]; x[i] = d_x[(size_t)gid*BV+i]; }
    hqc5_vect_add(s, x, s, VEC_N_SIZE_64);

    const uint8_t *keypair_seed = d_kpseed + (size_t)gid * 2 * SEED_BYTES;
    const uint8_t *sigma        = d_sigma  + (size_t)gid * PARAM_SECURITY_BYTES;
    const uint8_t *seed_kem     = seeds    + (size_t)gid * SEED_BYTES;
    uint8_t *ek = pk + (size_t)gid * PUBLIC_KEY_BYTES;
    uint8_t *dk = sk + (size_t)gid * SECRET_KEY_BYTES;
    memcpy(ek, keypair_seed + SEED_BYTES, SEED_BYTES);
    memcpy(ek + SEED_BYTES, s, VEC_N_SIZE_BYTES);
    memcpy(dk, ek, PUBLIC_KEY_BYTES);
    memcpy(dk + PUBLIC_KEY_BYTES, keypair_seed, SEED_BYTES);
    memcpy(dk + PUBLIC_KEY_BYTES + SEED_BYTES, sigma, PARAM_SECURITY_BYTES);
    memcpy(dk + PUBLIC_KEY_BYTES + SEED_BYTES + PARAM_SECURITY_BYTES, seed_kem, SEED_BYTES);
}

extern "C" void hqc5_keygen_batch(uint8_t *pk, uint8_t *sk, const uint8_t *seeds, int B) {
    static int init = 0; if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 65536); init = 1; }
    uint8_t *d_seeds, *d_pk, *d_sk, *d_kpseed, *d_sigma;
    uint64_t *d_y, *d_h, *d_x, *d_s;
    cudaMalloc(&d_seeds, (size_t)B*SEED_BYTES);
    cudaMalloc(&d_pk, (size_t)B*PUBLIC_KEY_BYTES);
    cudaMalloc(&d_sk, (size_t)B*SECRET_KEY_BYTES);
    cudaMalloc(&d_y,(size_t)B*BV*8);
    cudaMalloc(&d_h,(size_t)B*BV*8);
    cudaMalloc(&d_x,(size_t)B*BV*8);
    cudaMalloc(&d_s,(size_t)B*BV*8);
    cudaMalloc(&d_kpseed,(size_t)B*2*SEED_BYTES);
    cudaMalloc(&d_sigma,(size_t)B*PARAM_SECURITY_BYTES);
    cudaMemcpy(d_seeds, seeds, (size_t)B*SEED_BYTES, cudaMemcpyHostToDevice);
    BmmaScratch sc;
    bmma_scratch_alloc(&sc, B);

    hqc5_bmma_kg_p0<<<GRID(B),KEM_BLOCK>>>(d_y,d_h,d_x,d_kpseed,d_sigma,d_seeds,B);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_s, d_y, d_h, B, &sc);
    hqc5_bmma_kg_p1<<<GRID(B),KEM_BLOCK>>>(d_pk,d_sk,d_s,d_x,d_kpseed,d_sigma,d_seeds,B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc5_keygen_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(pk, d_pk, (size_t)B*PUBLIC_KEY_BYTES, cudaMemcpyDeviceToHost);
    cudaMemcpy(sk, d_sk, (size_t)B*SECRET_KEY_BYTES, cudaMemcpyDeviceToHost);
    bmma_scratch_free(&sc);
    cudaFree(d_seeds);
    cudaFree(d_pk);
    cudaFree(d_sk);
    cudaFree(d_y);
    cudaFree(d_h);
    cudaFree(d_x);
    cudaFree(d_s);
    cudaFree(d_kpseed);
    cudaFree(d_sigma);
}

/* ======================================================================= ENCAPS */
__global__ void hqc5_bmma_en_p0(uint64_t *d_h, uint64_t *d_s, uint64_t *d_r1, uint64_t *d_r2,
                                uint64_t *d_e, uint64_t *d_v, uint8_t *K_out,
                                const uint8_t *ek_in, const uint8_t *m_in,
                                const uint8_t *salt_in, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    uint64_t h[BV], s[BV], r1[BV], r2[BV], e[BV], v[BV];
    for (int i = 0; i < BV; i++) { h[i]=s[i]=r1[i]=r2[i]=e[i]=v[i]=0; }

    const uint8_t *ek   = ek_in   + (size_t)gid * PUBLIC_KEY_BYTES;
    const uint8_t *m    = m_in    + (size_t)gid * PARAM_SECURITY_BYTES;
    const uint8_t *salt = salt_in + (size_t)gid * SALT_BYTES;

    uint8_t hash_ek[SEED_BYTES];
    uint8_t K_theta[SHARED_SECRET_BYTES + SEED_BYTES];
    uint8_t theta[SEED_BYTES];
    hqc5_hash_h(hash_ek, ek);
    hqc5_hash_g(K_theta, hash_ek, m, salt);
    memcpy(theta, K_theta + SEED_BYTES, SEED_BYTES);
    memcpy(K_out + (size_t)gid * SHARED_SECRET_BYTES, K_theta, SHARED_SECRET_BYTES);

    shake256_xof_ctx theta_xof;
    hqc5_xof_init(&theta_xof, theta, SEED_BYTES);
    hqc5_hqc_ek_pke_from_string(h, s, ek);
    hqc5_vect_sample_fixed_weight2(&theta_xof, r2, PARAM_OMEGA_R);
    hqc5_vect_sample_fixed_weight2(&theta_xof, e,  PARAM_OMEGA_E);
    hqc5_vect_sample_fixed_weight2(&theta_xof, r1, PARAM_OMEGA_R);
    hqc5_code_encode(v, (const uint64_t *)m);

    for (int i = 0; i < BV; i++) { d_h[(size_t)gid*BV+i]=h[i]; d_s[(size_t)gid*BV+i]=s[i];
        d_r1[(size_t)gid*BV+i]=r1[i];
        d_r2[(size_t)gid*BV+i]=r2[i];
        d_e[(size_t)gid*BV+i]=e[i];
        d_v[(size_t)gid*BV+i]=v[i];
        }
}

__global__ void hqc5_bmma_en_p1(uint8_t *c_kem, const uint64_t *d_u, const uint64_t *d_tmp,
                                const uint64_t *d_r1, const uint64_t *d_e, const uint64_t *d_v,
                                const uint8_t *salt_in, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    uint64_t u[BV], tmp[BV], r1[BV], e[BV], v[BV];
    for (int i = 0; i < BV; i++) { u[i]=d_u[(size_t)gid*BV+i]; tmp[i]=d_tmp[(size_t)gid*BV+i];
        r1[i]=d_r1[(size_t)gid*BV+i];
        e[i]=d_e[(size_t)gid*BV+i];
        v[i]=d_v[(size_t)gid*BV+i];
        }

    hqc5_vect_add(u, r1, u, VEC_N_SIZE_64);
    hqc5_vect_add(tmp, e, tmp, VEC_N_SIZE_64);
    hqc5_vect_truncate(tmp);
    hqc5_vect_add(v, v, tmp, VEC_N1N2_SIZE_64);

    const uint8_t *salt = salt_in + (size_t)gid * SALT_BYTES;
    uint8_t *ct = c_kem + (size_t)gid * CIPHERTEXT_BYTES;
    memcpy(ct, u, VEC_N_SIZE_BYTES);
    memcpy(ct + VEC_N_SIZE_BYTES, v, VEC_N1N2_SIZE_BYTES);
    memcpy(ct + VEC_N_SIZE_BYTES + VEC_N1N2_SIZE_BYTES, salt, SALT_BYTES);
}

extern "C" void hqc5_encaps_batch(uint8_t *c_kem, uint8_t *K, const uint8_t *ek,
                                  const uint8_t *m, const uint8_t *salt, int B) {
    static int init = 0; if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 65536); init = 1; }
    uint8_t *d_ek,*d_m,*d_salt,*d_ck,*d_K;
    uint64_t *d_h,*d_s,*d_r1,*d_r2,*d_e,*d_v,*d_u,*d_tmp;
    cudaMalloc(&d_ek,(size_t)B*PUBLIC_KEY_BYTES);
    cudaMalloc(&d_m,(size_t)B*PARAM_SECURITY_BYTES);
    cudaMalloc(&d_salt,(size_t)B*SALT_BYTES);
    cudaMalloc(&d_ck,(size_t)B*CIPHERTEXT_BYTES);
    cudaMalloc(&d_K,(size_t)B*SHARED_SECRET_BYTES);
    cudaMalloc(&d_h,(size_t)B*BV*8);
    cudaMalloc(&d_s,(size_t)B*BV*8);
    cudaMalloc(&d_r1,(size_t)B*BV*8);
    cudaMalloc(&d_r2,(size_t)B*BV*8);
    cudaMalloc(&d_e,(size_t)B*BV*8);
    cudaMalloc(&d_v,(size_t)B*BV*8);
    cudaMalloc(&d_u,(size_t)B*BV*8);
    cudaMalloc(&d_tmp,(size_t)B*BV*8);
    cudaMemcpy(d_ek,ek,(size_t)B*PUBLIC_KEY_BYTES,cudaMemcpyHostToDevice);
    cudaMemcpy(d_m,m,(size_t)B*PARAM_SECURITY_BYTES,cudaMemcpyHostToDevice);
    cudaMemcpy(d_salt,salt,(size_t)B*SALT_BYTES,cudaMemcpyHostToDevice);
    BmmaScratch sc;
    bmma_scratch_alloc(&sc, B);

    hqc5_bmma_en_p0<<<GRID(B),KEM_BLOCK>>>(d_h,d_s,d_r1,d_r2,d_e,d_v,d_K,d_ek,d_m,d_salt,B);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_u,   d_r2, d_h, B, &sc);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_tmp, d_r2, d_s, B, &sc);
    hqc5_bmma_en_p1<<<GRID(B),KEM_BLOCK>>>(d_ck,d_u,d_tmp,d_r1,d_e,d_v,d_salt,B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc5_encaps_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(c_kem,d_ck,(size_t)B*CIPHERTEXT_BYTES,cudaMemcpyDeviceToHost);
    cudaMemcpy(K,d_K,(size_t)B*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost);
    bmma_scratch_free(&sc);
    cudaFree(d_ek);
    cudaFree(d_m);
    cudaFree(d_salt);
    cudaFree(d_ck);
    cudaFree(d_K);
    cudaFree(d_h);
    cudaFree(d_s);
    cudaFree(d_r1);
    cudaFree(d_r2);
    cudaFree(d_e);
    cudaFree(d_v);
    cudaFree(d_u);
    cudaFree(d_tmp);
}

/* ======================================================================= DECAPS */
__global__ void hqc5_bmma_dc_p0(uint64_t *d_y, uint64_t *d_u0, uint64_t *d_v0, uint8_t *d_salt,
                                const uint8_t *ck_in, const uint8_t *dk_in, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    uint64_t y[BV], u0[BV], v0[BV];
    for (int i = 0; i < BV; i++) { y[i]=u0[i]=v0[i]=0; }
    const uint8_t *ct = ck_in + (size_t)gid * CIPHERTEXT_BYTES;
    const uint8_t *dk = dk_in + (size_t)gid * SECRET_KEY_BYTES;
    const uint8_t *dk_pke = dk + PUBLIC_KEY_BYTES;

    memcpy(u0, ct, VEC_N_SIZE_BYTES);
    memcpy(v0, ct + VEC_N_SIZE_BYTES, VEC_N1N2_SIZE_BYTES);
    memcpy(d_salt + (size_t)gid * SALT_BYTES, ct + VEC_N_SIZE_BYTES + VEC_N1N2_SIZE_BYTES, SALT_BYTES);
    hqc5_hqc_dk_pke_from_string(y, dk_pke);

    for (int i = 0; i < BV; i++) { d_y[(size_t)gid*BV+i]=y[i]; d_u0[(size_t)gid*BV+i]=u0[i];
        d_v0[(size_t)gid*BV+i]=v0[i]; }
}

__global__ void hqc5_bmma_dc_p1(uint64_t *d_h, uint64_t *d_s, uint64_t *d_r1, uint64_t *d_r2,
                                uint64_t *d_e, uint64_t *d_mprime, uint8_t *d_Ktheta, uint8_t *d_hashek,
                                const uint64_t *d_t1, const uint64_t *d_v0,
                                const uint8_t *dk_in, const uint8_t *d_salt, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    uint64_t t1[BV], v0[BV], h[BV], s[BV], r1[BV], r2[BV], e[BV];
    for (int i = 0; i < BV; i++) { t1[i]=d_t1[(size_t)gid*BV+i]; v0[i]=d_v0[(size_t)gid*BV+i];
        h[i]=s[i]=r1[i]=r2[i]=e[i]=0; }
    const uint8_t *dk = dk_in + (size_t)gid * SECRET_KEY_BYTES;
    const uint8_t *ek_pke = dk;
    const uint8_t *salt = d_salt + (size_t)gid * SALT_BYTES;

    uint64_t m_prime[(PARAM_SECURITY_BYTES + 7) / 8];
    uint8_t  K_theta[SHARED_SECRET_BYTES + SEED_BYTES];
    uint8_t  hash_ek[SEED_BYTES];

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

    for (int i = 0; i < BV; i++) { d_h[(size_t)gid*BV+i]=h[i]; d_s[(size_t)gid*BV+i]=s[i];
        d_r1[(size_t)gid*BV+i]=r1[i];
        d_r2[(size_t)gid*BV+i]=r2[i];
        d_e[(size_t)gid*BV+i]=e[i];
        }
    for (unsigned i = 0; i < (PARAM_SECURITY_BYTES + 7) / 8; i++) d_mprime[(size_t)gid*((PARAM_SECURITY_BYTES+7)/8)+i] = m_prime[i];
    memcpy(d_Ktheta + (size_t)gid * (SHARED_SECRET_BYTES + SEED_BYTES), K_theta, SHARED_SECRET_BYTES + SEED_BYTES);
    memcpy(d_hashek + (size_t)gid * SEED_BYTES, hash_ek, SEED_BYTES);
}

__global__ void hqc5_bmma_dc_p2(uint8_t *K_out, const uint64_t *d_ure, const uint64_t *d_tre,
                                const uint64_t *d_r1, const uint64_t *d_e, const uint64_t *d_mprime,
                                const uint64_t *d_u0, const uint64_t *d_v0, const uint8_t *d_salt,
                                const uint8_t *d_Ktheta, const uint8_t *d_hashek,
                                const uint8_t *dk_in, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    uint64_t ure[BV], tre[BV], r1[BV], e[BV], vre[BV], u0[BV], v0[BV];
    for (int i = 0; i < BV; i++) { ure[i]=d_ure[(size_t)gid*BV+i]; tre[i]=d_tre[(size_t)gid*BV+i];
        r1[i]=d_r1[(size_t)gid*BV+i];
        e[i]=d_e[(size_t)gid*BV+i];
        u0[i]=d_u0[(size_t)gid*BV+i];
        v0[i]=d_v0[(size_t)gid*BV+i];
        vre[i]=0;
        }

    uint64_t m_prime[(PARAM_SECURITY_BYTES + 7) / 8];
    for (unsigned i = 0; i < (PARAM_SECURITY_BYTES + 7) / 8; i++) m_prime[i] = d_mprime[(size_t)gid*((PARAM_SECURITY_BYTES+7)/8)+i];

    const uint8_t *dk = dk_in + (size_t)gid * SECRET_KEY_BYTES;
    const uint8_t *sigma = dk + PUBLIC_KEY_BYTES + SEED_BYTES;
    const uint8_t *salt  = d_salt   + (size_t)gid * SALT_BYTES;
    const uint8_t *K_theta = d_Ktheta + (size_t)gid * (SHARED_SECRET_BYTES + SEED_BYTES);
    const uint8_t *hash_ek = d_hashek + (size_t)gid * SEED_BYTES;

    hqc5_vect_add(ure, r1, ure, VEC_N_SIZE_64);
    hqc5_code_encode(vre, m_prime);
    hqc5_vect_add(tre, e, tre, VEC_N_SIZE_64);
    hqc5_vect_truncate(tre);
    hqc5_vect_add(vre, vre, tre, VEC_N1N2_SIZE_64);

    uint8_t K_bar[SHARED_SECRET_BYTES];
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

    uint8_t result = 0;
    result |= hqc5_vect_compare((uint8_t *)u0, (uint8_t *)ure, VEC_N_SIZE_BYTES);
    result |= hqc5_vect_compare((uint8_t *)v0, (uint8_t *)vre, VEC_N1N2_SIZE_BYTES);
    result -= 1;

    uint8_t *K_prime = K_out + (size_t)gid * SHARED_SECRET_BYTES;
    for (size_t i = 0; i < SHARED_SECRET_BYTES; i++)
        K_prime[i] = (K_theta[i] & result) ^ (K_bar[i] & ~result);
}

extern "C" void hqc5_decaps_batch(uint8_t *K, const uint8_t *c_kem, const uint8_t *dk, int B) {
    static int init = 0; if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 65536); init = 1; }
    const int MPW = (PARAM_SECURITY_BYTES + 7) / 8;
    uint8_t *d_ck,*d_dk,*d_K,*d_salt,*d_Ktheta,*d_hashek;
    uint64_t *d_y,*d_u0,*d_v0,*d_t1,*d_h,*d_s,*d_r1,*d_r2,*d_e,*d_ure,*d_tre,*d_mprime;
    cudaMalloc(&d_ck,(size_t)B*CIPHERTEXT_BYTES);
    cudaMalloc(&d_dk,(size_t)B*SECRET_KEY_BYTES);
    cudaMalloc(&d_K,(size_t)B*SHARED_SECRET_BYTES);
    cudaMalloc(&d_salt,(size_t)B*SALT_BYTES);
    cudaMalloc(&d_Ktheta,(size_t)B*(SHARED_SECRET_BYTES+SEED_BYTES));
    cudaMalloc(&d_hashek,(size_t)B*SEED_BYTES);
    cudaMalloc(&d_y,(size_t)B*BV*8);
    cudaMalloc(&d_u0,(size_t)B*BV*8);
    cudaMalloc(&d_v0,(size_t)B*BV*8);
    cudaMalloc(&d_t1,(size_t)B*BV*8);
    cudaMalloc(&d_h,(size_t)B*BV*8);
    cudaMalloc(&d_s,(size_t)B*BV*8);
    cudaMalloc(&d_r1,(size_t)B*BV*8);
    cudaMalloc(&d_r2,(size_t)B*BV*8);
    cudaMalloc(&d_e,(size_t)B*BV*8);
    cudaMalloc(&d_ure,(size_t)B*BV*8);
    cudaMalloc(&d_tre,(size_t)B*BV*8);
    cudaMalloc(&d_mprime,(size_t)B*MPW*8);
    cudaMemcpy(d_ck,c_kem,(size_t)B*CIPHERTEXT_BYTES,cudaMemcpyHostToDevice);
    cudaMemcpy(d_dk,dk,(size_t)B*SECRET_KEY_BYTES,cudaMemcpyHostToDevice);
    BmmaScratch sc;
    bmma_scratch_alloc(&sc, B);

    hqc5_bmma_dc_p0<<<GRID(B),KEM_BLOCK>>>(d_y,d_u0,d_v0,d_salt,d_ck,d_dk,B);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_t1, d_y, d_u0, B, &sc);
    hqc5_bmma_dc_p1<<<GRID(B),KEM_BLOCK>>>(d_h,d_s,d_r1,d_r2,d_e,d_mprime,d_Ktheta,d_hashek,d_t1,d_v0,d_dk,d_salt,B);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_ure, d_r2, d_h, B, &sc);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_tre, d_r2, d_s, B, &sc);
    hqc5_bmma_dc_p2<<<GRID(B),KEM_BLOCK>>>(d_K,d_ure,d_tre,d_r1,d_e,d_mprime,d_u0,d_v0,d_salt,d_Ktheta,d_hashek,d_dk,B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc5_decaps_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(K,d_K,(size_t)B*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost);
    bmma_scratch_free(&sc);
    cudaFree(d_ck);
    cudaFree(d_dk);
    cudaFree(d_K);
    cudaFree(d_salt);
    cudaFree(d_Ktheta);
    cudaFree(d_hashek);
    cudaFree(d_y);
    cudaFree(d_u0);
    cudaFree(d_v0);
    cudaFree(d_t1);
    cudaFree(d_h);
    cudaFree(d_s);
    cudaFree(d_r1);
    cudaFree(d_r2);
    cudaFree(d_e);
    cudaFree(d_ure);
    cudaFree(d_tre);
    cudaFree(d_mprime);
}
