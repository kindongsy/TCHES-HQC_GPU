
#include <stdint.h>
#include <string.h>
#include <cuda_runtime.h>

#ifndef HQC3_CG_KEM_BODIES_ONLY
#include "kem_dev/hqc3_kem_device.cuh"
#include "hqc3_cg_mul_thread.cuh"
#endif

#define CG_EN_VEC_U64 576

#ifndef CG_KEM_BLOCK
#define CG_KEM_BLOCK 64
#endif

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
#  define HQC3_ENCAPS_MAXNREG __maxnreg__(192)
#else
#  define HQC3_ENCAPS_MAXNREG
#endif
__global__ void HQC3_ENCAPS_MAXNREG hqc3_cg_encaps_kernel(uint8_t *c_kem, uint8_t *K_out,
                                      const uint8_t *ek_in, const uint8_t *m_in,
                                      const uint8_t *salt_in, int n) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    uint64_t h[CG_EN_VEC_U64], s[CG_EN_VEC_U64], r1[CG_EN_VEC_U64], r2[CG_EN_VEC_U64];
    uint64_t e[CG_EN_VEC_U64], u[CG_EN_VEC_U64], tmp[CG_EN_VEC_U64], v[CG_EN_VEC_U64];
    for (int i = 0; i < CG_EN_VEC_U64; i++) {
        h[i]=s[i]=r1[i]=r2[i]=e[i]=u[i]=tmp[i]=v[i]=0;
    }

    const uint8_t *ek   = ek_in   + (size_t)gid * PUBLIC_KEY_BYTES;
    const uint8_t *m    = m_in    + (size_t)gid * PARAM_SECURITY_BYTES;
    const uint8_t *salt = salt_in + (size_t)gid * SALT_BYTES;

    uint8_t hash_ek[SEED_BYTES];
    uint8_t K_theta[SHARED_SECRET_BYTES + SEED_BYTES];
    uint8_t theta[SEED_BYTES];
    hqc3_hash_h(hash_ek, ek);
    hqc3_hash_g(K_theta, hash_ek, m, salt);
    memcpy(theta, K_theta + SEED_BYTES, SEED_BYTES);
    memcpy(K_out + (size_t)gid * SHARED_SECRET_BYTES, K_theta, SHARED_SECRET_BYTES);

    shake256_xof_ctx theta_xof;
    hqc3_xof_init(&theta_xof, theta, SEED_BYTES);
    hqc3_hqc_ek_pke_from_string(h, s, ek);
    hqc3_vect_sample_fixed_weight2(&theta_xof, r2, PARAM_OMEGA_R);
    hqc3_vect_sample_fixed_weight2(&theta_xof, e,  PARAM_OMEGA_E);
    hqc3_vect_sample_fixed_weight2(&theta_xof, r1, PARAM_OMEGA_R);

    hqc3_vect_mul_thread(u, r2, h);
    hqc3_vect_add(u, r1, u, VEC_N_SIZE_64);
    hqc3_code_encode(v, (const uint64_t *)m);

    hqc3_vect_mul_thread(tmp, r2, s);
    hqc3_vect_add(tmp, e, tmp, VEC_N_SIZE_64);
    hqc3_vect_truncate(tmp);
    hqc3_vect_add(v, v, tmp, VEC_N1N2_SIZE_64);

    uint8_t *ct = c_kem + (size_t)gid * CIPHERTEXT_BYTES;
    memcpy(ct, u, VEC_N_SIZE_BYTES);
    memcpy(ct + VEC_N_SIZE_BYTES, v, VEC_N1N2_SIZE_BYTES);
    memcpy(ct + VEC_N_SIZE_BYTES + VEC_N1N2_SIZE_BYTES, salt, SALT_BYTES);
}

extern "C" void hqc3_encaps_batch(uint8_t *c_kem, uint8_t *K, const uint8_t *ek,
                                  const uint8_t *m, const uint8_t *salt, int B) {
    static int init = 0;
    if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 196608); init = 1; }
    const int block = CG_KEM_BLOCK;
    const int grid  = (B + block - 1) / block;

    uint8_t *d_ek, *d_m, *d_salt, *d_ck, *d_K;
    cudaMalloc(&d_ek,   (size_t)B * PUBLIC_KEY_BYTES);
    cudaMalloc(&d_m,    (size_t)B * PARAM_SECURITY_BYTES);
    cudaMalloc(&d_salt, (size_t)B * SALT_BYTES);
    cudaMalloc(&d_ck,   (size_t)B * CIPHERTEXT_BYTES);
    cudaMalloc(&d_K,    (size_t)B * SHARED_SECRET_BYTES);
    cudaMemcpy(d_ek,   ek,   (size_t)B * PUBLIC_KEY_BYTES,     cudaMemcpyHostToDevice);
    cudaMemcpy(d_m,    m,    (size_t)B * PARAM_SECURITY_BYTES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_salt, salt, (size_t)B * SALT_BYTES,           cudaMemcpyHostToDevice);

    hqc3_cg_encaps_kernel<<<grid, block>>>(d_ck, d_K, d_ek, d_m, d_salt, B);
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
