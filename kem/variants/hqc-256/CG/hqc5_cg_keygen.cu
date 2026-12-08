
#include <stdint.h>
#include <string.h>
#include <cuda_runtime.h>

#ifndef HQC5_CG_KEM_BODIES_ONLY
#include "kem_dev/hqc5_kem_device.cuh"
#include "hqc5_cg_mul_thread.cuh"
#endif

#define CG_KG_VEC_U64 1024

__global__ void hqc5_cg_keygen_kernel(uint8_t *pk, uint8_t *sk,
                                      const uint8_t *seeds, int n) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    uint64_t y[CG_KG_VEC_U64], h[CG_KG_VEC_U64], x[CG_KG_VEC_U64], s[CG_KG_VEC_U64];
    for (int i = 0; i < CG_KG_VEC_U64; i++) { y[i] = 0; h[i] = 0; x[i] = 0; s[i] = 0; }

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

    hqc5_vect_mul_thread(s, y, h);
    hqc5_vect_add(s, x, s, VEC_N_SIZE_64);

    uint8_t *ek = pk + (size_t)gid * PUBLIC_KEY_BYTES;
    uint8_t *dk = sk + (size_t)gid * SECRET_KEY_BYTES;
    memcpy(ek, keypair_seed + SEED_BYTES, SEED_BYTES);
    memcpy(ek + SEED_BYTES, s, VEC_N_SIZE_BYTES);
    memcpy(dk, ek, PUBLIC_KEY_BYTES);
    memcpy(dk + PUBLIC_KEY_BYTES, keypair_seed, SEED_BYTES);
    memcpy(dk + PUBLIC_KEY_BYTES + SEED_BYTES, sigma, PARAM_SECURITY_BYTES);
    memcpy(dk + PUBLIC_KEY_BYTES + SEED_BYTES + PARAM_SECURITY_BYTES, seed_kem, SEED_BYTES);
}

#ifndef CG_KEM_BLOCK
#define CG_KEM_BLOCK 64
#endif
extern "C" void hqc5_keygen_batch(uint8_t *pk, uint8_t *sk, const uint8_t *seeds, int B) {
    static int init = 0;
    if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 196608); init = 1; }
    const int block = CG_KEM_BLOCK;
    const int grid  = (B + block - 1) / block;

    uint8_t *d_seeds, *d_pk, *d_sk;
    cudaMalloc(&d_seeds, (size_t)B * SEED_BYTES);
    cudaMalloc(&d_pk,    (size_t)B * PUBLIC_KEY_BYTES);
    cudaMalloc(&d_sk,    (size_t)B * SECRET_KEY_BYTES);
    cudaMemcpy(d_seeds, seeds, (size_t)B * SEED_BYTES, cudaMemcpyHostToDevice);

    hqc5_cg_keygen_kernel<<<grid, block>>>(d_pk, d_sk, d_seeds, B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc5_keygen_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(pk, d_pk, (size_t)B * PUBLIC_KEY_BYTES, cudaMemcpyDeviceToHost);
    cudaMemcpy(sk, d_sk, (size_t)B * SECRET_KEY_BYTES, cudaMemcpyDeviceToHost);
    cudaFree(d_seeds);
    cudaFree(d_pk);
    cudaFree(d_sk);
}
