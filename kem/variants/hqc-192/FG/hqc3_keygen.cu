
#include <stdint.h>
#include <string.h>
#include <cuda_runtime.h>

#ifndef HQC3_KEM_BODIES_ONLY
#include "kem_dev/hqc3_kem_device.cuh"
#include "hqc3_mul_warp.cuh"
#include "keccak_warp.cuh"
#endif

#define KG_VEC_U64    576
#define KG_PERWARP_U64 (HQC3_MUL_WS_U64 + 4 * KG_VEC_U64)

extern __shared__ uint64_t kg_smem[];

__global__ void hqc3_kem_keygen_kernel(uint8_t *pk, uint8_t *sk,
                                       const uint8_t *seeds, int n) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wib  = threadIdx.x >> 5;
    const unsigned wpb  = blockDim.x  >> 5;
    const unsigned wid  = blockIdx.x * wpb + wib;
    if (wid >= (unsigned)n) return;

    uint64_t *base = kg_smem + (size_t)wib * KG_PERWARP_U64;
    uint64_t *ws = base;
    uint64_t *y  = base + HQC3_MUL_WS_U64;
    uint64_t *h  = y + KG_VEC_U64;
    uint64_t *x  = h + KG_VEC_U64;
    uint64_t *s  = x + KG_VEC_U64;

    const uint8_t *seed_kem = seeds + (size_t)wid * SEED_BYTES;
    uint8_t sigma[PARAM_SECURITY_BYTES];
    uint8_t keypair_seed[2 * SEED_BYTES];

    if (lane == 0)
        for (int i = 0; i < KG_VEC_U64; i++) { y[i] = 0; h[i] = 0; x[i] = 0; }
    __syncwarp();

    uint32_t *sup_y = (uint32_t *)(ws + 512);
    uint32_t *sup_x = (uint32_t *)(ws + 600);
#ifdef HQC_WARP_HASH_I
    uint8_t *seed_pke_sm = (uint8_t *)s;
    uint8_t *keypair_sm  = (uint8_t *)(s + 8);
    if (lane == 0) {
        shake256_xof_ctx ctx;
        hqc3_xof_init(&ctx, seed_kem, SEED_BYTES);
        hqc3_xof_get_bytes(&ctx, seed_pke_sm, SEED_BYTES);
        hqc3_xof_get_bytes(&ctx, sigma, PARAM_SECURITY_BYTES);
    }
    __syncwarp();
    keccak_warp_hash(keypair_sm, 2 * SEED_BYTES, seed_pke_sm, SEED_BYTES,
                     HQC_I_FCT_DOMAIN, SHA3_512_RATE, 0x06, lane);
    __syncwarp();
    if (lane == 0) {
        memcpy(keypair_seed, keypair_sm, 2 * SEED_BYTES);
        shake256_xof_ctx dk_xof;
        hqc3_xof_init(&dk_xof, keypair_seed, SEED_BYTES);
        hqc3_vect_generate_random_support1(&dk_xof, sup_y, PARAM_OMEGA);
        hqc3_vect_generate_random_support1(&dk_xof, sup_x, PARAM_OMEGA);
        memcpy(ws, keypair_seed + SEED_BYTES, SEED_BYTES);
    }
    __syncwarp();
#else
    if (lane == 0) {
        shake256_xof_ctx ctx;
        uint8_t seed_pke[SEED_BYTES];
        hqc3_xof_init(&ctx, seed_kem, SEED_BYTES);
        hqc3_xof_get_bytes(&ctx, seed_pke, SEED_BYTES);
        hqc3_xof_get_bytes(&ctx, sigma, PARAM_SECURITY_BYTES);

        hqc3_hash_i(keypair_seed, seed_pke);

        shake256_xof_ctx dk_xof;
        hqc3_xof_init(&dk_xof, keypair_seed, SEED_BYTES);
        hqc3_vect_generate_random_support1(&dk_xof, sup_y, PARAM_OMEGA);
        hqc3_vect_generate_random_support1(&dk_xof, sup_x, PARAM_OMEGA);
        memcpy(ws, keypair_seed + SEED_BYTES, SEED_BYTES);
    }
    __syncwarp();
#endif
    hqc3_vect_write_support_to_vector_warp(y, sup_y, PARAM_OMEGA, lane);
    hqc3_vect_write_support_to_vector_warp(x, sup_x, PARAM_OMEGA, lane);
    __syncwarp();
    shake256_expand_warp((uint8_t *)h, (const uint8_t *)ws, SEED_BYTES, HQC_XOF_DOMAIN,
                         VEC_N_SIZE_BYTES, lane);
    __syncwarp();
    if (lane == 0)
        h[VEC_N_SIZE_64 - 1] &= BITMASK(PARAM_N, 64);
    __syncwarp();

    hqc3_vect_mul_warp(ws, s, y, h);
    __syncwarp();

    for (int i = (int)lane; i < VEC_N_SIZE_64; i += 32) s[i] ^= x[i];
    __syncwarp();
    {
        uint8_t *ek = pk + (size_t)wid * PUBLIC_KEY_BYTES;
        uint8_t *dk = sk + (size_t)wid * SECRET_KEY_BYTES;
        const uint8_t *sb = (const uint8_t *)s;
        for (int i = (int)lane; i < VEC_N_SIZE_BYTES; i += 32) {
            uint8_t b = sb[i];
            ek[SEED_BYTES + i] = b;
            dk[SEED_BYTES + i] = b;
        }
        if (lane == 0) {
            memcpy(ek, keypair_seed + SEED_BYTES, SEED_BYTES);
            memcpy(dk, keypair_seed + SEED_BYTES, SEED_BYTES);
            memcpy(dk + PUBLIC_KEY_BYTES, keypair_seed, SEED_BYTES);
            memcpy(dk + PUBLIC_KEY_BYTES + SEED_BYTES, sigma, PARAM_SECURITY_BYTES);
            memcpy(dk + PUBLIC_KEY_BYTES + SEED_BYTES + PARAM_SECURITY_BYTES, seed_kem, SEED_BYTES);
        }
        __syncwarp();
    }
}

/* Host launcher: B keypairs from B injected seed_kem (each SEED_BYTES). */
extern "C" void hqc3_keygen_batch(uint8_t *pk, uint8_t *sk, const uint8_t *seeds, int B) {
    static int init = 0;
    if (!init) {
        cudaDeviceSetLimit(cudaLimitStackSize, 65536);
        cudaFuncSetAttribute(hqc3_kem_keygen_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        init = 1;
    }
    const int wpb = 1;
    int grid = (B + wpb - 1) / wpb;
    size_t smem = (size_t)wpb * KG_PERWARP_U64 * sizeof(uint64_t);

    uint8_t *d_seeds, *d_pk, *d_sk;
    cudaMalloc(&d_seeds, (size_t)B * SEED_BYTES);
    cudaMalloc(&d_pk,    (size_t)B * PUBLIC_KEY_BYTES);
    cudaMalloc(&d_sk,    (size_t)B * SECRET_KEY_BYTES);
    cudaMemcpy(d_seeds, seeds, (size_t)B * SEED_BYTES, cudaMemcpyHostToDevice);

    hqc3_kem_keygen_kernel<<<grid, wpb * 32, smem>>>(d_pk, d_sk, d_seeds, B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc3_keygen_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(pk, d_pk, (size_t)B * PUBLIC_KEY_BYTES, cudaMemcpyDeviceToHost);
    cudaMemcpy(sk, d_sk, (size_t)B * SECRET_KEY_BYTES, cudaMemcpyDeviceToHost);
    cudaFree(d_seeds);
    cudaFree(d_pk);
    cudaFree(d_sk);
}
