
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "gpu_polymul.cuh"
#include "hqc5_polymul.cu"

#ifndef HQC_INPUT_U64
#error "HQC_INPUT_U64 must come from hqc5_polymul.cu"
#endif

#define WRAP_BLOCK 128

#define WRAP_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                           \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/* The FAFFT pipeline allocates large per-thread local arrays; the default 1 KB device stack causes silent corruption. */
static void ensure_device_limits(void) {
    static int done = 0;
    if (!done) {
        WRAP_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 65536));
        done = 1;
    }
}

extern "C" void gpu_vect_mul_batch(uint64_t *c, const uint64_t *a, const uint64_t *b, size_t B) {
    if (B == 0) return;
    ensure_device_limits();

    const int    block     = WRAP_BLOCK;
    const size_t grid      = (B + block - 1) / block;
    const size_t instances = grid * (size_t)block;

    const size_t in_bytes  = instances * HQC_INPUT_BYTES;
    const size_t out_bytes = instances * HQC_OUTPUT_BYTES;

    uint64_t *h_a = (uint64_t *)calloc(instances, HQC_INPUT_U64 * sizeof(uint64_t));
    uint64_t *h_b = (uint64_t *)calloc(instances, HQC_INPUT_U64 * sizeof(uint64_t));
    uint64_t *h_c = (uint64_t *)malloc(out_bytes);
    if (!h_a || !h_b || !h_c) { fprintf(stderr, "host alloc failed\n"); exit(1); }

    for (size_t i = 0; i < B; i++) {
        memcpy(h_a + i * HQC_INPUT_U64, a + i * GPU_POLYMUL_N64, GPU_POLYMUL_N64 * sizeof(uint64_t));
        memcpy(h_b + i * HQC_INPUT_U64, b + i * GPU_POLYMUL_N64, GPU_POLYMUL_N64 * sizeof(uint64_t));
    }

    uint8_t *d_a = NULL, *d_b = NULL, *d_c = NULL;
    WRAP_CHECK(cudaMalloc(&d_a, in_bytes));
    WRAP_CHECK(cudaMalloc(&d_b, in_bytes));
    WRAP_CHECK(cudaMalloc(&d_c, out_bytes));
    WRAP_CHECK(cudaMemcpy(d_a, h_a, in_bytes, cudaMemcpyHostToDevice));
    WRAP_CHECK(cudaMemcpy(d_b, h_b, in_bytes, cudaMemcpyHostToDevice));

    hqc5_cg_A_kernel<<<(unsigned)grid, block>>>(d_c, d_a, d_b);
    WRAP_CHECK(cudaGetLastError());
    WRAP_CHECK(cudaDeviceSynchronize());

    WRAP_CHECK(cudaMemcpy(h_c, d_c, out_bytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < B; i++) {
        memcpy(c + i * GPU_POLYMUL_N64, h_c + i * HQC_OUTPUT_U64, GPU_POLYMUL_N64 * sizeof(uint64_t));
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
}

extern "C" void gpu_vect_mul(uint64_t *o, const uint64_t *a1, const uint64_t *a2) {
    gpu_vect_mul_batch(o, a1, a2, 1);
}
