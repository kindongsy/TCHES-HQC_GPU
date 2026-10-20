#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#include "hqc128_polymul.cu"

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(_e));               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

int main(void)
{
    const int GRID = 128, BLOCK = 128;
    const int instances = GRID * BLOCK;

    CHECK_CUDA(cudaDeviceSetLimit(cudaLimitStackSize, 65536));

    uint8_t *d_a = NULL, *d_b = NULL, *d_c = NULL;
    CHECK_CUDA(cudaMalloc(&d_a, (size_t)instances * HQC_INPUT_BYTES));
    CHECK_CUDA(cudaMalloc(&d_b, (size_t)instances * HQC_INPUT_BYTES));
    CHECK_CUDA(cudaMalloc(&d_c, (size_t)instances * HQC_OUTPUT_BYTES));
    CHECK_CUDA(cudaMemset(d_a, 0xA5, (size_t)instances * HQC_INPUT_BYTES));
    CHECK_CUDA(cudaMemset(d_b, 0x3C, (size_t)instances * HQC_INPUT_BYTES));
    CHECK_CUDA(cudaMemset(d_c, 0,    (size_t)instances * HQC_OUTPUT_BYTES));

    hqc128_polymul_kernel<<<GRID, BLOCK>>>(d_c, d_a, d_b);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());

    printf("ncu_harness: hqc128_polymul_kernel launched grid=%d block=%d "
           "(instances=%d)\n", GRID, BLOCK, instances);
    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_c));
    return 0;
}
