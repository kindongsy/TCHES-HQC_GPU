#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>

#include "hqc128_polymul.cu"

int main(void)
{
    cudaDeviceProp prop;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);

    cudaFuncAttributes fa;
    cudaError_t e = cudaFuncGetAttributes(&fa, hqc128_polymul_kernel);
    if (e != cudaSuccess) {
        printf("cudaFuncGetAttributes failed: %s\n", cudaGetErrorString(e));
        return 1;
    }

    const int BLOCK = 128;
    int maxBlocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocks,
                                                  hqc128_polymul_kernel,
                                                  BLOCK, 0);

    int warps_per_block   = (BLOCK + prop.warpSize - 1) / prop.warpSize;
    int active_warps_sm   = maxBlocks * warps_per_block;
    int max_warps_sm      = prop.maxThreadsPerMultiProcessor / prop.warpSize;
    double theo_occ       = 100.0 * (double)active_warps_sm / (double)max_warps_sm;

    printf("=== HQC-1 CG polymul kernel: cudaFuncGetAttributes / occupancy (no HW counters) ===\n");
    printf("GPU                         : %s (SM %d.%d, %d SMs, warpSize %d)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.warpSize);
    printf("kernel                      : hqc128_polymul_kernel\n");
    printf("numRegs (registers/thread)  : %d\n", fa.numRegs);
    printf("localSizeBytes (stack/thr)  : %zu  (= %.1f KB)  <- per-multiply working set\n",
           (size_t)fa.localSizeBytes, fa.localSizeBytes / 1024.0);
    printf("sharedSizeBytes (static)    : %zu\n", (size_t)fa.sharedSizeBytes);
    printf("constSizeBytes              : %zu\n", (size_t)fa.constSizeBytes);
    printf("maxThreadsPerBlock          : %d\n", fa.maxThreadsPerBlock);
    printf("--- occupancy at block=%d ---\n", BLOCK);
    printf("max active blocks / SM      : %d\n", maxBlocks);
    printf("active warps / SM           : %d of %d\n", active_warps_sm, max_warps_sm);
    printf("theoretical occupancy       : %.2f%%\n", theo_occ);
    printf("NOTE: register cap is 255 (numRegs), and the ~%.0f KB per-thread local\n",
           fa.localSizeBytes / 1024.0);
    printf("      working set is what pins occupancy low -- the memory-latency-bound\n");
    printf("      diagnosis of Section 5.2. Achieved occupancy / DRAM %% / stall\n");
    printf("      breakdown require ncu HW counters (blocked here; see nsight_hqc1_cg_mul.md).\n");
    return 0;
}
