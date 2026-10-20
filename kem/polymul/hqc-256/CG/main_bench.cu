
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "hqc5_polymul.cu"
#include "bench_cpu_ref.cuh"

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                           \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/* Compare one GPU product against the CPU reference for a given seed. */
static bool verify_once(unsigned seed)
{
    uint64_t ha[BENCH_CANONICAL_U64], hb[BENCH_CANONICAL_U64];
    generate_canonical_input(ha, hb, seed);

    uint8_t *h_a = (uint8_t *)calloc(1, HQC_INPUT_BYTES);
    uint8_t *h_b = (uint8_t *)calloc(1, HQC_INPUT_BYTES);
    memcpy(h_a, ha, sizeof(ha));
    memcpy(h_b, hb, sizeof(hb));

    uint8_t *d_a, *d_b, *d_c;
    CHECK_CUDA(cudaMalloc(&d_a, HQC_INPUT_BYTES));
    CHECK_CUDA(cudaMalloc(&d_b, HQC_INPUT_BYTES));
    CHECK_CUDA(cudaMalloc(&d_c, HQC_OUTPUT_BYTES));
    CHECK_CUDA(cudaMemcpy(d_a, h_a, HQC_INPUT_BYTES, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b, HQC_INPUT_BYTES, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_c, 0, HQC_OUTPUT_BYTES));

    hqc5_cg_A_kernel<<<1, 1>>>(d_c, d_a, d_b);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());

    uint64_t gpu[BENCH_CANONICAL_U64], cpu[BENCH_CANONICAL_U64];
    CHECK_CUDA(cudaMemcpy(gpu, d_c, sizeof(gpu), cudaMemcpyDeviceToHost));
    vect_mul_cpu(cpu, ha, hb);
    printf("  [cpu-vs-gpu] first input a[0]=%016lx b[0]=%016lx -> first output word c[0]: cpu=%016lx gpu=%016lx\n",
           (unsigned long)ha[0], (unsigned long)hb[0],
           (unsigned long)cpu[0], (unsigned long)gpu[0]);
    bool ok = (memcmp(gpu, cpu, sizeof(cpu)) == 0);

    free(h_a);
    free(h_b);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return ok;
}

/* Interleaved sweep over (block, N). */
static void sweep_interleaved(void)
{
    const int Bs[] = {32, 64, 128, 256};
    const int Ns[] = {1024, 2048, 3072, 4096, 5120, 6144, 8192, 10240};
    const int NB = 4, NN = 8, NC = NB * NN, ROUNDS = 12;

    int maxinst = Ns[NN - 1] + 512;
    uint64_t ha[BENCH_CANONICAL_U64], hb[BENCH_CANONICAL_U64];
    generate_canonical_input(ha, hb, 42);

    size_t in_bytes = (size_t)maxinst * HQC_INPUT_BYTES;
    size_t out_bytes = (size_t)maxinst * HQC_OUTPUT_BYTES;
    uint8_t *h_a = (uint8_t *)calloc(1, in_bytes);
    uint8_t *h_b = (uint8_t *)calloc(1, in_bytes);
    for (int i = 0; i < maxinst; i++) {
        memcpy(h_a + (size_t)i * HQC_INPUT_BYTES, ha, sizeof(ha));
        memcpy(h_b + (size_t)i * HQC_INPUT_BYTES, hb, sizeof(hb));
    }
    uint8_t *d_a, *d_b, *d_c;
    CHECK_CUDA(cudaMalloc(&d_a, in_bytes));
    CHECK_CUDA(cudaMalloc(&d_b, in_bytes));
    CHECK_CUDA(cudaMalloc(&d_c, out_bytes));
    CHECK_CUDA(cudaMemcpy(d_a, h_a, in_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b, in_bytes, cudaMemcpyHostToDevice));

    int *ok = (int *)calloc(NC, sizeof(int));
    for (int c = 0; c < NC; c++) {
        int blk = Bs[c / NN], W = Ns[c % NN], grid = (W + blk - 1) / blk;
        hqc5_cg_A_kernel<<<grid, blk>>>(d_c, d_a, d_b);
        ok[c] = (cudaGetLastError() == cudaSuccess);
        cudaDeviceSynchronize();
    }

    for (int k = 0; k < 20; k++) hqc5_cg_A_kernel<<<64, 64>>>(d_c, d_a, d_b);
    CHECK_CUDA(cudaDeviceSynchronize());

    double *t = (double *)calloc((size_t)NC * ROUNDS, sizeof(double));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int r = 0; r < ROUNDS; r++) {
        for (int c = 0; c < NC; c++) {
            if (!ok[c]) continue;
            int blk = Bs[c / NN], W = Ns[c % NN], grid = (W + blk - 1) / blk;
            cudaEventRecord(e0);
            hqc5_cg_A_kernel<<<grid, blk>>>(d_c, d_a, d_b);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            t[(size_t)c * ROUNDS + r] = (ms > 0.0f) ? ((double)(grid * blk) * 1e3 / ms) : 0.0;
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    printf("\n[interleaved block x N sweep]  %d configurations, %d rounds, median per configuration\n",
           NC, ROUNDS);
    double best = 0.0;
    int bb = 0, bn = 0;
    for (int c = 0; c < NC; c++) {
        int blk = Bs[c / NN], W = Ns[c % NN], grid = (W + blk - 1) / blk, inst = grid * blk;
        if (!ok[c]) {
            printf("  block=%-4d N=%-6d  --  (does not launch on this GPU)\n", blk, W);
            continue;
        }
        double v[64];
        for (int r = 0; r < ROUNDS; r++) v[r] = t[(size_t)c * ROUNDS + r];
        for (int i = 1; i < ROUNDS; i++) {
            double key = v[i];
            int j = i - 1;
            while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; }
            v[j + 1] = key;
        }
        double med = v[ROUNDS / 2];
        printf("  block=%-4d N=%-6d  %10.0f polymul/s\n", blk, inst, med);
        printf("SWEEP %d %.4f %.0f\n", inst, med > 0 ? 1e6 / med : 0.0, med);
        if (med > best) { best = med; bb = blk; bn = inst; }
    }
    printf("  >>> PEAK throughput = %.0f polymul/s @ block=%d N=%d\n", best, bb, bn);

    free(t);
    free(ok);
    free(h_a);
    free(h_b);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}

int main(void)
{
    setbuf(stdout, NULL);
    CHECK_CUDA(cudaDeviceSetLimit(cudaLimitStackSize, 65536));

    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("=== HQC-256 polymul kernel (CG, radix-4 butterfly fusion) ===\n");
    printf("GPU         : %s (SM %d.%d, %d SMs)\n", p.name, p.major, p.minor, p.multiProcessorCount);
    printf("PARAM_N     : %d  (vec_n_64 = %d)\n", HQC_PARAM_N, (int)BENCH_CANONICAL_U64);

    printf("\n[Verification vs CPU schoolbook]\n");
    bool ok = true;
    for (int i = 0; i < 3; i++) {
        bool q = verify_once(0xC0FFEEu + (unsigned)i);
        printf("  [#%d] %s\n", i, q ? "PASS" : "FAIL");
        ok &= q;
    }
    if (!ok) {
        printf("\nVerification FAILED - aborting benchmark.\n");
        return 1;
    }

    sweep_interleaved();
    printf("\nDone.\n");
    return 0;
}
