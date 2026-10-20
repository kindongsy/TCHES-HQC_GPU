
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "hqc128_polymul.cu"
#include "bench_cpu_ref.cuh"

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(_e));               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static bool verify_once(unsigned int seed)
{
    uint64_t h_a_canon[BENCH_CANONICAL_U64];
    uint64_t h_b_canon[BENCH_CANONICAL_U64];
    generate_canonical_input(h_a_canon, h_b_canon, seed);

    uint64_t a_padded[HQC_INPUT_U64] = {0};
    uint64_t b_padded[HQC_INPUT_U64] = {0};
    memcpy(a_padded, h_a_canon, BENCH_CANONICAL_U64 * sizeof(uint64_t));
    memcpy(b_padded, h_b_canon, BENCH_CANONICAL_U64 * sizeof(uint64_t));

    uint8_t *d_a = NULL, *d_b = NULL, *d_c = NULL;
    CHECK_CUDA(cudaMalloc(&d_a, HQC_INPUT_BYTES));
    CHECK_CUDA(cudaMalloc(&d_b, HQC_INPUT_BYTES));
    CHECK_CUDA(cudaMalloc(&d_c, HQC_OUTPUT_BYTES));

    CHECK_CUDA(cudaMemcpy(d_a, a_padded, HQC_INPUT_BYTES, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, b_padded, HQC_INPUT_BYTES, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_c, 0, HQC_OUTPUT_BYTES));

    hqc128_polymul_kernel<<<1, 1>>>(d_c, d_a, d_b);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());

    uint64_t gpu_out[BENCH_CANONICAL_U64];
    CHECK_CUDA(cudaMemcpy(gpu_out, d_c,
                          BENCH_CANONICAL_U64 * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));

    uint64_t cpu_out[BENCH_CANONICAL_U64];
    vect_mul_cpu(cpu_out, h_a_canon, h_b_canon);

    bool pass = compare_results(gpu_out, cpu_out);
    printf("  [cpu-vs-gpu] first input a[0]=%016lx b[0]=%016lx -> first output word c[0]: cpu=%016lx gpu=%016lx  %s\n",
           (unsigned long)h_a_canon[0], (unsigned long)h_b_canon[0], (unsigned long)cpu_out[0], (unsigned long)gpu_out[0], pass ? "MATCH" : "DIFF");
    if (!pass) {
        for (int i = 0; i < BENCH_CANONICAL_U64; i++) {
            if (gpu_out[i] != cpu_out[i]) {
                fprintf(stderr,
                        "  first diff at word %d: gpu=0x%016lx cpu=0x%016lx\n",
                        i,
                        (unsigned long)gpu_out[i],
                        (unsigned long)cpu_out[i]);
                break;
            }
        }
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return pass;
}

static void measure(int grid, int block, int repeats,
                    uint8_t *d_c, const uint8_t *d_a, const uint8_t *d_b,
                    float *times_us)
{
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    for (int w = 0; w < 3; w++) {
        hqc128_polymul_kernel<<<grid, block>>>(d_c, d_a, d_b);
    }
    if (cudaGetLastError() != cudaSuccess) {
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        for (int i = 0; i < repeats; i++) times_us[i] = -1.0f;
        return;
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    for (int i = 0; i < repeats; i++) {
        cudaEventRecord(e0);
        hqc128_polymul_kernel<<<grid, block>>>(d_c, d_a, d_b);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        times_us[i] = ms * 1000.0f;
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

static int fcompare(const void *x, const void *y) {
    float a = *(const float *)x, b = *(const float *)y;
    return (a > b) - (a < b);
}

static double g_peak = 0.0;
static int g_peak_n = 0;

static void report(const char *label, int grid, int block,
                   float *times_us, int repeats)
{
    if (times_us[0] < 0.0f) {
        printf("\n[%s]  grid=%d  block=%d   --  (configuration does not launch on this GPU)\n",
               label, grid, block);
        return;
    }
    double sum = 0.0;
    for (int i = 0; i < repeats; i++) sum += times_us[i];
    double mean = sum / repeats;

    double var = 0.0;
    for (int i = 0; i < repeats; i++) {
        double d = times_us[i] - mean;
        var += d * d;
    }
    double stddev = (repeats > 1) ? (var / (repeats - 1)) : 0.0;
    if (stddev > 0.0) {
        double g = stddev;
        for (int it = 0; it < 32; it++) g = 0.5 * (g + stddev / g);
        stddev = g;
    }

    qsort(times_us, repeats, sizeof(float), fcompare);
    double median = times_us[repeats / 2];

    int instances = grid * block;
    double tput = (mean > 0.0) ? (instances * 1.0e6 / mean) : 0.0;

    printf("\n[%s]  grid=%d  block=%d  instances=%d\n",
           label, grid, block, instances);
    printf("  mean       : %12.2f us\n", mean);
    printf("  median     : %12.2f us\n", median);
    printf("  stddev     : %12.2f us\n", stddev);
    printf("  min        : %12.2f us\n", times_us[0]);
    printf("  max        : %12.2f us\n", times_us[repeats - 1]);
    printf("  throughput : %12.0f ops/sec\n", tput);
    if (tput > g_peak) { g_peak = tput; g_peak_n = instances; }
}

static void inspect_threads(int grid, int block, int show_words)
{
    int instances = grid * block;
    int tids[3]  = { 0, instances / 2, instances - 1 };
    const char *names[3] = { "first", "middle", "last" };

    int head_start = 0;
    int head_end   = show_words - 1;
    int tail_start = BENCH_CANONICAL_U64 - show_words;
    int tail_end   = BENCH_CANONICAL_U64 - 1;

    size_t in_bytes  = (size_t)instances * HQC_INPUT_BYTES;
    size_t out_bytes = (size_t)instances * HQC_OUTPUT_BYTES;

    uint8_t *h_a = (uint8_t *)calloc(1, in_bytes);
    uint8_t *h_b = (uint8_t *)calloc(1, in_bytes);

    for (int i = 0; i < instances; i++) {
        uint64_t a_canon[BENCH_CANONICAL_U64];
        uint64_t b_canon[BENCH_CANONICAL_U64];
        generate_canonical_input(a_canon, b_canon, (unsigned)(0xBEEF00 + i));
        memcpy(h_a + (size_t)i * HQC_INPUT_BYTES,
               a_canon, BENCH_CANONICAL_U64 * sizeof(uint64_t));
        memcpy(h_b + (size_t)i * HQC_INPUT_BYTES,
               b_canon, BENCH_CANONICAL_U64 * sizeof(uint64_t));
    }

    uint8_t *d_a = NULL, *d_b = NULL, *d_c = NULL;
    CHECK_CUDA(cudaMalloc(&d_a, in_bytes));
    CHECK_CUDA(cudaMalloc(&d_b, in_bytes));
    CHECK_CUDA(cudaMalloc(&d_c, out_bytes));
    CHECK_CUDA(cudaMemcpy(d_a, h_a, in_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b, in_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_c, 0, out_bytes));

    hqc128_polymul_kernel<<<grid, block>>>(d_c, d_a, d_b);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());

    uint8_t *h_c = (uint8_t *)calloc(1, out_bytes);
    CHECK_CUDA(cudaMemcpy(h_c, d_c, out_bytes, cudaMemcpyDeviceToHost));

    printf("\n[Thread data inspection]  grid=%d  block=%d  instances=%d\n",
           grid, block, instances);
    printf("  meaningful range: u64[0..%d] (%d words = %d bits, padded [%d..%d] not shown)\n",
           BENCH_CANONICAL_U64 - 1, BENCH_CANONICAL_U64, BENCH_PARAM_N,
           BENCH_CANONICAL_U64, HQC_INPUT_U64 - 1);
    printf("  showing head [%d..%d] and tail [%d..%d]\n",
           head_start, head_end, tail_start, tail_end);

    for (int t = 0; t < 3; t++) {
        int tid = tids[t];
        const uint64_t *a_ptr = (const uint64_t *)(h_a + (size_t)tid * HQC_INPUT_BYTES);
        const uint64_t *b_ptr = (const uint64_t *)(h_b + (size_t)tid * HQC_INPUT_BYTES);
        const uint64_t *gpu_c = (const uint64_t *)(h_c + (size_t)tid * HQC_OUTPUT_BYTES);

        uint64_t a_canon[BENCH_CANONICAL_U64];
        uint64_t b_canon[BENCH_CANONICAL_U64];
        generate_canonical_input(a_canon, b_canon, (unsigned)(0xBEEF00 + tid));
        uint64_t cpu_c[BENCH_CANONICAL_U64];
        vect_mul_cpu(cpu_c, a_canon, b_canon);
        bool pass = compare_results(gpu_c, cpu_c);

        printf("\n  === Thread %d (%s)  seed=0x%08x  [%s] ===\n",
               tid, names[t], (unsigned)(0xBEEF00 + tid),
               pass ? "PASS" : "FAIL");

        printf("  input A  [%3d..%3d]:", head_start, head_end);
        for (int j = head_start; j <= head_end; j++)
            printf(" %016lx", (unsigned long)a_ptr[j]);
        printf("\n");
        printf("  input A  [%3d..%3d]:", tail_start, tail_end);
        for (int j = tail_start; j <= tail_end; j++)
            printf(" %016lx", (unsigned long)a_ptr[j]);
        printf("\n");

        printf("  input B  [%3d..%3d]:", head_start, head_end);
        for (int j = head_start; j <= head_end; j++)
            printf(" %016lx", (unsigned long)b_ptr[j]);
        printf("\n");
        printf("  input B  [%3d..%3d]:", tail_start, tail_end);
        for (int j = tail_start; j <= tail_end; j++)
            printf(" %016lx", (unsigned long)b_ptr[j]);
        printf("\n");

        printf("  GPU out  [%3d..%3d]:", head_start, head_end);
        for (int j = head_start; j <= head_end; j++)
            printf(" %016lx", (unsigned long)gpu_c[j]);
        printf("\n");
        printf("  GPU out  [%3d..%3d]:", tail_start, tail_end);
        for (int j = tail_start; j <= tail_end; j++)
            printf(" %016lx", (unsigned long)gpu_c[j]);
        printf("\n");

        printf("  CPU out  [%3d..%3d]:", head_start, head_end);
        for (int j = head_start; j <= head_end; j++)
            printf(" %016lx", (unsigned long)cpu_c[j]);
        printf("\n");
        printf("  CPU out  [%3d..%3d]:", tail_start, tail_end);
        for (int j = tail_start; j <= tail_end; j++)
            printf(" %016lx", (unsigned long)cpu_c[j]);
        printf("\n");
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
}

static void benchmark_one(const char *label, int grid, int block, int repeats)
{
    int instances = grid * block;

    size_t in_bytes  = (size_t)instances * HQC_INPUT_BYTES;
    size_t out_bytes = (size_t)instances * HQC_OUTPUT_BYTES;

    uint64_t h_a_canon[BENCH_CANONICAL_U64];
    uint64_t h_b_canon[BENCH_CANONICAL_U64];
    generate_canonical_input(h_a_canon, h_b_canon, 42);

    uint8_t *h_a = (uint8_t *)malloc(in_bytes);
    uint8_t *h_b = (uint8_t *)malloc(in_bytes);
    memset(h_a, 0, in_bytes);
    memset(h_b, 0, in_bytes);
    for (int i = 0; i < instances; i++) {
        memcpy(h_a + (size_t)i * HQC_INPUT_BYTES,
               h_a_canon, BENCH_CANONICAL_U64 * sizeof(uint64_t));
        memcpy(h_b + (size_t)i * HQC_INPUT_BYTES,
               h_b_canon, BENCH_CANONICAL_U64 * sizeof(uint64_t));
    }

    uint8_t *d_a = NULL, *d_b = NULL, *d_c = NULL;
    CHECK_CUDA(cudaMalloc(&d_a, in_bytes));
    CHECK_CUDA(cudaMalloc(&d_b, in_bytes));
    CHECK_CUDA(cudaMalloc(&d_c, out_bytes));
    CHECK_CUDA(cudaMemcpy(d_a, h_a, in_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b, in_bytes, cudaMemcpyHostToDevice));

    float *times_us = (float *)malloc(repeats * sizeof(float));
    measure(grid, block, repeats, d_c, d_a, d_b, times_us);
    report(label, grid, block, times_us, repeats);

    free(times_us);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
}

int main(int argc, char **argv)
{
    setbuf(stdout, NULL);

    CHECK_CUDA(cudaDeviceSetLimit(cudaLimitStackSize, 65536));

    int dev = 0;
    cudaDeviceProp prop;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);

    printf("=== HQC-128 polymul kernel (BS SB Tower KA-R16) ===\n");
    printf("GPU         : %s (SM %d.%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("PARAM_N     : %d  (vec_n_64 = %d)\n",
           HQC_PARAM_N, (int)HQC_VEC_N_64);
    printf("input u64   : %d  (padded, %d bytes)\n",
           HQC_INPUT_U64, HQC_INPUT_BYTES);

    printf("\n[Verification vs CPU schoolbook]\n");
    int n_verify = 3;
    if (argc >= 2) n_verify = atoi(argv[1]);
    bool ok = true;
    for (int i = 0; i < n_verify; i++) {
        bool pass = verify_once((unsigned)(0xC0FFEE + i));
        printf("  [#%d] %s\n", i, pass ? "PASS" : "FAIL");
        if (!pass) { ok = false; break; }
    }
    if (!ok) {
        printf("\nVerification FAILED — aborting benchmark.\n");
        return 1;
    }

    inspect_threads(4, 4, 4);

    benchmark_one("latency",   1,   1, 20);

    benchmark_one("throughput g128xb128", 128, 128, 20);
    benchmark_one("throughput g256xb64",  256,  64, 20);
    benchmark_one("throughput g512xb32",  512,  32, 20);

    benchmark_one("sweep N=128   ",     1, 128, 20);
    benchmark_one("sweep N=512   ",     4, 128, 20);
    benchmark_one("sweep N=1024  ",     8, 128, 20);
    benchmark_one("sweep N=2048  ",    16, 128, 20);
    benchmark_one("sweep N=4096  ",    32, 128, 20);
    benchmark_one("sweep N=6144  ",    48, 128, 20);
    benchmark_one("sweep N=8192  ",    64, 128, 20);
    benchmark_one("sweep N=12288 ",    96, 128, 20);

    printf("\nDone.\n");
    printf("  >>> PEAK throughput = %.0f polymul/s @ N=%d\n", g_peak, g_peak_n);
    return 0;
}
