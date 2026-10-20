
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <cuda_runtime.h>

#include "hqc128_polymul_dispatch.cu"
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

static double g_peak = 0.0;
static int g_peak_n = 0;

static bool verify_one(unsigned int seed, int N)
{
    uint64_t h_a_canon[BENCH_CANONICAL_U64];
    uint64_t h_b_canon[BENCH_CANONICAL_U64];
    generate_canonical_input(h_a_canon, h_b_canon, seed);

    const size_t input_bytes = (size_t)N * HQC_INPUT_BYTES;
    const size_t output_bytes = (size_t)N * HQC_OUTPUT_BYTES;

    std::vector<uint8_t> h_a(input_bytes, 0), h_b(input_bytes, 0);
    std::vector<uint64_t> ref_a((size_t)N * BENCH_CANONICAL_U64), ref_b((size_t)N * BENCH_CANONICAL_U64);
    for (int p = 0; p < N; p++) {
        uint64_t *ra = &ref_a[(size_t)p * BENCH_CANONICAL_U64];
        uint64_t *rb = &ref_b[(size_t)p * BENCH_CANONICAL_U64];
        generate_canonical_input(ra, rb, seed + (unsigned)p);
        memcpy(h_a.data() + (size_t)p * HQC_INPUT_BYTES, ra, BENCH_CANONICAL_U64 * sizeof(uint64_t));
        memcpy(h_b.data() + (size_t)p * HQC_INPUT_BYTES, rb, BENCH_CANONICAL_U64 * sizeof(uint64_t));
    }
    memcpy(h_a_canon, &ref_a[0], BENCH_CANONICAL_U64 * sizeof(uint64_t));
    memcpy(h_b_canon, &ref_b[0], BENCH_CANONICAL_U64 * sizeof(uint64_t));

    uint8_t *d_a, *d_b, *d_c;
    CHECK_CUDA(cudaMalloc(&d_a, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_b, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_c, output_bytes));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), input_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), input_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_c, 0, output_bytes));

    CHECK_CUDA(hqc128_polymul_dispatch(d_c, d_a, d_b, N));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_c(output_bytes);
    CHECK_CUDA(cudaMemcpy(h_c.data(), d_c, output_bytes, cudaMemcpyDeviceToHost));
    uint64_t gpu_out[BENCH_CANONICAL_U64], cpu_out[BENCH_CANONICAL_U64];
    bool pass = true;
    int bad_inst = -1;
    const int probe[3] = { 0, N / 2, N - 1 };
    for (int t = 0; t < 3; t++) {
        int p = probe[t];
        if (t > 0 && p <= probe[t - 1]) continue;
        memcpy(gpu_out, h_c.data() + (size_t)p * HQC_OUTPUT_BYTES,
               BENCH_CANONICAL_U64 * sizeof(uint64_t));
        vect_mul_cpu(cpu_out, &ref_a[(size_t)p * BENCH_CANONICAL_U64],
                     &ref_b[(size_t)p * BENCH_CANONICAL_U64]);
        if (!compare_results(gpu_out, cpu_out)) { pass = false; bad_inst = p; break; }
    }
    if (pass) {
        memcpy(gpu_out, h_c.data(), BENCH_CANONICAL_U64 * sizeof(uint64_t));
        vect_mul_cpu(cpu_out, h_a_canon, h_b_canon);
    } else {
        fprintf(stderr, "  N=%d seed=%u: instance %d differs\n", N, seed, bad_inst);
    }
    printf("  [cpu-vs-gpu] first input a[0]=%016lx b[0]=%016lx -> first output word c[0]: cpu=%016lx gpu=%016lx  %s\n",
           (unsigned long)h_a_canon[0], (unsigned long)h_b_canon[0], (unsigned long)cpu_out[0], (unsigned long)gpu_out[0], pass ? "MATCH" : "DIFF");
    if (!pass) {
        for (int i = 0; i < BENCH_CANONICAL_U64; i++) {
            if (gpu_out[i] != cpu_out[i]) {
                fprintf(stderr, "  N=%d seed=%u first diff word %d: gpu=0x%016lx cpu=0x%016lx\n",
                        N, seed, i, (unsigned long)gpu_out[i], (unsigned long)cpu_out[i]);
                break;
            }
        }
    }
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return pass;
}

static float measure_dispatch(int N, int repeats)
{
    const size_t input_bytes  = (size_t)N * HQC_INPUT_BYTES;
    const size_t output_bytes = (size_t)N * HQC_OUTPUT_BYTES;

    uint8_t *d_a, *d_b, *d_c;
    CHECK_CUDA(cudaMalloc(&d_a, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_b, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_c, output_bytes));
    std::vector<uint8_t> h_a(input_bytes), h_b(input_bytes);
    for (size_t i = 0; i < input_bytes; i++) {
        h_a[i] = (uint8_t)((i * 1103515245u + 12345u) >> 4);
        h_b[i] = (uint8_t)((i * 7919u + 33u) >> 3);
    }
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), input_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), input_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    for (int i = 0; i < 3; i++) hqc128_polymul_dispatch(d_c, d_a, d_b, N);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEventRecord(e0);
    for (int i = 0; i < repeats; i++) hqc128_polymul_dispatch(d_c, d_a, d_b, N);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float total_ms;
    cudaEventElapsedTime(&total_ms, e0, e1);
    float wall_us = total_ms * 1000.0f / repeats;

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return wall_us;
}

int main(int argc, char **argv)
{
    int repeats = (argc > 1) ? atoi(argv[1]) : 200;

    hqc128_polymul_dispatch_init();

    printf("==== Verify (3 seeds, N = 1 and 1024) ====\n");
    int pass = 0, fail = 0;
    int verify_Ns[] = {1, 1024};
    for (size_t k = 0; k < sizeof(verify_Ns)/sizeof(verify_Ns[0]); k++) {
        int N = verify_Ns[k];
        for (unsigned s = 1; s <= 3; s++) {
            if (verify_one(s, N)) pass++;
            else fail++;
        }
    }
    printf("verify: PASS=%d FAIL=%d\n\n", pass, fail);
    if (fail > 0) return 2;

    printf("==== Bench wall (dispatch v2: N<=256 4w / N>=512 2w, repeats=%d) ====\n", repeats);
    printf("  %-6s %14s %14s %20s\n", "N", "wall (us)", "per-poly (us)", "active path");
    printf("  %-6s %14s %14s %20s\n", "------", "--------------", "--------------",
                                      "--------------------");
    int Ns[] = {1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192, 12288, 16384, 32768};
    for (size_t i = 0; i < sizeof(Ns)/sizeof(Ns[0]); i++) {
        int N = Ns[i];
        float w = measure_dispatch(N, repeats);
        const char *path = (N <= DUAL_PATH_THRESHOLD_V2) ? "4-warp full (4w)" : "2-warp cross (2w)";
        printf("  %-6d %14.2f %14.3f %20s\n", N, w, w / N, path);
        if (w > 0.0 && N * 1e6 / w > g_peak) { g_peak = N * 1e6 / w; g_peak_n = N; }
    }
    printf("  >>> PEAK throughput = %.0f polymul/s @ N=%d\n", g_peak, g_peak_n);
    return 0;
}
