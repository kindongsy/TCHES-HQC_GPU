
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_polymul.cu"
#include "bench_cpu_ref.cuh"

static_assert(GPU_POLYMUL_N64 == BENCH_CANONICAL_U64, "canonical word count mismatch");

#define N64 GPU_POLYMUL_N64

#define CPU_SAMPLE_CAP 24

/* Returns number of mismatching (sampled) elements (0 == pass). */
static int run_batch(size_t B, unsigned base_seed) {
    uint64_t *a   = (uint64_t *)malloc(B * N64 * sizeof(uint64_t));
    uint64_t *b   = (uint64_t *)malloc(B * N64 * sizeof(uint64_t));
    uint64_t *cg  = (uint64_t *)malloc(B * N64 * sizeof(uint64_t));
    uint64_t  cc[N64];
    if (!a || !b || !cg) { fprintf(stderr, "host alloc failed\n"); exit(1); }

    for (size_t i = 0; i < B; i++) {
        generate_canonical_input(a + i * N64, b + i * N64, base_seed + (unsigned)i);
    }

    gpu_vect_mul_batch(cg, a, b, B);

    size_t nsamp = (B < (size_t)CPU_SAMPLE_CAP) ? B : (size_t)CPU_SAMPLE_CAP;
    int mism = 0, checked = 0;
    for (size_t s = 0; s < nsamp; s++) {
        size_t i = (nsamp == 1) ? 0 : (size_t)((s * (B - 1)) / (nsamp - 1));
        vect_mul_cpu(cc, a + i * N64, b + i * N64);
        if (s == 0) printf("  [cpu-vs-gpu] first input a[0]=%016lx b[0]=%016lx -> first output word c[0]: cpu=%016lx gpu=%016lx  %s\n",
                          (unsigned long)a[i * N64], (unsigned long)b[i * N64], (unsigned long)cc[0], (unsigned long)cg[i * N64], cc[0] == cg[i * N64] ? "MATCH" : "DIFF");
        checked++;
        for (int w = 0; w < N64; w++) {
            if (cg[i * N64 + w] != cc[w]) {
                if (mism < 4) {
                    fprintf(stderr,
                            "  [B=%zu seed=%u] elem %zu word %d: gpu=%016lx cpu=%016lx\n",
                            B, base_seed, i, w,
                            (unsigned long)cg[i * N64 + w], (unsigned long)cc[w]);
                }
                mism++;
                break;
            }
        }
    }
    printf("    (CPU-verified %d/%zu elements)\n", checked, B);

    free(a);
    free(b);
    free(cg);
    return mism;
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);

    printf("=== HQC-5 CG  GPU vs CPU differential test ===\n");
    printf("PARAM_N=%d  canonical_u64=%d\n\n", GPU_POLYMUL_PARAM_N, N64);

    size_t sizes[] = {1, 2, 7, 128, 129, 1000, 4096};
    int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    if (argc >= 2) {
        sizes[0] = (size_t)strtoull(argv[1], NULL, 10);
        nsizes = 1;
    }

    int total_fail = 0;
    for (int s = 0; s < nsizes; s++) {
        unsigned seed = 0xA5A5 + (unsigned)s * 131071u;
        int mism = run_batch(sizes[s], seed);
        printf("  B=%-5zu : %s  (%d mismatches)\n",
               sizes[s], mism == 0 ? "PASS" : "FAIL", mism);
        total_fail += mism;
    }

    printf("\n%s\n", total_fail == 0 ? "ALL PASS" : "FAILED");
    return total_fail == 0 ? 0 : 1;
}
