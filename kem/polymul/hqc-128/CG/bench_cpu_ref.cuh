#ifndef BENCH_CPU_REF_CUH
#define BENCH_CPU_REF_CUH

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BENCH_PARAM_N       17669
#define BENCH_CANONICAL_U64 277

#ifndef CEIL_DIVIDE
#define CEIL_DIVIDE(a, b) (((a) + (b) - 1) / (b))
#endif

#ifndef BITMASK
#define BITMASK(a, size) ((1ULL << ((a) % (size))) - 1)
#endif

static inline void schoolbook_mul_cpu(uint64_t *r, const uint64_t *a, const uint64_t *b, int n) {
    for (int i = 0; i < 2 * n; i++) r[i] = 0;

    for (int i = 0; i < n * 64; i++) {
        int i_word = i / 64;
        int i_bit  = i % 64;
        if (!((a[i_word] >> i_bit) & 1)) continue;

        for (int j = 0; j < n * 64; j++) {
            int j_word = j / 64;
            int j_bit  = j % 64;
            if ((b[j_word] >> j_bit) & 1) {
                int k = i + j;
                int k_word = k / 64;
                int k_bit  = k % 64;
                if (k_word < 2 * n) {
                    r[k_word] ^= (1ULL << k_bit);
                }
            }
        }
    }
}

static inline void reduce_cpu(uint64_t *o, const uint64_t *a) {
    int vec_n     = CEIL_DIVIDE(BENCH_PARAM_N, 64);
    int shift     = BENCH_PARAM_N & 0x3F;
    int inv_shift = 64 - shift;

    for (int i = 0; i < vec_n; i++) {
        uint64_t high_idx = i + vec_n - 1;
        uint64_t r     = a[high_idx] >> shift;
        uint64_t carry = a[high_idx + 1] << inv_shift;
        o[i] = a[i] ^ r ^ carry;
        if (i == vec_n - 1) {
            o[i] &= BITMASK(BENCH_PARAM_N, 64);
        }
    }
}

static inline void vect_mul_cpu(uint64_t *o, const uint64_t *v1, const uint64_t *v2) {
    int n = BENCH_CANONICAL_U64;

    uint64_t *v1c = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *v2c = (uint64_t *)malloc(n * sizeof(uint64_t));
    memcpy(v1c, v1, n * sizeof(uint64_t));
    memcpy(v2c, v2, n * sizeof(uint64_t));
    v1c[n - 1] &= BITMASK(BENCH_PARAM_N, 64);
    v2c[n - 1] &= BITMASK(BENCH_PARAM_N, 64);

    uint64_t *unreduced = (uint64_t *)calloc(2 * n, sizeof(uint64_t));
    schoolbook_mul_cpu(unreduced, v1c, v2c, n);
    reduce_cpu(o, unreduced);

    free(unreduced);
    free(v1c);
    free(v2c);
}

static inline void generate_canonical_input(uint64_t *a, uint64_t *b, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < BENCH_CANONICAL_U64; i++) {
        a[i] = ((uint64_t)(unsigned)rand() << 32) | (uint64_t)(unsigned)rand();
        b[i] = ((uint64_t)(unsigned)rand() << 32) | (uint64_t)(unsigned)rand();
    }

    a[BENCH_CANONICAL_U64 - 1] &= BITMASK(BENCH_PARAM_N, 64);
    b[BENCH_CANONICAL_U64 - 1] &= BITMASK(BENCH_PARAM_N, 64);
}

static inline bool compare_results(const uint64_t *gpu_out, const uint64_t *cpu_out) {
    for (int i = 0; i < BENCH_CANONICAL_U64; i++) {
        if (gpu_out[i] != cpu_out[i]) return false;
    }
    return true;
}

#endif
