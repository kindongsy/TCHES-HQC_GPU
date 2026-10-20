
#ifndef HQC1_FG1_GPU_POLYMUL_CUH
#define HQC1_FG1_GPU_POLYMUL_CUH

#include <stdint.h>
#include <stddef.h>

#define GPU_POLYMUL_PARAM_N 17669
#define GPU_POLYMUL_N64     277

#ifdef __cplusplus
extern "C" {
#endif

void gpu_vect_mul_batch(uint64_t *c, const uint64_t *a, const uint64_t *b, size_t B);

void gpu_vect_mul(uint64_t *o, const uint64_t *a1, const uint64_t *a2);

#ifdef __cplusplus
}
#endif

#endif
