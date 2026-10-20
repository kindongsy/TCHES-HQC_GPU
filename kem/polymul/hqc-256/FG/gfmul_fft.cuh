#ifndef _GFMUL_FFT_H_
#define _GFMUL_FFT_H_

#include <stdint.h>
#include "cuda_compat.cuh"

void HD bmul2_2048_to_4096_prepare(uint32_t * a_out, const uint8_t * a_in);
void HD bmul2_2048_to_4096_mul(uint8_t * c, const uint32_t * a, const uint32_t * b);
void HD bmul2_2048_to_4096(uint8_t * c, const uint8_t * a, const uint8_t * b);

__device__ void bmul2_2048_to_4096_warp(uint8_t * c, const uint8_t * a, const uint8_t * b,
                                        uint32_t * a_u32, uint32_t * b_u32,
                                        uint32_t * d_scratch);
void HD bmul2_4096_to_8192_prepare(uint32_t * a_out, const uint8_t * a_in);
void HD bmul2_4096_to_8192_mul(uint8_t * c, const uint32_t * a, const uint32_t * b);
void HD bmul2_4096_to_8192(uint8_t * c, const uint8_t * a, const uint8_t * b);

#endif
