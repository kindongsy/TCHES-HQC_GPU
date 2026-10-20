#ifndef _BITCONVERSION_H_
#define _BITCONVERSION_H_

#include <stdint.h>
#include "cuda_compat.cuh"

void HD bc_1_16384(uint32_t *poly);
void HD ibc_1_16384(uint32_t *poly);
void HD bc_1_32768(uint32_t *poly);
void HD ibc_1_32768(uint32_t *poly);
void HD bc_1_65536(uint32_t *poly);
void HD ibc_1_65536(uint32_t *poly);
void HD bc_1_131072(uint32_t *poly);
void HD ibc_1_131072(uint32_t *poly);

__device__ void bc_1_16384_warp ( uint32_t * poly );
__device__ void ibc_1_32768_warp( uint32_t * poly );
__device__ void repr_s8_1_16384_warp( uint32_t * poly );
__device__ void irepr_s8_1_32768_warp( uint32_t * poly );
__device__ void cvt_to_fft_256_16384_warp ( uint32_t * poly );
__device__ void icvt_to_poly_256_32768_warp( uint32_t * poly );

#endif
