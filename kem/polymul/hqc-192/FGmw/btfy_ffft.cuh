#ifndef _BTFY_FFFT_H_
#define _BTFY_FFFT_H_

#include <stdint.h>
#include "cuda_compat.cuh"

void HD btfy_32768( uint32_t * poly );

void HD ibtfy_32768( uint32_t * poly );

__device__ void btfy_32768_warp ( uint32_t * poly, uint32_t * d_tmp1, uint32_t * d_tmp2 );
__device__ void ibtfy_32768_warp( uint32_t * poly, uint32_t * d_tmp1, uint32_t * d_tmp2 );

void HD btfy_65536( uint32_t * poly );

void HD ibtfy_65536( uint32_t * poly );

void HD btfy_131072(uint32_t * poly);

void HD ibtfy_131072(uint32_t * poly);

#endif
