#ifndef _BTFY_FFFT_H_
#define _BTFY_FFFT_H_

#include <stdint.h>
#include "cuda_compat.cuh"

void HD btfy_32768( uint32_t * poly );

void HD ibtfy_32768( uint32_t * poly );

void HD btfy_65536( uint32_t * poly );

void HD ibtfy_65536( uint32_t * poly );

void HD btfy_131072(uint32_t * poly);

void HD ibtfy_131072(uint32_t * poly);

#endif
