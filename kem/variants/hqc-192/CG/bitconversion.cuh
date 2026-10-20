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

#endif
