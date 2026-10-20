
#ifndef HQC3_KEM_DEVICE_CUH
#define HQC3_KEM_DEVICE_CUH

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>

#include "parameters.h"
#include "data_structures.h"
#include "fips202_dev.cuh"

typedef shake256incctx shake256_xof_ctx;
typedef sha3_512incctx  sha3_512_ctx;
typedef sha3_256incctx  sha3_256_ctx;

#ifndef HQC_PRNG_DOMAIN
#define HQC_PRNG_DOMAIN  0
#define HQC_XOF_DOMAIN   1
#define HQC_G_FCT_DOMAIN 0
#define HQC_H_FCT_DOMAIN 1
#define HQC_I_FCT_DOMAIN 2
#define HQC_J_FCT_DOMAIN 3
#endif

#include "symmetric_dev.cuh"
#include "vector_dev.cuh"

#define memset_zero(ptr, len) memset((ptr), 0, (len))
#include "gf_tables_dev.cuh"
#include "rs_tables_dev.cuh"
#include "gf_dev.cuh"
#include "fft_dev.cuh"
#include "reed_solomon_dev.cuh"
#include "reed_muller_dev.cuh"
#include "code_dev.cuh"
#include "parsing_dev.cuh"

#endif
