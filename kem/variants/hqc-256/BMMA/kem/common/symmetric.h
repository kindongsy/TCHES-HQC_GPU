
#ifndef HQC_SYMMETRIC_H
#define HQC_SYMMETRIC_H

#include <stdint.h>
#include "data_structures.h"
#include "fips202.h"
#include "parameters.h"

typedef sha3_512incctx sha3_512_ctx;

typedef sha3_256incctx sha3_256_ctx;

typedef shake256incctx shake256_xof_ctx;

#define HQC_PRNG_DOMAIN 0

#define HQC_XOF_DOMAIN 1

#define HQC_G_FCT_DOMAIN 0

#define HQC_H_FCT_DOMAIN 1

#define HQC_I_FCT_DOMAIN 2

#define HQC_J_FCT_DOMAIN 3

void prng_init(uint8_t *entropy_input, uint8_t *personalization_string, uint32_t enlen, uint32_t perlen);
void prng_get_bytes(uint8_t *output, uint32_t outlen);

void xof_init(shake256_xof_ctx *xof_ctx, const uint8_t *seed, uint32_t seed_size);
void xof_get_bytes(shake256_xof_ctx *xof_ctx, uint8_t *output, uint32_t output_size);

void hash_g(uint8_t *output, const uint8_t h_ek[SEED_BYTES], const uint8_t m[VEC_K_SIZE_BYTES],
            const uint8_t salt[SALT_BYTES]);
void hash_h(uint8_t *output, const uint8_t pk[PUBLIC_KEY_BYTES]);
void hash_i(uint8_t *output, const uint8_t *seed);
void hash_j(uint8_t *output, const uint8_t h_ek[SEED_BYTES], const uint8_t sigma[VEC_K_SIZE_BYTES],
            const ciphertext_kem_t *c_kem);

#endif
