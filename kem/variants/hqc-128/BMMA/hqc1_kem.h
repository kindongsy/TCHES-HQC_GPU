#ifndef HQC1_CG_KEM_H
#define HQC1_CG_KEM_H

#include <stdint.h>

#define HQC1_PUBLIC_KEY_BYTES    2241
#define HQC1_SECRET_KEY_BYTES    2321
#define HQC1_CIPHERTEXT_BYTES    4433
#define HQC1_SHARED_SECRET_BYTES 32

#ifdef __cplusplus
extern "C" {
#endif

int  hqc1_crypto_kem_keypair(uint8_t *pk, uint8_t *sk);

int  hqc1_crypto_kem_enc(uint8_t *ct, uint8_t *ss, const uint8_t *pk);

int  hqc1_crypto_kem_dec(uint8_t *ss, const uint8_t *ct, const uint8_t *sk);

#ifdef __cplusplus
}
#endif

#endif
