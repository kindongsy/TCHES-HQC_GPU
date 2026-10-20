#ifndef HQC5_CG_KEM_H
#define HQC5_CG_KEM_H
#include <stdint.h>
#define HQC5_PUBLIC_KEY_BYTES    7237
#define HQC5_SECRET_KEY_BYTES    7333
#define HQC5_CIPHERTEXT_BYTES    14421
#define HQC5_SHARED_SECRET_BYTES 32
#ifdef __cplusplus
extern "C" {
#endif
int hqc5_crypto_kem_keypair(uint8_t *pk, uint8_t *sk);
int hqc5_crypto_kem_enc(uint8_t *ct, uint8_t *ss, const uint8_t *pk);
int hqc5_crypto_kem_dec(uint8_t *ss, const uint8_t *ct, const uint8_t *sk);
#ifdef __cplusplus
}
#endif
#endif
