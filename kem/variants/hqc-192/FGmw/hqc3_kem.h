#ifndef HQC3_FG_KEM_H
#define HQC3_FG_KEM_H
#include <stdint.h>
#define HQC3_PUBLIC_KEY_BYTES    4514
#define HQC3_SECRET_KEY_BYTES    4602
#define HQC3_CIPHERTEXT_BYTES    8978
#define HQC3_SHARED_SECRET_BYTES 32
#ifdef __cplusplus
extern "C" {
#endif
int hqc3_crypto_kem_keypair(uint8_t *pk, uint8_t *sk);
int hqc3_crypto_kem_enc(uint8_t *ct, uint8_t *ss, const uint8_t *pk);
int hqc3_crypto_kem_dec(uint8_t *ss, const uint8_t *ct, const uint8_t *sk);
#ifdef __cplusplus
}
#endif
#endif
