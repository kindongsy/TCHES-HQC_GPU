
#include "../hqc5_kem.h"
#include "api.h"
#include "symmetric.h"

void hqc5_kem_seed(const uint8_t *entropy, size_t len) {
    prng_init((uint8_t *)entropy, NULL, (uint32_t)len, 0);
}

int hqc5_crypto_kem_keypair(uint8_t *pk, uint8_t *sk) {
    return crypto_kem_keypair(pk, sk);
}

int hqc5_crypto_kem_enc(uint8_t *ct, uint8_t *ss, const uint8_t *pk) {
    return crypto_kem_enc(ct, ss, pk);
}

int hqc5_crypto_kem_dec(uint8_t *ss, const uint8_t *ct, const uint8_t *sk) {
    return crypto_kem_dec(ss, ct, sk);
}
