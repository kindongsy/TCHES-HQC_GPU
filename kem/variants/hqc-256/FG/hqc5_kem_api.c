#define _DEFAULT_SOURCE
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "hqc5_kem.h"

extern void hqc5_keygen_batch(uint8_t *pk, uint8_t *sk, const uint8_t *seeds, int B);
extern void hqc5_encaps_batch(uint8_t *c_kem, uint8_t *K, const uint8_t *ek,
                              const uint8_t *m, const uint8_t *salt, int B);
extern void hqc5_decaps_batch(uint8_t *K, const uint8_t *c_kem, const uint8_t *dk, int B);

static void getrand(uint8_t *p, unsigned long n) { (void)syscall(SYS_getrandom, p, n, 0); }

int hqc5_crypto_kem_keypair(uint8_t *pk, uint8_t *sk) {
    uint8_t seed[32]; getrand(seed, 32);
    hqc5_keygen_batch(pk, sk, seed, 1);
    return 0;
}
int hqc5_crypto_kem_enc(uint8_t *ct, uint8_t *ss, const uint8_t *pk) {
    uint8_t m[16], salt[16]; getrand(m, 16); getrand(salt, 16);
    hqc5_encaps_batch(ct, ss, pk, m, salt, 1);
    return 0;
}
int hqc5_crypto_kem_dec(uint8_t *ss, const uint8_t *ct, const uint8_t *sk) {
    hqc5_decaps_batch(ss, ct, sk, 1);
    return 0;
}
