#include <stdio.h>
#include <string.h>
#include "hqc5_kem.h"

int main(void) {
    uint8_t pk[HQC5_PUBLIC_KEY_BYTES], sk[HQC5_SECRET_KEY_BYTES];
    uint8_t ct[HQC5_CIPHERTEXT_BYTES], ss_enc[HQC5_SHARED_SECRET_BYTES], ss_dec[HQC5_SHARED_SECRET_BYTES];

    hqc5_crypto_kem_keypair(pk, sk);
    printf("[keygen] pk=%d B, sk=%d B\n", HQC5_PUBLIC_KEY_BYTES, HQC5_SECRET_KEY_BYTES);
    hqc5_crypto_kem_enc(ct, ss_enc, pk);
    printf("[encaps] ct=%d B, ss=%d B\n", HQC5_CIPHERTEXT_BYTES, HQC5_SHARED_SECRET_BYTES);
    hqc5_crypto_kem_dec(ss_dec, ct, sk);
    printf("[decaps] ss=%d B\n", HQC5_SHARED_SECRET_BYTES);

    int ok = memcmp(ss_enc, ss_dec, HQC5_SHARED_SECRET_BYTES) == 0;
    printf("shared secret match: %s\n", ok ? "YES" : "NO");
    return ok ? 0 : 1;
}
