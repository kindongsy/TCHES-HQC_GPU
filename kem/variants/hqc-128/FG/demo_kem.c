#include <stdio.h>
#include <string.h>
#include "hqc1_kem.h"

int main(void) {
    uint8_t pk[HQC1_PUBLIC_KEY_BYTES], sk[HQC1_SECRET_KEY_BYTES];
    uint8_t ct[HQC1_CIPHERTEXT_BYTES], ss_enc[HQC1_SHARED_SECRET_BYTES], ss_dec[HQC1_SHARED_SECRET_BYTES];

    hqc1_crypto_kem_keypair(pk, sk);
    printf("[keygen] pk=%d B, sk=%d B\n", HQC1_PUBLIC_KEY_BYTES, HQC1_SECRET_KEY_BYTES);
    hqc1_crypto_kem_enc(ct, ss_enc, pk);
    printf("[encaps] ct=%d B, ss=%d B\n", HQC1_CIPHERTEXT_BYTES, HQC1_SHARED_SECRET_BYTES);
    hqc1_crypto_kem_dec(ss_dec, ct, sk);
    printf("[decaps] ss=%d B\n", HQC1_SHARED_SECRET_BYTES);

    int ok = memcmp(ss_enc, ss_dec, HQC1_SHARED_SECRET_BYTES) == 0;
    printf("shared secret match: %s\n", ok ? "YES" : "NO");
    return ok ? 0 : 1;
}
