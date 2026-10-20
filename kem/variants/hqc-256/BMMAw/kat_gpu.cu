#include <stdio.h>
#include <stdint.h>
#include <string.h>

extern "C" {
  void prng_init(uint8_t *entropy, uint8_t *perso, uint32_t enlen, uint32_t perlen);
  void prng_get_bytes(uint8_t *out, uint32_t outlen);
}
extern "C" void hqc5_keygen_batch(uint8_t*, uint8_t*, const uint8_t*, int);
extern "C" void hqc5_encaps_batch(uint8_t*, uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int);
extern "C" void hqc5_decaps_batch(uint8_t*, const uint8_t*, const uint8_t*, int);

#define PK 7237
#define SK 7333
#define CT 14421
#define SS 32
#define SEEDKEM 32
#define MB 32
#define SALTB 16
#define NV 100

static void fprintBstr(FILE *fp, const char *S, const uint8_t *A, unsigned long L) {
    fprintf(fp, "%s", S);
    for (unsigned long i = 0; i < L; i++) fprintf(fp, "%02X", A[i]);
    if (L == 0) fprintf(fp, "00");
    fprintf(fp, "\n");
}

static uint8_t seedkemA[NV*SEEDKEM], mA[NV*MB], saltA[NV*SALTB];
static uint8_t pkA[NV*PK], skA[NV*SK], ctA[NV*CT], ssA[NV*SS], ss1A[NV*SS];
static uint8_t pkB[NV*PK], skB[NV*SK], ctB[NV*CT], ssB[NV*SS], ss1B[NV*SS];

int main(void) {
    uint8_t entropy[48];
    for (int i = 0; i < 48; i++) entropy[i] = (uint8_t)i;
    prng_init(entropy, NULL, 48, 0);
    uint8_t seeds[NV][48];
    for (int i = 0; i < NV; i++) prng_get_bytes(seeds[i], 48);

    FILE *fp = fopen("PQCkemKAT_7333.rsp", "w");
    fprintf(fp, "# HQC-5\n\n");
    int ss_ok = 1;
    for (int c = 0; c < NV; c++) {
        prng_init(seeds[c], NULL, 48, 0);
        prng_get_bytes(seedkemA + c*SEEDKEM, SEEDKEM);
        hqc5_keygen_batch(pkA + c*PK, skA + c*SK, seedkemA + c*SEEDKEM, 1);
        prng_get_bytes(mA + c*MB, MB);
        prng_get_bytes(saltA + c*SALTB, SALTB);
        hqc5_encaps_batch(ctA + c*CT, ssA + c*SS, pkA + c*PK, mA + c*MB, saltA + c*SALTB, 1);
        hqc5_decaps_batch(ss1A + c*SS, ctA + c*CT, skA + c*SK, 1);
        if (memcmp(ssA + c*SS, ss1A + c*SS, SS)) ss_ok = 0;
        fprintf(fp, "count = %d\n", c);
        fprintBstr(fp, "seed = ", seeds[c], 48);
        fprintBstr(fp, "pk = ", pkA + c*PK, PK);
        fprintBstr(fp, "sk = ", skA + c*SK, SK);
        fprintBstr(fp, "ct = ", ctA + c*CT, CT);
        fprintBstr(fp, "ss = ", ssA + c*SS, SS);
        fprintf(fp, "\n");
    }
    fclose(fp);
    fprintf(stderr, "ss==ss1 for all counts: %s\n", ss_ok ? "YES" : "NO");

    hqc5_keygen_batch(pkB, skB, seedkemA, NV);
    hqc5_encaps_batch(ctB, ssB, pkA, mA, saltA, NV);
    hqc5_decaps_batch(ss1B, ctA, skA, NV);
    int b_kg = !memcmp(pkB, pkA, (size_t)NV*PK) && !memcmp(skB, skA, (size_t)NV*SK);
    int b_en = !memcmp(ctB, ctA, (size_t)NV*CT) && !memcmp(ssB, ssA, (size_t)NV*SS);
    int b_dc = !memcmp(ss1B, ssA, (size_t)NV*SS);
    fprintf(stderr, "BATCH(N=%d) cross-check vs per-vector KAT: keygen %s, encaps %s, decaps %s\n",
            NV, b_kg ? "OK" : "MISMATCH", b_en ? "OK" : "MISMATCH", b_dc ? "OK" : "MISMATCH");
    int all = ss_ok && b_kg && b_en && b_dc;
    return all ? 0 : 1;
}
