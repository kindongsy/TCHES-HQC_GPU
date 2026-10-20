#include <stdio.h>
#include <stdint.h>
#include <string.h>

extern "C" void hqc1_keygen_batch(uint8_t*, uint8_t*, const uint8_t*, int);
extern "C" void hqc1_encaps_batch(uint8_t*, uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int);
extern "C" void hqc1_decaps_batch(uint8_t*, const uint8_t*, const uint8_t*, int);

#define PK 2241
#define SK 2321
#define CT 4433
#define SS 32
#define SEEDKEM 32
#define MB 16
#define SALTB 16

int main(int argc, char** argv) {
    int B = (argc > 1) ? atoi(argv[1]) : 64;
    uint8_t *seeds = (uint8_t*)malloc((size_t)B*SEEDKEM);
    uint8_t *m     = (uint8_t*)malloc((size_t)B*MB);
    uint8_t *salt  = (uint8_t*)malloc((size_t)B*SALTB);
    uint8_t *pk = (uint8_t*)malloc((size_t)B*PK), *sk = (uint8_t*)malloc((size_t)B*SK);
    uint8_t *ct = (uint8_t*)malloc((size_t)B*CT);
    uint8_t *ss = (uint8_t*)malloc((size_t)B*SS), *ss1 = (uint8_t*)malloc((size_t)B*SS);
    for (int p = 0; p < B; p++) {
        for (int i = 0; i < SEEDKEM; i++) seeds[p*SEEDKEM+i] = (uint8_t)(p*7 + i*13 + 1);
        for (int i = 0; i < MB; i++)      m[p*MB+i]          = (uint8_t)(p*3 + i*5 + 2);
        for (int i = 0; i < SALTB; i++)   salt[p*SALTB+i]    = (uint8_t)(p*11 + i*2 + 3);
    }
    hqc1_keygen_batch(pk, sk, seeds, B);
    hqc1_encaps_batch(ct, ss, pk, m, salt, B);
    hqc1_decaps_batch(ss1, ct, sk, B);

    int bad = 0, first = -1;
    for (int p = 0; p < B; p++)
        if (memcmp(ss + p*SS, ss1 + p*SS, SS)) { bad++; if (first < 0) first = p; }
    printf("B=%d  ss==ss1 mismatches: %d", B, bad);
    if (bad) printf("  (first at instance %d)", first);
    printf("\n%s\n", bad ? "BATCH FAIL" : "BATCH PASS: all instances consistent");
    return bad ? 1 : 0;
}
