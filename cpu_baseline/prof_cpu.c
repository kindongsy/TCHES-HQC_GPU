#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <x86intrin.h>

#include "parameters.h"
#include "data_structures.h"
#include "symmetric.h"
#include "vector.h"
#include "code.h"
#include "parsing.h"
#include "gf2x.h"
#ifdef VEC_N_256_SIZE_64
#define PN64 VEC_N_256_SIZE_64
#else
#define PN64 VEC_N_SIZE_64
#endif

static inline uint64_t rdtsc(void){ unsigned aux; return __rdtscp(&aux); }

enum { P_MUL, P_ENC, P_DEC, P_HASH, P_SAMPLE, P_SETRND, P_OTHER, NPROF };
static const char *PN[NPROF] = {
    "vect_mul (polymul)","code_encode (RS+RM)","code_decode (RS+RM)",
    "hash i/h/g/j (SHA3)","sample_fixed_weight (SHAKE)","vect_set_random (XOF)","OTHER (parse/add/trunc/cmp)"
};
static uint64_t ACC[NPROF];
static long g_iters;

#define T(idx, stmt) do{ uint64_t _a=rdtsc(); stmt; uint64_t _b=rdtsc(); ACC[idx]+= _b-_a; }while(0)

/* ---------- keygen (kem.c crypto_kem_keypair + hqc.c hqc_pke_keygen) ---------- */
static void prof_keygen(uint8_t *ek_kem, uint8_t *dk_kem) {
    uint8_t seed_kem[SEED_BYTES], sigma[PARAM_SECURITY_BYTES], seed_pke[SEED_BYTES];
    uint8_t ek_pke[PUBLIC_KEY_BYTES], dk_pke[SEED_BYTES];
    shake256_xof_ctx ctx_kem;
    T(P_OTHER, prng_get_bytes(seed_kem, SEED_BYTES));
    T(P_OTHER, xof_init(&ctx_kem, seed_kem, SEED_BYTES));
    T(P_OTHER, xof_get_bytes(&ctx_kem, seed_pke, SEED_BYTES));
    T(P_OTHER, xof_get_bytes(&ctx_kem, sigma, PARAM_SECURITY_BYTES));
    uint8_t keypair_seed[2*SEED_BYTES]={0}; uint8_t *seed_dk=keypair_seed,*seed_ek=keypair_seed+SEED_BYTES;
    shake256_xof_ctx dk_xof={0}, ek_xof={0};
    uint64_t x[PN64] __attribute__((aligned(32)))={0},y[PN64] __attribute__((aligned(32)))={0},h[PN64] __attribute__((aligned(32)))={0},s[PN64] __attribute__((aligned(32)))={0};
    T(P_HASH,   hash_i(keypair_seed, seed_pke));
    T(P_OTHER,  xof_init(&dk_xof, seed_dk, SEED_BYTES));
    T(P_SAMPLE, vect_sample_fixed_weight1(&dk_xof, y, PARAM_OMEGA));
    T(P_SAMPLE, vect_sample_fixed_weight1(&dk_xof, x, PARAM_OMEGA));
    T(P_OTHER,  xof_init(&ek_xof, seed_ek, SEED_BYTES));
    T(P_SETRND, vect_set_random(&ek_xof, h));
    T(P_MUL,    vect_mul(s, y, h));
    T(P_OTHER,  vect_add(s, x, s, VEC_N_SIZE_64));
    T(P_OTHER, { memcpy(ek_pke, seed_ek, SEED_BYTES); memcpy(ek_pke+SEED_BYTES, s, VEC_N_SIZE_BYTES); memcpy(dk_pke, seed_dk, SEED_BYTES); });
    T(P_OTHER, { memcpy(ek_kem, ek_pke, PUBLIC_KEY_BYTES); memcpy(dk_kem, ek_kem, PUBLIC_KEY_BYTES);
                 memcpy(dk_kem+PUBLIC_KEY_BYTES, dk_pke, SEED_BYTES);
                 memcpy(dk_kem+PUBLIC_KEY_BYTES+SEED_BYTES, sigma, PARAM_SECURITY_BYTES);
                 memcpy(dk_kem+PUBLIC_KEY_BYTES+SEED_BYTES+PARAM_SECURITY_BYTES, seed_kem, SEED_BYTES); });
}

/* ---------- hqc_pke_encrypt body (shared by encaps + decaps re-encrypt) ---------- */
static void prof_pke_encrypt(ciphertext_pke_t *c_pke, const uint8_t *ek_pke, const uint64_t *m, const uint8_t *theta) {
    shake256_xof_ctx tx={0};
    uint64_t h[PN64] __attribute__((aligned(32)))={0},s[PN64] __attribute__((aligned(32)))={0},r1[PN64] __attribute__((aligned(32)))={0},r2[PN64] __attribute__((aligned(32)))={0},e[PN64] __attribute__((aligned(32)))={0},tmp[PN64] __attribute__((aligned(32)))={0};
    T(P_OTHER,  xof_init(&tx, theta, SEED_BYTES));
    T(P_OTHER,  hqc_ek_pke_from_string(h, s, ek_pke));
    T(P_SAMPLE, vect_sample_fixed_weight2(&tx, r2, PARAM_OMEGA_R));
    T(P_SAMPLE, vect_sample_fixed_weight2(&tx, e,  PARAM_OMEGA_E));
    T(P_SAMPLE, vect_sample_fixed_weight2(&tx, r1, PARAM_OMEGA_R));
    T(P_MUL,    vect_mul(c_pke->u, r2, h));
    T(P_OTHER,  vect_add(c_pke->u, r1, c_pke->u, VEC_N_SIZE_64));
    T(P_ENC,    code_encode(c_pke->v, m));
    T(P_MUL,    vect_mul(tmp, r2, s));
    T(P_OTHER,  vect_add(tmp, e, tmp, VEC_N_SIZE_64));
    T(P_OTHER,  vect_truncate(tmp));
    T(P_OTHER,  vect_add(c_pke->v, c_pke->v, tmp, VEC_N1N2_SIZE_64));
}

/* ---------- encaps (kem.c crypto_kem_enc) ---------- */
static void prof_encaps(uint8_t *c_kem, uint8_t *K, const uint8_t *ek_kem) {
    uint8_t m[PARAM_SECURITY_BYTES], K_theta[SHARED_SECRET_BYTES+SEED_BYTES], theta[SEED_BYTES], hek[SEED_BYTES];
    ciphertext_kem_t ct={0};
    T(P_OTHER, prng_get_bytes(m, PARAM_SECURITY_BYTES));
    T(P_OTHER, prng_get_bytes(ct.salt, SALT_BYTES));
    T(P_HASH,  hash_h(hek, ek_kem));
    T(P_HASH,  hash_g(K_theta, hek, m, ct.salt));
    T(P_OTHER, memcpy(theta, K_theta+SEED_BYTES, SEED_BYTES));
    prof_pke_encrypt(&ct.c_pke, ek_kem, (uint64_t*)m, theta);
    T(P_OTHER, hqc_c_kem_to_string(c_kem, &ct));
    T(P_OTHER, memcpy(K, K_theta, SHARED_SECRET_BYTES));
}

/* ---------- decaps (kem.c crypto_kem_dec + hqc.c hqc_pke_decrypt) ---------- */
static void prof_decaps(uint8_t *Kp, const uint8_t *c_kem, const uint8_t *dk_kem) {
    uint8_t ek_pke[PUBLIC_KEY_BYTES],dk_pke[SEED_BYTES],sigma[PARAM_SECURITY_BYTES],m_prime[PARAM_SECURITY_BYTES];
    uint8_t hek[SEED_BYTES],K_theta[SHARED_SECRET_BYTES+SEED_BYTES],K_bar[SHARED_SECRET_BYTES],theta_p[SEED_BYTES];
    ciphertext_kem_t ct={0}, ctp={0}; uint8_t result;
    T(P_OTHER, { memcpy(ek_pke,dk_kem,PUBLIC_KEY_BYTES); memcpy(dk_pke,dk_kem+PUBLIC_KEY_BYTES,SEED_BYTES);
                 memcpy(sigma,dk_kem+PUBLIC_KEY_BYTES+SEED_BYTES,PARAM_SECURITY_BYTES); });
    T(P_OTHER, hqc_c_kem_from_string(&ct.c_pke, ct.salt, c_kem));
    { uint64_t y[PN64] __attribute__((aligned(32)))={0},t1[PN64] __attribute__((aligned(32)))={0},t2[PN64] __attribute__((aligned(32)))={0};
      T(P_OTHER, hqc_dk_pke_from_string(y, dk_pke));
      T(P_MUL,   vect_mul(t1, y, ct.c_pke.u));
      T(P_OTHER, vect_truncate(t1));
      T(P_OTHER, vect_add(t2, ct.c_pke.v, t1, VEC_N1N2_SIZE_64));
      T(P_DEC,   code_decode((uint64_t*)m_prime, t2)); }
    result = 0;
    T(P_HASH, hash_h(hek, ek_pke));
    T(P_HASH, hash_g(K_theta, hek, m_prime, ct.salt));
    T(P_OTHER,{ memcpy(Kp, K_theta, SHARED_SECRET_BYTES); memcpy(theta_p, K_theta+SHARED_SECRET_BYTES, SEED_BYTES); });
    prof_pke_encrypt(&ctp.c_pke, ek_pke, (uint64_t*)m_prime, theta_p);
    T(P_OTHER, memcpy(ctp.salt, ct.salt, SALT_BYTES));
    T(P_HASH,  hash_j(K_bar, hek, sigma, &ct));
    T(P_OTHER,{ result |= vect_compare((uint8_t*)ct.c_pke.u,(uint8_t*)ctp.c_pke.u,VEC_N_SIZE_BYTES);
                result |= vect_compare((uint8_t*)ct.c_pke.v,(uint8_t*)ctp.c_pke.v,VEC_N1N2_SIZE_BYTES);
                result |= vect_compare(ct.salt, ctp.salt, SALT_BYTES); result-=1;
                for(size_t i=0;i<SHARED_SECRET_BYTES;i++) Kp[i]=(Kp[i]&result)^(K_bar[i]&~result); });
}

static void report(const char*op){
    uint64_t tot=0; for(int i=0;i<NPROF;i++) tot+=ACC[i];
    printf("\n=== CPU %s per-function (RDTSCP cycles) ===\n", op);
    printf("%-32s %16s %8s\n","function","avg cyc/op","%");
    for(int i=0;i<NPROF;i++) printf("%-32s %16.0f %7.1f%%\n",PN[i],(double)ACC[i]/g_iters,100.0*ACC[i]/tot);
    printf("%-32s %16.0f\n","TOTAL",(double)tot/g_iters);
}

int main(int argc,char**argv){
    long N=(argc>1)?atol(argv[1]):2000;
    g_iters=N;
    uint8_t ent[48]; for(int i=0;i<48;i++) ent[i]=(uint8_t)(i*7+1);
    prng_init(ent, NULL, 48, 0);
    static uint8_t ek[PUBLIC_KEY_BYTES], dk[SECRET_KEY_BYTES], ck[CIPHERTEXT_BYTES], K[SHARED_SECRET_BYTES], Kp[SHARED_SECRET_BYTES];
    prof_keygen(ek, dk); prof_encaps(ck, K, ek);
    memset(ACC,0,sizeof(ACC)); for(long i=0;i<N;i++) prof_keygen(ek, dk); report("KEYGEN");
    memset(ACC,0,sizeof(ACC)); for(long i=0;i<N;i++) prof_encaps(ck, K, ek); report("ENCAPS");
    memset(ACC,0,sizeof(ACC)); for(long i=0;i<N;i++) prof_decaps(Kp, ck, dk); report("DECAPS");
    return 0;
}
