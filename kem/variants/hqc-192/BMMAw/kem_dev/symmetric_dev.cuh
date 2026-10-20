#define hash_g hqc3_hash_g
#define hash_h hqc3_hash_h
#define hash_i hqc3_hash_i
#define hash_j hqc3_hash_j
#define prng_get_bytes hqc3_prng_get_bytes
#define prng_init hqc3_prng_init
#define xof_get_bytes hqc3_xof_get_bytes
#define xof_init hqc3_xof_init

__device__ shake256incctx shake256_prng_ctx;

__device__ void prng_init(uint8_t *entropy_input, uint8_t *personalization_string, uint32_t enlen, uint32_t perlen) {
    uint8_t domain = HQC_PRNG_DOMAIN;
    shake256_inc_init(&shake256_prng_ctx);
    shake256_inc_absorb(&shake256_prng_ctx, entropy_input, enlen);
    shake256_inc_absorb(&shake256_prng_ctx, personalization_string, perlen);
    shake256_inc_absorb(&shake256_prng_ctx, &domain, 1);
    shake256_inc_finalize(&shake256_prng_ctx);
}

__device__ void prng_get_bytes(uint8_t *output, uint32_t outlen) {
    shake256_inc_squeeze(output, outlen, &shake256_prng_ctx);
}

/* * @brief Initializes a SHAKE256 XOF context with a given seed. */
__device__ void xof_init(shake256_xof_ctx *xof_ctx, const uint8_t *seed, uint32_t seed_size) {
    uint8_t xof_domain = HQC_XOF_DOMAIN;
    shake256_inc_init(xof_ctx);
    shake256_inc_absorb(xof_ctx, seed, seed_size);
    shake256_inc_absorb(xof_ctx, &xof_domain, 1);
    shake256_inc_finalize(xof_ctx);
}

/* * @brief Extracts pseudorandom bytes from a SHAKE256 XOF context. */
__device__ void xof_get_bytes(shake256_xof_ctx *xof_ctx, uint8_t *output, uint32_t output_size) {
    shake256_inc_squeeze(output, output_size, xof_ctx);
}

/* * @brief Computes the hash function I (SHA3-512) with domain separation. */
__device__ void hash_i(uint8_t *output, const uint8_t *seed) {
    sha3_512_ctx i_hash_ctx = {0};
    uint8_t i_domain = HQC_I_FCT_DOMAIN;
    sha3_512_inc_init(&i_hash_ctx);
    sha3_512_inc_absorb(&i_hash_ctx, seed, SEED_BYTES);
    sha3_512_inc_absorb(&i_hash_ctx, &i_domain, 1);
    sha3_512_inc_finalize(output, &i_hash_ctx);
}

/* * @brief Compute the hash function H (SHA3-256) with domain separation. */
__device__ void hash_h(uint8_t *output, const uint8_t ek_kem[PUBLIC_KEY_BYTES]) {
    sha3_256_ctx h_hash_ctx = {0};
    uint8_t h_domain = HQC_H_FCT_DOMAIN;
    sha3_256_inc_init(&h_hash_ctx);
    sha3_256_inc_absorb(&h_hash_ctx, ek_kem, PUBLIC_KEY_BYTES);
    sha3_256_inc_absorb(&h_hash_ctx, &h_domain, 1);
    sha3_256_inc_finalize(output, &h_hash_ctx);
}

/* * @brief Compute the hash function G (SHA3-512) with domain separation. */
__device__ void hash_g(uint8_t *output, const uint8_t hash_ek_kem[SEED_BYTES], const uint8_t m[PARAM_SECURITY_BYTES],
            const uint8_t salt[SALT_BYTES]) {
    sha3_512_ctx g_hash_ctx = {0};
    uint8_t i_domain = HQC_G_FCT_DOMAIN;
    sha3_512_inc_init(&g_hash_ctx);
    sha3_512_inc_absorb(&g_hash_ctx, hash_ek_kem, SEED_BYTES);
    sha3_512_inc_absorb(&g_hash_ctx, m, PARAM_SECURITY_BYTES);
    sha3_512_inc_absorb(&g_hash_ctx, salt, SALT_BYTES);
    sha3_512_inc_absorb(&g_hash_ctx, &i_domain, 1);
    sha3_512_inc_finalize(output, &g_hash_ctx);
}

/* * @brief Compute the hash function J (SHA3-256) with domain separation. */
__device__ void hash_j(uint8_t *output, const uint8_t hash_ek_kem[SEED_BYTES], const uint8_t sigma[PARAM_SECURITY_BYTES],
            const ciphertext_kem_t *c_kem) {
    sha3_256_ctx k_hash_ctx = {0};
    uint8_t k_domain = HQC_J_FCT_DOMAIN;
    sha3_256_inc_init(&k_hash_ctx);
    sha3_256_inc_absorb(&k_hash_ctx, hash_ek_kem, SEED_BYTES);
    sha3_256_inc_absorb(&k_hash_ctx, sigma, PARAM_SECURITY_BYTES);
    sha3_256_inc_absorb(&k_hash_ctx, (uint8_t *)c_kem->c_pke.u, VEC_N_SIZE_BYTES);
    sha3_256_inc_absorb(&k_hash_ctx, (uint8_t *)c_kem->c_pke.v, VEC_N1N2_SIZE_BYTES);
    sha3_256_inc_absorb(&k_hash_ctx, c_kem->salt, SALT_BYTES);
    sha3_256_inc_absorb(&k_hash_ctx, &k_domain, 1);
    sha3_256_inc_finalize(output, &k_hash_ctx);
}
