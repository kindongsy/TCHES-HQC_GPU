#define hqc_c_kem_from_string hqc1_hqc_c_kem_from_string
#define hqc_c_kem_to_string hqc1_hqc_c_kem_to_string
#define hqc_dk_pke_from_string hqc1_hqc_dk_pke_from_string
#define hqc_ek_pke_from_string hqc1_hqc_ek_pke_from_string

/* * @brief Deserializes a decryption key into its internal vectorized form. */
__device__ void hqc_dk_pke_from_string(uint64_t *y, const uint8_t *dk_pke) {
    shake256_xof_ctx dk_xof_ctx = {0};
    xof_init(&dk_xof_ctx, dk_pke, SEED_BYTES);
    vect_sample_fixed_weight1(&dk_xof_ctx, y, PARAM_OMEGA);

    memset_zero(&dk_xof_ctx, sizeof dk_xof_ctx);
}

/* * @brief Deserializes an encryption key into its internal representation. */
__device__ void hqc_ek_pke_from_string(uint64_t *h, uint64_t *s, const uint8_t *ek_pke) {
    shake256_xof_ctx ek_xof_ctx = {0};

    xof_init(&ek_xof_ctx, ek_pke, SEED_BYTES);
    vect_set_random(&ek_xof_ctx, h);

    memcpy(s, ek_pke + SEED_BYTES, VEC_N_SIZE_BYTES);
}

/* * @brief Serializes a KEM ciphertext structure into a byte array. */
__device__ void hqc_c_kem_to_string(uint8_t *ct, const ciphertext_kem_t *c_kem) {
    memcpy(ct, c_kem->c_pke.u, VEC_N_SIZE_BYTES);
    memcpy(ct + VEC_N_SIZE_BYTES, c_kem->c_pke.v, VEC_N1N2_SIZE_BYTES);
    memcpy(ct + VEC_N_SIZE_BYTES + VEC_N1N2_SIZE_BYTES, c_kem->salt, SALT_BYTES);
}

/* * @brief Deserializes a KEM ciphertext byte array into its structured components. */
__device__ void hqc_c_kem_from_string(ciphertext_pke_t *c_pke, uint8_t *salt, const uint8_t *ct) {
    memcpy(c_pke->u, ct, VEC_N_SIZE_BYTES);
    memcpy(c_pke->v, ct + VEC_N_SIZE_BYTES, VEC_N1N2_SIZE_BYTES);
    memcpy(salt, ct + VEC_N_SIZE_BYTES + VEC_N1N2_SIZE_BYTES, SALT_BYTES);
}
