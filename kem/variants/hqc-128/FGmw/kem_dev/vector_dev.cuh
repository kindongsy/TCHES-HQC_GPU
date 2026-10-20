#define vect_add hqc1_vect_add
#define vect_compare hqc1_vect_compare
#define vect_generate_random_support1 hqc1_vect_generate_random_support1
#define vect_generate_random_support2 hqc1_vect_generate_random_support2
#define vect_print hqc1_vect_print
#define vect_sample_fixed_weight1 hqc1_vect_sample_fixed_weight1
#define vect_sample_fixed_weight2 hqc1_vect_sample_fixed_weight2
#define vect_sample_fixed_weight2_buf hqc1_vect_sample_fixed_weight2_buf
#define vect_sample_fixed_weight2_buf_warp hqc1_vect_sample_fixed_weight2_buf_warp
#define vect_write_support_to_vector_warp hqc1_vect_write_support_to_vector_warp
#define vect_gen_support2_buf hqc1_vect_gen_support2_buf
#define vect_set_random hqc1_vect_set_random
#define vect_truncate hqc1_vect_truncate
#define vect_write_support_to_vector hqc1_vect_write_support_to_vector
__device__ void vect_write_support_to_vector(uint64_t *v, uint32_t *support, uint16_t weight);

__device__ static inline uint32_t compare_u32(const uint32_t v1, const uint32_t v2);

__device__ static inline uint32_t compare_u32(const uint32_t v1, const uint32_t v2) {
    return 1 ^ (((v1 - v2) | (v2 - v1)) >> 31);
}

/* * @brief Constant-time Barrett reduction modulo PARAM_N. */
__device__ static inline uint32_t barrett_reduce(uint32_t x) {
    uint64_t q = ((uint64_t)x * PARAM_N_MU) >> 32;
    uint32_t r = x - (uint32_t)(q * PARAM_N);

    uint32_t reduce_flag = (((r - PARAM_N) >> 31) ^ 1);
    uint32_t mask = -reduce_flag;
    r -= mask & PARAM_N;
    return r;
}

/* * @brief Generates a random support set with uniform and unbiased sampling. */
__device__ void vect_generate_random_support1(shake256_xof_ctx *ctx, uint32_t *support, uint16_t weight) {
    uint8_t rand_bytes[3] = {0};
    uint32_t candidate = 0;

    for (size_t i = 0; i < weight;) {
        xof_get_bytes(ctx, rand_bytes, 3);
        candidate = rand_bytes[0] | (rand_bytes[1] << 8) | (rand_bytes[2] << 16);

        if (candidate >= UTILS_REJECTION_THRESHOLD) {
            continue;
        }
        candidate = barrett_reduce(candidate);

        int is_position_available = 1;
        for (size_t j = 0; j < i; j++) {
            if (candidate == support[j]) {
                is_position_available = 0;
                break;
            }
        }

        if (is_position_available == 1) {
            support[i] = candidate;
            i++;
        }
    }
}

/* * @brief Generates a random support set of distinct indices. */
__device__ void vect_generate_random_support2(shake256_xof_ctx *ctx, uint32_t *support, uint16_t weight) {
    uint32_t rand_u32[PARAM_OMEGA_R] = {0};

    xof_get_bytes(ctx, (uint8_t *)&rand_u32, 4 * weight);

    for (size_t i = 0; i < weight; ++i) {
        uint64_t buff = rand_u32[i];
        support[i] = i + ((buff * (PARAM_N - i)) >> 32);
    }

    for (int32_t i = (weight - 1); i-- > 0;) {
        uint32_t found = 0;

        for (size_t j = i + 1; j < weight; ++j) {
            found |= compare_u32(support[j], support[i]);
        }

        uint32_t mask = -found;
        support[i] = (mask & i) ^ (~mask & support[i]);
    }
}

/* Buffer-based support2 (no XOF): same dedup as generate_random_support2 but rand_u32 supplied (e.g. */
__device__ void vect_gen_support2_buf(uint32_t *support, uint16_t weight, const uint32_t *rand_u32) {
    for (size_t i = 0; i < weight; ++i) {
        uint64_t buff = rand_u32[i];
        support[i] = i + ((buff * (PARAM_N - i)) >> 32);
    }
    for (int32_t i = (weight - 1); i-- > 0;) {
        uint32_t found = 0;
        for (size_t j = i + 1; j < weight; ++j) found |= compare_u32(support[j], support[i]);
        uint32_t mask = -found;
        support[i] = (mask & i) ^ (~mask & support[i]);
    }
}
__device__ void vect_sample_fixed_weight2_buf(uint64_t *v, uint16_t weight, const uint32_t *rand_u32) {
    uint32_t support[PARAM_OMEGA_R] = {0};
    vect_gen_support2_buf(support, weight, rand_u32);
    vect_write_support_to_vector(v, support, weight);
}

/* warp-parallel O(N*omega) CT-gather write ONLY (support already generated, in SMEM). */
__device__ inline void vect_write_support_to_vector_warp(uint64_t *v, const uint32_t *support,
        uint16_t weight, unsigned lane){
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32){
        uint64_t val=0;
        for(int j=0;j<weight;j++){ uint64_t mask=-(uint64_t)((support[j]>>6)==(uint32_t)i); val|=mask&(1ULL<<(support[j]&63)); }
        v[i]=val;
    }
    __syncwarp();
}

/* warp-parallel (32 lane) version of _buf (byte-identical, same Fisher-Yates+CT-gather). */
__device__ inline void vect_sample_fixed_weight2_buf_warp(uint64_t *v, uint16_t weight,
        const uint32_t *rand_u32, uint32_t *support, unsigned lane){
    for(int i=(int)lane;i<weight;i+=32) support[i]=i+(uint32_t)(((uint64_t)rand_u32[i]*(PARAM_N-i))>>32);
    __syncwarp();
    for(int i=weight-1; --i>=0;){
        uint32_t found=0;
        for(int j=i+1+(int)lane;j<weight;j+=32) found|=compare_u32(support[j],support[i]);
        for(int o=16;o;o>>=1) found|=__shfl_xor_sync(0xFFFFFFFFu,found,o);
        if(lane==0){ uint32_t m=-found; support[i]=(m&i)^(~m&support[i]); }
        __syncwarp();
    }
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32){
        uint64_t val=0;
        for(int j=0;j<weight;j++){ uint64_t mask=-(uint64_t)((support[j]>>6)==(uint32_t)i); val|=mask&(1ULL<<(support[j]&63)); }
        v[i]=val;
    }
    __syncwarp();
}

/* * @brief Sets bits in a vector based on a support set. */
__device__ void vect_write_support_to_vector(uint64_t *v, uint32_t *support, uint16_t weight) {
    uint32_t index_tab[PARAM_OMEGA_R] = {0};
    uint64_t bit_tab[PARAM_OMEGA_R] = {0};

    for (size_t i = 0; i < weight; i++) {
        index_tab[i] = support[i] >> 6;
        int32_t pos = support[i] & 0x3f;
        bit_tab[i] = ((uint64_t)1) << pos;
    }

    uint64_t val = 0;
    for (uint32_t i = 0; i < VEC_N_SIZE_64; i++) {
        val = 0;
        for (uint32_t j = 0; j < weight; j++) {
            uint32_t tmp = i - index_tab[j];
            int val1 = 1 ^ ((tmp | -tmp) >> 31);
            uint64_t mask = -val1;
            val |= (bit_tab[j] & mask);
        }
        v[i] |= val;
    }
}

/* * @brief Generate a random binary vector of fixed Hamming weight. */
__device__ void vect_sample_fixed_weight1(shake256_xof_ctx *ctx, uint64_t *v, uint16_t weight) {
    uint32_t support[PARAM_OMEGA_R] = {0};
    vect_generate_random_support1(ctx, support, weight);
    vect_write_support_to_vector(v, support, weight);
}

/* * @brief Generate a random binary vector of fixed Hamming weight. */
__device__ void vect_sample_fixed_weight2(shake256_xof_ctx *ctx, uint64_t *v, uint16_t weight) {
    uint32_t support[PARAM_OMEGA_R] = {0};
    vect_generate_random_support2(ctx, support, weight);
    vect_write_support_to_vector(v, support, weight);
}

/* * @brief Generates a random vector of dimension <b>PARAM_N</b>  This function generates a random binary vector of dimension <b>PARAM_N</b>. */
__device__ void vect_set_random(shake256_xof_ctx *ctx, uint64_t *v) {
    xof_get_bytes(ctx, (uint8_t *)v, VEC_N_SIZE_BYTES);
    v[VEC_N_SIZE_64 - 1] &= BITMASK(PARAM_N, 64);
}

__device__ void vect_add(uint64_t *o, const uint64_t *v1, const uint64_t *v2, uint32_t size) {
    for (uint32_t i = 0; i < size; ++i) {
        o[i] = v1[i] ^ v2[i];
    }
}

__device__ uint8_t vect_compare(const uint8_t *v1, const uint8_t *v2, uint32_t size) {
    uint16_t r = 0x0100;

    for (size_t i = 0; i < size; i++) {
        r |= v1[i] ^ v2[i];
    }

    return (r - 1) >> 8;
}

/* * Truncate the bit-array v in-place to PARAM_N1N2 bits, zeroing out all bits beyond that. */
__device__ void vect_truncate(uint64_t *v) {
    size_t orig_words = (PARAM_N + 63) / 64;
    size_t new_full_words = PARAM_N1N2 / 64;
    size_t remaining_bits = PARAM_N1N2 % 64;

    if (remaining_bits > 0) {
        uint64_t mask = (UINT64_C(1) << remaining_bits) - 1;
        v[new_full_words] &= mask;
        new_full_words++;
    }

    for (size_t i = new_full_words; i < orig_words; i++) {
        v[i] = 0;
    }
}

/* * @brief Prints a given number of bytes  @param[in] v Pointer to an array of bytes @param[in] size Integer that is number of bytes to be displayed / */
__device__ void vect_print(const uint64_t *v, const uint32_t size) {
    if (size == VEC_K_SIZE_BYTES) {
        uint8_t tmp[VEC_K_SIZE_BYTES] = {0};
        memcpy(tmp, v, VEC_K_SIZE_BYTES);
        for (uint32_t i = 0; i < VEC_K_SIZE_BYTES; ++i) {
            printf("%02x", tmp[i]);
        }
    } else if (size == VEC_N_SIZE_BYTES) {
        uint8_t tmp[VEC_N_SIZE_BYTES] = {0};
        memcpy(tmp, v, VEC_N_SIZE_BYTES);
        for (uint32_t i = 0; i < VEC_N_SIZE_BYTES; ++i) {
            printf("%02x", tmp[i]);
        }
    } else if (size == VEC_N1N2_SIZE_BYTES) {
        uint8_t tmp[VEC_N1N2_SIZE_BYTES] = {0};
        memcpy(tmp, v, VEC_N1N2_SIZE_BYTES);
        for (uint32_t i = 0; i < VEC_N1N2_SIZE_BYTES; ++i) {
            printf("%02x", tmp[i]);
        }
    } else if (size == VEC_N1_SIZE_BYTES) {
        uint8_t tmp[VEC_N1_SIZE_BYTES] = {0};
        memcpy(tmp, v, VEC_N1_SIZE_BYTES);
        for (uint32_t i = 0; i < VEC_N1_SIZE_BYTES; ++i) {
            printf("%02x", tmp[i]);
        }
    }
}
