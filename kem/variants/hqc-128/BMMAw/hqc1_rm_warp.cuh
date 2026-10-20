#ifndef HQC1_RM_WARP_CUH
#define HQC1_RM_WARP_CUH

/* em (concatenated code word, SMEM) <- tmp (RS code word bytes, SMEM). */
__device__ inline void hqc1_reed_muller_encode_warp(uint64_t *cdw, const uint64_t *msg, unsigned lane) {
    const uint8_t *message_array = (const uint8_t *)msg;
    rm_codeword_t *codeArray = (rm_codeword_t *)cdw;
    for (unsigned i = lane; i < VEC_N1_SIZE_BYTES; i += 32u) {
        unsigned pos = i * MULTIPLICITY;
        encode(&codeArray[pos], message_array[i]);
        for (unsigned copy = 1; copy < MULTIPLICITY; copy++)
            memcpy(&codeArray[pos + copy], &codeArray[pos], sizeof(rm_codeword_t));
    }
}

/* tmp (RS code word bytes, SMEM) <- em (received word, SMEM). */
__device__ inline void hqc1_reed_muller_decode_warp(uint64_t *msg, const uint64_t *cdw, unsigned lane) {
    uint8_t *message_array = (uint8_t *)msg;
    rm_codeword_t *codeArray = (rm_codeword_t *)cdw;
    for (unsigned i = lane; i < VEC_N1_SIZE_BYTES; i += 32u) {
        rm_expanded_cdw expanded;
        expand_and_sum(&expanded, &codeArray[i * MULTIPLICITY]);
        rm_expanded_cdw transform;
        hadamard(&expanded, &transform);
        transform[0] -= 64 * MULTIPLICITY;
        message_array[i] = find_peaks(&transform);
    }
}

/* code_encode = RS encode (lane 0) -> RM encode (warp). */
__device__ inline void hqc1_code_encode_warp(uint64_t *em, const uint64_t *m, uint64_t *scratch, unsigned lane) {
    if (lane == 0) hqc1_reed_solomon_encode(scratch, m);
    __syncwarp();
    hqc1_reed_muller_encode_warp(em, scratch, lane);
    __syncwarp();
}

/* RS decode with warp-parallel syndromes: lane i computes syndrome i (i < 2*PARAM_DELTA = 32, one per lane), each a length-(PARAM_N1-1) gf_mul accumulation. */
__device__ inline void hqc1_reed_solomon_decode_warp(uint64_t *msg, const uint64_t *cdw,
                                                     uint16_t *synd, unsigned lane) {
    const uint8_t *cb = (const uint8_t *)cdw;
    for (unsigned i = lane; i < 2u * PARAM_DELTA; i += 32u) {
        uint16_t s = 0;
        for (unsigned j = 1; j < PARAM_N1; ++j)
            s ^= gf_mul(cb[j], alpha_ij_pow[i][j - 1]);
        s ^= cb[0];
        synd[i] = s;
    }
    __syncwarp();
    if (lane == 0) {
        uint16_t sigma[1 << PARAM_FFT] = {0};
        uint8_t  error[1 << PARAM_M]   = {0};
        uint16_t z[PARAM_N1]           = {0};
        uint16_t error_values[PARAM_N1]= {0};
        uint8_t  cdw_b[PARAM_N1];
        for (unsigned k = 0; k < PARAM_N1; ++k) cdw_b[k] = cb[k];
        uint16_t deg = compute_elp(sigma, synd);
        compute_roots(error, sigma);
        compute_z_poly(z, sigma, deg, synd);
        compute_error_values(error_values, z, error);
        correct_errors(cdw_b, error_values);
        memcpy(msg, cdw_b + (PARAM_G - 1), PARAM_K);
    }
}

/* code_decode = RM decode (warp) -> RS decode (warp syndromes + lane0 tail). */
__device__ inline void hqc1_code_decode_warp(uint64_t *m, const uint64_t *em, uint64_t *scratch, unsigned lane) {
    hqc1_reed_muller_decode_warp(scratch, em, lane);
    __syncwarp();
    hqc1_reed_solomon_decode_warp(m, scratch, (uint16_t *)(scratch + 16), lane);
    __syncwarp();
}

#endif
