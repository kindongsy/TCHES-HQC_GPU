#ifndef HQC3_RM_BLOCK_CUH
#define HQC3_RM_BLOCK_CUH

__device__ inline void hqc3_reed_muller_encode_block(uint64_t *cdw, const uint64_t *msg) {
    const uint8_t *message_array = (const uint8_t *)msg;
    rm_codeword_t *codeArray = (rm_codeword_t *)cdw;
    for (unsigned i = threadIdx.x; i < VEC_N1_SIZE_BYTES; i += blockDim.x) {
        unsigned pos = i * MULTIPLICITY;
        encode(&codeArray[pos], message_array[i]);
        for (unsigned copy = 1; copy < MULTIPLICITY; copy++)
            memcpy(&codeArray[pos + copy], &codeArray[pos], sizeof(rm_codeword_t));
    }
}

__device__ inline void hqc3_reed_muller_decode_block(uint64_t *msg, const uint64_t *cdw) {
    uint8_t *message_array = (uint8_t *)msg;
    rm_codeword_t *codeArray = (rm_codeword_t *)cdw;
    for (unsigned i = threadIdx.x; i < VEC_N1_SIZE_BYTES; i += blockDim.x) {
        rm_expanded_cdw expanded;
        expand_and_sum(&expanded, &codeArray[i * MULTIPLICITY]);
        rm_expanded_cdw transform;
        hadamard(&expanded, &transform);
        transform[0] -= 64 * MULTIPLICITY;
        message_array[i] = find_peaks(&transform);
    }
}

/* code_encode = RS encode (thread 0) -> RM encode (block). */
__device__ inline void hqc3_code_encode_block(uint64_t *em, const uint64_t *m, uint64_t *scratch) {
    if (threadIdx.x == 0) hqc3_reed_solomon_encode(scratch, m);
    __syncthreads();
    hqc3_reed_muller_encode_block(em, scratch);
    __syncthreads();
}

/* RS decode with block-parallel syndromes: thread i computes syndrome i (i < 2*PARAM_DELTA = 32). */
__device__ inline void hqc3_reed_solomon_decode_block(uint64_t *msg, const uint64_t *cdw,
                                                      uint16_t *synd) {
    const uint8_t *cb = (const uint8_t *)cdw;
    for (unsigned i = threadIdx.x; i < 2u * PARAM_DELTA; i += blockDim.x) {
        uint16_t s = 0;
        for (unsigned j = 1; j < PARAM_N1; ++j)
            s ^= gf_mul(cb[j], alpha_ij_pow[i][j - 1]);
        s ^= cb[0];
        synd[i] = s;
    }
    __syncthreads();
    uint8_t  *sm_err  = (uint8_t *)(synd + 2 * PARAM_DELTA + 1);
    uint16_t *sm_sigma= (uint16_t *)(sm_err + (1 << PARAM_M));
    uint16_t *sm_fft  = sm_sigma + (1 << PARAM_FFT);
    if (threadIdx.x == 0) {
        for (unsigned k = 0; k < (1u << PARAM_FFT); ++k) sm_sigma[k] = 0;
        synd[2 * PARAM_DELTA] = compute_elp(sm_sigma, synd);
    }
    __syncthreads();
    if (threadIdx.x < 32) compute_roots_warp(sm_err, sm_sigma, sm_fft, threadIdx.x);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint16_t z[PARAM_N1] = {0};
        uint16_t error_values[PARAM_N1] = {0};
        uint8_t  cdw_b[PARAM_N1];
        for (unsigned k = 0; k < PARAM_N1; ++k) cdw_b[k] = cb[k];
        compute_z_poly(z, sm_sigma, synd[2 * PARAM_DELTA], synd);
        compute_error_values(error_values, z, sm_err);
        correct_errors(cdw_b, error_values);
        memcpy(msg, cdw_b + (PARAM_G - 1), PARAM_K);
    }
}

/* code_decode = RM decode (block) -> RS decode (block syndromes + thread0 tail). */
__device__ inline void hqc3_code_decode_block(uint64_t *m, const uint64_t *em, uint64_t *scratch) {
    hqc3_reed_muller_decode_block(scratch, em);
    __syncthreads();
    hqc3_reed_solomon_decode_block(m, scratch, (uint16_t *)(scratch + 16));
    __syncthreads();
}

#endif
