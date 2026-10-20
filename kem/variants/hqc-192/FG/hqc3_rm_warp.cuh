#ifndef HQC3_RM_WARP_CUH
#define HQC3_RM_WARP_CUH

/* em (concatenated code word, SMEM) <- tmp (RS code word bytes, SMEM). */
__device__ inline void hqc3_reed_muller_encode_warp(uint64_t *cdw, const uint64_t *msg, unsigned lane) {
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
__device__ inline void hqc3_reed_muller_decode_warp(uint64_t *msg, const uint64_t *cdw, unsigned lane) {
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
__device__ inline void hqc3_code_encode_warp(uint64_t *em, const uint64_t *m, uint64_t *scratch, unsigned lane) {
    if (lane == 0) hqc3_reed_solomon_encode(scratch, m);
    __syncwarp();
    hqc3_reed_muller_encode_warp(em, scratch, lane);
    __syncwarp();
}

/* RS decode with warp-parallel syndromes: lane i computes syndrome i (i < 2*PARAM_DELTA = 32, one per lane), each a length-(PARAM_N1-1) gf_mul accumulation. */
__device__ inline void hqc3_reed_solomon_decode_warp(uint64_t *msg, const uint64_t *cdw,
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
    uint16_t *sm_z    = synd + 2 * PARAM_DELTA;
    uint16_t *sm_beta = sm_z + (PARAM_DELTA + 1);
    uint16_t *sm_ej   = sm_beta + PARAM_DELTA;
    uint16_t *sm_ev   = sm_ej + PARAM_DELTA;
    uint8_t  *sm_err  = (uint8_t *)(sm_ev + PARAM_N1);
    uint16_t *sm_sigma= (uint16_t *)(sm_err + (1 << PARAM_M));
    uint16_t *sm_fft  = sm_sigma + (1 << PARAM_FFT);
    uint16_t delta_real = 0, deg_sh = 0;
    for (unsigned k = lane; k < (1u << PARAM_FFT); k += 32u) sm_sigma[k] = 0;
    __syncwarp();
    if (lane == 0) deg_sh = compute_elp(sm_sigma, synd);
    deg_sh = __shfl_sync(0xFFFFFFFFu, deg_sh, 0);
    __syncwarp();
    compute_roots_warp(sm_err, sm_sigma, sm_fft, lane);
    __syncwarp();
    if (lane == 0) {
        compute_z_poly(sm_z, sm_sigma, deg_sh, synd);
        for (unsigned k = 0; k < PARAM_DELTA; ++k) sm_beta[k] = 0;
        uint16_t dc = 0;
        for (size_t i = 0; i < PARAM_N1; i++) {
            uint16_t found = 0, m1 = (uint16_t)(-((int32_t)sm_err[i]) >> 31);
            for (size_t j = 0; j < PARAM_DELTA; j++) {
                uint16_t m2 = ~((uint16_t)(-((int32_t)j ^ dc) >> 31));
                sm_beta[j] += m1 & m2 & gf_exp[i];
                found += m1 & m2 & 1;
            }
            dc += found;
        }
        delta_real = dc;
    }
    delta_real = __shfl_sync(0xFFFFFFFFu, delta_real, 0);
    __syncwarp();
    for (unsigned i = lane; i < PARAM_DELTA; i += 32u) {
        uint16_t tmp1 = 1, tmp2 = 1, inverse = gf_inverse(sm_beta[i]), ipj = 1;
        for (size_t j = 1; j <= PARAM_DELTA; ++j) { ipj = gf_mul(ipj, inverse); tmp1 ^= gf_mul(ipj, sm_z[j]); }
        for (size_t k = 1; k < PARAM_DELTA; ++k) tmp2 = gf_mul(tmp2, (1 ^ gf_mul(inverse, sm_beta[(i + k) % PARAM_DELTA])));
        uint16_t m1 = (uint16_t)(((int16_t)i - delta_real) >> 15);
        sm_ej[i] = m1 & gf_mul(tmp1, gf_inverse(tmp2));
    }
    __syncwarp();
    for (unsigned i = lane; i < PARAM_N1; i += 32u) {
        uint16_t rank = 0;
        for (unsigned t = 0; t < PARAM_N1; ++t) {
            uint16_t e  = (uint16_t)(-((int32_t)sm_err[t]) >> 31) & 1u;
            uint16_t lt = (uint16_t)(((int32_t)t - (int32_t)i) >> 31) & 1u;
            rank += e & lt;
        }
        uint16_t ev = 0, m1 = (uint16_t)(-((int32_t)sm_err[i]) >> 31);
        for (size_t j = 0; j < PARAM_DELTA; j++) {
            uint16_t m2 = ~((uint16_t)(-((int32_t)j ^ rank) >> 31));
            ev += m1 & m2 & sm_ej[j];
        }
        sm_ev[i] = (uint16_t)(cb[i] ^ (uint8_t)ev);
    }
    __syncwarp();
    if (lane == 0) {
        uint8_t *mb = (uint8_t *)msg;
        for (unsigned k = 0; k < PARAM_K; ++k) mb[k] = (uint8_t)sm_ev[(PARAM_G - 1) + k];
    }
}

/* code_decode = RM decode (warp) -> RS decode (warp syndromes + lane0 tail). */
__device__ inline void hqc3_code_decode_warp(uint64_t *m, const uint64_t *em, uint64_t *scratch, unsigned lane) {
    hqc3_reed_muller_decode_warp(scratch, em, lane);
    __syncwarp();
    hqc3_reed_solomon_decode_warp(m, scratch, (uint16_t *)(scratch + 16), lane);
    __syncwarp();
}

#endif
