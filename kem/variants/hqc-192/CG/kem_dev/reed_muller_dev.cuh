#ifndef HQC_CG_BIGFN_DEFINED
#define HQC_CG_BIGFN_DEFINED
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 12)
#define HQC_CG_BIGFN __noinline__
#else
#define HQC_CG_BIGFN
#endif
#endif

#define encode hqc3_encode
#define expand_and_sum hqc3_expand_and_sum
#define hadamard hqc3_hadamard
#define reed_muller_decode hqc3_reed_muller_decode
#define reed_muller_encode hqc3_reed_muller_encode

#define MULTIPLICITY CEIL_DIVIDE(PARAM_N2, 128)

typedef int16_t rm_expanded_cdw[128];

#define BIT0MASK(x) (int32_t)(-((x) & 1))

__device__ void encode(rm_codeword_t *word, int32_t message);
__device__ void hadamard(rm_expanded_cdw *src, rm_expanded_cdw *dst);
__device__ void expand_and_sum(rm_expanded_cdw *dest, rm_codeword_t src[]);
__device__ int32_t find_peaks(rm_expanded_cdw *transform);

__device__ void encode(rm_codeword_t *word, int32_t message) {
    int32_t first_word;

    first_word = BIT0MASK(message >> 7);

    first_word ^= BIT0MASK(message >> 0) & 0xaaaaaaaa;
    first_word ^= BIT0MASK(message >> 1) & 0xcccccccc;
    first_word ^= BIT0MASK(message >> 2) & 0xf0f0f0f0;
    first_word ^= BIT0MASK(message >> 3) & 0xff00ff00;
    first_word ^= BIT0MASK(message >> 4) & 0xffff0000;

    word->u32[0] = first_word;

    first_word ^= BIT0MASK(message >> 5);
    word->u32[1] = first_word;
    first_word ^= BIT0MASK(message >> 6);
    word->u32[3] = first_word;
    first_word ^= BIT0MASK(message >> 5);
    word->u32[2] = first_word;
    return;
}

__device__ void hadamard(rm_expanded_cdw *src, rm_expanded_cdw *dst) {
    rm_expanded_cdw *p1 = src;
    rm_expanded_cdw *p2 = dst;
    for (int32_t pass = 0; pass < 7; pass++) {
        for (int32_t i = 0; i < 64; i++) {
            (*p2)[i] = (*p1)[2 * i] + (*p1)[2 * i + 1];
            (*p2)[i + 64] = (*p1)[2 * i] - (*p1)[2 * i + 1];
        }
        rm_expanded_cdw *p3 = p1;
        p1 = p2;
        p2 = p3;
    }
}

__device__ void expand_and_sum(rm_expanded_cdw *dest, rm_codeword_t src[]) {
    for (int32_t part = 0; part < 4; part++) {
        for (int32_t bit = 0; bit < 32; bit++) {
            (*dest)[part * 32 + bit] = src[0].u32[part] >> bit & 1;
        }
    }
    for (int32_t copy = 1; copy < MULTIPLICITY; copy++) {
        for (int32_t part = 0; part < 4; part++) {
            for (int32_t bit = 0; bit < 32; bit++) {
                (*dest)[part * 32 + bit] += src[copy].u32[part] >> bit & 1;
            }
        }
    }
}

__device__ int32_t find_peaks(rm_expanded_cdw *transform) {
    int32_t peak_abs_value = 0;
    int32_t peak_value = 0;
    int32_t peak_pos = 0;
    for (int32_t i = 0; i < 128; i++) {
        int32_t t = (*transform)[i];
        int32_t pos_mask = -(t > 0);
        int32_t absolute = (pos_mask & t) | (~pos_mask & -t);
        peak_value = absolute > peak_abs_value ? t : peak_value;
        peak_pos = absolute > peak_abs_value ? i : peak_pos;
        peak_abs_value = absolute > peak_abs_value ? absolute : peak_abs_value;
    }
    peak_pos |= 128 * (peak_value > 0);
    return peak_pos;
}

__device__ HQC_CG_BIGFN void reed_muller_encode(uint64_t *cdw, const uint64_t *msg) {
    uint8_t *message_array = (uint8_t *)msg;
    rm_codeword_t *codeArray = (rm_codeword_t *)cdw;
    for (size_t i = 0; i < VEC_N1_SIZE_BYTES; i++) {
        int32_t pos = i * MULTIPLICITY;
        encode(&codeArray[pos], message_array[i]);
        for (size_t copy = 1; copy < MULTIPLICITY; copy++) {
            memcpy(&codeArray[pos + copy], &codeArray[pos], sizeof(rm_codeword_t));
        }
    }
}

__device__ HQC_CG_BIGFN void reed_muller_decode(uint64_t *msg, const uint64_t *cdw) {
    uint8_t *message_array = (uint8_t *)msg;
    rm_codeword_t *codeArray = (rm_codeword_t *)cdw;
    rm_expanded_cdw expanded;
    for (size_t i = 0; i < VEC_N1_SIZE_BYTES; i++) {
        expand_and_sum(&expanded, &codeArray[i * MULTIPLICITY]);
        rm_expanded_cdw transform;
        hadamard(&expanded, &transform);
        transform[0] -= 64 * MULTIPLICITY;
        message_array[i] = find_peaks(&transform);
    }
}
