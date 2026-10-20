#ifndef HQC_CG_BIGFN_DEFINED
#define HQC_CG_BIGFN_DEFINED
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 12)
#define HQC_CG_BIGFN __noinline__
#else
#define HQC_CG_BIGFN
#endif
#endif

#define code_decode hqc3_code_decode
#define code_encode hqc3_code_encode

#ifdef VERBOSE
#endif

__device__ HQC_CG_BIGFN void code_encode(uint64_t *em, const uint64_t *m) {
    uint64_t tmp[VEC_N1_SIZE_64] = {0};

    reed_solomon_encode(tmp, m);
    reed_muller_encode(em, tmp);

#ifdef VERBOSE
    printf("\n\nReed-Solomon code word: ");
    vect_print(tmp, VEC_N1_SIZE_BYTES);
    printf("\n\nConcatenated code word: ");
    vect_print(em, VEC_N1N2_SIZE_BYTES);
#endif
    memset_zero(tmp, sizeof tmp);
}

__device__ HQC_CG_BIGFN void code_decode(uint64_t *m, const uint64_t *em) {
    uint64_t tmp[VEC_N1_SIZE_64] = {0};

    reed_muller_decode(tmp, em);
    reed_solomon_decode(m, tmp);

#ifdef VERBOSE
    printf("\n\nReed-Muller decoding result (the input for the Reed-Solomon decoding algorithm): ");
    vect_print(tmp, VEC_N1_SIZE_BYTES);
#endif

    memset_zero(tmp, sizeof tmp);
}
