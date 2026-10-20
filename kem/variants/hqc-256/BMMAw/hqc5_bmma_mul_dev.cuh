
#ifndef HQC5_BMMA_MUL_DEV_CUH
#define HQC5_BMMA_MUL_DEV_CUH

#define HQC_TB_NO_MAIN
#include "hqc5_polymul_tcopt_tb.cu"

/* canonical u64 (stride n64) -> 32-bit packed (stride n32), with top-word mask. */
__global__ void bmma_u64_to_u32_kernel(uint32_t *__restrict__ d32,
                                       const uint64_t *__restrict__ d64,
                                       int n64, int n32, int n, int B) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * n64;
    if (idx >= total) return;
    int p = (int)(idx / n64), i = (int)(idx % n64);
    uint64_t v = d64[(size_t)p * n64 + i];
    uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
    int sh = n & 31, top = (n - 1) >> 5, slo = 2 * i, shi = 2 * i + 1;
    if (sh && slo == top) lo &= (1u << sh) - 1u;
    if (sh && shi == top) hi &= (1u << sh) - 1u;
    d32[(size_t)p * n32 + slo] = lo;
    if (shi < n32) d32[(size_t)p * n32 + shi] = hi;
}

/* 32-bit packed (stride n32) -> canonical u64 (stride n64). */
__global__ void bmma_u32_to_u64_kernel(uint64_t *__restrict__ d64,
                                       const uint32_t *__restrict__ d32,
                                       int n64, int n32, int B) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * n64;
    if (idx >= total) return;
    int p = (int)(idx / n64), i = (int)(idx % n64);
    uint32_t lo = (2 * i     < n32) ? d32[(size_t)p * n32 + 2 * i]     : 0u;
    uint32_t hi = (2 * i + 1 < n32) ? d32[(size_t)p * n32 + 2 * i + 1] : 0u;
    d64[(size_t)p * n64 + i] = ((uint64_t)hi << 32) | (uint64_t)lo;
}

struct BmmaScratch {
    uint32_t *a32, *b32, *apad, *brev, *c32;
    int cap;
};

static inline void bmma_scratch_alloc(BmmaScratch *sc, int B) {
    const int n32 = HQC_U32, pad = compute_pad_words(HQC_N);
    sc->cap = B;
    cudaMalloc(&sc->a32,  (size_t)B * n32 * 4);
    cudaMalloc(&sc->b32,  (size_t)B * n32 * 4);
    cudaMalloc(&sc->apad, (size_t)B * pad * 4);
    cudaMalloc(&sc->brev, (size_t)B * pad * 4);
    cudaMalloc(&sc->c32,  (size_t)B * n32 * 4);
}
static inline void bmma_scratch_free(BmmaScratch *sc) {
    cudaFree(sc->a32);
    cudaFree(sc->b32);
    cudaFree(sc->apad);
    cudaFree(sc->brev);
    cudaFree(sc->c32);
}

template<int S, int TB>
static inline void bmma_mul_dev(uint64_t *d_c, const uint64_t *d_a, const uint64_t *d_b,
                                int B, BmmaScratch *sc, cudaStream_t stream = 0) {
    const int n = HQC_N, n32 = HQC_U32, n64 = HQC_U64;
    const int K_CHUNKS = (n + 255) / 256, OUT_TILES = (n + 127) / 128;
    const int pad = compute_pad_words(n);
    long tot = (long)B * n64;
    int blk = 256;
    unsigned g = (unsigned)((tot + blk - 1) / blk);

    bmma_u64_to_u32_kernel<<<g, blk, 0, stream>>>(sc->a32, d_a, n64, n32, n, B);
    bmma_u64_to_u32_kernel<<<g, blk, 0, stream>>>(sc->b32, d_b, n64, n32, n, B);
    launch_pack(sc->apad, sc->brev, sc->a32, sc->b32, n, n32, pad, B, stream);
    cudaMemsetAsync(sc->c32, 0, (size_t)B * n32 * 4, stream);
    launch_tb<S, TB>(sc->c32, sc->apad, sc->brev, n, K_CHUNKS, OUT_TILES, n32, pad, B, stream);
    bmma_u32_to_u64_kernel<<<g, blk, 0, stream>>>(d_c, sc->c32, n64, n32, B);
}

#endif
