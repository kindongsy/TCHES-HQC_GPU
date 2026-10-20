
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#include "bench_cpu_ref.cuh"

#define HQC_N            BENCH_PARAM_N
#define HQC_U64          BENCH_CANONICAL_U64
#define HQC_U32          (((HQC_N) + 31) / 32)

#define CHECK(x) do { cudaError_t e = (x); \
    if (e != cudaSuccess) { fprintf(stderr, "CUDA err %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(2); } \
} while (0)

/* ---------- BMMA instruction wrapper (m16n8k256 INT1 b1.and.popc) ---------- / */
__device__ __forceinline__ void mma_m16n8k256_b1_acc(
    const uint32_t (&A)[4], const uint32_t (&B)[2], int32_t (&D)[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(D[0]), "+r"(D[1]), "+r"(D[2]), "+r"(D[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[0]), "r"(B[1]));
}

/* ---------- A/B funnel-shift packing ---------- / */
__device__ __forceinline__ void pack_A_funnel(
    const uint32_t* __restrict__ a_pad, int n, int k0, uint32_t Areg[4])
{
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tig  = lane & 3;
    int kk0   = k0 + tig * 32;
    int kk128 = kk0 + 128;
    int v0 = n - kk0;
    if (v0 < 0) v0 = 0;
    else if (v0 > 32) v0 = 32;
    int v1 = n - kk128;
    if (v1 < 0) v1 = 0;
    else if (v1 > 32) v1 = 32;
    uint32_t m0 = (v0 == 32) ? 0xFFFFFFFFu : ((v0 == 0) ? 0u : ((1u << v0) - 1u));
    uint32_t m1 = (v1 == 32) ? 0xFFFFFFFFu : ((v1 == 0) ? 0u : ((1u << v1) - 1u));
    int base0 = kk0 + gid;
    auto fwin = [a_pad](int idx) -> uint32_t {
        int w = idx >> 5;
        int s = idx & 31;
        return __funnelshift_r(a_pad[w], a_pad[w + 1], s);
    };
    Areg[0] = (m0 == 0u) ? 0u : (fwin(base0)       & m0);
    Areg[1] = (m0 == 0u) ? 0u : (fwin(base0 + 8)   & m0);
    Areg[2] = (m1 == 0u) ? 0u : (fwin(base0 + 128) & m1);
    Areg[3] = (m1 == 0u) ? 0u : (fwin(base0 + 136) & m1);
}

__device__ __forceinline__ void pack_B_funnel(
    const uint32_t* __restrict__ b_rev_pad, int n, int T, int k0, uint32_t Breg[2])
{
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tig  = lane & 3;
    int q = gid;
    int kk0   = k0 + tig * 32;
    int kk128 = kk0 + 128;
    int v0 = n - kk0;
    if (v0 < 0) v0 = 0;
    else if (v0 > 32) v0 = 32;
    int v1 = n - kk128;
    if (v1 < 0) v1 = 0;
    else if (v1 > 32) v1 = 32;
    uint32_t m0 = (v0 == 32) ? 0xFFFFFFFFu : ((v0 == 0) ? 0u : ((1u << v0) - 1u));
    uint32_t m1 = (v1 == 32) ? 0xFFFFFFFFu : ((v1 == 0) ? 0u : ((1u << v1) - 1u));
    int s0 = (kk0   - T - 16 * q) % n;
    if (s0 < 0) s0 += n;
    int s1 = (kk128 - T - 16 * q) % n;
    if (s1 < 0) s1 += n;
    auto fwin = [b_rev_pad](int idx) -> uint32_t {
        int w = idx >> 5;
        int s = idx & 31;
        return __funnelshift_r(b_rev_pad[w], b_rev_pad[w + 1], s);
    };
    Breg[0] = (m0 == 0u) ? 0u : (fwin(s0) & m0);
    Breg[1] = (m1 == 0u) ? 0u : (fwin(s1) & m1);
}

__device__ __forceinline__ void pack_B_funnel_lo(
    const uint32_t* __restrict__ b_rev_pad, int n, int T, int k0, uint32_t* Breg0_out)
{
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tig  = lane & 3;
    int q = gid;
    int kk0 = k0 + tig * 32;
    int v0 = n - kk0;
    if (v0 < 0) v0 = 0;
    else if (v0 > 32) v0 = 32;
    uint32_t m0 = (v0 == 32) ? 0xFFFFFFFFu : ((v0 == 0) ? 0u : ((1u << v0) - 1u));
    int s0 = (kk0 - T - 16 * q) % n;
    if (s0 < 0) s0 += n;
    auto fwin = [b_rev_pad](int idx) -> uint32_t {
        int w = idx >> 5;
        int s = idx & 31;
        return __funnelshift_r(b_rev_pad[w], b_rev_pad[w + 1], s);
    };
    *Breg0_out = (m0 == 0u) ? 0u : (fwin(s0) & m0);
}

template<int SPLIT_WARPS, int TB>
__global__ void bmma_kernel_tb(
    uint32_t* __restrict__ c_array,
    const uint32_t* __restrict__ a_array,
    const uint32_t* __restrict__ b_rev_array,
    int n, int K_CHUNKS, int n_words_32, int pad_words, int n_polymul, int n_out_tiles)
{
    extern __shared__ uint32_t s_partial[];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int gid = lane >> 2;
    int tig = lane & 3;
    int polymul_id = blockIdx.y;
    int base_T_tile = TB * blockIdx.x;
    if (polymul_id >= n_polymul) return;
    const uint32_t* a_pad = a_array + (size_t)polymul_id * pad_words;
    const uint32_t* b_rev_pad = b_rev_array + (size_t)polymul_id * pad_words;
    uint32_t* c_p = c_array + (size_t)polymul_id * n_words_32;

    int32_t acc[TB][4];
    #pragma unroll
    for (int tb = 0; tb < TB; tb++) { acc[tb][0]=acc[tb][1]=acc[tb][2]=acc[tb][3]=0; }

    if constexpr (SPLIT_WARPS == 2 && TB == 8) {
        uint32_t r0_lo=0, r0_hi=0, r1_lo=0, r1_hi=0;
        uint32_t r2_lo=0, r2_hi=0, r3_lo=0, r3_hi=0;
        bool ring_valid = false;

        for (int chunk_id = warp_id; chunk_id < K_CHUNKS; chunk_id += SPLIT_WARPS) {
            int k0 = chunk_id * 256;
            uint32_t Areg[4];
            pack_A_funnel(a_pad, n, k0, Areg);
            uint32_t Breg[2];
            bool is_last_chunk = (chunk_id == K_CHUNKS - 1);
            bool can_reuse = ring_valid && !is_last_chunk;

            for (int tb = 4; tb < TB; tb++) {
                int T = 128 * (base_T_tile + tb);
                if (T >= n) break;
                if (can_reuse) {
                    if (tb == 4) { Breg[0] = r0_lo; Breg[1] = r0_hi; }
                    if (tb == 5) { Breg[0] = r1_lo; Breg[1] = r1_hi; }
                    if (tb == 6) { Breg[0] = r2_lo; Breg[1] = r2_hi; }
                    if (tb == 7) { Breg[0] = r3_lo; Breg[1] = r3_hi; }
                } else {
                    pack_B_funnel(b_rev_pad, n, T, k0, Breg);
                }
                mma_m16n8k256_b1_acc(Areg, Breg, acc[tb]);
            }
            uint32_t Breg_lo_carry = 0;
            for (int tb = 0; tb < 4; tb++) {
                int T = 128 * (base_T_tile + tb);
                if (T >= n) break;
                if (tb == 0) {
                    pack_B_funnel(b_rev_pad, n, T, k0, Breg);
                } else {
                    Breg[1] = Breg_lo_carry;
                    pack_B_funnel_lo(b_rev_pad, n, T, k0, &Breg[0]);
                }
                Breg_lo_carry = Breg[0];
                if (tb == 0) { r0_lo = Breg[0]; r0_hi = Breg[1]; }
                if (tb == 1) { r1_lo = Breg[0]; r1_hi = Breg[1]; }
                if (tb == 2) { r2_lo = Breg[0]; r2_hi = Breg[1]; }
                if (tb == 3) { r3_lo = Breg[0]; r3_hi = Breg[1]; }
                mma_m16n8k256_b1_acc(Areg, Breg, acc[tb]);
            }
            ring_valid = !is_last_chunk;
        }
    } else {
        for (int chunk_id = warp_id; chunk_id < K_CHUNKS; chunk_id += SPLIT_WARPS) {
            int k0 = chunk_id * 256;
            uint32_t Areg[4];
            pack_A_funnel(a_pad, n, k0, Areg);

            uint32_t Breg[2];
            uint32_t Breg_lo_carry = 0;
            #pragma unroll
            for (int tb = 0; tb < TB; tb++) {
                int T = 128 * (base_T_tile + tb);
                if (T >= n) break;
                if (tb == 0) {
                    pack_B_funnel(b_rev_pad, n, T, k0, Breg);
                } else {
                    Breg[1] = Breg_lo_carry;
                    pack_B_funnel_lo(b_rev_pad, n, T, k0, &Breg[0]);
                }
                Breg_lo_carry = Breg[0];
                mma_m16n8k256_b1_acc(Areg, Breg, acc[tb]);
            }
        }
    }

    for (int i = threadIdx.x; i < SPLIT_WARPS * 4 * TB; i += blockDim.x) {
        s_partial[i] = 0;
    }
    __syncthreads();
    #pragma unroll
    for (int tb = 0; tb < TB; tb++) {
        int T = 128 * (base_T_tile + tb);
        if (T >= n) break;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int row = gid + ((i & 2) ? 8 : 0);
            int col = tig * 2 + (i & 1);
            int out_idx_local = 16 * col + row;
            uint32_t bit = (uint32_t)(acc[tb][i] & 1);
            atomicXor(&s_partial[(tb * SPLIT_WARPS + warp_id) * 4 + (out_idx_local >> 5)],
                      bit << (out_idx_local & 31));
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane < 4) {
        #pragma unroll
        for (int tb = 0; tb < TB; tb++) {
            int T = 128 * (base_T_tile + tb);
            if (T >= n) break;
            uint32_t merged = 0;
            #pragma unroll
            for (int w = 0; w < SPLIT_WARPS; w++) merged ^= s_partial[(tb * SPLIT_WARPS + w) * 4 + lane];
            int idx_lo = T + lane * 32;
            if (idx_lo + 32 <= n) c_p[(T >> 5) + lane] = merged;
            else if (idx_lo < n) {
                int valid_bits = n - idx_lo;
                uint32_t mask = (1u << valid_bits) - 1u;
                c_p[(T >> 5) + lane] = merged & mask;
            }
        }
    }
}

static int compute_pad_words(int n) { return ((n + 64 + 31) / 32) + 1; }

static void u64_to_u32(uint32_t* dst, const uint64_t* src, int n_words_64)
{
    for (int i = 0; i < n_words_64; i++) {
        dst[2*i + 0] = (uint32_t)(src[i] & 0xFFFFFFFFu);
        dst[2*i + 1] = (uint32_t)(src[i] >> 32);
    }
}

static void u32_to_u64(uint64_t* dst, const uint32_t* src, int n_words_64, int n_words_32_max)
{
    for (int i = 0; i < n_words_64; i++) {
        uint32_t lo = (2*i + 0 < n_words_32_max) ? src[2*i + 0] : 0u;
        uint32_t hi = (2*i + 1 < n_words_32_max) ? src[2*i + 1] : 0u;
        dst[i] = ((uint64_t)hi << 32) | (uint64_t)lo;
    }
}

static void build_a_pad(uint32_t* a_pad, const uint32_t* a, int n, int n_words)
{
    int pad_words = compute_pad_words(n);
    memset(a_pad, 0, pad_words * 4);
    memcpy(a_pad, a, n_words * 4);
    if (n & 31) a_pad[n_words - 1] &= (1u << (n & 31)) - 1u;
    for (int i = 0; i < 32; i++) {
        int bit_idx = n + i;
        uint32_t a_bit = (a[i >> 5] >> (i & 31)) & 1u;
        a_pad[bit_idx >> 5] |= a_bit << (bit_idx & 31);
    }
}

static void build_b_rev_pad(uint32_t* b_rev_pad, const uint32_t* b, int n)
{
    int pad_words = compute_pad_words(n);
    memset(b_rev_pad, 0, pad_words * 4);
    b_rev_pad[0] = b[0] & 1u;
    for (int j = 1; j < n; j++) {
        int src = n - j;
        uint32_t bit = (b[src >> 5] >> (src & 31)) & 1u;
        b_rev_pad[j >> 5] |= bit << (j & 31);
    }
    for (int i = 0; i < 32; i++) {
        int bit_idx = n + i;
        uint32_t bit = (b_rev_pad[i >> 5] >> (i & 31)) & 1u;
        b_rev_pad[bit_idx >> 5] |= bit << (bit_idx & 31);
    }
}

template<int S, int TB>
static void launch_tb(uint32_t* d_c, const uint32_t* d_a, const uint32_t* d_b,
                      int n, int K_CHUNKS, int OUT_TILES, int n_words_32, int pad_words,
                      int N, cudaStream_t stream)
{
    int grid_x = (OUT_TILES + TB - 1) / TB;
    size_t smem = (size_t)S * 4 * TB * sizeof(uint32_t);
    dim3 grid(grid_x, N);
    bmma_kernel_tb<S, TB><<<grid, 32 * S, smem, stream>>>(
        d_c, d_a, d_b, n, K_CHUNKS, n_words_32, pad_words, N, OUT_TILES);
}

/* ---------- GPU pack: build a_pad + b_rev on device, in parallel ---------- Replaces the O(n) single-thread host build_a_pad / build_b_rev_pad. */
__global__ void gpu_pack_kernel(
    uint32_t* __restrict__ a_pad, uint32_t* __restrict__ b_rev,
    const uint32_t* __restrict__ a32, const uint32_t* __restrict__ b32,
    int n, int n_words_32, int pad_words, int N)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * pad_words;
    if (idx >= total) return;
    int p = (int)(idx / pad_words);
    int w = (int)(idx % pad_words);
    const uint32_t* A = a32 + (size_t)p * n_words_32;
    const uint32_t* B = b32 + (size_t)p * n_words_32;
    int sh = n & 31;
    uint32_t av;
    if      (w <  n_words_32 - 1) av = A[w];
    else if (w == n_words_32 - 1) av = sh ? (A[w] & ((1u << sh) - 1u)) : A[w];
    else                          av = 0u;
    uint32_t bv = 0u;
    int jbase = 32 * w;
    #pragma unroll
    for (int L = 0; L < 32; L++) {
        int j = jbase + L;
        if (j >= n) break;
        uint32_t bit = (j == 0) ? (B[0] & 1u) : ((B[(n - j) >> 5] >> ((n - j) & 31)) & 1u);
        bv |= bit << L;
    }
    int wlo = n >> 5, whi = (n + 31) >> 5;
    if (w == wlo || w == whi) {
        uint32_t firstA = A[0], firstB = 0u;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            uint32_t bit = (i == 0) ? (B[0] & 1u) : ((B[(n - i) >> 5] >> ((n - i) & 31)) & 1u);
            firstB |= bit << i;
        }
        if (w == wlo) { av |= (firstA << sh);          bv |= (firstB << sh); }
        if (w == whi) { av |= (firstA >> (32 - sh));   bv |= (firstB >> (32 - sh)); }
    }
    a_pad[(size_t)p * pad_words + w] = av;
    b_rev[(size_t)p * pad_words + w] = bv;
}

static inline void launch_pack(uint32_t* a_pad, uint32_t* b_rev,
    const uint32_t* a32, const uint32_t* b32, int n, int n_words_32, int pad_words,
    int N, cudaStream_t stream)
{
    long total = (long)N * pad_words;
    int blk = 256;
    unsigned grid = (unsigned)((total + blk - 1) / blk);
    gpu_pack_kernel<<<grid, blk, 0, stream>>>(a_pad, b_rev, a32, b32, n, n_words_32, pad_words, N);
}

/* a_pad-only GPU pack — for the b-fixed scenario (b_rev precomputed once, reused). */
__global__ void gpu_pack_a_kernel(uint32_t* __restrict__ a_pad, const uint32_t* __restrict__ a32,
    int n, int n_words_32, int pad_words, int N)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)N * pad_words) return;
    int p = (int)(idx / pad_words), w = (int)(idx % pad_words);
    const uint32_t* A = a32 + (size_t)p * n_words_32;
    int sh = n & 31;
    uint32_t av;
    if      (w <  n_words_32 - 1) av = A[w];
    else if (w == n_words_32 - 1) av = sh ? (A[w] & ((1u << sh) - 1u)) : A[w];
    else                          av = 0u;
    int wlo = n >> 5, whi = (n + 31) >> 5;
    if (w == wlo) av |= (A[0] << sh);
    if (w == whi) av |= (A[0] >> (32 - sh));
    a_pad[(size_t)p * pad_words + w] = av;
}
static inline void launch_pack_a(uint32_t* a_pad, const uint32_t* a32, int n, int n_words_32,
    int pad_words, int N, cudaStream_t stream) {
    long total = (long)N * pad_words;
    int blk = 256;
    gpu_pack_a_kernel<<<(unsigned)((total+blk-1)/blk), blk, 0, stream>>>(a_pad, a32, n, n_words_32, pad_words, N);
}

template<int S, int TB>
static int verify_tb(int N, int n_seeds)
{
    int n = HQC_N;
    int n_words_32 = HQC_U32;
    int K_CHUNKS  = (n + 255) / 256;
    int OUT_TILES = (n + 127) / 128;
    int pad_words = compute_pad_words(n);

    uint64_t* h_a64 = (uint64_t*)calloc((size_t)N * HQC_U64, 8);
    uint64_t* h_b64 = (uint64_t*)calloc((size_t)N * HQC_U64, 8);
    uint64_t* h_c_cpu = (uint64_t*)calloc((size_t)N * HQC_U64, 8);
    uint64_t* h_c_gpu = (uint64_t*)calloc((size_t)N * HQC_U64, 8);
    uint32_t* h_a32 = (uint32_t*)calloc(n_words_32, 4);
    uint32_t* h_b32 = (uint32_t*)calloc(n_words_32, 4);
    uint32_t* h_c32 = (uint32_t*)calloc((size_t)N * n_words_32, 4);
    uint32_t* h_a_pad_arr = (uint32_t*)calloc((size_t)N * pad_words, 4);
    uint32_t* h_b_rev_arr = (uint32_t*)calloc((size_t)N * pad_words, 4);

    uint32_t *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, (size_t)N * pad_words * 4));
    CHECK(cudaMalloc(&d_b, (size_t)N * pad_words * 4));
    CHECK(cudaMalloc(&d_c, (size_t)N * n_words_32 * 4));

    int pass = 0, fail = 0;
    for (int seed = 0; seed < n_seeds; seed++) {
        for (int p = 0; p < N; p++) {
            generate_canonical_input(h_a64 + (size_t)p * HQC_U64,
                                     h_b64 + (size_t)p * HQC_U64,
                                     0xc0fe + seed * 1000 + p);
            vect_mul_cpu(h_c_cpu + (size_t)p * HQC_U64,
                         h_a64 + (size_t)p * HQC_U64,
                         h_b64 + (size_t)p * HQC_U64);
            u64_to_u32(h_a32, h_a64 + (size_t)p * HQC_U64, HQC_U64);
            u64_to_u32(h_b32, h_b64 + (size_t)p * HQC_U64, HQC_U64);
            if (n & 31) {
                h_a32[n_words_32 - 1] &= (1u << (n & 31)) - 1u;
                h_b32[n_words_32 - 1] &= (1u << (n & 31)) - 1u;
            }
            build_a_pad(h_a_pad_arr + (size_t)p * pad_words, h_a32, n, n_words_32);
            build_b_rev_pad(h_b_rev_arr + (size_t)p * pad_words, h_b32, n);
        }
        CHECK(cudaMemcpy(d_a, h_a_pad_arr, (size_t)N * pad_words * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_b, h_b_rev_arr, (size_t)N * pad_words * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemset(d_c, 0, (size_t)N * n_words_32 * 4));
        launch_tb<S, TB>(d_c, d_a, d_b, n, K_CHUNKS, OUT_TILES, n_words_32, pad_words, N, 0);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(h_c32, d_c, (size_t)N * n_words_32 * 4, cudaMemcpyDeviceToHost));

        bool seed_ok = true;
        for (int p = 0; p < N; p++) {
            memset(h_c_gpu + (size_t)p * HQC_U64, 0, HQC_U64 * 8);
            u32_to_u64(h_c_gpu + (size_t)p * HQC_U64, h_c32 + (size_t)p * n_words_32, HQC_U64, n_words_32);
            if (seed == 0 && p == 0) printf("  [cpu-vs-gpu] S=%d TB=%d first input a[0]=%016lx b[0]=%016lx -> first output word c[0]: cpu=%016lx gpu=%016lx  %s\n",
                S, TB, (unsigned long)h_a64[0], (unsigned long)h_b64[0], (unsigned long)h_c_cpu[0], (unsigned long)h_c_gpu[0], h_c_cpu[0] == h_c_gpu[0] ? "MATCH" : "DIFF");
            for (int i = 0; i < HQC_U64; i++) {
                if (h_c_cpu[(size_t)p * HQC_U64 + i] != h_c_gpu[(size_t)p * HQC_U64 + i]) {
                    if (seed_ok) fprintf(stderr, "  S=%d TB=%d N=%d FAIL p=%d w=%d\n",
                        S, TB, N, p, i);
                    seed_ok = false;
                    break;
                }
            }
        }
        if (seed_ok) pass++;
        else fail++;
    }
    printf("verify (S=%d TB=%d N=%d): PASS=%d FAIL=%d\n", S, TB, N, pass, fail);

    free(h_a64);
    free(h_b64);
    free(h_c_cpu);
    free(h_c_gpu);
    free(h_a32);
    free(h_b32);
    free(h_c32);
    free(h_a_pad_arr);
    free(h_b_rev_arr);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return fail;
}

template<int S, int TB>
static double bench_tb(int N, int n_iter)
{
    int n = HQC_N;
    int n_words_32 = HQC_U32;
    int K_CHUNKS  = (n + 255) / 256;
    int OUT_TILES = (n + 127) / 128;
    int pad_words = compute_pad_words(n);

    uint32_t* h_a_pad_arr = (uint32_t*)calloc((size_t)N * pad_words, 4);
    uint32_t* h_b_rev_arr = (uint32_t*)calloc((size_t)N * pad_words, 4);
    uint32_t* h_a32 = (uint32_t*)calloc(n_words_32, 4);
    uint32_t* h_b32 = (uint32_t*)calloc(n_words_32, 4);
    uint64_t buf_a[HQC_U64], buf_b[HQC_U64];
    for (int p = 0; p < N; p++) {
        generate_canonical_input(buf_a, buf_b, 0xfade + p);
        u64_to_u32(h_a32, buf_a, HQC_U64);
        u64_to_u32(h_b32, buf_b, HQC_U64);
        if (n & 31) {
            h_a32[n_words_32 - 1] &= (1u << (n & 31)) - 1u;
            h_b32[n_words_32 - 1] &= (1u << (n & 31)) - 1u;
        }
        build_a_pad(h_a_pad_arr + (size_t)p * pad_words, h_a32, n, n_words_32);
        build_b_rev_pad(h_b_rev_arr + (size_t)p * pad_words, h_b32, n);
    }
    free(h_a32);
    free(h_b32);

    uint32_t *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, (size_t)N * pad_words * 4));
    CHECK(cudaMalloc(&d_b, (size_t)N * pad_words * 4));
    CHECK(cudaMalloc(&d_c, (size_t)N * n_words_32 * 4));
    CHECK(cudaMemcpy(d_a, h_a_pad_arr, (size_t)N * pad_words * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b_rev_arr, (size_t)N * pad_words * 4, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CHECK(cudaMemsetAsync(d_c, 0, (size_t)N * n_words_32 * 4, stream));
    launch_tb<S, TB>(d_c, d_a, d_b, n, K_CHUNKS, OUT_TILES, n_words_32, pad_words, N, stream);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    for (int w = 0; w < 8; w++) CHECK(cudaGraphLaunch(graph_exec, stream));
    CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s, stream);
    for (int it = 0; it < n_iter; it++) CHECK(cudaGraphLaunch(graph_exec, stream));
    cudaEventRecord(e, stream);
    cudaEventSynchronize(e);
    float ms = 0;
    cudaEventElapsedTime(&ms, s, e);
    double per_us = (double)ms * 1000.0 / n_iter;

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    free(h_a_pad_arr);
    free(h_b_rev_arr);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return per_us;
}

template<int S, int TB>
static int verify_gpupack(int N, int n_seeds)
{
    int n=HQC_N, n_words_32=HQC_U32, K_CHUNKS=(n+255)/256, OUT_TILES=(n+127)/128, pad_words=compute_pad_words(n);
    uint64_t* h_a64=(uint64_t*)calloc((size_t)N*HQC_U64,8);
    uint64_t* h_b64=(uint64_t*)calloc((size_t)N*HQC_U64,8);
    uint64_t* h_c_cpu=(uint64_t*)calloc((size_t)N*HQC_U64,8);
    uint64_t* h_c_gpu=(uint64_t*)calloc((size_t)N*HQC_U64,8);
    uint32_t* h_a32=(uint32_t*)calloc((size_t)N*n_words_32,4);
    uint32_t* h_b32=(uint32_t*)calloc((size_t)N*n_words_32,4);
    uint32_t* h_c32=(uint32_t*)calloc((size_t)N*n_words_32,4);
    uint32_t *d_a32,*d_b32,*d_apad,*d_brev,*d_c;
    CHECK(cudaMalloc(&d_a32,(size_t)N*n_words_32*4));
    CHECK(cudaMalloc(&d_b32,(size_t)N*n_words_32*4));
    CHECK(cudaMalloc(&d_apad,(size_t)N*pad_words*4));
    CHECK(cudaMalloc(&d_brev,(size_t)N*pad_words*4));
    CHECK(cudaMalloc(&d_c,(size_t)N*n_words_32*4));
    int pass=0, fail=0;
    for (int seed=0; seed<n_seeds; seed++) {
        for (int p=0;p<N;p++) {
            generate_canonical_input(h_a64+(size_t)p*HQC_U64, h_b64+(size_t)p*HQC_U64, 0xc0fe + seed*1000 + p);
            vect_mul_cpu(h_c_cpu+(size_t)p*HQC_U64, h_a64+(size_t)p*HQC_U64, h_b64+(size_t)p*HQC_U64);
            u64_to_u32(h_a32+(size_t)p*n_words_32, h_a64+(size_t)p*HQC_U64, HQC_U64);
            u64_to_u32(h_b32+(size_t)p*n_words_32, h_b64+(size_t)p*HQC_U64, HQC_U64);
            if (n&31) { h_a32[(size_t)p*n_words_32+n_words_32-1]&=(1u<<(n&31))-1u;
                        h_b32[(size_t)p*n_words_32+n_words_32-1]&=(1u<<(n&31))-1u; }
        }
        CHECK(cudaMemcpy(d_a32,h_a32,(size_t)N*n_words_32*4,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_b32,h_b32,(size_t)N*n_words_32*4,cudaMemcpyHostToDevice));
        launch_pack(d_apad,d_brev,d_a32,d_b32,n,n_words_32,pad_words,N,0);
        CHECK(cudaMemset(d_c,0,(size_t)N*n_words_32*4));
        launch_tb<S,TB>(d_c,d_apad,d_brev,n,K_CHUNKS,OUT_TILES,n_words_32,pad_words,N,0);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(h_c32,d_c,(size_t)N*n_words_32*4,cudaMemcpyDeviceToHost));
        bool ok=true;
        for (int p=0;p<N&&ok;p++) {
            memset(h_c_gpu+(size_t)p*HQC_U64,0,HQC_U64*8);
            u32_to_u64(h_c_gpu+(size_t)p*HQC_U64, h_c32+(size_t)p*n_words_32, HQC_U64, n_words_32);
            for (int i=0;i<HQC_U64;i++) if (h_c_cpu[(size_t)p*HQC_U64+i]!=h_c_gpu[(size_t)p*HQC_U64+i]) {
                fprintf(stderr,"  GPU-pack S=%d TB=%d FAIL p=%d w=%d\n",S,TB,p,i);
                ok=false;
                break;
                }
        }
        if (ok) pass++;
        else fail++;
    }
    printf("verify GPU-pack (S=%d TB=%d N=%d): PASS=%d FAIL=%d\n", S, TB, N, pass, fail);
    free(h_a64);
    free(h_b64);
    free(h_c_cpu);
    free(h_c_gpu);
    free(h_a32);
    free(h_b32);
    free(h_c32);
    cudaFree(d_a32);
    cudaFree(d_b32);
    cudaFree(d_apad);
    cudaFree(d_brev);
    cudaFree(d_c);
    return fail;
}

template<int S, int TB>
static double bench_tb_gpupack(int N, int n_iter)
{
    int n=HQC_N, n_words_32=HQC_U32, K_CHUNKS=(n+255)/256, OUT_TILES=(n+127)/128, pad_words=compute_pad_words(n);
    uint32_t* h_a32=(uint32_t*)calloc((size_t)N*n_words_32,4);
    uint32_t* h_b32=(uint32_t*)calloc((size_t)N*n_words_32,4);
    uint64_t ba[HQC_U64], bb[HQC_U64];
    for (int p=0;p<N;p++) {
        generate_canonical_input(ba,bb,0xfade + p);
        u64_to_u32(h_a32+(size_t)p*n_words_32,ba,HQC_U64);
        u64_to_u32(h_b32+(size_t)p*n_words_32,bb,HQC_U64);
        if (n&31) { h_a32[(size_t)p*n_words_32+n_words_32-1]&=(1u<<(n&31))-1u;
                    h_b32[(size_t)p*n_words_32+n_words_32-1]&=(1u<<(n&31))-1u; }
    }
    uint32_t *d_a32,*d_b32,*d_apad,*d_brev,*d_c;
    CHECK(cudaMalloc(&d_a32,(size_t)N*n_words_32*4));
    CHECK(cudaMalloc(&d_b32,(size_t)N*n_words_32*4));
    CHECK(cudaMalloc(&d_apad,(size_t)N*pad_words*4));
    CHECK(cudaMalloc(&d_brev,(size_t)N*pad_words*4));
    CHECK(cudaMalloc(&d_c,(size_t)N*n_words_32*4));
    CHECK(cudaMemcpy(d_a32,h_a32,(size_t)N*n_words_32*4,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b32,h_b32,(size_t)N*n_words_32*4,cudaMemcpyHostToDevice));
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t gx;
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    CHECK(cudaMemsetAsync(d_c,0,(size_t)N*n_words_32*4,stream));
    launch_pack(d_apad,d_brev,d_a32,d_b32,n,n_words_32,pad_words,N,stream);
    launch_tb<S,TB>(d_c,d_apad,d_brev,n,K_CHUNKS,OUT_TILES,n_words_32,pad_words,N,stream);
    CHECK(cudaStreamEndCapture(stream,&graph));
    CHECK(cudaGraphInstantiate(&gx,graph,nullptr,nullptr,0));
    for (int w=0;w<8;w++) CHECK(cudaGraphLaunch(gx,stream));
    CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t s,e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s,stream);
    for (int it=0;it<n_iter;it++) CHECK(cudaGraphLaunch(gx,stream));
    cudaEventRecord(e,stream);
    cudaEventSynchronize(e);
    float ms=0;
    cudaEventElapsedTime(&ms,s,e);
    double per_us=(double)ms*1000.0/n_iter;
    cudaGraphExecDestroy(gx);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    free(h_a32);
    free(h_b32);
    cudaFree(d_a32);
    cudaFree(d_b32);
    cudaFree(d_apad);
    cudaFree(d_brev);
    cudaFree(d_c);
    return per_us;
}

template<int S, int TB>
static double bench_tb_gpupack_bfix(int N, int n_iter)
{
    int n=HQC_N, n_words_32=HQC_U32, K_CHUNKS=(n+255)/256, OUT_TILES=(n+127)/128, pad_words=compute_pad_words(n);
    uint32_t* h_a32=(uint32_t*)calloc((size_t)N*n_words_32,4);
    uint32_t* h_b32=(uint32_t*)calloc((size_t)N*n_words_32,4);
    uint64_t ba[HQC_U64], bb[HQC_U64];
    for (int p=0;p<N;p++) {
        generate_canonical_input(ba,bb,0xfade + p);
        u64_to_u32(h_a32+(size_t)p*n_words_32,ba,HQC_U64);
        u64_to_u32(h_b32+(size_t)p*n_words_32,bb,HQC_U64);
        if (n&31) { h_a32[(size_t)p*n_words_32+n_words_32-1]&=(1u<<(n&31))-1u;
                    h_b32[(size_t)p*n_words_32+n_words_32-1]&=(1u<<(n&31))-1u; }
    }
    uint32_t *d_a32,*d_b32,*d_apad,*d_brev,*d_c;
    CHECK(cudaMalloc(&d_a32,(size_t)N*n_words_32*4));
    CHECK(cudaMalloc(&d_b32,(size_t)N*n_words_32*4));
    CHECK(cudaMalloc(&d_apad,(size_t)N*pad_words*4));
    CHECK(cudaMalloc(&d_brev,(size_t)N*pad_words*4));
    CHECK(cudaMalloc(&d_c,(size_t)N*n_words_32*4));
    CHECK(cudaMemcpy(d_a32,h_a32,(size_t)N*n_words_32*4,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b32,h_b32,(size_t)N*n_words_32*4,cudaMemcpyHostToDevice));
    launch_pack(d_apad,d_brev,d_a32,d_b32,n,n_words_32,pad_words,N,0);
    CHECK(cudaDeviceSynchronize());
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t gx;
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    CHECK(cudaMemsetAsync(d_c,0,(size_t)N*n_words_32*4,stream));
    launch_pack_a(d_apad,d_a32,n,n_words_32,pad_words,N,stream);
    launch_tb<S,TB>(d_c,d_apad,d_brev,n,K_CHUNKS,OUT_TILES,n_words_32,pad_words,N,stream);
    CHECK(cudaStreamEndCapture(stream,&graph));
    CHECK(cudaGraphInstantiate(&gx,graph,nullptr,nullptr,0));
    for (int w=0;w<8;w++) CHECK(cudaGraphLaunch(gx,stream));
    CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t s,e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s,stream);
    for (int it=0;it<n_iter;it++) CHECK(cudaGraphLaunch(gx,stream));
    cudaEventRecord(e,stream);
    cudaEventSynchronize(e);
    float ms=0;
    cudaEventElapsedTime(&ms,s,e);
    double per_us=(double)ms*1000.0/n_iter;
    cudaGraphExecDestroy(gx);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    free(h_a32);
    free(h_b32);
    cudaFree(d_a32);
    cudaFree(d_b32);
    cudaFree(d_apad);
    cudaFree(d_brev);
    cudaFree(d_c);
    return per_us;
}

#include <chrono>

template<int S, int TB>
static void profile_one(int N) {
    int n = HQC_N, n_words_32 = HQC_U32, K_CHUNKS = (n+255)/256, OUT_TILES = (n+127)/128;
    int pad_words = compute_pad_words(n);
    uint32_t* h_a = (uint32_t*)calloc((size_t)N*pad_words, 4);
    uint32_t* h_b = (uint32_t*)calloc((size_t)N*pad_words, 4);
    uint32_t* h32a = (uint32_t*)calloc(n_words_32, 4);
    uint32_t* h32b = (uint32_t*)calloc(n_words_32, 4);
    uint64_t ba[HQC_U64], bb[HQC_U64];
    for (int p = 0; p < N; p++) {
        generate_canonical_input(ba, bb, 0xfade + p);
        u64_to_u32(h32a, ba, HQC_U64);
        u64_to_u32(h32b, bb, HQC_U64);
        if (n & 31) { h32a[n_words_32-1] &= (1u<<(n&31))-1u; h32b[n_words_32-1] &= (1u<<(n&31))-1u; }
        build_a_pad(h_a + (size_t)p*pad_words, h32a, n, n_words_32);
        build_b_rev_pad(h_b + (size_t)p*pad_words, h32b, n);
    }
    free(h32a);
    free(h32b);
    uint32_t *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, (size_t)N*pad_words*4));
    CHECK(cudaMalloc(&d_b, (size_t)N*pad_words*4));
    CHECK(cudaMalloc(&d_c, (size_t)N*n_words_32*4));
    CHECK(cudaMemcpy(d_a, h_a, (size_t)N*pad_words*4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, (size_t)N*pad_words*4, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_c, 0, (size_t)N*n_words_32*4));
    launch_tb<S, TB>(d_c, d_a, d_b, n, K_CHUNKS, OUT_TILES, n_words_32, pad_words, N, 0);
    CHECK(cudaDeviceSynchronize());
    free(h_a);
    free(h_b);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}

#ifndef HQC_TB_NO_MAIN
static void bench_host_pack(int N, int reps, double* a_us, double* brev_us, double* unpack_us) {
    int n = HQC_N, n_words_32 = HQC_U32, pad_words = compute_pad_words(n);
    uint32_t* h_a   = (uint32_t*)calloc((size_t)N*pad_words, 4);
    uint32_t* h_b   = (uint32_t*)calloc((size_t)N*pad_words, 4);
    uint64_t* c64   = (uint64_t*)calloc((size_t)N*HQC_U64, 8);
    uint32_t* c32   = (uint32_t*)calloc((size_t)N*n_words_32, 4);
    uint32_t* in_a  = (uint32_t*)calloc((size_t)N*n_words_32, 4);
    uint32_t* in_b  = (uint32_t*)calloc((size_t)N*n_words_32, 4);
    uint32_t h32a[HQC_U32], h32b[HQC_U32];
    uint64_t ba[HQC_U64], bb[HQC_U64];
    for (int p = 0; p < N; p++) {
        generate_canonical_input(ba, bb, 0xfade + p);
        u64_to_u32(h32a, ba, HQC_U64);
        u64_to_u32(h32b, bb, HQC_U64);
        memcpy(in_a + (size_t)p*n_words_32, h32a, n_words_32*4);
        memcpy(in_b + (size_t)p*n_words_32, h32b, n_words_32*4);
    }
    using clk = std::chrono::high_resolution_clock;
    double ba_ = 1e18, bb_ = 1e18, bup = 1e18;
    for (int r = 0; r < reps; r++) {
        auto t0 = clk::now();
        for (int p = 0; p < N; p++)
            build_a_pad(h_a + (size_t)p*pad_words, in_a + (size_t)p*n_words_32, n, n_words_32);
        auto t1 = clk::now();
        for (int p = 0; p < N; p++)
            build_b_rev_pad(h_b + (size_t)p*pad_words, in_b + (size_t)p*n_words_32, n);
        auto t2 = clk::now();
        for (int p = 0; p < N; p++)
            u32_to_u64(c64 + (size_t)p*HQC_U64, c32 + (size_t)p*n_words_32, HQC_U64, n_words_32);
        auto t3 = clk::now();
        double da = std::chrono::duration<double, std::micro>(t1-t0).count();
        double db = std::chrono::duration<double, std::micro>(t2-t1).count();
        double up = std::chrono::duration<double, std::micro>(t3-t2).count();
        if (da < ba_) ba_ = da;
        if (db < bb_) bb_ = db;
        if (up < bup) bup = up;
    }
    *a_us = ba_; *brev_us = bb_; *unpack_us = bup;
    free(h_a);
    free(h_b);
    free(c64);
    free(c32);
    free(in_a);
    free(in_b);
}

int main(int argc, char** argv)
{
    setbuf(stdout, NULL);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    if (argc >= 5 && strcmp(argv[1], "prof") == 0) {
        int S = atoi(argv[2]), TB = atoi(argv[3]), N = atoi(argv[4]);
        if      (S==2  && TB==8) profile_one<2,8>(N);
        else if (S==14 && TB==1) profile_one<14,1>(N);
        else if (S==4  && TB==4) profile_one<4,4>(N);
        else if (S==2  && TB==4) profile_one<2,4>(N);
        else { fprintf(stderr, "prof: unsupported (S=%d,TB=%d)\n", S, TB); return 2; }
        return 0;
    }

    printf("GPU: %s sm_%d%d  SMs=%d\n", prop.name, prop.major, prop.minor,
        prop.multiProcessorCount);
    printf("HQC-5 [6] BMMA TB-amortized independent throughput, n=%d\n", HQC_N);
    printf("  reuse 1: output-tile batching, A shared across the K chunks of a tile\n");
    printf("  reuse 2: the upper half of B is reused by the next output tile\n");
    printf("==========================================================\n");

    int n_iter = (argc > 1) ? atoi(argv[1]) : 500;

    int fail = 0;
    fail += verify_tb<2, 4>(4, 1);
    fail += verify_tb<4, 4>(8, 1);
    fail += verify_tb<2, 8>(8, 1);
    fail += verify_tb<14, 1>(1, 1);
    fail += verify_gpupack<2, 8>(4, 1);
    if (fail) { fprintf(stderr, "*** Verify failed.\n"); return 1; }
    printf("==========================================================\n");

    printf("Sweep: best (S, TB) per N\n");
    printf("----------------------------------------------------------\n");
    printf("  S   TB   N        wall(us)    per-poly(us)  Mops/s\n");
    struct C { int S, TB, N; const char* tag; };
    C cfgs[] = {
        {14, 1, 1,    "N=1 latency corner (S=14,TB=1) instance"},
        {4, 4, 16,    ""},
        {4, 4, 32,    ""},
        {4, 4, 64,    "★ N=64 sweet spot"},
        {4, 4, 128,   ""},
        {2, 8, 128,   "★ N=128 sweet spot"},
        {2, 4, 256,   ""},
        {2, 8, 256,   "★ N=256 sweet spot"},
        {2, 8, 1024,  "★ N=1024 throughput peak"},
        {2, 8, 4096,  ""},
    };
    for (int i = 0; i < (int)(sizeof(cfgs) / sizeof(cfgs[0])); i++) {
        C& c = cfgs[i];
        double us = -1;
        if (c.S == 14 && c.TB == 1) us = bench_tb<14, 1>(c.N, n_iter);
        else if (c.S == 4 && c.TB == 4) us = bench_tb<4, 4>(c.N, n_iter);
        else if (c.S == 2 && c.TB == 4) us = bench_tb<2, 4>(c.N, n_iter);
        else if (c.S == 2 && c.TB == 8) us = bench_tb<2, 8>(c.N, n_iter);
        if (us < 0) continue;
        printf("  %-3d %-4d %-6d  %10.2f  %10.4f  %7.3f  %s\n",
            c.S, c.TB, c.N, us, us / c.N, (double)c.N / us, c.tag);
    }

    printf("\n[Table P] host pack/unpack (us, best of 5) — BMMA pre/post, excl. data copy\n");
    printf("  N        a_pad(us)   b_rev(us)   unpack(us)   pack_total(us)\n");
    int NsP[] = {1, 16, 64, 256, 1024, 4096, 16384};
    for (int j = 0; j < (int)(sizeof(NsP)/sizeof(NsP[0])); j++) {
        double pa, pb, up;
        bench_host_pack(NsP[j], 5, &pa, &pb, &up);
        printf("  %-6d  %10.2f  %10.2f  %10.2f  %12.2f\n", NsP[j], pa, pb, up, pa+pb);
    }

    printf("\n[Table Q] GPU-pack compute-e2e (S=2,TB=8) — pack(GPU)+kernel, excl. copy\n");
    printf("  N       kernel-only  gpupack-full  gpupack-bfix   Mops-full  Mops-bfix\n");
    int NsQ[] = {1, 16, 64, 256, 1024, 4096, 16384};
    for (int j = 0; j < (int)(sizeof(NsQ)/sizeof(NsQ[0])); j++) {
        int N = NsQ[j];
        double ko = bench_tb<2,8>(N, n_iter);
        double ef = bench_tb_gpupack<2,8>(N, n_iter);
        double eb = bench_tb_gpupack_bfix<2,8>(N, n_iter);
        printf("  %-6d  %11.2f  %12.2f  %12.2f  %9.3f  %9.3f\n",
            N, ko, ef, eb, (double)N/ef, (double)N/eb);
    }

    printf("\n[Table R] GPU-pack compute-e2e (S=14,TB=1 latency corner) — pack(GPU)+kernel, excl. copy\n");
    printf("  N       kernel-only  gpupack-full   Mops-full\n");
    int NsR[] = {1, 16, 64, 256, 1024, 4096, 16384};
    for (int j = 0; j < (int)(sizeof(NsR)/sizeof(NsR[0])); j++) {
        int N = NsR[j];
        double ko = bench_tb<14,1>(N, n_iter);
        double ef = bench_tb_gpupack<14,1>(N, n_iter);
        printf("  %-6d  %11.2f  %12.2f  %9.3f\n", N, ko, ef, (double)N/ef);
    }

    { int Ns[]={1,16,64,256,1024,4096,16384};
      for (int q=0;q<7;q++){ int N=Ns[q];
        double t8 = bench_tb_gpupack<2,8>(N, n_iter) / N;
        double t1 = bench_tb_gpupack<14,1>(N, n_iter) / N;
        double best = (t8 < t1) ? t8 : t1;
        printf("SWEEP %d %.4f %.0f\n", N, best, 1e6/best); } }
    return 0;
}
#endif
