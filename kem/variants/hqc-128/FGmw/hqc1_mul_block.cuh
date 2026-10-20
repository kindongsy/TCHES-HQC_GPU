
#ifndef HQC1_MUL_BLOCK_CUH
#define HQC1_MUL_BLOCK_CUH

#include "gft_mul_vi.cu"
#include "btfy_ffft.cu"
#include "bitconversion.cu"
#include "encode.cu"
#include "gfmul_fft.cu"
#include "karat_mult.cuh"
#include "karat_mult_r16.cuh"

#define HQC1_MUL_INPUT_U64   280

#define HQC1B_W0_WS_U64        2192
#define HQC1B_PREP_A_TMP2_U64  512
#define HQC1B_PREP_B_SCR1_U64  512
#define HQC1B_PREP_B_SCR2_U64  512
#define HQC1B_W_HELP_U64       384
#define HQC1B_HELPER_TOTAL     (3 * HQC1B_W_HELP_U64)
#define HQC1B_EDGE_TOTAL       72
#define HQC1_MUL_BLK_WS_U64    (HQC1B_W0_WS_U64 + HQC1B_PREP_A_TMP2_U64 \
                                + HQC1B_PREP_B_SCR1_U64 + HQC1B_PREP_B_SCR2_U64 \
                                + HQC1B_HELPER_TOTAL + HQC1B_EDGE_TOTAL)

__device__ static const int HQC1B_CROSS_T_START[4] = {0, 3, 6, 8};
__device__ static const int HQC1B_CROSS_N_ITER[4]  = {3, 3, 2, 2};

/* Block-cooperative  c_out = a * b mod (X^17669 - 1). */
__device__ inline void hqc1_vect_mul_block(uint64_t *s_workspace, uint64_t *c_out,
                                           const uint64_t *a, const uint64_t *b) {
    const unsigned lane          = threadIdx.x & 31u;
    const unsigned warp_in_block = threadIdx.x >> 5;

    uint64_t *ws_w0       = s_workspace;
    uint64_t *c_unreduced = ws_w0;
    uint64_t *tmp0_w0     = ws_w0 + 560;
    uint64_t *tmp1_w0     = ws_w0 + 608;
    uint32_t *a_u32       = (uint32_t *)(ws_w0 + 656);
    uint32_t *b_u32       = (uint32_t *)(ws_w0 + 1168);
    uint32_t *d_scratch_a = (uint32_t *)(ws_w0 + 1680);

    size_t off = HQC1B_W0_WS_U64;
    uint32_t *prep_a_tmp2 = (uint32_t *)(s_workspace + off);
    off += HQC1B_PREP_A_TMP2_U64;
    uint32_t *d_scratch_b = (uint32_t *)(s_workspace + off);
    off += HQC1B_PREP_B_SCR1_U64;
    uint32_t *prep_b_tmp2 = (uint32_t *)(s_workspace + off);
    off += HQC1B_PREP_B_SCR2_U64;
    uint64_t *helper      = s_workspace + off;
    off += HQC1B_HELPER_TOTAL;
    uint64_t *edge_bufs   = s_workspace + off;

    if (warp_in_block == 0)
        for (int i = (int)lane; i < 560; i += 32) c_unreduced[i] = 0ULL;
    __syncthreads();

    if (warp_in_block == 0)
        bmul2_2048_to_4096_prepare_warp(a_u32, (const uint8_t *)a, d_scratch_a, prep_a_tmp2);
    else if (warp_in_block == 2)
        bmul2_2048_to_4096_prepare_warp(b_u32, (const uint8_t *)b, d_scratch_b, prep_b_tmp2);
    __syncthreads();

    if (warp_in_block == 0)
        bmul2_2048_to_4096_mul_warp((uint8_t *)c_unreduced, a_u32, b_u32, d_scratch_a);

    if (warp_in_block == 0) {
        const uint64_t *a_rem = a + 256, *b_rem = b + 256;
        uint64_t *karat_ws_w0 = (uint64_t *)d_scratch_a;
        karat_mult_1536_r16_warp(c_unreduced + 512, a_rem, b_rem, karat_ws_w0);
    }

    __syncthreads();
    {
        const uint64_t *a_poly = a, *b_poly = b;
        const uint64_t *a_rem  = a + 256, *b_rem = b + 256;
        const unsigned w  = warp_in_block;
        const int t_start = HQC1B_CROSS_T_START[w];
        const int n_iter  = HQC1B_CROSS_N_ITER[w];

        uint64_t *my_tmp0, *my_tmp1, *my_karat_ws;
        if (w == 0) {
            my_tmp0 = tmp0_w0;
            my_tmp1 = tmp1_w0;
            my_karat_ws = (uint64_t *)d_scratch_a;
        } else {
            const int slot = w - 1;
            my_tmp0     = helper + slot * HQC1B_W_HELP_U64 + 0;
            my_tmp1     = helper + slot * HQC1B_W_HELP_U64 + 48;
            my_karat_ws = helper + slot * HQC1B_W_HELP_U64 + 96;
        }
        uint64_t *my_edge = (w == 0) ? nullptr : (edge_bufs + (w - 1) * 24);

        for (int dt = 0; dt < n_iter; dt++) {
            int t = t_start + dt;
            int i = t * 24;
            karat_mult_1536_r16_dual_warp(my_tmp0, a_poly + i, b_rem,
                                          my_tmp1, b_poly + i, a_rem, my_karat_ws);
            const bool first_iter_of_warp = (dt == 0);
            for (unsigned j = lane; j < 48; j += 32) {
                uint64_t v = my_tmp0[j] ^ my_tmp1[j];
                if (w > 0 && first_iter_of_warp && j < 24) my_edge[j] = v;
                else c_unreduced[256 + i + j] ^= v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    if (warp_in_block == 0) {
        for (unsigned j = lane; j < 24; j += 32) c_unreduced[256 +  72 + j] ^= edge_bufs[0 * 24 + j];
        for (unsigned j = lane; j < 24; j += 32) c_unreduced[256 + 144 + j] ^= edge_bufs[1 * 24 + j];
        for (unsigned j = lane; j < 24; j += 32) c_unreduced[256 + 192 + j] ^= edge_bufs[2 * 24 + j];
    }
    __syncthreads();

    if (warp_in_block == 0) {
        const uint64_t *a_poly = a, *b_poly = b;
        const uint64_t *a_rem  = a + 256, *b_rem = b + 256;
        uint64_t *karat_ws_w0  = (uint64_t *)d_scratch_a;

        {
            const int i = 240;
            karat_mult_1024_r16_pair_warp(tmp0_w0, a_poly + i, b_rem,
                                          tmp1_w0, b_poly + i, a_rem, karat_ws_w0);
            if (lane < 32) c_unreduced[256 + i + lane] ^= tmp0_w0[lane] ^ tmp1_w0[lane];
            __syncwarp();
        }
        {
            const uint64_t *a_h = a_poly + 240, *b_h = b_poly + 240;
            const uint64_t *a_rem2 = a_rem + 16, *b_rem2 = b_rem + 16;
            uint64_t *out_a0 = tmp0_w0, *out_b0 = tmp0_w0 + 16, *out_a1 = tmp0_w0 + 32, *out_b1 = tmp1_w0;
            karat_mult_512_r16_quad_warp(out_a0, a_h + 0, b_rem2, out_b0, b_h + 0, a_rem2,
                                         out_a1, a_h + 8, b_rem2, out_b1, b_h + 8, a_rem2, karat_ws_w0);
            if (lane < 24) {
                uint64_t v = 0;
                if (lane < 16) v ^= out_a0[lane] ^ out_b0[lane];
                if (lane >= 8) { int l2 = lane - 8; v ^= out_a1[l2] ^ out_b1[l2]; }
                c_unreduced[512 + lane] ^= v;
            }
            __syncwarp();
        }
        {
            const int vec_n = 277, shift = 17669 & 0x3F, inv_shift = 64 - shift;
            for (int i = (int)lane; i < vec_n; i += 32) {
                int high_idx = i + vec_n - 1;
                uint64_t r     = c_unreduced[high_idx] >> shift;
                uint64_t carry = c_unreduced[high_idx + 1] << inv_shift;
                uint64_t v = c_unreduced[i] ^ r ^ carry;
                if (i == vec_n - 1) v &= (1ULL << (17669 % 64)) - 1;
                c_out[i] = v;
            }
        }
        __syncwarp();
    }
    __syncthreads();
}

#endif
