#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>

static const int M = 16, N = 8, K = 256, K_WORDS = K / 32;

__device__ __forceinline__
void mma_b1_and_popc(const uint32_t (&A)[4], const uint32_t (&B)[2], int32_t (&D)[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(D[0]), "+r"(D[1]), "+r"(D[2]), "+r"(D[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
}

/* Fragment layout is fixed by the PTX ISA: g = lane/4 picks the row of A and the column of B, t = lane%4 picks the 32-bit word along K. */
__global__ void one_mma(const uint32_t *A_bits, const uint32_t *B_bits, int32_t *D_out)
{
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;

    uint32_t A[4] = { A_bits[ g      * K_WORDS + t    ],
                      A_bits[(g + 8) * K_WORDS + t    ],
                      A_bits[ g      * K_WORDS + 4 + t],
                      A_bits[(g + 8) * K_WORDS + 4 + t] };
    uint32_t B[2] = { B_bits[g * K_WORDS + t], B_bits[g * K_WORDS + 4 + t] };
    int32_t  D[4] = { 0, 0, 0, 0 };

    mma_b1_and_popc(A, B, D);

    D_out[ g      * N + 2 * t    ] = D[0];
    D_out[ g      * N + 2 * t + 1] = D[1];
    D_out[(g + 8) * N + 2 * t    ] = D[2];
    D_out[(g + 8) * N + 2 * t + 1] = D[3];
}

static void reference(const uint32_t *A, const uint32_t *B, int32_t *D)
{
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            int sum = 0;
            for (int w = 0; w < K_WORDS; w++)
                sum += __builtin_popcount(A[r * K_WORDS + w] & B[c * K_WORDS + w]);
            D[r * N + c] = sum;
        }
}

static void print_bits(const char *label, const uint32_t *row)
{
    printf("  %s", label);
    for (int w = 0; w < 4; w++) printf(" %08x", row[w]);
    printf(" ...\n");
}

int main(void)
{
    uint32_t hA[M * K_WORDS], hB[N * K_WORDS];
    int32_t  hD[M * N], hRef[M * N];

    srand(7);
    for (int i = 0; i < M * K_WORDS; i++) hA[i] = ((uint32_t)rand() << 16) ^ (uint32_t)rand();
    for (int i = 0; i < N * K_WORDS; i++) hB[i] = ((uint32_t)rand() << 16) ^ (uint32_t)rand();
    reference(hA, hB, hRef);

    uint32_t *dA, *dB;
    int32_t *dD;
    cudaMalloc(&dA, sizeof hA);
    cudaMalloc(&dB, sizeof hB);
    cudaMalloc(&dD, sizeof hD);
    cudaMemcpy(dA, hA, sizeof hA, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, sizeof hB, cudaMemcpyHostToDevice);

    one_mma<<<1, 32>>>(dA, dB, dD);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n(the instruction needs sm_80 or newer)\n", cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(hD, dD, sizeof hD, cudaMemcpyDeviceToHost);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("INT1 tensor-core example - mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc\n");
    printf("Device: %s (sm_%d%d)\n\n", prop.name, prop.major, prop.minor);

    printf("OPERATION\n");
    printf("  A : %d x %d bits   (row-major, %d words of 32 bits per row)\n", M, K, K_WORDS);
    printf("  B : %d x %d bits   (column-major, %d words of 32 bits per column)\n", K, N, K_WORDS);
    printf("  D : %d x %d int32,  D[r][c] = popcount( A[r][*] AND B[*][c] )\n", M, N);
    printf("  One warp of 32 lanes issues a single instruction and produces all %d accumulators.\n\n", M * N);

    printf("INPUT (pseudo-random, srand(7); first 4 of %d words shown)\n", K_WORDS);
    print_bits("A row 0    :", hA);
    print_bits("A row 1    :", hA + K_WORDS);
    print_bits("B column 0 :", hB);
    print_bits("B column 1 :", hB + K_WORDS);

    printf("\nOUTPUT  D[r][c], each value a popcount in 0..%d\n", K);
    printf("        GPU tensor core                   host popcount(A[r] AND B[c])\n");
    printf("        c0  c1  c2  c3  c4  c5  c6  c7    c0  c1  c2  c3  c4  c5  c6  c7\n");
    for (int r = 0; r < M; r++) {
        printf("  r=%-2d ", r);
        for (int c = 0; c < N; c++) printf(" %3d", hD[r * N + c]);
        printf("   ");
        for (int c = 0; c < N; c++) printf(" %3d", hRef[r * N + c]);
        printf("\n");
    }

    int mismatches = 0, first_bad = -1;
    for (int i = 0; i < M * N; i++)
        if (hD[i] != hRef[i]) { if (first_bad < 0) first_bad = i; mismatches++; }

    printf("\nCHECK against the host reference popcount(A[r] AND B[c])\n");
    if (mismatches == 0)
        printf("  %d of %d accumulators match  ->  ALL MATCH\n", M * N, M * N);
    else
        printf("  %d of %d differ  ->  MISMATCH, first at r=%d c=%d: gpu=%d cpu=%d\n",
               mismatches, M * N, first_bad / N, first_bad % N, hD[first_bad], hRef[first_bad]);
    printf("  GF(2) reading: the coefficient is the parity, so D[0][0] = %d gives bit %d.\n",
           hD[0], hD[0] & 1);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dD);
    return mismatches;
}
