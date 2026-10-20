#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>
#include "hqc1_bmma_resident.cu"

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
static int dcmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static double wall_ms(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec*1e3+(double)t.tv_nsec*1e-6;}

static uint8_t *g_seeds,*g_pk,*g_sk,*g_m,*g_salt,*g_ck,*g_K, *g_kpseed,*g_sigma,*g_Ktheta,*g_hashek,*g_salt2;
static uint64_t *V[16];
static uint64_t *g_mprime;
static BmmaScratch g_sc;
static uint8_t *h_seeds,*h_pk,*h_sk,*h_m,*h_salt,*h_ck,*h_K;
#define GB(n) (((n)+KEM_BLOCK-1)/KEM_BLOCK)

template<int S,int TB> static void run_keygen(int N){
    hqc1_bmma_kg_p0_warp<<<(N+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*ENW_WS_U64*8>>>(V[0],V[1],V[2],g_kpseed,g_sigma,g_seeds,N);
    bmma_mul_dev<S,TB>(V[3],V[0],V[1],N,&g_sc);
    hqc1_bmma_kg_p1_warp<<<(N+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*KGT_PERWARP_U64*8>>>(g_pk,g_sk,V[3],V[2],g_kpseed,g_sigma,g_seeds,N);
}
template<int S,int TB> static void run_encaps(int N){
    hqc1_bmma_en_p0_warp<<<(N+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*ENW_WS_U64*8>>>(V[0],V[1],V[2],V[3],V[4],V[5],g_K,g_pk,g_m,g_salt,N);
    bmma_mul_dev<S,TB>(V[6],V[3],V[0],N,&g_sc);
    bmma_mul_dev<S,TB>(V[7],V[3],V[1],N,&g_sc);
    hqc1_bmma_en_p1_warp<<<(N+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,0>>>(g_ck,V[6],V[7],V[2],V[4],V[5],g_salt,N);
}
template<int S,int TB> static void run_decaps(int N){
    hqc1_bmma_dc_p0_warp<<<(N+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,0>>>(V[0],V[1],V[2],g_salt2,g_ck,g_sk,N);
    bmma_mul_dev<S,TB>(V[3],V[0],V[1],N,&g_sc);
    hqc1_bmma_dc_p1_warp<<<(N+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*DCW_PERWARP_U64*8>>>(V[4],V[5],V[6],V[7],V[8],g_mprime,g_Ktheta,g_hashek,V[3],V[2],g_sk,g_salt2,N);
    bmma_mul_dev<S,TB>(V[9], V[7],V[4],N,&g_sc);
    bmma_mul_dev<S,TB>(V[10],V[7],V[5],N,&g_sc);
    hqc1_bmma_dc_p2_warp<<<(N+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*DP2_PERWARP_U64*8>>>(g_K,V[9],V[10],V[6],V[8],g_mprime,V[1],V[2],g_salt2,g_Ktheta,g_hashek,g_sk,N);
}
/* ci: 0=S2,TB8 (throughput) ; 3=S14,TB1 (latency) */
static void run(int op,int ci,int N){
    if(op==0){ if(ci==0)run_keygen<2,8>(N); else run_keygen<14,1>(N); }
    else if(op==1){ if(ci==0)run_encaps<2,8>(N); else run_encaps<14,1>(N); }
    else { if(ci==0)run_decaps<2,8>(N); else run_decaps<14,1>(N); }
}
static void e2e(int op,int ci,int N){
    if(op==0){ CK(cudaMemcpy(g_seeds,h_seeds,(size_t)N*SEED_BYTES,cudaMemcpyHostToDevice)); run(0,ci,N);
               CK(cudaMemcpy(h_pk,g_pk,(size_t)N*PUBLIC_KEY_BYTES,cudaMemcpyDeviceToHost));
               CK(cudaMemcpy(h_sk,g_sk,(size_t)N*SECRET_KEY_BYTES,cudaMemcpyDeviceToHost));
               }
    else if(op==1){ CK(cudaMemcpy(g_pk,h_pk,(size_t)N*PUBLIC_KEY_BYTES,cudaMemcpyHostToDevice)); CK(cudaMemcpy(g_m,h_m,(size_t)N*PARAM_SECURITY_BYTES,cudaMemcpyHostToDevice)); CK(cudaMemcpy(g_salt,h_salt,(size_t)N*SALT_BYTES,cudaMemcpyHostToDevice));
               run(1,ci,N);
               CK(cudaMemcpy(h_ck,g_ck,(size_t)N*CIPHERTEXT_BYTES,cudaMemcpyDeviceToHost));
               CK(cudaMemcpy(h_K,g_K,(size_t)N*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost));
               }
    else { CK(cudaMemcpy(g_ck,h_ck,(size_t)N*CIPHERTEXT_BYTES,cudaMemcpyHostToDevice)); CK(cudaMemcpy(g_sk,h_sk,(size_t)N*SECRET_KEY_BYTES,cudaMemcpyHostToDevice));
           run(2,ci,N);
           CK(cudaMemcpy(h_K,g_K,(size_t)N*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost));
           }
}

int main(void){
    cudaDeviceProp pr;
    int dev;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&pr,dev);
    const int maxN=16384, ROUNDS=9;
    const int MPW=(PARAM_SECURITY_BYTES+7)/8;
    CK(cudaMalloc(&g_seeds,(size_t)maxN*SEED_BYTES));
    CK(cudaMalloc(&g_pk,(size_t)maxN*PUBLIC_KEY_BYTES));
    CK(cudaMalloc(&g_sk,(size_t)maxN*SECRET_KEY_BYTES));
    CK(cudaMalloc(&g_m,(size_t)maxN*PARAM_SECURITY_BYTES));
    CK(cudaMalloc(&g_salt,(size_t)maxN*SALT_BYTES));
    CK(cudaMalloc(&g_ck,(size_t)maxN*CIPHERTEXT_BYTES));
    CK(cudaMalloc(&g_K,(size_t)maxN*SHARED_SECRET_BYTES));
    CK(cudaMalloc(&g_kpseed,(size_t)maxN*2*SEED_BYTES));
    CK(cudaMalloc(&g_sigma,(size_t)maxN*PARAM_SECURITY_BYTES));
    CK(cudaMalloc(&g_Ktheta,(size_t)maxN*(SHARED_SECRET_BYTES+SEED_BYTES)));
    CK(cudaMalloc(&g_hashek,(size_t)maxN*SEED_BYTES));
    CK(cudaMalloc(&g_salt2,(size_t)maxN*SALT_BYTES));
    CK(cudaMalloc(&g_mprime,(size_t)maxN*MPW*8));
    for(int i=0;i<16;i++) CK(cudaMalloc(&V[i],(size_t)maxN*BV*8));
    bmma_scratch_alloc(&g_sc,maxN);
    CK(cudaMallocHost(&h_seeds,(size_t)maxN*SEED_BYTES));
    CK(cudaMallocHost(&h_pk,(size_t)maxN*PUBLIC_KEY_BYTES));
    CK(cudaMallocHost(&h_sk,(size_t)maxN*SECRET_KEY_BYTES));
    CK(cudaMallocHost(&h_m,(size_t)maxN*PARAM_SECURITY_BYTES));
    CK(cudaMallocHost(&h_salt,(size_t)maxN*SALT_BYTES));
    CK(cudaMallocHost(&h_ck,(size_t)maxN*CIPHERTEXT_BYTES));
    CK(cudaMallocHost(&h_K,(size_t)maxN*SHARED_SECRET_BYTES));
    memset(h_seeds,0x5a,(size_t)maxN*SEED_BYTES);
    memset(h_m,0x3c,(size_t)maxN*PARAM_SECURITY_BYTES);
    memset(h_salt,0x77,(size_t)maxN*SALT_BYTES);
    CK(cudaMemcpy(g_seeds,h_seeds,(size_t)maxN*SEED_BYTES,cudaMemcpyHostToDevice));
    run_keygen<2,8>(maxN);
    CK(cudaDeviceSynchronize());
    run_encaps<2,8>(maxN);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_pk,g_pk,(size_t)maxN*PUBLIC_KEY_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sk,g_sk,(size_t)maxN*SECRET_KEY_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ck,g_ck,(size_t)maxN*CIPHERTEXT_BYTES,cudaMemcpyDeviceToHost));

    int Ns[]={1,256,1024,4096,16384};
    const int NN=5;
    const char* opn[3]={"keygen","encaps","decaps"};
    const char* cn[2]={"S2TB8","S14TB1"};
    int cis[2]={0,1};
    cudaEvent_t e0,e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for(int w=0;w<30;w++){ e2e(2,0,4096); } CK(cudaDeviceSynchronize());
    printf("=== BMMAw HQC-128 END-TO-END (host+device, wall, pinned)  GPU=%s ===\n",pr.name);
    printf("%-7s %-7s %7s %11s %11s %11s %13s\n","op","cfg","N","e2e_ms","ker_ms","xfer_ms","e2e_us/op");
    for(int op=0;op<3;op++) for(int c=0;c<2;c++){ int ci=cis[c];
        for(int ni=0;ni<NN;ni++){ int N=Ns[ni];
            double *te=(double*)malloc(ROUNDS*sizeof(double)),*tk=(double*)malloc(ROUNDS*sizeof(double));
            for(int r=0;r<ROUNDS;r++){ CK(cudaDeviceSynchronize());
                double a=wall_ms();
                e2e(op,ci,N);
                CK(cudaDeviceSynchronize());
                double b=wall_ms();
                te[r]=b-a;
                CK(cudaEventRecord(e0));
                run(op,ci,N);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float km=0;
                CK(cudaEventElapsedTime(&km,e0,e1));
                tk[r]=km;
                }
            qsort(te,ROUNDS,sizeof(double),dcmp);
            qsort(tk,ROUNDS,sizeof(double),dcmp);
            printf("%-7s %-7s %7d %11.4f %11.4f %11.4f %13.2f\n",opn[op],cn[c],N,te[ROUNDS/2],tk[ROUNDS/2],te[ROUNDS/2]-tk[ROUNDS/2],te[ROUNDS/2]*1e3/N);
            free(te);
            free(tk);
        }
    }
    return 0;
}
