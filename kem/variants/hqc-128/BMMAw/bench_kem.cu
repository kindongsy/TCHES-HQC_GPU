#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "hqc1_bmma_resident.cu"

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
static int dcmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}

static uint8_t *g_seeds,*g_pk,*g_sk,*g_m,*g_salt,*g_ck,*g_K, *g_kpseed,*g_sigma,*g_Ktheta,*g_hashek,*g_salt2;
static uint64_t *V[16];
static uint64_t *g_mprime;
static BmmaScratch g_sc;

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

enum {NCFG=4};
static const char* cfgname[NCFG]={"S2,TB8","S4,TB4","S8,TB2","S14,TB1"};
static void run(int op,int ci,int N){
    if(op==0){ if(ci==0)run_keygen<2,8>(N); else if(ci==1)run_keygen<4,4>(N); else if(ci==2)run_keygen<8,2>(N); else run_keygen<14,1>(N); }
    else if(op==1){ if(ci==0)run_encaps<2,8>(N); else if(ci==1)run_encaps<4,4>(N); else if(ci==2)run_encaps<8,2>(N); else run_encaps<14,1>(N); }
    else { if(ci==0)run_decaps<2,8>(N); else if(ci==1)run_decaps<4,4>(N); else if(ci==2)run_decaps<8,2>(N); else run_decaps<14,1>(N); }
}

int main(void){
    CK(cudaDeviceSetLimit(cudaLimitStackSize,65536));
    cudaDeviceProp pr;
    int dev;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&pr,dev);
    const int maxN=65536;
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
    CK(cudaMemset(g_seeds,0x5a,(size_t)maxN*SEED_BYTES));
    CK(cudaMemset(g_m,0x3c,(size_t)maxN*PARAM_SECURITY_BYTES));
    CK(cudaMemset(g_salt,0x77,(size_t)maxN*SALT_BYTES));
    run_keygen<2,8>(maxN);
    CK(cudaDeviceSynchronize());
    run_encaps<2,8>(maxN);
    CK(cudaDeviceSynchronize());

    int Ns[]={1,256,1024,4096,8192,16384,32768,65536};
    const int NN=8;
    const int ROUNDS=7;
    for(int w=0;w<30;w++){ run_keygen<2,8>(4096); } CK(cudaDeviceSynchronize());
    printf("=== BMMA GPU-RESIDENT KEM bench (phase pipeline)  GPU=%s  (kernel-only, interleaved ROUNDS=%d) ===\n",pr.name,ROUNDS);
    { int rc=system("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader|head -1"); (void)rc; }

    cudaEvent_t e0,e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const char* opn[3]={"keygen","encaps","decaps"};
    for(int op=0;op<3;op++){
        double *T=(double*)calloc((size_t)NCFG*NN*ROUNDS,sizeof(double));
        int *ok=(int*)calloc((size_t)NCFG*NN,sizeof(int));
        for(int ci=0;ci<NCFG;ci++)for(int ni=0;ni<NN;ni++) ok[ci*NN+ni]=1;
        for(int r=0;r<ROUNDS;r++)for(int ci=0;ci<NCFG;ci++)for(int ni=0;ni<NN;ni++){
            if(!ok[ci*NN+ni]) continue;
            CK(cudaEventRecord(e0));
            run(op,ci,Ns[ni]);
            cudaError_t le=cudaGetLastError();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            if(le!=cudaSuccess){ ok[ci*NN+ni]=0; continue; }
            float ms=0;
            CK(cudaEventElapsedTime(&ms,e0,e1));
            T[((size_t)ci*NN+ni)*ROUNDS+r]=(double)Ns[ni]*1e3/ms;
        }
        printf("\n--- %s : throughput (ops/s), rows=BMMA cfg cols=N ---\n           ",opn[op]);
        for(int ni=0;ni<NN;ni++) printf("%9d",Ns[ni]); printf("\n");
        double best=0;
        int bc=0,bn=0;
        double lat=1e30;
        int lc=0;
        for(int ci=0;ci<NCFG;ci++){
            printf("%-9s",cfgname[ci]);
            for(int ni=0;ni<NN;ni++){
                if(!ok[ci*NN+ni]){ printf("       --"); continue; }
                double *row=&T[((size_t)ci*NN+ni)*ROUNDS];
                qsort(row,ROUNDS,sizeof(double),dcmp);
                double med=row[ROUNDS/2];
                printf("%9.0f",med);
                if(med>best){best=med;bc=ci;bn=Ns[ni];}
                if(Ns[ni]==1){double us=1e6/med; if(us<lat){lat=us;lc=ci;}}
            }
            printf("\n");
        }
        printf("  >>> %s PEAK throughput = %.0f ops/s @ cfg=%s N=%d   |  N=1 latency = %.1f us (cfg=%s)\n",
               opn[op],best,cfgname[bc],bn,lat,cfgname[lc]);
        free(T);
        free(ok);
    }
    return 0;
}
