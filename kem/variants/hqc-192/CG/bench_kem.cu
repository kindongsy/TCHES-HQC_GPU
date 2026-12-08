#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "kem_dev/hqc3_kem_device.cuh"
#include "hqc3_cg_mul_thread.cuh"
#define HQC3_CG_KEM_BODIES_ONLY
#include "hqc3_cg_keygen.cu"
#include "hqc3_cg_encaps.cu"
#include "hqc3_cg_decaps.cu"

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
static int dcmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}

static uint8_t *d_seeds,*d_pk,*d_sk,*d_m,*d_salt,*d_ck,*d_K;

/* Per-op stack cap: 192KB under WSL2, 384KB otherwise; see README for native Linux. */
static size_t host_stack_cap(){
    FILE*f=fopen("/proc/version","r");
    if(!f) return 393216;
    char b[512];
    size_t n=fread(b,1,sizeof(b)-1,f);
    fclose(f);
    b[n<sizeof(b)?n:sizeof(b)-1]=0;
    return (strstr(b,"microsoft")||strstr(b,"Microsoft")||strstr(b,"WSL")) ? 196608 : 393216;
}

static bool launch(int op,int N,int block){
    int grid=(N+block-1)/block;
    if(op==0) hqc3_cg_keygen_kernel<<<grid,block>>>(d_pk,d_sk,d_seeds,N);
    else if(op==1) hqc3_cg_encaps_kernel<<<grid,block>>>(d_ck,d_K,d_pk,d_m,d_salt,N);
    else hqc3_cg_decaps_kernel<<<grid,block>>>(d_K,d_ck,d_sk,N);
    return cudaGetLastError()==cudaSuccess;
}

int main(void){
    CK(cudaDeviceSetLimit(cudaLimitStackSize,196608));
    cudaDeviceProp pr;
    int dev;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&pr,dev);
    const int maxN=16384;
    CK(cudaMalloc(&d_seeds,(size_t)maxN*SEED_BYTES));
    CK(cudaMalloc(&d_pk,(size_t)maxN*PUBLIC_KEY_BYTES));
    CK(cudaMalloc(&d_sk,(size_t)maxN*SECRET_KEY_BYTES));
    CK(cudaMalloc(&d_m,(size_t)maxN*PARAM_SECURITY_BYTES));
    CK(cudaMalloc(&d_salt,(size_t)maxN*SALT_BYTES));
    CK(cudaMalloc(&d_ck,(size_t)maxN*CIPHERTEXT_BYTES));
    CK(cudaMalloc(&d_K,(size_t)maxN*SHARED_SECRET_BYTES));
    CK(cudaMemset(d_seeds,0x5a,(size_t)maxN*SEED_BYTES));
    CK(cudaMemset(d_m,0x3c,(size_t)maxN*PARAM_SECURITY_BYTES));
    CK(cudaMemset(d_salt,0x77,(size_t)maxN*SALT_BYTES));
    launch(0,maxN,128);
    CK(cudaDeviceSynchronize());
    launch(1,maxN,128);
    CK(cudaDeviceSynchronize());

    int blocks[]={32,64,128,256};
    const int NB=4;
    int Ns[]={1,256,1024,2048,4096,8192,16384};
    const int NN=7;
    const int ROUNDS=7;
    for(int w=0;w<40;w++){ launch(0,4096,128); } CK(cudaDeviceSynchronize());
    printf("=== CG GPU-RESIDENT KEM bench  GPU=%s  (kernel-only, interleaved ROUNDS=%d) ===\n",pr.name,ROUNDS);
    { int rc=system("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader|head -1"); (void)rc; }

    cudaEvent_t e0,e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const char* opn[3]={"keygen","encaps","decaps"};
    for(int op=0;op<3;op++){
        cudaFuncAttributes fa;
        if(op==0) CK(cudaFuncGetAttributes(&fa,(const void*)hqc3_cg_keygen_kernel));
        else if(op==1) CK(cudaFuncGetAttributes(&fa,(const void*)hqc3_cg_encaps_kernel));
        else CK(cudaFuncGetAttributes(&fa,(const void*)hqc3_cg_decaps_kernel));
        size_t mrg=(op==2)?12288:2048;
        size_t stk=((size_t)fa.localSizeBytes+mrg+511)/512*512;
        size_t stkcap=host_stack_cap();
        if(stk>stkcap) stk=stkcap;
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 12)
        if(op==2 && stk<131072) stk=131072;
#endif
        CK(cudaDeviceSetLimit(cudaLimitStackSize,stk));
        for(int w=0;w<20;w++){ launch(op,4096,128); } CK(cudaDeviceSynchronize());
        printf("  [%s frame=%zuB -> cudaLimitStackSize=%zuB]\n",opn[op],(size_t)fa.localSizeBytes,stk);
        double *T=(double*)calloc((size_t)NB*NN*ROUNDS,sizeof(double));
        int *ok=(int*)calloc((size_t)NB*NN,sizeof(int));
        for(int bi=0;bi<NB;bi++)for(int ni=0;ni<NN;ni++) ok[bi*NN+ni]=1;
        for(int r=0;r<ROUNDS;r++)
          for(int bi=0;bi<NB;bi++)for(int ni=0;ni<NN;ni++){
            if(!ok[bi*NN+ni]) continue;
            int N=Ns[ni],block=blocks[bi];
            CK(cudaEventRecord(e0));
            bool good=launch(op,N,block);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            if(!good){ ok[bi*NN+ni]=0; continue; }
            float ms=0;
            CK(cudaEventElapsedTime(&ms,e0,e1));
            T[((size_t)bi*NN+ni)*ROUNDS+r]=(double)N*1e3/ms;
          }
        printf("\n--- %s : throughput (ops/s), rows=block cols=N ---\n      ",opn[op]);
        for(int ni=0;ni<NN;ni++) printf("%9d",Ns[ni]); printf("\n");
        double best=0;
        int bb=0,bn=0;
        double lat_best=1e30;
        int lb=0;
        for(int bi=0;bi<NB;bi++){
            printf("blk%3d",blocks[bi]);
            for(int ni=0;ni<NN;ni++){
                if(!ok[bi*NN+ni]){ printf("       --"); continue; }
                double *row=&T[((size_t)bi*NN+ni)*ROUNDS];
                qsort(row,ROUNDS,sizeof(double),dcmp);
                double med=row[ROUNDS/2];
                printf("%9.0f",med);
                if(med>best){best=med;bb=blocks[bi];bn=Ns[ni];}
                if(Ns[ni]==1){ double us=1e6/med; if(us<lat_best){lat_best=us;lb=blocks[bi];} }
            }
            printf("\n");
        }
        if(lat_best<1e29) printf("  >>> %s PEAK throughput = %.0f ops/s @ block=%d N=%d   |  N=1 latency = %.1f us (%d=bb)\n",opn[op],best,bb,bn,lat_best,lb);
        else            printf("  >>> %s PEAK throughput = %.0f ops/s @ block=%d N=%d   |  N=1 latency = n/a\n",opn[op],best,bb,bn);
        free(T);
        free(ok);
    }
    return 0;
}
