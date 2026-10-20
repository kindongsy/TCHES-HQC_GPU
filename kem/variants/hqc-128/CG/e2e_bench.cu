#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#include "kem_dev/hqc1_kem_device.cuh"
#include "hqc1_cg_mul_thread.cuh"
#define HQC1_CG_KEM_BODIES_ONLY
#include "hqc1_cg_keygen.cu"
#include "hqc1_cg_encaps.cu"
#include "hqc1_cg_decaps.cu"

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
static int dcmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static double wall_ms(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec*1e3+(double)t.tv_nsec*1e-6;}
static size_t host_stack_cap(){FILE*f=fopen("/proc/version","r");if(!f)return 393216;char b[512];size_t n=fread(b,1,sizeof(b)-1,f);fclose(f);b[n]=0;return (strstr(b,"microsoft")||strstr(b,"Microsoft")||strstr(b,"WSL"))?196608:393216;}

static uint8_t *d_seeds,*d_pk,*d_sk,*d_m,*d_salt,*d_ck,*d_K;
static uint8_t *h_seeds,*h_pk,*h_sk,*h_m,*h_salt,*h_ck,*h_K;

static bool launch(int op,int N,int block){
    int grid=(N+block-1)/block;
    if(op==0) hqc1_cg_keygen_kernel<<<grid,block>>>(d_pk,d_sk,d_seeds,N);
    else if(op==1) hqc1_cg_encaps_kernel<<<grid,block>>>(d_ck,d_K,d_pk,d_m,d_salt,N);
    else hqc1_cg_decaps_kernel<<<grid,block>>>(d_K,d_ck,d_sk,N);
    return cudaGetLastError()==cudaSuccess;
}
/* end-to-end one op: H2D inputs -> kernel -> D2H outputs (synchronous memcpy = stream-ordered) */
static void e2e(int op,int N,int block){
    if(op==0){
        CK(cudaMemcpy(d_seeds,h_seeds,(size_t)N*SEED_BYTES,cudaMemcpyHostToDevice));
        launch(0,N,block);
        CK(cudaMemcpy(h_pk,d_pk,(size_t)N*PUBLIC_KEY_BYTES,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sk,d_sk,(size_t)N*SECRET_KEY_BYTES,cudaMemcpyDeviceToHost));
    } else if(op==1){
        CK(cudaMemcpy(d_pk,h_pk,(size_t)N*PUBLIC_KEY_BYTES,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_m,h_m,(size_t)N*PARAM_SECURITY_BYTES,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_salt,h_salt,(size_t)N*SALT_BYTES,cudaMemcpyHostToDevice));
        launch(1,N,block);
        CK(cudaMemcpy(h_ck,d_ck,(size_t)N*CIPHERTEXT_BYTES,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_K,d_K,(size_t)N*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost));
    } else {
        CK(cudaMemcpy(d_ck,h_ck,(size_t)N*CIPHERTEXT_BYTES,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sk,h_sk,(size_t)N*SECRET_KEY_BYTES,cudaMemcpyHostToDevice));
        launch(2,N,block);
        CK(cudaMemcpy(h_K,d_K,(size_t)N*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost));
    }
}

int main(void){
    cudaDeviceProp pr;
    int dev;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&pr,dev);
    const int maxN=65536, block=128, ROUNDS=9;
    CK(cudaMalloc(&d_seeds,(size_t)maxN*SEED_BYTES));
    CK(cudaMalloc(&d_pk,(size_t)maxN*PUBLIC_KEY_BYTES));
    CK(cudaMalloc(&d_sk,(size_t)maxN*SECRET_KEY_BYTES));
    CK(cudaMalloc(&d_m,(size_t)maxN*PARAM_SECURITY_BYTES));
    CK(cudaMalloc(&d_salt,(size_t)maxN*SALT_BYTES));
    CK(cudaMalloc(&d_ck,(size_t)maxN*CIPHERTEXT_BYTES));
    CK(cudaMalloc(&d_K,(size_t)maxN*SHARED_SECRET_BYTES));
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

    CK(cudaDeviceSetLimit(cudaLimitStackSize,196608));
    CK(cudaMemcpy(d_seeds,h_seeds,(size_t)maxN*SEED_BYTES,cudaMemcpyHostToDevice));
    launch(0,maxN,block);
    CK(cudaDeviceSynchronize());
    launch(1,maxN,block);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_pk,d_pk,(size_t)maxN*PUBLIC_KEY_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sk,d_sk,(size_t)maxN*SECRET_KEY_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ck,d_ck,(size_t)maxN*CIPHERTEXT_BYTES,cudaMemcpyDeviceToHost));

    int Ns[]={1,256,1024,4096,16384,65536};
    const int NN=6;
    const char* opn[3]={"keygen","encaps","decaps"};
    cudaEvent_t e0,e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    printf("=== CG HQC-128 END-TO-END (host+device, wall-clock, pinned)  GPU=%s ===\n",pr.name);
    printf("# e2e = H2D(inputs)+kernel+D2H(outputs); ker = kernel-only (cudaEvent); xfer = e2e-ker\n");
    printf("%-7s %7s %12s %12s %12s %14s\n","op","N","e2e_ms","ker_ms","xfer_ms","e2e_us/op");
    for(int op=0;op<3;op++){
        cudaFuncAttributes fa;
        if(op==0) CK(cudaFuncGetAttributes(&fa,(const void*)hqc1_cg_keygen_kernel));
        else if(op==1) CK(cudaFuncGetAttributes(&fa,(const void*)hqc1_cg_encaps_kernel));
        else CK(cudaFuncGetAttributes(&fa,(const void*)hqc1_cg_decaps_kernel));
        size_t stkcap=host_stack_cap();
        size_t mrg=(op==2)?((stkcap>196608)?200000:12288):2048;
        size_t stk=((size_t)fa.localSizeBytes+mrg+511)/512*512;
        if(stk>stkcap) stk=stkcap;
        CK(cudaDeviceSetLimit(cudaLimitStackSize,stk));
        for(int w=0;w<20;w++){ e2e(op,4096,block); } CK(cudaDeviceSynchronize());
        for(int ni=0;ni<NN;ni++){
            int N=Ns[ni];
            double *te=(double*)malloc(ROUNDS*sizeof(double));
            double *tk=(double*)malloc(ROUNDS*sizeof(double));
            for(int r=0;r<ROUNDS;r++){
                CK(cudaDeviceSynchronize());
                double a=wall_ms();
                e2e(op,N,block);
                CK(cudaDeviceSynchronize());
                double b=wall_ms();
                te[r]=b-a;
                CK(cudaEventRecord(e0));
                launch(op,N,block);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float km=0;
                CK(cudaEventElapsedTime(&km,e0,e1));
                tk[r]=(double)km;
            }
            qsort(te,ROUNDS,sizeof(double),dcmp);
            qsort(tk,ROUNDS,sizeof(double),dcmp);
            double e=te[ROUNDS/2], k=tk[ROUNDS/2];
            printf("%-7s %7d %12.4f %12.4f %12.4f %14.2f\n",opn[op],N,e,k,e-k,e*1e3/N);
            free(te);
            free(tk);
        }
    }
    return 0;
}
