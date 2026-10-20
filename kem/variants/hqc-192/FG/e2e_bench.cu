#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>
#include "kem_dev/hqc3_kem_device.cuh"
#include "hqc3_mul_warp.cuh"
#include "hqc3_rm_warp.cuh"
#include "keccak_warp.cuh"
#include "hqc3_keygen.cu"
#include "hqc3_encaps.cu"
#include "hqc3_decaps.cu"

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
static int dcmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static double wall_ms(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec*1e3+(double)t.tv_nsec*1e-6;}

static uint8_t *d_seeds,*d_pk,*d_sk,*d_m,*d_salt,*d_ck,*d_K;
static uint8_t *h_seeds,*h_pk,*h_sk,*h_m,*h_salt,*h_ck,*h_K;

static bool launch(int op,int N,int wpb){
    int grid=(N+wpb-1)/wpb, block=wpb*32;
    size_t smem=(op==0)?(size_t)wpb*KG_PERWARP_U64*8:(op==1)?(size_t)wpb*EN_PERWARP_U64*8:(size_t)wpb*DC_PERWARP_U64*8;
    if(op==0) hqc3_kem_keygen_kernel<<<grid,block,smem>>>(d_pk,d_sk,d_seeds,N);
    else if(op==1) hqc3_kem_encaps_kernel<<<grid,block,smem>>>(d_ck,d_K,d_pk,d_m,d_salt,N);
    else hqc3_kem_decaps_kernel<<<grid,block,smem>>>(d_K,d_ck,d_sk,N);
    return cudaGetLastError()==cudaSuccess;
}
static void e2e(int op,int N,int wpb){
    if(op==0){ CK(cudaMemcpy(d_seeds,h_seeds,(size_t)N*SEED_BYTES,cudaMemcpyHostToDevice)); launch(0,N,wpb);
               CK(cudaMemcpy(h_pk,d_pk,(size_t)N*PUBLIC_KEY_BYTES,cudaMemcpyDeviceToHost));
               CK(cudaMemcpy(h_sk,d_sk,(size_t)N*SECRET_KEY_BYTES,cudaMemcpyDeviceToHost));
               }
    else if(op==1){ CK(cudaMemcpy(d_pk,h_pk,(size_t)N*PUBLIC_KEY_BYTES,cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_m,h_m,(size_t)N*PARAM_SECURITY_BYTES,cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_salt,h_salt,(size_t)N*SALT_BYTES,cudaMemcpyHostToDevice));
               launch(1,N,wpb);
               CK(cudaMemcpy(h_ck,d_ck,(size_t)N*CIPHERTEXT_BYTES,cudaMemcpyDeviceToHost));
               CK(cudaMemcpy(h_K,d_K,(size_t)N*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost));
               }
    else { CK(cudaMemcpy(d_ck,h_ck,(size_t)N*CIPHERTEXT_BYTES,cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_sk,h_sk,(size_t)N*SECRET_KEY_BYTES,cudaMemcpyHostToDevice));
           launch(2,N,wpb);
           CK(cudaMemcpy(h_K,d_K,(size_t)N*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost));
           }
}

int main(void){
    cudaDeviceProp pr;
    int dev;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&pr,dev);
    const int maxN=16384, ROUNDS=9;
    CK(cudaDeviceSetLimit(cudaLimitStackSize,65536));
    CK(cudaFuncSetAttribute(hqc3_kem_keygen_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,96*1024));
    CK(cudaFuncSetAttribute(hqc3_kem_encaps_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,96*1024));
    CK(cudaFuncSetAttribute(hqc3_kem_decaps_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,96*1024));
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
    CK(cudaMemcpy(d_seeds,h_seeds,(size_t)maxN*SEED_BYTES,cudaMemcpyHostToDevice));
    launch(0,maxN,1);
    CK(cudaDeviceSynchronize());
    launch(1,maxN,1);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_pk,d_pk,(size_t)maxN*PUBLIC_KEY_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sk,d_sk,(size_t)maxN*SECRET_KEY_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ck,d_ck,(size_t)maxN*CIPHERTEXT_BYTES,cudaMemcpyDeviceToHost));

    int Ns[]={1,256,1024,4096,16384};
    const int NN=5;
    int wpbs[1]={1};
    const char* wn[1]={"wpb1"};
    const char* opn[3]={"keygen","encaps","decaps"};
    cudaEvent_t e0,e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for(int w=0;w<30;w++){ e2e(2,4096,1); } CK(cudaDeviceSynchronize());
    printf("=== FG1 HQC-192 END-TO-END (host+device, wall, pinned)  GPU=%s ===\n",pr.name);
    printf("%-7s %-6s %7s %11s %11s %11s %13s\n","op","cfg","N","e2e_ms","ker_ms","xfer_ms","e2e_us/op");
    for(int op=0;op<3;op++) for(int c=0;c<1;c++){ int wpb=wpbs[c];
        for(int ni=0;ni<NN;ni++){ int N=Ns[ni];
            double *te=(double*)malloc(ROUNDS*sizeof(double)),*tk=(double*)malloc(ROUNDS*sizeof(double));
            for(int r=0;r<ROUNDS;r++){ CK(cudaDeviceSynchronize());
                double a=wall_ms();
                e2e(op,N,wpb);
                CK(cudaDeviceSynchronize());
                double b=wall_ms();
                te[r]=b-a;
                CK(cudaEventRecord(e0));
                launch(op,N,wpb);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float km=0;
                CK(cudaEventElapsedTime(&km,e0,e1));
                tk[r]=km;
                }
            qsort(te,ROUNDS,sizeof(double),dcmp);
            qsort(tk,ROUNDS,sizeof(double),dcmp);
            printf("%-7s %-6s %7d %11.4f %11.4f %11.4f %13.2f\n",opn[op],wn[c],N,te[ROUNDS/2],tk[ROUNDS/2],te[ROUNDS/2]-tk[ROUNDS/2],te[ROUNDS/2]*1e3/N);
            free(te);
            free(tk);
        }
    }
    return 0;
}
