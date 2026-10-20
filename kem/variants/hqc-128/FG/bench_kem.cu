#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "kem_dev/hqc1_kem_device.cuh"
#include "hqc1_mul_warp.cuh"
#include "hqc1_rm_warp.cuh"
#include "keccak_warp.cuh"
#define HQC1_KEM_BODIES_ONLY
#include "hqc1_keygen.cu"
#include "hqc1_encaps.cu"
#include "hqc1_decaps.cu"

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
static int dcmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static uint8_t *d_seeds,*d_pk,*d_sk,*d_m,*d_salt,*d_ck,*d_K;

static bool launch(int op,int N,int wpb){
    int grid=(N+wpb-1)/wpb, block=wpb*32;
    size_t smem=(op==0)?(size_t)wpb*KG_PERWARP_U64*8:(op==1)?(size_t)wpb*EN_PERWARP_U64*8:(size_t)wpb*DC_PERWARP_U64*8;
    if(op==0) hqc1_kem_keygen_kernel<<<grid,block,smem>>>(d_pk,d_sk,d_seeds,N);
    else if(op==1) hqc1_kem_encaps_kernel<<<grid,block,smem>>>(d_ck,d_K,d_pk,d_m,d_salt,N);
    else hqc1_kem_decaps_kernel<<<grid,block,smem>>>(d_K,d_ck,d_sk,N);
    return cudaGetLastError()==cudaSuccess;
}

int main(void){
    CK(cudaDeviceSetLimit(cudaLimitStackSize,65536));
    CK(cudaFuncSetAttribute(hqc1_kem_keygen_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,96*1024));
    CK(cudaFuncSetAttribute(hqc1_kem_encaps_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,96*1024));
    CK(cudaFuncSetAttribute(hqc1_kem_decaps_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,96*1024));
    cudaDeviceProp pr;
    int dev;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&pr,dev);
    const int maxN=65536;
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
    launch(0,maxN,1);
    CK(cudaDeviceSynchronize());
    launch(1,maxN,1);
    CK(cudaDeviceSynchronize());

    int cfg[]={1,2,3,4};
    const int NC=4;
    int Ns[]={1,256,1024,4096,8192,16384,32768,65536};
    const int NN=8;
    const int ROUNDS=7;
    for(int w=0;w<40;w++){ launch(0,4096,1); } CK(cudaDeviceSynchronize());
    printf("=== FG-1warp GPU-RESIDENT KEM bench  GPU=%s  (kernel-only, interleaved ROUNDS=%d) ===\n",pr.name,ROUNDS);
    { int rc=system("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader|head -1"); (void)rc; }

    cudaEvent_t e0,e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const char* opn[3]={"keygen","encaps","decaps"};
    int nop=getenv("KG_ONLY")?1:3;
    for(int op=0;op<nop;op++){
        double *T=(double*)calloc((size_t)NC*NN*ROUNDS,sizeof(double));
        int *ok=(int*)calloc((size_t)NC*NN,sizeof(int));
        for(int ci=0;ci<NC;ci++)for(int ni=0;ni<NN;ni++) ok[ci*NN+ni]=1;
        for(int r=0;r<ROUNDS;r++)for(int ci=0;ci<NC;ci++)for(int ni=0;ni<NN;ni++){
            if(!ok[ci*NN+ni]) continue;
            CK(cudaEventRecord(e0));
            bool good=launch(op,Ns[ni],cfg[ci]);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            if(!good){ ok[ci*NN+ni]=0; continue; }
            float ms=0;
            CK(cudaEventElapsedTime(&ms,e0,e1));
            T[((size_t)ci*NN+ni)*ROUNDS+r]=(double)Ns[ni]*1e3/ms;
        }
        printf("\n--- %s : throughput (ops/s), rows=warps/blk cols=N ---\n      ",opn[op]);
        for(int ni=0;ni<NN;ni++) printf("%9d",Ns[ni]); printf("\n");
        double best=0;
        int bc=0,bn=0;
        double lat=1e30;
        int lc=0;
        for(int ci=0;ci<NC;ci++){
            printf("wpb%3d",cfg[ci]);
            for(int ni=0;ni<NN;ni++){
                if(!ok[ci*NN+ni]){ printf("       --"); continue; }
                double *row=&T[((size_t)ci*NN+ni)*ROUNDS];
                qsort(row,ROUNDS,sizeof(double),dcmp);
                double med=row[ROUNDS/2];
                printf("%9.0f",med);
                if(med>best){best=med;bc=cfg[ci];bn=Ns[ni];}
                if(Ns[ni]==1){double us=1e6/med; if(us<lat){lat=us;lc=cfg[ci];}}
            }
            printf("\n");
        }
        if(lat<1e29) printf("  >>> %s PEAK throughput = %.0f ops/s @ wpb=%d N=%d   |  N=1 latency = %.1f us (%d=bc)\n",opn[op],best,bc,bn,lat,lc);
        else            printf("  >>> %s PEAK throughput = %.0f ops/s @ wpb=%d N=%d   |  N=1 latency = n/a\n",opn[op],best,bc,bn);
        free(T);
        free(ok);
    }
    return 0;
}
