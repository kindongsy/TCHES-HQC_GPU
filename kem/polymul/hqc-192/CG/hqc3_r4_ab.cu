#include <cstdio>
#include <cstdlib>
#include "hqc192_polymul.cu"

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));exit(1);}}while(0)
static int dcmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return(x>y)-(x<y);}

/* ---- 65536-pt forward/inverse FFT, RADIX-parametrized ---- */
template<int RADIX> static __device__ void btfy_65536_V(uint32_t* p){
    const int B=27;
    int dl=2048;
    if(RADIX==2){ btfy_layer<B>(p,dl,10);btfy_layer<B>(p,dl,9);btfy_layer<B>(p,dl,8);
                  btfy_layer<B>(p,dl,7);
                  btfy_layer<B>(p,dl,6);
                  btfy_layer<B>(p,dl,5);
                  }
    else        { btfy_r4f<B>(p,dl,10);btfy_r4f<B>(p,dl,8);btfy_r4f<B>(p,dl,6); }
    btfy_layer_s4<B>(p,dl);
    btfy_layer_s3<B>(p,dl);
    btfy_layer_s2<B>(p,dl);
    btfy_layer_s1<B>(p,dl);
    btfy_layer_s0<B>(p,dl);
}
template<int RADIX> static __device__ void ibtfy_65536_V(uint32_t* p){
    const int B=27;
    int dl=2048;
    ibtfy_layer_s0<B>(p,dl);
    ibtfy_layer_s1<B>(p,dl);
    ibtfy_layer_s2<B>(p,dl);
    ibtfy_layer_s3<B>(p,dl);
    ibtfy_layer_s4<B>(p,dl);
    if(RADIX==2){ ibtfy_layer<B>(p,dl,5);ibtfy_layer<B>(p,dl,6);ibtfy_layer<B>(p,dl,7);
                  ibtfy_layer<B>(p,dl,8);
                  ibtfy_layer<B>(p,dl,9);
                  ibtfy_layer<B>(p,dl,10);
                  }
    else        { ibtfy_r4f<B>(p,dl,5);ibtfy_r4f<B>(p,dl,7);ibtfy_r4f<B>(p,dl,9); }
}

/* ---- bmul2_4096_to_8192 (RADIX-parametrized), mirrors gfmul_fft.cu exactly ---- */
template<int RADIX> static __device__ void bmul2_prep_V(uint32_t* a_out,const uint8_t* a_in){
    uint32_t a0[32768/32]={0};
    memcpy(a0,a_in,4096);
    bc_1_32768(a0);
    uint32_t temp[16];
    for(int i=0;i<((65536/32)/32);i++){ for(int j=0;j<16;j++) temp[j]=a0[((65536/32)/32)*j+i];
        encode_trunc_fft(a_out+i*32,temp); }
    btfy_65536_V<RADIX>(a_out);
}
template<int RADIX> static __device__ void bmul2_mul_V(uint8_t* c,const uint32_t* a,const uint32_t* b){
    uint32_t a0[65536/32];
    uint32_t* c32=(uint32_t*)c;
    for(int i=0;i<(65536/32);i+=32) gf232v_mul(a0+i,a+i,b+i);
    ibtfy_65536_V<RADIX>(a0);
    uint32_t temp[32];
    for(int i=0;i<(65536/32);i+=32){ decode_trunc_fft(temp,a0+i);
        for(int j=0;j<32;j++) c32[((65536/32)/32)*j+i/32]=temp[j]; }
    ibc_1_65536(c32);
}
template<int RADIX> static __device__ void bmul2_V(uint8_t* c,const uint8_t* a,const uint8_t* b){
    uint32_t au[65536/32],bu[65536/32];
    bmul2_prep_V<RADIX>(au,a);
    bmul2_prep_V<RADIX>(bu,b);
    bmul2_mul_V<RADIX>(c,au,bu);
}

/* ---- full HQC-3 polymul kernel (RADIX-parametrized FFT + identical karat tail) ---- */
template<int RADIX> __global__ void kernel_V(uint8_t* d_c,const uint8_t* d_a,const uint8_t* d_b){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const uint64_t* a=(const uint64_t*)(d_a+(size_t)tid*HQC_INPUT_BYTES);
    const uint64_t* b=(const uint64_t*)(d_b+(size_t)tid*HQC_INPUT_BYTES);
    uint8_t* c_out=d_c+(size_t)tid*HQC_OUTPUT_BYTES;
    uint64_t c_unreduced[1152];
    memset(c_unreduced,0,sizeof(c_unreduced));
    bmul2_V<RADIX>((uint8_t*)c_unreduced,(const uint8_t*)a,(const uint8_t*)b);
    const uint64_t *a_poly=a,*b_poly=b,*a_rem=a+512,*b_rem=b+512;
    uint64_t tmp[128];
    karat_mult_4096_r16(tmp,a_rem,b_rem);
    for(int j=0;j<128;j++) c_unreduced[1024+j]^=tmp[j];
    for(int i=0;i<512;i+=64){
        karat_mult_4096_r16(tmp,a_poly+i,b_rem);
        for(int j=0;j<128;j++) c_unreduced[512+i+j]^=tmp[j];
        karat_mult_4096_r16(tmp,b_poly+i,a_rem);
        for(int j=0;j<128;j++) c_unreduced[512+i+j]^=tmp[j];
    }
    reduce_gpu((uint64_t*)c_out,c_unreduced);
}

int main(){
    CK(cudaDeviceSetLimit(cudaLimitStackSize,131072));
    const int maxN=16384;
    uint8_t *da,*db,*d2,*d4;
    CK(cudaMalloc(&da,(size_t)maxN*HQC_INPUT_BYTES));
    CK(cudaMalloc(&db,(size_t)maxN*HQC_INPUT_BYTES));
    CK(cudaMalloc(&d2,(size_t)maxN*HQC_OUTPUT_BYTES));
    CK(cudaMalloc(&d4,(size_t)maxN*HQC_OUTPUT_BYTES));
    CK(cudaMemset(da,0x5a,(size_t)maxN*HQC_INPUT_BYTES));
    CK(cudaMemset(db,0x3c,(size_t)maxN*HQC_INPUT_BYTES));

    int vN=2048,vb=64,vg=vN/vb;
    kernel_V<2><<<vg,vb>>>(d2,da,db);
    kernel_V<4><<<vg,vb>>>(d4,da,db);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    uint64_t *h2=(uint64_t*)malloc((size_t)vN*HQC_OUTPUT_BYTES),*h4=(uint64_t*)malloc((size_t)vN*HQC_OUTPUT_BYTES);
    CK(cudaMemcpy(h2,d2,(size_t)vN*HQC_OUTPUT_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h4,d4,(size_t)vN*HQC_OUTPUT_BYTES,cudaMemcpyDeviceToHost));
    int mism=0;
    for(int t=0;t<vN;t++) if(memcmp(h2+(size_t)t*HQC_OUTPUT_U64,h4+(size_t)t*HQC_OUTPUT_U64,HQC_VEC_N_64*8)) mism++;
    printf("VERIFY r4 vs r2: %s (%d/%d mismatch)\n", mism?"FAIL":"PASS", mism, vN);

    for(int w=0;w<40;w++) kernel_V<4><<<64,64>>>(d4,da,db); CK(cudaDeviceSynchronize());
    { int rc=system("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader|head -1"); (void)rc; }

    cudaEvent_t e0,e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    int Ns[]={2048,4096,6144,8192};
    int blocks[]={32,64,128};
    int R=11;
    double p2=0,p4=0;
    printf("  blk     N      r2(k/s)   r4(k/s)   ratio\n");
    for(int bi=0;bi<3;bi++) for(int ni=0;ni<4;ni++){
        int N=Ns[ni],bl=blocks[bi],g=(N+bl-1)/bl;
        double t2[16],t4[16];
        for(int r=0;r<R;r++){
            CK(cudaEventRecord(e0));
            kernel_V<2><<<g,bl>>>(d2,da,db);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms,e0,e1));
            t2[r]=(double)N*1e3/ms;
            CK(cudaEventRecord(e0));
            kernel_V<4><<<g,bl>>>(d4,da,db);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms,e0,e1));
            t4[r]=(double)N*1e3/ms;
        }
        qsort(t2,R,8,dcmp);
        qsort(t4,R,8,dcmp);
        printf("  %3d  %6d  %9.0f %9.0f   %.2fx\n",bl,N,t2[R/2],t4[R/2],t4[R/2]/t2[R/2]);
        if(t2[R/2]>p2)p2=t2[R/2];
        if(t4[R/2]>p4)p4=t4[R/2];
    }
    printf("\n  PEAK  r2=%.0f  r4=%.0f  (%.2fx)\n",p2,p4,p4/p2);
    return 0;
}
