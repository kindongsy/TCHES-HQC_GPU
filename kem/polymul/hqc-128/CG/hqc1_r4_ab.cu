#include <cstdio>
#include <cstdlib>
#include "hqc128_polymul.cu"

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));exit(1);}}while(0)
static int dcmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return(x>y)-(x<y);}

/* ---- 32768-pt forward/inverse FFT, RADIX-parametrized ---- */
template<int RADIX> static __device__ void btfy_32768_V(uint32_t* p){
    int dl=1024;
    if(RADIX==2){ btfy_layer(p,dl,9);btfy_layer(p,dl,8);btfy_layer(p,dl,7);btfy_layer(p,dl,6);btfy_layer(p,dl,5); }
    else        { btfy_r4f(p,dl,9);btfy_r4f(p,dl,7);btfy_layer(p,dl,5); }
    btfy_layer_s4(p,dl);
    btfy_layer_s3(p,dl);
    btfy_layer_s2(p,dl);
    btfy_layer_s1(p,dl);
    btfy_layer_s0(p,dl);
}
template<int RADIX> static __device__ void ibtfy_32768_V(uint32_t* p){
    int dl=1024;
    ibtfy_layer_s0(p,dl);
    ibtfy_layer_s1(p,dl);
    ibtfy_layer_s2(p,dl);
    ibtfy_layer_s3(p,dl);
    ibtfy_layer_s4(p,dl);
    if(RADIX==2){ ibtfy_layer(p,dl,5);ibtfy_layer(p,dl,6);ibtfy_layer(p,dl,7);ibtfy_layer(p,dl,8);ibtfy_layer(p,dl,9); }
    else        { ibtfy_r4f(p,dl,5);ibtfy_r4f(p,dl,7);ibtfy_layer(p,dl,9); }
}

/* ---- bmul2_2048_to_4096 (RADIX-parametrized), mirrors gfmul_fft.cu exactly ---- */
template<int RADIX> static __device__ void bmul2_prep_V(uint32_t* a_out,const uint8_t* a_in){
    uint32_t a0[16384/32];
    memcpy(a0,a_in,2048);
    bc_1_16384(a0);
    uint32_t temp[16];
    for(int i=0;i<((32768/32)/32);i++){ for(int j=0;j<16;j++) temp[j]=a0[((32768/32)/32)*j+i];
        encode_trunc_fft(a_out+i*32,temp); }
    btfy_32768_V<RADIX>(a_out);
}
template<int RADIX> static __device__ void bmul2_mul_V(uint8_t* c,const uint32_t* a,const uint32_t* b){
    uint32_t a0[32768/32];
    uint32_t* c32=(uint32_t*)c;
    for(int i=0;i<(32768/32);i+=32) gf232v_mul(a0+i,a+i,b+i);
    ibtfy_32768_V<RADIX>(a0);
    uint32_t temp[32];
    for(int i=0;i<(32768/32);i+=32){ decode_trunc_fft(temp,a0+i);
        for(int j=0;j<32;j++) c32[((32768/32)/32)*j+i/32]=temp[j]; }
    ibc_1_32768(c32);
}
template<int RADIX> static __device__ void bmul2_V(uint8_t* c,const uint8_t* a,const uint8_t* b){
    uint32_t au[32768/32],bu[32768/32];
    bmul2_prep_V<RADIX>(au,a);
    bmul2_prep_V<RADIX>(bu,b);
    bmul2_mul_V<RADIX>(c,au,bu);
}

/* ---- full HQC-1 polymul kernel (RADIX-parametrized FFT + identical karat tail) ---- */
template<int RADIX> __global__ void kernel_V(uint8_t* d_c,const uint8_t* d_a,const uint8_t* d_b){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const uint64_t* a=(const uint64_t*)(d_a+(size_t)tid*HQC_INPUT_BYTES);
    const uint64_t* b=(const uint64_t*)(d_b+(size_t)tid*HQC_INPUT_BYTES);
    uint8_t* c_out=d_c+(size_t)tid*HQC_OUTPUT_BYTES;
    uint64_t c_unreduced[560];
    memset(c_unreduced,0,sizeof(c_unreduced));
    bmul2_V<RADIX>((uint8_t*)c_unreduced,(const uint8_t*)a,(const uint8_t*)b);

    const uint64_t *a_poly=a,*b_poly=b,*a_rem=a+256,*b_rem=b+256;
    poly_swap((uint32_t*)(c_unreduced+256),(const uint32_t*)(c_unreduced+256),512);
    uint64_t a_rem_sw[24],b_rem_sw[24];
    poly_swap((uint32_t*)a_rem_sw,(const uint32_t*)a_rem,48);
    poly_swap((uint32_t*)b_rem_sw,(const uint32_t*)b_rem,48);
    karat_mult_1536_r16_ns(c_unreduced+512,a_rem_sw,b_rem_sw);
    {
        uint64_t tmp0[48];
        uint64_t a_sw[24],b_sw[24];
        for(int i=0;i<240;i+=24){
            poly_swap((uint32_t*)a_sw,(const uint32_t*)(a_poly+i),48);
            poly_swap((uint32_t*)b_sw,(const uint32_t*)(b_poly+i),48);
            karat_mult_1536_r16_ns(tmp0,a_sw,b_rem_sw);
            for(int j=0;j<48;j++) c_unreduced[256+i+j]^=tmp0[j];
            karat_mult_1536_r16_ns(tmp0,b_sw,a_rem_sw);
            for(int j=0;j<48;j++) c_unreduced[256+i+j]^=tmp0[j];
        }
    }
    {
        uint64_t a_tail_sw[16],b_tail_sw[16];
        poly_swap((uint32_t*)a_tail_sw,(const uint32_t*)(a_poly+240),32);
        poly_swap((uint32_t*)b_tail_sw,(const uint32_t*)(b_poly+240),32);
        { uint64_t t0[32];
          karat_mult_1024_r16_ns(t0,a_tail_sw,b_rem_sw);
          for(int j=0;j<32;j++) c_unreduced[496+j]^=t0[j];
          karat_mult_1024_r16_ns(t0,b_tail_sw,a_rem_sw);
          for(int j=0;j<32;j++) c_unreduced[496+j]^=t0[j];
          }
        { uint64_t t0[16];
          for(int k=0;k<16;k+=8){
            karat_mult_512_r16_ns(t0,a_tail_sw+k,b_rem_sw+16);
            for(int j=0;j<16;j++) c_unreduced[512+k+j]^=t0[j];
            karat_mult_512_r16_ns(t0,b_tail_sw+k,a_rem_sw+16);
            for(int j=0;j<16;j++) c_unreduced[512+k+j]^=t0[j];
            } }
    }
    poly_invswap((uint32_t*)(c_unreduced+256),304*2);
    reduce_gpu((uint64_t*)c_out,c_unreduced);
}

int main(){
    CK(cudaDeviceSetLimit(cudaLimitStackSize,131072));
    const int maxN=16384;
    uint8_t *da,*db,*dr,*d2,*d4;
    CK(cudaMalloc(&da,(size_t)maxN*HQC_INPUT_BYTES));
    CK(cudaMalloc(&db,(size_t)maxN*HQC_INPUT_BYTES));
    CK(cudaMalloc(&dr,(size_t)maxN*HQC_OUTPUT_BYTES));
    CK(cudaMalloc(&d2,(size_t)maxN*HQC_OUTPUT_BYTES));
    CK(cudaMalloc(&d4,(size_t)maxN*HQC_OUTPUT_BYTES));
    CK(cudaMemset(da,0x5a,(size_t)maxN*HQC_INPUT_BYTES));
    CK(cudaMemset(db,0x3c,(size_t)maxN*HQC_INPUT_BYTES));

    int vN=2048,vb=64,vg=vN/vb;
    hqc128_polymul_kernel<<<vg,vb>>>(dr,da,db);
    kernel_V<4><<<vg,vb>>>(d4,da,db);
    kernel_V<2><<<vg,vb>>>(d2,da,db);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    uint64_t *hr=(uint64_t*)malloc((size_t)vN*HQC_OUTPUT_BYTES),
             *h2=(uint64_t*)malloc((size_t)vN*HQC_OUTPUT_BYTES),
             *h4=(uint64_t*)malloc((size_t)vN*HQC_OUTPUT_BYTES);
    CK(cudaMemcpy(hr,dr,(size_t)vN*HQC_OUTPUT_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h2,d2,(size_t)vN*HQC_OUTPUT_BYTES,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h4,d4,(size_t)vN*HQC_OUTPUT_BYTES,cudaMemcpyDeviceToHost));
    int m4r=0,m2r=0;
    for(int t=0;t<vN;t++){
        if(memcmp(h4+(size_t)t*HQC_OUTPUT_U64,hr+(size_t)t*HQC_OUTPUT_U64,HQC_VEC_N_64*8)) m4r++;
        if(memcmp(h2+(size_t)t*HQC_OUTPUT_U64,hr+(size_t)t*HQC_OUTPUT_U64,HQC_VEC_N_64*8)) m2r++;
    }
    printf("VERIFY harness r4 vs package: %s (%d)\n", m4r?"FAIL":"PASS", m4r);
    printf("VERIFY r2 vs r4(=package):    %s (%d)\n", m2r?"FAIL":"PASS", m2r);

    for(int w=0;w<40;w++) kernel_V<4><<<64,64>>>(d4,da,db); CK(cudaDeviceSynchronize());
    { int rc=system("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader|head -1"); (void)rc; }
    cudaEvent_t e0,e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    int Ns[]={2048,4096,8192,12288};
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
