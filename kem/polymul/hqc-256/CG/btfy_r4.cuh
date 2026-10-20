#ifndef BTFY_R4_CUH
#define BTFY_R4_CUH
template<int B> static __device__ __forceinline__
void bf_pair(uint32_t* lo, uint32_t* hi, int si, int blk){
    uint32_t t[32], s[32];
    dispatch_gft_fn(B-si, t, hi);
    if(blk==0){ for(int j=0;j<32;j++) lo[j]^=t[j]; }
    else if(blk==1){ gf232v_mul_0x2(s,hi); for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    else if(blk==2){ gf232v_mul_0x5(s,hi); for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    else { uint32_t si_a=s0_gft[blk];
           if(si_a<16) gf232v_mulscalar_gf16(s,hi,si_a);
           else gf232v_mulscalar_gf256(s,hi,si_a);
           for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    for(int j=0;j<32;j++) hi[j]^=lo[j];
}
template<int B> static __device__ void btfy_r4(uint32_t* data, int datalen, int si){
    int len_hi=1<<si, len_lo=1<<(si-1), blk_hi=1<<(si+1);
    int Bsi=0;
    for(int k=0;k<datalen;k+=blk_hi){
        for(int i=0;i<len_lo;i+=32){
            uint32_t e0[32],e1[32],e2[32],e3[32];
            for(int j=0;j<32;j++){ e0[j]=data[k+i+j]; e1[j]=data[k+len_lo+i+j]; e2[j]=data[k+len_hi+i+j]; e3[j]=data[k+len_hi+len_lo+i+j]; }
            bf_pair<B>(e0,e2,si,Bsi);
            bf_pair<B>(e1,e3,si,Bsi);
            bf_pair<B>(e0,e1,si-1,2*Bsi);
            bf_pair<B>(e2,e3,si-1,2*Bsi+1);
            for(int j=0;j<32;j++){ data[k+i+j]=e0[j]; data[k+len_lo+i+j]=e1[j]; data[k+len_hi+i+j]=e2[j]; data[k+len_hi+len_lo+i+j]=e3[j]; }
        }
        Bsi++;
    }
}
static __device__ void btfy_131072_r4(uint32_t* poly){
    const int B=28;
    int dl=4096;
    btfy_r4<B>(poly,dl,11);
    btfy_r4<B>(poly,dl,9);
    btfy_r4<B>(poly,dl,7);
    btfy_layer<B>(poly,dl,5);
    btfy_layer_s4<B>(poly,dl);
    btfy_layer_s3<B>(poly,dl);
    btfy_layer_s2<B>(poly,dl);
    btfy_layer_s1<B>(poly,dl);
    btfy_layer_s0<B>(poly,dl);
}
#endif

template<int B> static __device__ __forceinline__
void ibf_pair(uint32_t* lo, uint32_t* hi, int si, int blk){
    uint32_t t[32], s[32];
    for(int j=0;j<32;j++) hi[j]^=lo[j];
    dispatch_gft_fn(B-si, t, hi);
    if(blk==0){ for(int j=0;j<32;j++) lo[j]^=t[j]; }
    else if(blk==1){ gf232v_mul_0x2(s,hi); for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    else if(blk==2){ gf232v_mul_0x5(s,hi); for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    else { uint32_t si_a=s0_gft[blk];
           if(si_a<16) gf232v_mulscalar_gf16(s,hi,si_a);
           else gf232v_mulscalar_gf256(s,hi,si_a);
           for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
}
template<int B> static __device__ void ibtfy_r4(uint32_t* data, int datalen, int si){
    int len_si=1<<si, len_si1=1<<(si+1), blk=1<<(si+2);
    int B1=0;
    for(int k=0;k<datalen;k+=blk){
        for(int i=0;i<len_si;i+=32){
            uint32_t e0[32],e1[32],e2[32],e3[32];
            for(int j=0;j<32;j++){ e0[j]=data[k+i+j]; e1[j]=data[k+len_si+i+j]; e2[j]=data[k+len_si1+i+j]; e3[j]=data[k+len_si1+len_si+i+j]; }
            ibf_pair<B>(e0,e1,si,2*B1);
            ibf_pair<B>(e2,e3,si,2*B1+1);
            ibf_pair<B>(e0,e2,si+1,B1);
            ibf_pair<B>(e1,e3,si+1,B1);
            for(int j=0;j<32;j++){ data[k+i+j]=e0[j]; data[k+len_si+i+j]=e1[j]; data[k+len_si1+i+j]=e2[j]; data[k+len_si1+len_si+i+j]=e3[j]; }
        }
        B1++;
    }
}
static __device__ void ibtfy_131072_r4(uint32_t* poly){
    const int B=28;
    int dl=4096;
    ibtfy_layer_s0<B>(poly,dl);
    ibtfy_layer_s1<B>(poly,dl);
    ibtfy_layer_s2<B>(poly,dl);
    ibtfy_layer_s3<B>(poly,dl);
    ibtfy_layer_s4<B>(poly,dl);
    ibtfy_r4<B>(poly,dl,5);
    ibtfy_r4<B>(poly,dl,7);
    ibtfy_r4<B>(poly,dl,9);
    ibtfy_layer<B>(poly,dl,11);
}
