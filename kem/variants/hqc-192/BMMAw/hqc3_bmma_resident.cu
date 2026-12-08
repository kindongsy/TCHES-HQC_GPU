
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <cuda_runtime.h>
#include "kem_dev/hqc3_kem_device.cuh"
#include "hqc3_bmma_mul_dev.cuh"

#define BV   VEC_N_SIZE_64
#ifndef KEM_BLOCK
#define KEM_BLOCK 64
#endif
#ifndef BMMA_KEM_S
#define BMMA_KEM_S 2
#endif
#ifndef BMMA_KEM_TB
#define BMMA_KEM_TB 8
#endif
#define GRID(n) (((n) + KEM_BLOCK - 1) / KEM_BLOCK)

#include "keccak_warp.cuh"
#include "hqc3_rm_warp.cuh"
#include "bmma_sample_buf.cuh"
#ifndef ENW_WPB
#define ENW_WPB 4
#endif
#define ENW_WS_U64 384
extern __shared__ uint64_t enw_smem[];
__global__ void hqc3_bmma_en_p0_warp(uint64_t *d_h,uint64_t *d_s,uint64_t *d_r1,uint64_t *d_r2,
                                     uint64_t *d_e,uint64_t *d_v,uint8_t *K_out,
                                     const uint8_t *ek_in,const uint8_t *m_in,
                                     const uint8_t *salt_in,int n){
    const unsigned lane=threadIdx.x&31u, wib=threadIdx.x>>5, wpb=blockDim.x>>5;
    const unsigned wid=blockIdx.x*wpb+wib;
    if(wid>=(unsigned)n) return;
    uint64_t *ws=enw_smem+(size_t)wib*ENW_WS_U64;
    const uint8_t *ek=ek_in+(size_t)wid*PUBLIC_KEY_BYTES;
    const uint8_t *mm=m_in +(size_t)wid*PARAM_SECURITY_BYTES;
    const uint8_t *salt=salt_in+(size_t)wid*SALT_BYTES;
    uint64_t *gh=d_h+(size_t)wid*BV,*gs=d_s+(size_t)wid*BV,*gr1=d_r1+(size_t)wid*BV,
             *gr2=d_r2+(size_t)wid*BV,*ge=d_e+(size_t)wid*BV,*gv=d_v+(size_t)wid*BV;
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32){ gh[i]=gs[i]=gr1[i]=gr2[i]=ge[i]=gv[i]=0; }
    __syncwarp();
    keccak_warp_hash((uint8_t*)ws,SEED_BYTES,ek,PUBLIC_KEY_BYTES,HQC_H_FCT_DOMAIN,SHA3_256_RATE,0x06,lane);
    __syncwarp();
    if(lane==0){
        uint8_t hash_ek[SEED_BYTES];
        memcpy(hash_ek,ws,SEED_BYTES);
        uint8_t K_theta[SHARED_SECRET_BYTES+SEED_BYTES];
        hqc3_hash_g(K_theta,hash_ek,mm,salt);
        memcpy(K_out+(size_t)wid*SHARED_SECRET_BYTES,K_theta,SHARED_SECRET_BYTES);
        memcpy(ws,K_theta+SEED_BYTES,SEED_BYTES);
    }
    __syncwarp();
    { uint8_t *gsb=(uint8_t*)gs; const uint8_t *eb=ek+SEED_BYTES;
      for(int i=(int)lane;i<VEC_N_SIZE_BYTES;i+=32) gsb[i]=eb[i]; }
    __syncwarp();
    shake256_expand_warp((uint8_t*)gh,ek,SEED_BYTES,HQC_XOF_DOMAIN,VEC_N_SIZE_BYTES,lane);
    __syncwarp();
    if(lane==0) gh[VEC_N_SIZE_64-1]&=BITMASK(PARAM_N,64);
    __syncwarp();
    shake256_expand_warp((uint8_t*)(ws+8),(const uint8_t*)ws,SEED_BYTES,HQC_XOF_DOMAIN,4*(2*PARAM_OMEGA_R+PARAM_OMEGA_E),lane);
    __syncwarp();
    {
        const uint32_t *rb=(const uint32_t*)(ws+8);
        uint32_t *sup=(uint32_t*)(ws+256);
        hqc3_vect_sample_fixed_weight2_buf_warp(gr2,PARAM_OMEGA_R,rb,sup,lane);
        hqc3_vect_sample_fixed_weight2_buf_warp(ge,PARAM_OMEGA_E,rb+PARAM_OMEGA_R,sup,lane);
        hqc3_vect_sample_fixed_weight2_buf_warp(gr1,PARAM_OMEGA_R,rb+PARAM_OMEGA_R+PARAM_OMEGA_E,sup,lane);
    }
    __syncwarp();
    hqc3_code_encode_warp(gv,(const uint64_t*)mm,ws+8,lane);
    __syncwarp();
}
__global__ void hqc3_bmma_kg_p0_warp(uint64_t *d_y,uint64_t *d_h,uint64_t *d_x,
                                     uint8_t *d_kpseed,uint8_t *d_sigma,const uint8_t *seeds,int n){
    const unsigned lane=threadIdx.x&31u, wib=threadIdx.x>>5, wpb=blockDim.x>>5;
    const unsigned wid=blockIdx.x*wpb+wib;
    if(wid>=(unsigned)n) return;
    uint64_t *ws=enw_smem+(size_t)wib*ENW_WS_U64;
    const uint8_t *seed_kem=seeds+(size_t)wid*SEED_BYTES;
    uint64_t *gy=d_y+(size_t)wid*BV,*gh=d_h+(size_t)wid*BV,*gx=d_x+(size_t)wid*BV;
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32){ gh[i]=0; }
    __syncwarp();
    uint32_t *sup_y=(uint32_t*)(ws+8),*sup_x=(uint32_t*)(ws+80);
    if(lane==0){
        shake256_xof_ctx ctx;
        uint8_t seed_pke[SEED_BYTES];
        uint8_t sigma[PARAM_SECURITY_BYTES];
        uint8_t keypair_seed[2*SEED_BYTES];
        hqc3_xof_init(&ctx,seed_kem,SEED_BYTES);
        hqc3_xof_get_bytes(&ctx,seed_pke,SEED_BYTES);
        hqc3_xof_get_bytes(&ctx,sigma,PARAM_SECURITY_BYTES);
        hqc3_hash_i(keypair_seed,seed_pke);
        shake256_xof_ctx dk_xof;
        hqc3_xof_init(&dk_xof,keypair_seed,SEED_BYTES);
        hqc3_vect_generate_random_support1(&dk_xof,sup_y,PARAM_OMEGA);
        hqc3_vect_generate_random_support1(&dk_xof,sup_x,PARAM_OMEGA);
        memcpy(ws,keypair_seed+SEED_BYTES,SEED_BYTES);
        memcpy(d_kpseed+(size_t)wid*2*SEED_BYTES,keypair_seed,2*SEED_BYTES);
        memcpy(d_sigma+(size_t)wid*PARAM_SECURITY_BYTES,sigma,PARAM_SECURITY_BYTES);
    }
    __syncwarp();
    hqc3_vect_write_support_to_vector_warp(gy,sup_y,PARAM_OMEGA,lane);
    hqc3_vect_write_support_to_vector_warp(gx,sup_x,PARAM_OMEGA,lane);
    __syncwarp();
    shake256_expand_warp((uint8_t*)gh,(const uint8_t*)ws,SEED_BYTES,HQC_XOF_DOMAIN,VEC_N_SIZE_BYTES,lane);
    __syncwarp();
    if(lane==0) gh[VEC_N_SIZE_64-1]&=BITMASK(PARAM_N,64);
}
#define DCW_WS_U64 384
#define DCW_PERWARP_U64 (DCW_WS_U64 + VEC_N1N2_SIZE_64 + ((PARAM_SECURITY_BYTES+7)/8) + 8)
__global__ void hqc3_bmma_dc_p1_warp(uint64_t *d_h,uint64_t *d_s,uint64_t *d_r1,uint64_t *d_r2,
        uint64_t *d_e,uint64_t *d_mprime,uint8_t *d_Ktheta,uint8_t *d_hashek,
        const uint64_t *d_t1,const uint64_t *d_v0,const uint8_t *dk_in,const uint8_t *d_salt,int n){
    const unsigned lane=threadIdx.x&31u, wib=threadIdx.x>>5, wpb=blockDim.x>>5;
    const unsigned wid=blockIdx.x*wpb+wib;
    if(wid>=(unsigned)n) return;
    uint64_t *base=enw_smem+(size_t)wib*DCW_PERWARP_U64;
    uint64_t *ws=base, *t1s=ws+DCW_WS_U64, *mps=t1s+VEC_N1N2_SIZE_64;
    const uint8_t *dk=dk_in+(size_t)wid*SECRET_KEY_BYTES;
    const uint8_t *ek_pke=dk;
    const uint8_t *salt=d_salt+(size_t)wid*SALT_BYTES;
    uint64_t *gh=d_h+(size_t)wid*BV,*gs=d_s+(size_t)wid*BV,*gr1=d_r1+(size_t)wid*BV,
             *gr2=d_r2+(size_t)wid*BV,*ge=d_e+(size_t)wid*BV;
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32){ gr1[i]=gr2[i]=ge[i]=0; }
    __syncwarp();
    for(int i=(int)lane;i<VEC_N1N2_SIZE_64;i+=32)
        t1s[i] = d_t1[(size_t)wid*BV+i] ^ d_v0[(size_t)wid*BV+i];
#if (PARAM_N1N2 % 64)
    if(lane==0) t1s[VEC_N1N2_SIZE_64-1] &= ((1ULL<<(PARAM_N1N2%64))-1);
#endif
    __syncwarp();
    hqc3_code_decode_warp(mps,t1s,ws,lane);
    __syncwarp();
    keccak_warp_hash((uint8_t*)ws,SEED_BYTES,ek_pke,PUBLIC_KEY_BYTES,HQC_H_FCT_DOMAIN,SHA3_256_RATE,0x06,lane);
    __syncwarp();
    if(lane==0){
        uint8_t hash_ek[SEED_BYTES];
        memcpy(hash_ek,ws,SEED_BYTES);
        uint8_t K_theta[SHARED_SECRET_BYTES+SEED_BYTES];
        hqc3_hash_g(K_theta,hash_ek,(const uint8_t*)mps,salt);
        memcpy(d_Ktheta+(size_t)wid*(SHARED_SECRET_BYTES+SEED_BYTES),K_theta,SHARED_SECRET_BYTES+SEED_BYTES);
        memcpy(d_hashek+(size_t)wid*SEED_BYTES,hash_ek,SEED_BYTES);
        for(unsigned i=0;i<(PARAM_SECURITY_BYTES+7)/8;i++) d_mprime[(size_t)wid*((PARAM_SECURITY_BYTES+7)/8)+i]=mps[i];
        memcpy(ws,K_theta+SHARED_SECRET_BYTES,SEED_BYTES);
    }
    __syncwarp();
    { uint8_t *gsb=(uint8_t*)gs; const uint8_t *eb=ek_pke+SEED_BYTES;
      for(int i=(int)lane;i<VEC_N_SIZE_BYTES;i+=32) gsb[i]=eb[i]; }
    __syncwarp();
    shake256_expand_warp((uint8_t*)gh,ek_pke,SEED_BYTES,HQC_XOF_DOMAIN,VEC_N_SIZE_BYTES,lane);
    __syncwarp();
    if(lane==0) gh[VEC_N_SIZE_64-1]&=BITMASK(PARAM_N,64);
    __syncwarp();
    shake256_expand_warp((uint8_t*)(ws+8),(const uint8_t*)ws,SEED_BYTES,HQC_XOF_DOMAIN,4*(2*PARAM_OMEGA_R+PARAM_OMEGA_E),lane);
    __syncwarp();
    {
        const uint32_t *rb=(const uint32_t*)(ws+8);
        uint32_t *sup=(uint32_t*)(ws+256);
        hqc3_vect_sample_fixed_weight2_buf_warp(gr2,PARAM_OMEGA_R,rb,sup,lane);
        hqc3_vect_sample_fixed_weight2_buf_warp(ge,PARAM_OMEGA_E,rb+PARAM_OMEGA_R,sup,lane);
        hqc3_vect_sample_fixed_weight2_buf_warp(gr1,PARAM_OMEGA_R,rb+PARAM_OMEGA_R+PARAM_OMEGA_E,sup,lane);
    }
    __syncwarp();
}
__global__ void hqc3_bmma_dc_p0_warp(uint64_t *d_y,uint64_t *d_u0,uint64_t *d_v0,uint8_t *d_salt,
                                     const uint8_t *ck_in,const uint8_t *dk_in,int n){
    const unsigned lane=threadIdx.x&31u,wib=threadIdx.x>>5,wpb=blockDim.x>>5;
    const unsigned wid=blockIdx.x*wpb+wib;
    if(wid>=(unsigned)n) return;
    const uint8_t *ct=ck_in+(size_t)wid*CIPHERTEXT_BYTES;
    const uint8_t *dk=dk_in+(size_t)wid*SECRET_KEY_BYTES;
    const uint8_t *dk_pke=dk+PUBLIC_KEY_BYTES;
    uint64_t *gy=d_y+(size_t)wid*BV,*gu0=d_u0+(size_t)wid*BV,*gv0=d_v0+(size_t)wid*BV;
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32){ gy[i]=gu0[i]=gv0[i]=0; }
    __syncwarp();
    uint8_t *u0b=(uint8_t*)gu0,*v0b=(uint8_t*)gv0;
    for(int i=(int)lane;i<VEC_N_SIZE_BYTES;i+=32) u0b[i]=ct[i];
    for(int i=(int)lane;i<VEC_N1N2_SIZE_BYTES;i+=32) v0b[i]=ct[VEC_N_SIZE_BYTES+i];
    if(lane==0){
        memcpy(d_salt+(size_t)wid*SALT_BYTES,ct+VEC_N_SIZE_BYTES+VEC_N1N2_SIZE_BYTES,SALT_BYTES);
        uint64_t y[BV];
        for(int i=0;i<VEC_N_SIZE_64;i++)y[i]=0;
        hqc3_hqc_dk_pke_from_string(y,dk_pke);
        for(int i=0;i<VEC_N_SIZE_64;i++) gy[i]=y[i];
    }
    __syncwarp();
}
#ifndef KGT_PERWARP_U64
#define KGT_PERWARP_U64 VEC_N_SIZE_64
#endif
__global__ void hqc3_bmma_kg_p1_warp(uint8_t *pk,uint8_t *sk,const uint64_t *d_s,const uint64_t *d_x,
                                     const uint8_t *d_kpseed,const uint8_t *d_sigma,const uint8_t *seeds,int n){
    const unsigned lane=threadIdx.x&31u,wib=threadIdx.x>>5,wpb=blockDim.x>>5;
    const unsigned wid=blockIdx.x*wpb+wib;
    if(wid>=(unsigned)n) return;
    uint64_t *s_sh=enw_smem+(size_t)wib*KGT_PERWARP_U64;
    const uint8_t *keypair_seed=d_kpseed+(size_t)wid*2*SEED_BYTES;
    const uint8_t *sigma=d_sigma+(size_t)wid*PARAM_SECURITY_BYTES;
    const uint8_t *seed_kem=seeds+(size_t)wid*SEED_BYTES;
    uint8_t *ek=pk+(size_t)wid*PUBLIC_KEY_BYTES;
    uint8_t *dk=sk+(size_t)wid*SECRET_KEY_BYTES;
    if(lane==0){
        uint64_t s[BV],x[BV];
        for(int i=0;i<VEC_N_SIZE_64;i++){s[i]=d_s[(size_t)wid*BV+i];x[i]=d_x[(size_t)wid*BV+i];}
        hqc3_vect_add(s,x,s,VEC_N_SIZE_64);
        for(int i=0;i<VEC_N_SIZE_64;i++) s_sh[i]=s[i];
        memcpy(ek,keypair_seed+SEED_BYTES,SEED_BYTES);
        memcpy(dk+PUBLIC_KEY_BYTES,keypair_seed,SEED_BYTES);
        memcpy(dk+PUBLIC_KEY_BYTES+SEED_BYTES,sigma,PARAM_SECURITY_BYTES);
        memcpy(dk+PUBLIC_KEY_BYTES+SEED_BYTES+PARAM_SECURITY_BYTES,seed_kem,SEED_BYTES);
    }
    __syncwarp();
    { const uint8_t *sb=(const uint8_t*)s_sh; for(int i=(int)lane;i<VEC_N_SIZE_BYTES;i+=32) ek[SEED_BYTES+i]=sb[i]; }
    __syncwarp();
    for(int i=(int)lane;i<PUBLIC_KEY_BYTES;i+=32) dk[i]=ek[i];
    __syncwarp();
}
#ifndef ENT_PERWARP_U64
#define ENT_PERWARP_U64 (VEC_N_SIZE_64 + VEC_N1N2_SIZE_64)
#endif
__global__ void hqc3_bmma_en_p1_warp(uint8_t *c_kem,const uint64_t *d_u,const uint64_t *d_tmp,
                                     const uint64_t *d_r1,const uint64_t *d_e,const uint64_t *d_v,
                                     const uint8_t *salt_in,int n){
    const unsigned lane=threadIdx.x&31u,wib=threadIdx.x>>5,wpb=blockDim.x>>5;
    const unsigned wid=blockIdx.x*wpb+wib;
    if(wid>=(unsigned)n) return;
    const uint8_t *salt=salt_in+(size_t)wid*SALT_BYTES;
    uint8_t *ct=c_kem+(size_t)wid*CIPHERTEXT_BYTES;
    uint64_t *gu=(uint64_t*)d_u+(size_t)wid*BV,*gv=(uint64_t*)d_v+(size_t)wid*BV;
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32)
        gu[i] = d_u[(size_t)wid*BV+i] ^ d_r1[(size_t)wid*BV+i];
    for(int i=(int)lane;i<VEC_N1N2_SIZE_64;i+=32)
        gv[i] = d_v[(size_t)wid*BV+i] ^ d_tmp[(size_t)wid*BV+i] ^ d_e[(size_t)wid*BV+i];
#if (PARAM_N1N2 % 64)
    if(lane==0) gv[VEC_N1N2_SIZE_64-1] &= ((1ULL<<(PARAM_N1N2%64))-1);
#endif
    __syncwarp();
    const uint8_t *ub=(const uint8_t*)gu,*vb=(const uint8_t*)gv;
    for(int i=(int)lane;i<VEC_N_SIZE_BYTES;i+=32) ct[i]=ub[i];
    for(int i=(int)lane;i<VEC_N1N2_SIZE_BYTES;i+=32) ct[VEC_N_SIZE_BYTES+i]=vb[i];
    if(lane==0) memcpy(ct+VEC_N_SIZE_BYTES+VEC_N1N2_SIZE_BYTES,salt,SALT_BYTES);
    __syncwarp();
}
#ifndef DP2_PERWARP_U64
#define DP2_PERWARP_U64 (128 + VEC_N1N2_SIZE_64)
#endif
__global__ void hqc3_bmma_dc_p2_warp(uint8_t *K_out, const uint64_t *d_ure, const uint64_t *d_tre,
        const uint64_t *d_r1, const uint64_t *d_e, const uint64_t *d_mprime,
        const uint64_t *d_u0, const uint64_t *d_v0, const uint8_t *d_salt,
        const uint8_t *d_Ktheta, const uint8_t *d_hashek, const uint8_t *dk_in, int n){
    const unsigned lane=threadIdx.x&31u, wib=threadIdx.x>>5, wpb=blockDim.x>>5;
    const unsigned wid=blockIdx.x*wpb+wib;
    if(wid>=(unsigned)n) return;
    uint64_t *ws=enw_smem+(size_t)wib*DP2_PERWARP_U64;
    uint64_t *vre=ws+128;
    const uint8_t *dk=dk_in+(size_t)wid*SECRET_KEY_BYTES;
    const uint8_t *sigma=dk+PUBLIC_KEY_BYTES+SEED_BYTES;
    const uint8_t *salt=d_salt+(size_t)wid*SALT_BYTES;
    const uint8_t *K_theta=d_Ktheta+(size_t)wid*(SHARED_SECRET_BYTES+SEED_BYTES);
    const uint8_t *hash_ek=d_hashek+(size_t)wid*SEED_BYTES;
    const uint64_t *gu0=d_u0+(size_t)wid*BV,*gv0=d_v0+(size_t)wid*BV;
    uint64_t *gure=(uint64_t*)d_ure+(size_t)wid*BV;
    uint64_t m_prime[(PARAM_SECURITY_BYTES+7)/8];
    for(unsigned i=0;i<(PARAM_SECURITY_BYTES+7)/8;i++) m_prime[i]=d_mprime[(size_t)wid*((PARAM_SECURITY_BYTES+7)/8)+i];
    for(int i=(int)lane;i<VEC_N1N2_SIZE_64;i+=32) vre[i]=0;
    __syncwarp();
    hqc3_code_encode_warp(vre,(const uint64_t*)m_prime,ws+16,lane);
    __syncwarp();
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32) gure[i] ^= d_r1[(size_t)wid*BV+i];
    for(int i=(int)lane;i<VEC_N1N2_SIZE_64;i+=32) vre[i] ^= d_tre[(size_t)wid*BV+i] ^ d_e[(size_t)wid*BV+i];
#if (PARAM_N1N2 % 64)
    if(lane==0) vre[VEC_N1N2_SIZE_64-1] &= ((1ULL<<(PARAM_N1N2%64))-1);
#endif
    __syncwarp();
    if(lane==0){
        memcpy((uint8_t*)ws,hash_ek,SEED_BYTES);
        memcpy((uint8_t*)ws+SEED_BYTES,salt,SALT_BYTES);
        ((uint8_t*)ws)[SEED_BYTES+SALT_BYTES]=HQC_J_FCT_DOMAIN;
    }
    __syncwarp();
    {
        kw_piece pc[6]={ {(const uint8_t*)ws,SEED_BYTES},{sigma,PARAM_SECURITY_BYTES},
            {(const uint8_t*)gu0,VEC_N_SIZE_BYTES},{(const uint8_t*)gv0,VEC_N1N2_SIZE_BYTES},
            {(const uint8_t*)ws+SEED_BYTES,SALT_BYTES},{(const uint8_t*)ws+SEED_BYTES+SALT_BYTES,1} };
        keccak_warp_hash_pieces((uint8_t*)(ws+8),SHARED_SECRET_BYTES,pc,6,SHA3_256_RATE,0x06,lane);
    }
    __syncwarp();
    if(lane==0){
        uint8_t K_bar[SHARED_SECRET_BYTES];
        memcpy(K_bar,(uint8_t*)(ws+8),SHARED_SECRET_BYTES);
        uint8_t result=0;
        result |= hqc3_vect_compare((uint8_t*)gu0,(uint8_t*)gure,VEC_N_SIZE_BYTES);
        result |= hqc3_vect_compare((uint8_t*)gv0,(uint8_t*)vre,VEC_N1N2_SIZE_BYTES);
        result -= 1;
        uint8_t *K_prime=K_out+(size_t)wid*SHARED_SECRET_BYTES;
        for(size_t i=0;i<SHARED_SECRET_BYTES;i++) K_prime[i]=(K_theta[i]&result)^(K_bar[i]&~result);
    }
    __syncwarp();
}

/* ======================================================================= KEYGEN */

extern "C" void hqc3_keygen_batch(uint8_t *pk, uint8_t *sk, const uint8_t *seeds, int B) {
    static int init = 0; if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 65536); init = 1; }
    uint8_t *d_seeds, *d_pk, *d_sk, *d_kpseed, *d_sigma;
    uint64_t *d_y, *d_h, *d_x, *d_s;
    cudaMalloc(&d_seeds, (size_t)B*SEED_BYTES);
    cudaMalloc(&d_pk, (size_t)B*PUBLIC_KEY_BYTES);
    cudaMalloc(&d_sk, (size_t)B*SECRET_KEY_BYTES);
    cudaMalloc(&d_y,(size_t)B*BV*8);
    cudaMalloc(&d_h,(size_t)B*BV*8);
    cudaMalloc(&d_x,(size_t)B*BV*8);
    cudaMalloc(&d_s,(size_t)B*BV*8);
    cudaMalloc(&d_kpseed,(size_t)B*2*SEED_BYTES);
    cudaMalloc(&d_sigma,(size_t)B*PARAM_SECURITY_BYTES);
    cudaMemcpy(d_seeds, seeds, (size_t)B*SEED_BYTES, cudaMemcpyHostToDevice);
    BmmaScratch sc;
    bmma_scratch_alloc(&sc, B);

    hqc3_bmma_kg_p0_warp<<<(B+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*ENW_WS_U64*8>>>(d_y,d_h,d_x,d_kpseed,d_sigma,d_seeds,B);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_s, d_y, d_h, B, &sc);
    hqc3_bmma_kg_p1_warp<<<(B+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*KGT_PERWARP_U64*8>>>(d_pk,d_sk,d_s,d_x,d_kpseed,d_sigma,d_seeds,B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc3_keygen_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(pk, d_pk, (size_t)B*PUBLIC_KEY_BYTES, cudaMemcpyDeviceToHost);
    cudaMemcpy(sk, d_sk, (size_t)B*SECRET_KEY_BYTES, cudaMemcpyDeviceToHost);
    bmma_scratch_free(&sc);
    cudaFree(d_seeds);
    cudaFree(d_pk);
    cudaFree(d_sk);
    cudaFree(d_y);
    cudaFree(d_h);
    cudaFree(d_x);
    cudaFree(d_s);
    cudaFree(d_kpseed);
    cudaFree(d_sigma);
}

/* ======================================================================= ENCAPS */

extern "C" void hqc3_encaps_batch(uint8_t *c_kem, uint8_t *K, const uint8_t *ek,
                                  const uint8_t *m, const uint8_t *salt, int B) {
    static int init = 0; if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 65536); init = 1; }
    uint8_t *d_ek,*d_m,*d_salt,*d_ck,*d_K;
    uint64_t *d_h,*d_s,*d_r1,*d_r2,*d_e,*d_v,*d_u,*d_tmp;
    cudaMalloc(&d_ek,(size_t)B*PUBLIC_KEY_BYTES);
    cudaMalloc(&d_m,(size_t)B*PARAM_SECURITY_BYTES);
    cudaMalloc(&d_salt,(size_t)B*SALT_BYTES);
    cudaMalloc(&d_ck,(size_t)B*CIPHERTEXT_BYTES);
    cudaMalloc(&d_K,(size_t)B*SHARED_SECRET_BYTES);
    cudaMalloc(&d_h,(size_t)B*BV*8);
    cudaMalloc(&d_s,(size_t)B*BV*8);
    cudaMalloc(&d_r1,(size_t)B*BV*8);
    cudaMalloc(&d_r2,(size_t)B*BV*8);
    cudaMalloc(&d_e,(size_t)B*BV*8);
    cudaMalloc(&d_v,(size_t)B*BV*8);
    cudaMalloc(&d_u,(size_t)B*BV*8);
    cudaMalloc(&d_tmp,(size_t)B*BV*8);
    cudaMemcpy(d_ek,ek,(size_t)B*PUBLIC_KEY_BYTES,cudaMemcpyHostToDevice);
    cudaMemcpy(d_m,m,(size_t)B*PARAM_SECURITY_BYTES,cudaMemcpyHostToDevice);
    cudaMemcpy(d_salt,salt,(size_t)B*SALT_BYTES,cudaMemcpyHostToDevice);
    BmmaScratch sc;
    bmma_scratch_alloc(&sc, B);

    hqc3_bmma_en_p0_warp<<<(B+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*ENW_WS_U64*8>>>(d_h,d_s,d_r1,d_r2,d_e,d_v,d_K,d_ek,d_m,d_salt,B);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_u,   d_r2, d_h, B, &sc);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_tmp, d_r2, d_s, B, &sc);
    hqc3_bmma_en_p1_warp<<<(B+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,0>>>(d_ck,d_u,d_tmp,d_r1,d_e,d_v,d_salt,B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc3_encaps_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(c_kem,d_ck,(size_t)B*CIPHERTEXT_BYTES,cudaMemcpyDeviceToHost);
    cudaMemcpy(K,d_K,(size_t)B*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost);
    bmma_scratch_free(&sc);
    cudaFree(d_ek);
    cudaFree(d_m);
    cudaFree(d_salt);
    cudaFree(d_ck);
    cudaFree(d_K);
    cudaFree(d_h);
    cudaFree(d_s);
    cudaFree(d_r1);
    cudaFree(d_r2);
    cudaFree(d_e);
    cudaFree(d_v);
    cudaFree(d_u);
    cudaFree(d_tmp);
}

/* ======================================================================= DECAPS */

extern "C" void hqc3_decaps_batch(uint8_t *K, const uint8_t *c_kem, const uint8_t *dk, int B) {
    static int init = 0; if (!init) { cudaDeviceSetLimit(cudaLimitStackSize, 65536); init = 1; }
    const int MPW = (PARAM_SECURITY_BYTES + 7) / 8;
    uint8_t *d_ck,*d_dk,*d_K,*d_salt,*d_Ktheta,*d_hashek;
    uint64_t *d_y,*d_u0,*d_v0,*d_t1,*d_h,*d_s,*d_r1,*d_r2,*d_e,*d_ure,*d_tre,*d_mprime;
    cudaMalloc(&d_ck,(size_t)B*CIPHERTEXT_BYTES);
    cudaMalloc(&d_dk,(size_t)B*SECRET_KEY_BYTES);
    cudaMalloc(&d_K,(size_t)B*SHARED_SECRET_BYTES);
    cudaMalloc(&d_salt,(size_t)B*SALT_BYTES);
    cudaMalloc(&d_Ktheta,(size_t)B*(SHARED_SECRET_BYTES+SEED_BYTES));
    cudaMalloc(&d_hashek,(size_t)B*SEED_BYTES);
    cudaMalloc(&d_y,(size_t)B*BV*8);
    cudaMalloc(&d_u0,(size_t)B*BV*8);
    cudaMalloc(&d_v0,(size_t)B*BV*8);
    cudaMalloc(&d_t1,(size_t)B*BV*8);
    cudaMalloc(&d_h,(size_t)B*BV*8);
    cudaMalloc(&d_s,(size_t)B*BV*8);
    cudaMalloc(&d_r1,(size_t)B*BV*8);
    cudaMalloc(&d_r2,(size_t)B*BV*8);
    cudaMalloc(&d_e,(size_t)B*BV*8);
    cudaMalloc(&d_ure,(size_t)B*BV*8);
    cudaMalloc(&d_tre,(size_t)B*BV*8);
    cudaMalloc(&d_mprime,(size_t)B*MPW*8);
    cudaMemcpy(d_ck,c_kem,(size_t)B*CIPHERTEXT_BYTES,cudaMemcpyHostToDevice);
    cudaMemcpy(d_dk,dk,(size_t)B*SECRET_KEY_BYTES,cudaMemcpyHostToDevice);
    BmmaScratch sc;
    bmma_scratch_alloc(&sc, B);

    hqc3_bmma_dc_p0_warp<<<(B+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,0>>>(d_y,d_u0,d_v0,d_salt,d_ck,d_dk,B);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_t1, d_y, d_u0, B, &sc);
    hqc3_bmma_dc_p1_warp<<<(B+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*DCW_PERWARP_U64*8>>>(d_h,d_s,d_r1,d_r2,d_e,d_mprime,d_Ktheta,d_hashek,d_t1,d_v0,d_dk,d_salt,B);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_ure, d_r2, d_h, B, &sc);
    bmma_mul_dev<BMMA_KEM_S,BMMA_KEM_TB>(d_tre, d_r2, d_s, B, &sc);
    hqc3_bmma_dc_p2_warp<<<(B+ENW_WPB-1)/ENW_WPB,ENW_WPB*32,ENW_WPB*DP2_PERWARP_U64*8>>>(d_K,d_ure,d_tre,d_r1,d_e,d_mprime,d_u0,d_v0,d_salt,d_Ktheta,d_hashek,d_dk,B);
    { cudaError_t e_ = cudaGetLastError(); if (e_ == cudaSuccess) e_ = cudaDeviceSynchronize();
      if (e_ != cudaSuccess) { fprintf(stderr, "hqc3_decaps_batch: CUDA error: %s (see README, Requirements)\n", cudaGetErrorString(e_)); exit(1); } }

    cudaMemcpy(K,d_K,(size_t)B*SHARED_SECRET_BYTES,cudaMemcpyDeviceToHost);
    bmma_scratch_free(&sc);
    cudaFree(d_ck);
    cudaFree(d_dk);
    cudaFree(d_K);
    cudaFree(d_salt);
    cudaFree(d_Ktheta);
    cudaFree(d_hashek);
    cudaFree(d_y);
    cudaFree(d_u0);
    cudaFree(d_v0);
    cudaFree(d_t1);
    cudaFree(d_h);
    cudaFree(d_s);
    cudaFree(d_r1);
    cudaFree(d_r2);
    cudaFree(d_e);
    cudaFree(d_ure);
    cudaFree(d_tre);
    cudaFree(d_mprime);
}
