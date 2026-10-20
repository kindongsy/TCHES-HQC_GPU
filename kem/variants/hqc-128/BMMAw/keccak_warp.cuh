#ifndef KECCAK_WARP_CUH
#define KECCAK_WARP_CUH
#define KW_FULL 0xFFFFFFFFu
__device__ __forceinline__ uint64_t kw_rol(uint64_t x,int n){ return n?((x<<n)|(x>>(64-n))):x; }
__device__ __constant__ int KW_RHO[25]   = {0,1,62,28,27, 36,44,6,55,20, 3,10,43,25,39, 41,45,15,21,8, 18,2,61,56,14};
__device__ __constant__ int KW_PISRC[25] = {0,6,12,18,24, 3,9,10,16,22, 1,7,13,19,20, 4,5,11,17,23, 2,8,14,15,21};

__device__ inline uint64_t keccak_f1600_warp(uint64_t a, unsigned lane){
    const unsigned x=lane%5u, y=lane/5u;
    for(int r=0;r<NROUNDS;++r){
        uint64_t C = __shfl_sync(KW_FULL,a,x)^__shfl_sync(KW_FULL,a,x+5u)^__shfl_sync(KW_FULL,a,x+10u)
                   ^ __shfl_sync(KW_FULL,a,x+15u)^__shfl_sync(KW_FULL,a,x+20u);
        uint64_t D = __shfl_sync(KW_FULL,C,(x+4u)%5u) ^ kw_rol(__shfl_sync(KW_FULL,C,(x+1u)%5u),1);
        a ^= D;
        a = kw_rol(a, KW_RHO[lane<25?lane:0]);
        a = __shfl_sync(KW_FULL, a, KW_PISRC[lane<25?lane:0]);
        uint64_t n1=__shfl_sync(KW_FULL,a,((x+1u)%5u)+5u*y), n2=__shfl_sync(KW_FULL,a,((x+2u)%5u)+5u*y);
        a ^= (~n1)&n2;
        if(lane==0) a ^= KeccakF_RoundConstants[r];
    }
    return a;
}

#define KW_RATE 136
__device__ inline void shake256_expand_warp(uint8_t *out, const uint8_t *seed, int seedlen,
                                            uint8_t domain, int outlen, unsigned lane){
    const int msglen = seedlen + 1;
    uint64_t a = 0;
    if(lane<25){ uint64_t w=0; for(int b=0;b<8;b++){ int idx=(int)lane*8+b;
        uint8_t by=(idx<seedlen)?seed[idx]:(idx==seedlen)?domain:0;
        w|=((uint64_t)by)<<(8*b);
        } a=w; }
    if(lane==(unsigned)(msglen/8)) a ^= ((uint64_t)0x1F)<<(8*(msglen%8));
    if(lane==(unsigned)((KW_RATE-1)/8)) a ^= ((uint64_t)0x80)<<(8*((KW_RATE-1)%8));
    int produced=0;
    while(produced<outlen){
        a = keccak_f1600_warp(a, lane);
        int blk = (outlen-produced < KW_RATE)?(outlen-produced):KW_RATE;
        if(lane<17){ for(int b=0;b<8;b++){ int off=(int)lane*8+b; if(off<blk) out[produced+off]=(uint8_t)(a>>(8*b)); } }
        produced += blk;
    }
}

/* General warp Keccak hash/XOF: absorb (in[0..inlen) || dom), squeeze outlen bytes. */
__device__ inline void keccak_warp_hash(uint8_t *out, int outlen, const uint8_t *in, int inlen,
                                        uint8_t dom, int rate, uint8_t pad, unsigned lane){
    const int rw = rate/8;
    uint64_t a = 0;
    int pos = 0;
    while(inlen - pos >= rate){
        if((int)lane < rw){ uint64_t w=0; for(int b=0;b<8;b++) w|=((uint64_t)in[pos+(int)lane*8+b])<<(8*b); a ^= w; }
        a = keccak_f1600_warp(a, lane);
        pos += rate;
    }
    int rem = inlen - pos;
    if((int)lane < rw){ uint64_t w=0; for(int b=0;b<8;b++){ int idx=(int)lane*8+b;
        uint8_t by=(idx<rem)?in[pos+idx]:(idx==rem)?dom:0;
        w|=((uint64_t)by)<<(8*b);
        } a ^= w; }
    int pp = rem+1;
    if(lane==(unsigned)(pp/8)) a ^= ((uint64_t)pad)<<(8*(pp%8));
    if(lane==(unsigned)((rate-1)/8)) a ^= ((uint64_t)0x80)<<(8*((rate-1)%8));
    int produced=0;
    while(produced<outlen){
        a = keccak_f1600_warp(a, lane);
        int blk = (outlen-produced < rate)?(outlen-produced):rate;
        if((int)lane < rw){ for(int b=0;b<8;b++){ int off=(int)lane*8+b; if(off<blk) out[produced+off]=(uint8_t)(a>>(8*b)); } }
        produced += blk;
    }
}
typedef struct { const uint8_t *p; int len; } kw_piece;
__device__ __forceinline__ uint8_t kw_byte_at(const kw_piece *pc, int npc, int g){
    for(int i=0;i<npc;i++){ if(g<pc[i].len) return pc[i].p[g]; g-=pc[i].len; } return 0;
}
__device__ inline void keccak_warp_hash_pieces(uint8_t *out, int outlen, const kw_piece *pc, int npc,
                                               int rate, uint8_t pad, unsigned lane){
    const int rw = rate/8;
    int total=0;
    for(int i=0;i<npc;i++) total+=pc[i].len;
    uint64_t a=0;
    int pos=0;
    while(total - pos >= rate){
        if((int)lane<rw){ uint64_t w=0; for(int b=0;b<8;b++) w|=((uint64_t)kw_byte_at(pc,npc,pos+(int)lane*8+b))<<(8*b); a^=w; }
        a=keccak_f1600_warp(a,lane);
        pos+=rate;
    }
    int rem=total-pos;
    if((int)lane<rw){ uint64_t w=0; for(int b=0;b<8;b++){ int idx=(int)lane*8+b;
        uint8_t by=(idx<rem)?kw_byte_at(pc,npc,pos+idx):(idx==rem)?pad:0;
        w|=((uint64_t)by)<<(8*b);
        } a^=w; }
    if(lane==(unsigned)((rate-1)/8)) a ^= ((uint64_t)0x80)<<(8*((rate-1)%8));
    int produced=0;
    while(produced<outlen){ a=keccak_f1600_warp(a,lane);
        int blk=(outlen-produced<rate)?(outlen-produced):rate;
        if((int)lane<rw){ for(int b=0;b<8;b++){ int off=(int)lane*8+b; if(off<blk) out[produced+off]=(uint8_t)(a>>(8*b)); } }
        produced+=blk; }
}
#endif
