#ifndef BMMA_SAMPLE_BUF_CUH
#define BMMA_SAMPLE_BUF_CUH
__device__ inline void hqc5_vect_gen_support2_buf(uint32_t *support, uint16_t weight, const uint32_t *rand_u32){
    for(size_t i=0;i<weight;++i){ uint64_t buff=rand_u32[i]; support[i]=i+((buff*(PARAM_N-i))>>32); }
    for(int32_t i=(weight-1);i-->0;){
        uint32_t found=0;
        for(size_t j=i+1;j<weight;++j) found|=compare_u32(support[j],support[i]);
        uint32_t mask=-found;
        support[i]=(mask&i)^(~mask&support[i]);
    }
}
__device__ inline void hqc5_vect_sample_fixed_weight2_buf(uint64_t *v, uint16_t weight, const uint32_t *rand_u32){
    uint32_t support[PARAM_OMEGA_R]={0};
    hqc5_vect_gen_support2_buf(support,weight,rand_u32);
    vect_write_support_to_vector(v,support,weight);
}

/* warp version: generate(warp) + dedup(outer seq, inner warp-reduce) + write_support(warp word loop). */
__device__ inline void hqc5_vect_sample_fixed_weight2_buf_warp(uint64_t *v, uint16_t weight,
        const uint32_t *rand_u32, uint32_t *support, unsigned lane){
    for(int i=(int)lane;i<weight;i+=32) support[i]=i+(uint32_t)(((uint64_t)rand_u32[i]*(PARAM_N-i))>>32);
    __syncwarp();
    for(int i=weight-1; --i>=0;){
        uint32_t found=0;
        for(int j=i+1+(int)lane;j<weight;j+=32) found|=compare_u32(support[j],support[i]);
        for(int o=16;o;o>>=1) found|=__shfl_xor_sync(0xFFFFFFFFu,found,o);
        if(lane==0){ uint32_t m=-found; support[i]=(m&i)^(~m&support[i]); }
        __syncwarp();
    }
    for(int i=(int)lane;i<VEC_N_SIZE_64;i+=32){
        uint64_t val=0;
        for(int j=0;j<weight;j++){
            uint64_t mask=-(uint64_t)((support[j]>>6)==(uint32_t)i);
            val|=mask&(1ULL<<(support[j]&63));
        }
        v[i]=val;
    }
    __syncwarp();
}

#endif
