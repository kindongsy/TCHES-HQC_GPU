#include "hqc192_polymul.cu"

#define BENCH_PARAM_N       35851
#define BENCH_CANONICAL_U64 561
#define BMASK(a,s) ((1ULL<<((a)%(s)))-1)

static void schoolbook(uint64_t *r, const uint64_t *a, const uint64_t *b, int n){
    for(int i=0;i<2*n;i++) r[i]=0;
    for(int i=0;i<n*64;i++){ if(!((a[i>>6]>>(i&63))&1)) continue;
        for(int j=0;j<n*64;j++) if((b[j>>6]>>(j&63))&1){int k=i+j;r[k>>6]^=(1ULL<<(k&63));}}}
static void reduce_cpu(uint64_t *o,const uint64_t *a){ int vn=561,sh=BENCH_PARAM_N&63,ish=64-sh;
    for(int i=0;i<vn;i++){uint64_t hi=i+vn-1,r=a[hi]>>sh,c=a[hi+1]<<ish;o[i]=a[i]^r^c;if(i==vn-1)o[i]&=BMASK(BENCH_PARAM_N,64);}}
static void vect_mul_cpu(uint64_t *o,const uint64_t *v1,const uint64_t *v2){ int n=561;
    uint64_t v1c[561],v2c[561]; for(int i=0;i<n;i++){v1c[i]=v1[i];v2c[i]=v2[i];}
    v1c[n-1]&=BMASK(BENCH_PARAM_N,64);
    v2c[n-1]&=BMASK(BENCH_PARAM_N,64);
    uint64_t *un=(uint64_t*)calloc(2*n,8);
    schoolbook(un,v1c,v2c,n);
    reduce_cpu(o,un);
    free(un);
    }
static void gen(uint64_t *a,uint64_t *b,unsigned s){ srand(s);
    for(int i=0;i<561;i++){a[i]=((uint64_t)(unsigned)rand()<<32)|(unsigned)rand();b[i]=((uint64_t)(unsigned)rand()<<32)|(unsigned)rand();}
    a[560]&=BMASK(BENCH_PARAM_N,64);
    b[560]&=BMASK(BENCH_PARAM_N,64);
    }
#define CK(c) do{cudaError_t e=(c); if(e){printf("CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

static bool verify_once(unsigned seed){
    uint64_t ha[561],hb[561];
    gen(ha,hb,seed);
    uint64_t ap[HQC_INPUT_U64]={0},bp[HQC_INPUT_U64]={0};
    for(int i=0;i<561;i++){ap[i]=ha[i];bp[i]=hb[i];}
    uint8_t *da,*db,*dc;
    CK(cudaMalloc(&da,HQC_INPUT_BYTES));
    CK(cudaMalloc(&db,HQC_INPUT_BYTES));
    CK(cudaMalloc(&dc,HQC_OUTPUT_BYTES));
    CK(cudaMemcpy(da,ap,HQC_INPUT_BYTES,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db,bp,HQC_INPUT_BYTES,cudaMemcpyHostToDevice));
    CK(cudaMemset(dc,0,HQC_OUTPUT_BYTES));
    hqc192_polymul_kernel<<<1,32,HQC_WARP_WS_BYTES>>>(dc,da,db);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    uint64_t gpu[561],cpu[561];
    CK(cudaMemcpy(gpu,dc,561*8,cudaMemcpyDeviceToHost));
    vect_mul_cpu(cpu,ha,hb);
    printf("  [cpu-vs-gpu] first input a[0]=%016lx b[0]=%016lx -> first output word c[0]: cpu=%016lx gpu=%016lx  %s\n",(unsigned long)ha[0],(unsigned long)hb[0],(unsigned long)cpu[0],(unsigned long)gpu[0],cpu[0]==gpu[0]?"MATCH":"DIFF");
    bool ok=true; for(int i=0;i<561;i++) if(gpu[i]!=cpu[i]){ok=false;printf("  diff@%d gpu=%016lx cpu=%016lx\n",i,(unsigned long)gpu[i],(unsigned long)cpu[i]);break;}
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    return ok;
}
static double g_peak = 0.0;
static int g_peak_n = 0;

static int fcmp(const void*x,const void*y){float a=*(const float*)x,b=*(const float*)y;return(a>b)-(a<b);}
static void bench(const char*label,int grid,int block){
    int warps=grid*(block/32);
    size_t inb=(size_t)warps*HQC_INPUT_BYTES, outb=(size_t)warps*HQC_OUTPUT_BYTES;
    size_t smem=(size_t)(block/32)*HQC_WARP_WS_BYTES;
    uint8_t *da,*db,*dc;
    CK(cudaMalloc(&da,inb));
    CK(cudaMalloc(&db,inb));
    CK(cudaMalloc(&dc,outb));
    CK(cudaMemset(da,0x5a,inb));
    CK(cudaMemset(db,0x3c,inb));
    cudaEvent_t e0,e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for(int w=0;w<5;w++) hqc192_polymul_kernel<<<grid,block,smem>>>(dc,da,db);
    if(cudaGetLastError()!=cudaSuccess){
        printf("  %-22s grid=%-6d block=%-3d warps=%-6d  --  (does not launch on this GPU)\n",
               label,grid,block,warps);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(da);
        cudaFree(db);
        cudaFree(dc);
        return;
    }
    CK(cudaDeviceSynchronize());
    const int R=20;
    float t[R];
    for(int i=0;i<R;i++){cudaEventRecord(e0);hqc192_polymul_kernel<<<grid,block,smem>>>(dc,da,db);cudaEventRecord(e1);cudaEventSynchronize(e1);float ms=0;cudaEventElapsedTime(&ms,e0,e1);t[i]=ms*1000.f;}
    qsort(t,R,sizeof(float),fcmp);
    double med=t[R/2];
    printf("  %-22s grid=%-6d block=%-3d warps=%-6d  median=%10.2f us  tput=%10.0f ops/s\n",
        label,grid,block,warps,med, med>0?warps*1e6/med:0);
    printf("SWEEP %d %.4f %.0f\n", warps, med/warps, med>0?warps*1e6/med:0);
    if(med>0 && warps*1e6/med > g_peak){ g_peak = warps*1e6/med; g_peak_n = warps; }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
}
int main(void){
    setbuf(stdout,NULL);
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 65536));
    CK(cudaFuncSetAttribute(hqc192_polymul_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,99*1024));
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p,0);
    printf("=== FG HQC-3 polymul (warp, n=35851) ===\n");
    printf("GPU: %s (SM %d.%d, %d SMs)  warp ws=%d B\n",p.name,p.major,p.minor,p.multiProcessorCount,HQC_WARP_WS_BYTES);
    printf("[verify]\n");
    bool ok=true;
    for(int i=0;i<3;i++){bool q=verify_once(0xC0FFEEu+i);printf("  #%d %s\n",i,q?"PASS":"FAIL");ok&=q;}
    if(!ok){printf("VERIFY FAILED\n");return 1;}
    { size_t inb=(size_t)8192*HQC_INPUT_BYTES, outb=(size_t)8192*HQC_OUTPUT_BYTES;
      uint8_t *wa,*wb,*wc;
      CK(cudaMalloc(&wa,inb));
      CK(cudaMalloc(&wb,inb));
      CK(cudaMalloc(&wc,outb));
      CK(cudaMemset(wa,0x5a,inb));
      CK(cudaMemset(wb,0x3c,inb));
      for(int k=0;k<30;k++) hqc192_polymul_kernel<<<8192,32,HQC_WARP_WS_BYTES>>>(wc,wa,wb);
      CK(cudaDeviceSynchronize());
      cudaFree(wa);
      cudaFree(wb);
      cudaFree(wc);
      }
    printf("[bench]  SM clock now: ");
    fflush(stdout);
    { int rc=system("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader|head -1"); (void)rc; }
    { int Ns[]={1,16,64,256,1024,4096,16384,24576};
      int WPs[]={1,2,3,4};
      for(int w=0;w<4;w++) for(int q=0;q<8;q++){
        int wp=WPs[w], N=Ns[q], grid=(N+wp-1)/wp;
        char lbl[48];
        snprintf(lbl,48,"sweep wpb=%d",wp);
        bench(lbl,grid,wp*32); } }
    printf("  >>> PEAK throughput = %.0f polymul/s @ N=%d\n", g_peak, g_peak_n);
    return 0;
}
