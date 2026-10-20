#include "hqc192_polymul_dispatch.cu"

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

typedef cudaError_t (*launch_fn)(uint8_t*,const uint8_t*,const uint8_t*,int,cudaStream_t);

static bool verify(const char* name, launch_fn fn, int N){
    uint64_t *ha=(uint64_t*)malloc((size_t)N*561*8), *hb=(uint64_t*)malloc((size_t)N*561*8);
    uint8_t *hin_a=(uint8_t*)calloc((size_t)N,HQC_INPUT_BYTES), *hin_b=(uint8_t*)calloc((size_t)N,HQC_INPUT_BYTES);
    for(int p=0;p<N;p++){ gen(ha+(size_t)p*561, hb+(size_t)p*561, 0xC0FFEEu+p);
        memcpy(hin_a+(size_t)p*HQC_INPUT_BYTES, ha+(size_t)p*561, 561*8);
        memcpy(hin_b+(size_t)p*HQC_INPUT_BYTES, hb+(size_t)p*561, 561*8); }
    uint8_t *da,*db,*dc;
    CK(cudaMalloc(&da,(size_t)N*HQC_INPUT_BYTES));
    CK(cudaMalloc(&db,(size_t)N*HQC_INPUT_BYTES));
    CK(cudaMalloc(&dc,(size_t)N*HQC_OUTPUT_BYTES));
    CK(cudaMemcpy(da,hin_a,(size_t)N*HQC_INPUT_BYTES,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db,hin_b,(size_t)N*HQC_INPUT_BYTES,cudaMemcpyHostToDevice));
    CK(cudaMemset(dc,0,(size_t)N*HQC_OUTPUT_BYTES));
    CK(fn(dc,da,db,N,0));
    CK(cudaDeviceSynchronize());
    uint8_t *hc=(uint8_t*)malloc((size_t)N*HQC_OUTPUT_BYTES);
    CK(cudaMemcpy(hc,dc,(size_t)N*HQC_OUTPUT_BYTES,cudaMemcpyDeviceToHost));
    bool ok=true;
    uint64_t cpu[561];
    for(int p=0;p<N&&ok;p++){ vect_mul_cpu(cpu, ha+(size_t)p*561, hb+(size_t)p*561);
        const uint64_t* g=(const uint64_t*)(hc+(size_t)p*HQC_OUTPUT_BYTES);
        if(p==0) printf("  [cpu-vs-gpu] %s first input a[0]=%016lx b[0]=%016lx -> first output word c[0]: cpu=%016lx gpu=%016lx  %s\n",name,(unsigned long)ha[0],(unsigned long)hb[0],(unsigned long)cpu[0],(unsigned long)g[0],cpu[0]==g[0]?"MATCH":"DIFF");
        for(int i=0;i<561;i++) if(g[i]!=cpu[i]){ printf("  %s FAIL p=%d w=%d g=%016lx c=%016lx\n",name,p,i,(unsigned long)g[i],(unsigned long)cpu[i]); ok=false; break; } }
    printf("verify %s (N=%d): %s\n", name, N, ok?"PASS":"FAIL");
    free(ha);
    free(hb);
    free(hin_a);
    free(hin_b);
    free(hc);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    return ok;
}
static double g_peak = 0.0;
static int g_peak_n = 0;

static int fcmp(const void*x,const void*y){float a=*(const float*)x,b=*(const float*)y;return(a>b)-(a<b);}
static void bench(const char* label, launch_fn fn, int N){
    uint8_t *da,*db,*dc;
    CK(cudaMalloc(&da,(size_t)N*HQC_INPUT_BYTES));
    CK(cudaMalloc(&db,(size_t)N*HQC_INPUT_BYTES));
    CK(cudaMalloc(&dc,(size_t)N*HQC_OUTPUT_BYTES));
    CK(cudaMemset(da,0x5a,(size_t)N*HQC_INPUT_BYTES));
    CK(cudaMemset(db,0x3c,(size_t)N*HQC_INPUT_BYTES));
    cudaEvent_t e0,e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for(int w=0;w<5;w++){ CK(fn(dc,da,db,N,0)); } CK(cudaDeviceSynchronize());
    const int R=20;
    float t[R];
    for(int i=0;i<R;i++){cudaEventRecord(e0);fn(dc,da,db,N,0);cudaEventRecord(e1);cudaEventSynchronize(e1);float ms=0;cudaEventElapsedTime(&ms,e0,e1);t[i]=ms*1000.f;}
    qsort(t,R,sizeof(float),fcmp);
    double med=t[R/2];
    printf("  %-26s N=%-6d  median=%10.2f us  per-poly=%8.3f us  tput=%10.0f ops/s\n",
        label,N,med,med/N, med>0?N*1e6/med:0);
    printf("SWEEP %d %.4f %.0f\n", N, med/N, med>0?N*1e6/med:0);
    if(med>0 && N*1e6/med > g_peak){ g_peak = N*1e6/med; g_peak_n = N; }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
}
int main(void){
    setbuf(stdout,NULL);
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 65536));
    hqc192_polymul_dispatch_init();
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p,0);
    printf("=== FG multi-warp (02b) HQC-3 polymul (n=35851) ===\n");
    printf("GPU: %s sm_%d%d  SMs=%d  blk ws=%d B\n",p.name,p.major,p.minor,p.multiProcessorCount,HQC_BLK_WS_BYTES);
    printf("[verify both paths]\n");
    bool ok=true;
    ok &= verify("4warp",       launch_4warp,       4);
    ok &= verify("cross2warp",  launch_cross2warp,  4);
    ok &= verify("dispatch",    hqc192_polymul_dispatch, 4);
    if(!ok){printf("VERIFY FAILED\n");return 1;}
    { size_t inb=(size_t)8192*HQC_INPUT_BYTES, outb=(size_t)8192*HQC_OUTPUT_BYTES;
      uint8_t *wa,*wb,*wc;
      CK(cudaMalloc(&wa,inb));
      CK(cudaMalloc(&wb,inb));
      CK(cudaMalloc(&wc,outb));
      CK(cudaMemset(wa,0x5a,inb));
      CK(cudaMemset(wb,0x3c,inb));
      for(int k=0;k<30;k++){ CK(launch_cross2warp(wc,wa,wb,8192,0)); } CK(cudaDeviceSynchronize());
      cudaFree(wa);
      cudaFree(wb);
      cudaFree(wc);
      }
    printf("[bench]  SM clock now: ");
    fflush(stdout);
    { int rc=system("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader|head -1"); (void)rc; }
    { int Ns[]={1,16,64,256,1024,4096,16384,32768};
      for(int q=0;q<8;q++) bench("sweep(dispatch)", hqc192_polymul_dispatch, Ns[q]); }
    printf("  >>> PEAK throughput = %.0f polymul/s @ N=%d\n", g_peak, g_peak_n);
    return 0;
}
