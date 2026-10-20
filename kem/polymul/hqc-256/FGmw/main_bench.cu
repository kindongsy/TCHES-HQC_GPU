#include "hqc5_polymul_mw.cu"
#ifdef HQC5_HAVE_A
#endif

#define BENCH_PARAM_N 57637
#define BENCH_U64     901
#define BMASK(a,s) ((1ULL<<((a)%(s)))-1)
static void schoolbook(uint64_t *r,const uint64_t *a,const uint64_t *b,int n){
    for(int i=0;i<2*n;i++) r[i]=0;
    for(int i=0;i<n*64;i++){ if(!((a[i>>6]>>(i&63))&1)) continue;
        for(int j=0;j<n*64;j++) if((b[j>>6]>>(j&63))&1){int k=i+j;r[k>>6]^=(1ULL<<(k&63));}}}
static void reduce_cpu(uint64_t *o,const uint64_t *a){int vn=BENCH_U64,sh=BENCH_PARAM_N&63,is=64-sh;
    for(int i=0;i<vn;i++){uint64_t hi=i+vn-1,r=a[hi]>>sh,c=a[hi+1]<<is;o[i]=a[i]^r^c;if(i==vn-1)o[i]&=BMASK(BENCH_PARAM_N,64);}}
static void vmul_cpu(uint64_t *o,const uint64_t *u,const uint64_t *v){int n=BENCH_U64;
    uint64_t *uc=(uint64_t*)malloc(n*8),*vc=(uint64_t*)malloc(n*8);
    memcpy(uc,u,n*8);
    memcpy(vc,v,n*8);
    uc[n-1]&=BMASK(BENCH_PARAM_N,64);
    vc[n-1]&=BMASK(BENCH_PARAM_N,64);
    uint64_t *un=(uint64_t*)calloc(2*n,8);
    schoolbook(un,uc,vc,n);
    reduce_cpu(o,un);
    free(un);
    free(uc);
    free(vc);
    }
static void gen(uint64_t *a,uint64_t *b,unsigned s){srand(s);
    for(int i=0;i<BENCH_U64;i++){a[i]=((uint64_t)(unsigned)rand()<<32)|(unsigned)rand();b[i]=((uint64_t)(unsigned)rand()<<32)|(unsigned)rand();}
    a[BENCH_U64-1]&=BMASK(BENCH_PARAM_N,64);
    b[BENCH_U64-1]&=BMASK(BENCH_PARAM_N,64);
    }
#define CK(c) do{cudaError_t e=(c); if(e){printf("CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
typedef void(*kern)(uint8_t*,const uint8_t*,const uint8_t*);

static bool verify(const char*nm, kern K, size_t smem, unsigned seed){
    uint64_t ha[BENCH_U64],hb[BENCH_U64];
    gen(ha,hb,seed);
    uint64_t ap[HQC_INPUT_U64]={0},bp[HQC_INPUT_U64]={0};
    for(int i=0;i<BENCH_U64;i++){ap[i]=ha[i];bp[i]=hb[i];}
    uint8_t *da,*db,*dc;
    CK(cudaMalloc(&da,HQC_INPUT_BYTES));
    CK(cudaMalloc(&db,HQC_INPUT_BYTES));
    CK(cudaMalloc(&dc,HQC_OUTPUT_BYTES));
    CK(cudaMemcpy(da,ap,HQC_INPUT_BYTES,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db,bp,HQC_INPUT_BYTES,cudaMemcpyHostToDevice));
    CK(cudaMemset(dc,0,HQC_OUTPUT_BYTES));
    K<<<1,64,smem>>>(dc,da,db);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    uint64_t g[BENCH_U64],c[BENCH_U64];
    CK(cudaMemcpy(g,dc,BENCH_U64*8,cudaMemcpyDeviceToHost));
    vmul_cpu(c,ha,hb);
    printf("  [cpu-vs-gpu] %s first input a[0]=%016lx b[0]=%016lx -> first output word c[0]: cpu=%016lx gpu=%016lx  %s\n",nm,(unsigned long)ha[0],(unsigned long)hb[0],(unsigned long)c[0],(unsigned long)g[0],c[0]==g[0]?"MATCH":"DIFF");
    bool ok=true;for(int i=0;i<BENCH_U64;i++)if(g[i]!=c[i]){ok=false;printf("  %s diff@%d g=%016lx c=%016lx\n",nm,i,(unsigned long)g[i],(unsigned long)c[i]);break;}
    printf("verify %s seed %08x: %s\n",nm,seed,ok?"PASS":"FAIL");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    return ok;
    }
static double g_peak = 0.0;
static int g_peak_n = 0;

static int fcmp(const void*x,const void*y){float a=*(const float*)x,b=*(const float*)y;return(a>b)-(a<b);}
static void bench(const char*tag, kern K, size_t smem, int N){
    size_t inb=(size_t)N*HQC_INPUT_BYTES,outb=(size_t)N*HQC_OUTPUT_BYTES;
    uint8_t *da,*db,*dc;
    CK(cudaMalloc(&da,inb));
    CK(cudaMalloc(&db,inb));
    CK(cudaMalloc(&dc,outb));
    CK(cudaMemset(da,0x5a,inb));
    CK(cudaMemset(db,0x3c,inb));
    cudaEvent_t e0,e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for(int w=0;w<5;w++)K<<<N,64,smem>>>(dc,da,db); CK(cudaDeviceSynchronize());
    const int R=15;
    float t[R];
    for(int i=0;i<R;i++){cudaEventRecord(e0);K<<<N,64,smem>>>(dc,da,db);cudaEventRecord(e1);cudaEventSynchronize(e1);float ms=0;cudaEventElapsedTime(&ms,e0,e1);t[i]=ms*1000.f;}
    qsort(t,R,sizeof(float),fcmp);
    double med=t[R/2];
    printf("SWEEP %s %d %.4f %.0f\n",tag,N,med/N,med>0?N*1e6/med:0);
    if(med>0 && N*1e6/med > g_peak){ g_peak = N*1e6/med; g_peak_n = N; }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    }

int main(){
    setbuf(stdout,NULL);
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 65536));
    CK(cudaFuncSetAttribute(hqc5_mw_B_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,99*1024));
#ifdef HQC5_HAVE_A
    CK(cudaFuncSetAttribute(hqc5_mw_A_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,99*1024));
#endif
    printf("=== HQC-5 FG multi-warp (n=57637, 2 warps/block): B=65536-Karatsuba%s ===\n",
#ifdef HQC5_HAVE_A
        "  A=131072-FFT");
#else
        "  (A pending)");
#endif
    bool ok=true;
    ok&=verify("B",hqc5_mw_B_kernel,HQC_MWB_WS_BYTES,0xC0FFEE);
    ok&=verify("B",hqc5_mw_B_kernel,HQC_MWB_WS_BYTES,0xC0FFEF);
#ifdef HQC5_HAVE_A
    ok&=verify("A",hqc5_mw_A_kernel,HQC_MWA_WS_BYTES,0xC0FFEE);
    ok&=verify("A",hqc5_mw_A_kernel,HQC_MWA_WS_BYTES,0xC0FFEF);
#endif
    if(!ok){printf("VERIFY FAILED\n");return 1;}
    { uint8_t*wa,*wb,*wc;size_t ib=(size_t)4096*HQC_INPUT_BYTES,ob=(size_t)4096*HQC_OUTPUT_BYTES;
      CK(cudaMalloc(&wa,ib));
      CK(cudaMalloc(&wb,ib));
      CK(cudaMalloc(&wc,ob));
      CK(cudaMemset(wa,1,ib));
      CK(cudaMemset(wb,2,ib));
      for(int k=0;k<30;k++)hqc5_mw_B_kernel<<<4096,64,HQC_MWB_WS_BYTES>>>(wc,wa,wb); CK(cudaDeviceSynchronize());cudaFree(wa);cudaFree(wb);cudaFree(wc);}
    printf("[bench] clock: ");{int rc=system("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader|head -1");(void)rc;}
    int Ns[]={1,16,64,256,1024,4096,16384};
    for(int q=0;q<7;q++) bench("mwB",hqc5_mw_B_kernel,HQC_MWB_WS_BYTES,Ns[q]);
#ifdef HQC5_HAVE_A
    for(int q=0;q<7;q++) bench("mwA",hqc5_mw_A_kernel,HQC_MWA_WS_BYTES,Ns[q]);
#endif
    printf("  >>> PEAK throughput = %.0f polymul/s @ N=%d\n", g_peak, g_peak_n);
    return 0;
}
