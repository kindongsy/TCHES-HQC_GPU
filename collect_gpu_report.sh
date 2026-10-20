#!/bin/sh
# collect_gpu_report.sh  --  one-shot spec + version + KEM benchmark collector

set -u
cd "$(dirname "$0")"
export PATH="/usr/local/cuda/bin:$PATH"
OUT="gpu_report_$(hostname 2>/dev/null || echo gpu)_$(date +%Y%m%d_%H%M).txt"

emit() {
  printf '
  printf '
  printf '

  printf '============ 1. SYSTEM ============\n'
  uname -a
  printf '\n-- CPU --\n'
  lscpu 2>/dev/null | grep -iE 'model name|architecture|^cpu\(s\)|vendor' || head -12 /proc/cpuinfo

  printf '\n============ 2. CUDA / DRIVER / JETPACK ============\n'
  printf -- '-- nvcc --version --\n'
  nvcc --version 2>/dev/null || printf 'nvcc NOT FOUND (add CUDA bin to PATH)\n'
  printf '\n-- nvidia-smi --\n'
  nvidia-smi 2>/dev/null || printf '(no nvidia-smi -- normal on Jetson; memory is unified)\n'
  printf '\n-- JetPack / L4T (Jetson only) --\n'
  cat /etc/nv_tegra_release 2>/dev/null || printf '(not a Jetson)\n'
  dpkg-query -W nvidia-jetpack 2>/dev/null || \
    apt-cache show nvidia-jetpack 2>/dev/null | grep -i '^Version' | head -1 || true

  printf '\n============ 3. DEVICE PROPERTIES (cudaGetDeviceProperties) ============\n'
  cat > /tmp/_devq.cu <<'CU'
int main(){int n=0; cudaGetDeviceCount(&n);
  if(n==0){printf("NO CUDA DEVICE FOUND\n"); return 0;}
  for(int d=0; d<n; ++d){ cudaDeviceProp p; cudaGetDeviceProperties(&p,d);
    int clk=0,mclk=0,bus=0;   /* CUDA 13 removed p.clockRate / p.memoryClockRate / p.memoryBusWidth */
    cudaDeviceGetAttribute(&clk,  cudaDevAttrClockRate,            d);
    cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate,      d);
    cudaDeviceGetAttribute(&bus,  cudaDevAttrGlobalMemoryBusWidth, d);
    double bw = 2.0*(double)mclk*1000.0*(bus/8.0)/1e9;
    printf("Device %d : %s\n", d, p.name);
    printf("  compute capability : %d.%d  ->  sm_%d%d\n", p.major,p.minor,p.major,p.minor);
    printf("  SMs                : %d\n", p.multiProcessorCount);
    printf("  global memory      : %.2f GB\n", p.totalGlobalMem/1073741824.0);
    printf("  shared mem / SM    : %zu KB\n", (size_t)(p.sharedMemPerMultiprocessor/1024));
    printf("  shared/block optin : %zu KB\n", (size_t)(p.sharedMemPerBlockOptin/1024));
    printf("  GPU clock          : %.0f MHz\n", clk/1000.0);
    printf("  mem clock / bus    : %.0f MHz / %d-bit\n", mclk/1000.0, bus);
    printf("  mem bandwidth      : %.0f GB/s\n", bw);
  }
  return 0;}
CU
  SM=""
  if nvcc -O2 /tmp/_devq.cu -o /tmp/_devq 2>/tmp/_devq_err; then
    /tmp/_devq > /tmp/_devq_out 2>&1
    cat /tmp/_devq_out
    SM=$(grep -oE 'sm_[0-9]+' /tmp/_devq_out | head -1)
  else
    printf 'deviceQuery compile FAILED (arch will be auto-detected by run_all_bench.sh):\n'; cat /tmp/_devq_err
  fi
  printf '\n>>> Detected build arch = %s\n' "$SM"

  printf '\n============ 4. KEM BENCHMARK  (arch=%s) ============\n' "$SM"
  export SM
  sh ./run_all_bench.sh

  printf '\n
}

emit 2>&1 | tee "$OUT"
printf '\n==> Report written to: %s\n' "$OUT"
printf '==> Send this ONE file back. (Full per-cell logs are also in bench_logs/*.log)\n'
