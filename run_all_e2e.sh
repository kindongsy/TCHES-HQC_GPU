#!/bin/sh
# End-to-end benchmark (transfers included) of all 15 KEM cells sequentially (GPU-exclusive!)

set -u
cd "$(dirname "$0")"

if [ -z "${SM:-}" ]; then
  cat > /tmp/_arch.cu <<'CU'
int main(){cudaDeviceProp p;if(cudaGetDeviceProperties(&p,0)==cudaSuccess)printf("sm_%d%d\n",p.major,p.minor);return 0;}
CU
  SM=$(nvcc -O2 /tmp/_arch.cu -o /tmp/_arch 2>/dev/null && /tmp/_arch 2>/dev/null)
  [ -z "$SM" ] && SM=sm_89
fi
export SM
echo "[arch] building all cells for $SM  (override: SM=sm_86 sh $(basename "$0"))"
mkdir -p e2e_logs
for lv in hqc-128 hqc-192 hqc-256; do
  for v in CG BMMA BMMAw FG FGmw; do
    d="kem/variants/$lv/$v"
    if [ ! -d "$d" ]; then echo "SKIP $d (missing)"; continue; fi
    echo "=============================================="
    echo ">>> $lv / $v"
    { make --no-print-directory -C "$d" e2e 2>&1; echo $? > /tmp/e2e_status; } | tee "e2e_logs/${lv}_${v}.log"
    if [ "$(cat /tmp/e2e_status)" != "0" ]; then
      echo "!!! FAIL (see e2e_logs/${lv}_${v}.log)"
    fi
  done
done
echo "=============================================="
echo "Done. Full logs in e2e_logs/*.log"
