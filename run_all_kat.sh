#!/bin/sh
# Run the NIST KAT for all 15 KEM cells (3 levels x 5 variants), one at a time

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
PASS=0; FAIL=0; FAILED=""
for lv in hqc-128 hqc-192 hqc-256; do
  for v in CG BMMA BMMAw FG FGmw; do
    d="kem/variants/$lv/$v"
    if [ ! -d "$d" ]; then echo "SKIP $d (missing)"; continue; fi
    echo "=============================================="
    echo ">>> $lv / $v"
    { make --no-print-directory -C "$d" kat 2>&1; echo $? > /tmp/kat_status; } | tee "/tmp/kat_${lv}_${v}.log"
    if [ "$(cat /tmp/kat_status)" = "0" ]; then
      PASS=$((PASS+1))
    else
      echo "!!! FAIL - log: /tmp/kat_${lv}_${v}.log"
      FAIL=$((FAIL+1)); FAILED="$FAILED $lv/$v"
    fi
  done
done
echo "=============================================="
echo "SUMMARY: $PASS passed, $FAIL failed$FAILED"
