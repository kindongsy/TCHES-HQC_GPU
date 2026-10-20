#!/bin/bash
# CPU KEM benchmark, reference C (scalar gf2x)

R=hqc-next-release; L=$1
SRC="$R/src/ref/hqc.c $R/src/ref/gf2x.c $R/src/ref/vector.c $R/src/ref/gf.c $R/src/ref/parsing.c \
     $R/src/ref/reed_solomon.c $R/src/ref/reed_muller.c \
     $R/src/common/kem.c $R/src/common/code.c $R/src/common/fft.c \
     $R/src/common/symmetric.c $R/src/common/crypto_memset.c \
     $R/lib/fips202/fips202.c"
INC="-I$R/src/common/hqc-$L -I$R/src/ref/hqc-$L -I$R/src/ref -I$R/src/common -I$R/lib/fips202"
gcc -O3 -march=native -w $INC $R/tests/bench/benchmark_kem.c $SRC -o bench_kem_hqc$L 2>&1 | head -20
[ -x ./bench_kem_hqc$L ] && echo "built bench_kem_hqc$L  (run: ./bench_kem_hqc$L)"
