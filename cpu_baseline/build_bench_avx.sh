#!/bin/bash
# CPU KEM benchmark, AVX2 (PCLMULQDQ gf2x)

R=hqc-next-release; L=$1
SRC="$R/src/x86_64/common/hqc.c \
     $R/src/x86_64/common/hqc-$L/gf2x.c $R/src/x86_64/avx256/vector.c $R/src/x86_64/avx256/gf.c \
     $R/src/x86_64/avx256/reed_muller.c $R/src/x86_64/avx256/hqc-$L/reed_solomon.c \
     $R/src/x86_64/common/parsing.c \
     $R/src/common/kem.c $R/src/common/code.c $R/src/common/fft.c \
     $R/src/common/symmetric.c $R/src/common/crypto_memset.c \
     $R/lib/fips202/fips202.c"
INC="-I$R/src/common/hqc-$L -I$R/src/x86_64/common/hqc-$L -I$R/src/x86_64/avx256 \
     -I$R/src/x86_64/common -I$R/src/ref -I$R/src/common -I$R/lib/fips202"
gcc -O3 -march=native -mavx2 -mpclmul -mbmi -mbmi2 -w $INC \
    $R/tests/bench/benchmark_kem.c $SRC -o bench_kem_avx_hqc$L 2>&1 | head -20
[ -x ./bench_kem_avx_hqc$L ] && echo "built bench_kem_avx_hqc$L  (run: ./bench_kem_avx_hqc$L)"
