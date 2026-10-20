#!/bin/bash
# CPU per-function rdtsc profiler build for HQC-{1,3,5} (reference C, ref gf2x = simple port baseline)

R=hqc-next-release; L=$1
SRC="$R/src/ref/gf2x.c $R/src/ref/vector.c $R/src/ref/gf.c $R/src/ref/parsing.c \
     $R/src/ref/reed_solomon.c $R/src/ref/reed_muller.c \
     $R/src/common/code.c $R/src/common/fft.c $R/src/common/symmetric.c $R/src/common/crypto_memset.c \
     $R/lib/fips202/fips202.c"
INC="-I$R/src/ref/hqc-$L -I$R/src/ref -I$R/src/common -I$R/src/common/hqc-$L -I$R/lib/fips202"
gcc -O3 -march=native -w $INC prof_cpu.c $SRC -o prof_cpu_hqc$L 2>&1 | head -20
