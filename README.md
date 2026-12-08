# Optimizing HQC with Enhanced Parallel Binary Polynomial Multiplication on GPUs
### Artifact — source code for the paper's implementation

**Paper:** Optimizing HQC with Enhanced Parallel Binary Polynomial Multiplication on GPUs  
**Authors:** DongCheon Kim¹, JunHyeok Choi¹, Wai Kong Lee², Seog Chung Seo¹  
¹ Kookmin University, Seoul, Republic of Korea · ² Universiti Tunku Abdul Rahman, Kampar, Malaysia

This package contains the GPU implementation described in the paper: five KEM variants at the three HQC security levels, the standalone binary polynomial multipliers they are built on, and the CPU baselines they are compared against.
It passes the official NIST known-answer tests, and on the RTX 4090 its kernel-only benchmarks reproduce the paper's peak throughput values to within about 5%.

---

## 1. What is in here

### The KEM — `kem/variants/hqc-{128,192,256}/{CG,FG,FGmw,BMMA,BMMAw}` (15 cells)

The whole KEM runs on the GPU.
The five variants differ in two ways: how threads are mapped to a KEM operation, and how the polynomial multiplication is done.

| Variant | Thread mapping | Multiplication | Non-multiplication stages |
|---|---|---|---|
| **CG** | 1 thread = 1 KEM operation | single-thread tower FAFFT | serial |
| **FG** | 1 warp (32 lanes) = 1 KEM operation | warp-cooperative FAFFT | warp-cooperative |
| **FGmw** | 1 block = 1 KEM operation, four warps at HQC-1 and HQC-3, two at HQC-5 | block-cooperative FAFFT | warp- and block-cooperative |
| **BMMA** | phase pipeline, 1 thread = 1 KEM | batched INT1 tensor-core (Toeplitz) | serial |
| **BMMAw** | phase pipeline, 1 warp = 1 KEM | batched INT1 tensor-core (Toeplitz) | warp-cooperative |

BMMA and BMMAw split each operation into several kernels at the multiplication boundaries, because the tensor-core multiplication processes the whole batch at once;
all intermediate state stays in device memory and the host only sequences the launches.

### The multipliers — `kem/polymul/hqc-{128,192,256}/{CG,FG,FGmw,BMMA}` (12 cells)
The same multipliers, benchmarked on their own.
Each bench first checks the GPU product against a CPU reference and prints both sides before timing anything.

### CPU baselines — `cpu_baseline/`
The HQC reference C and AVX2 implementations, with a per-function `rdtscp` profiler.
The vendored source is the official HQC release v5.0.0 of 2025-08-22.
Run the build scripts inside `cpu_baseline/`, with the security level 1, 3 or 5 as the argument:
```
cd cpu_baseline
bash build_bench.sh 1        # bench_kem_hqc1, reference C
bash build_bench_avx.sh 1    # bench_kem_avx_hqc1, AVX2
bash build_prof.sh 1         # prof_cpu_hqc1, per-function profile of the reference C
bash build_prof_avx.sh 1     # prof_cpu_avx_hqc1, per-function profile of the AVX2 code
```
`build_prof_avx.sh` needs gcc 13 or older, because gcc 14 and newer reject a pointer conversion in `prof_cpu.c`.

### Also included
`kem/kat/` NIST KAT vectors · `experiments/int_mma_example/` a self-checking example of the INT1 tensor-core instruction the BMMA variants require.

---

## 2. Requirements

The CUDA toolkit · one of the three GPUs of the paper, the RTX 4090 (sm_89), the RTX 3090 (sm_86) or the Jetson AGX Orin (sm_87) · gcc · GNU make · python3 for parsing benchmark output.
Reference GPU: RTX 4090 (sm_89).
Other GPUs differ in memory, supported instructions and supported CUDA versions, and the artifact may not run on them.
The BMMA and BMMAw variants use the INT1 `mma.m16n8k256.and.popc` instruction, which exists from Ampere on.
When a kernel cannot run, the KAT, the demo and the library of every variant stop with a CUDA error message.

Versions used, as in Table 9 of the paper and in the environment reports written by `collect_gpu_report.sh`:

| | RTX 4090 | RTX 3090 | Jetson AGX Orin |
|---|---|---|---|
| CUDA toolkit | 13.1, nvcc V13.1.80 | 13.1, nvcc V13.1.80 | 11.4, nvcc V11.4.315 |
| Driver or board support | NVIDIA driver 616.56 (610.47 in the July 2026 report) | NVIDIA driver 610.62 | JetPack 5.1.2, L4T R35.4.1 |
| Operating system | WSL2, kernel 6.6.87.2 | WSL2, kernel 6.6.87.2 | L4T, Ubuntu-based |

The desktop host ran Ubuntu 22.04.5 LTS under WSL2 with gcc 11.4.0, GNU Make 4.3 and Python 3.10.12 when the RTX 4090 build was last checked, on 2026-10-04.
`bench_latency.py` needs only the Python standard library.
The desktop GPUs used CUDA 13.1 and the Jetson used CUDA 11.4.

Every build accepts `SM=`, and defaults to `sm_89`:
```
make SM=sm_86 kat        # RTX 3090
make SM=sm_87 kat        # Jetson AGX Orin
```

### CG stack under WSL2 and native Linux
CG keeps the coefficient arrays of the multiplication on the per-thread stack.
It requests a stack of 64 KB at HQC-1 and 192 KB at HQC-3 and HQC-5, and up to 384 KB in its benchmarks, and the driver reserves this for every thread that can be resident on the GPU.
Under WSL2, where the RTX 4090 and RTX 3090 numbers of the paper were measured, these requests succeed.
Under native Linux a 24 GB RTX 4090 can reserve only about 120 KB per thread, so there the CG KAT and demo run only at HQC-1, and the CG benchmarks stop with a CUDA error.

---

## 3. Quick start

```bash
sh run_all_kat.sh                    # correctness: all 15 cells against the NIST vectors  (13 min 30 s on the RTX 4090, fresh build included)
sh run_all_bench.sh                  # performance: all 15 cells, configuration x batch    (~20 min)
sh run_all_e2e.sh                    # end-to-end: all 15 cells, transfers included (Table 11)
sh collect_gpu_report.sh             # environment report (device query + the full bench)
```

One cell at a time:
```bash
cd kem/variants/hqc-128/CG
make kat        # regenerate the .rsp on the GPU and diff it against kem/kat/, then print
                # the first vector's input seed and output shared secret from both files
make bench      # kernel-only throughput and N=1 latency sweep
make e2e        # the same, with host-to-device and device-to-host transfers included
make lib demo   # build the library and call keygen / encaps / decaps independently through the API
make batchtest  # (hqc-128 CG/BMMA/BMMAw) check every instance of a B>1 batch
```

A multiplier on its own:
```bash
cd kem/polymul/hqc-128/CG && make run
```

### Reading the benchmark output

Every variant prints one table per operation.
Rows are launch configurations and columns are batch sizes N.
The row label names the one knob that variant exposes.

| Variant | Row label | What the sweep varies |
|---|---|---|
| CG | `blk 32 … blk256` | One thread runs one KEM operation, so the sweep is over threads per block. |
| FG | `wpb 1 … wpb 4` | One warp runs one operation, so the sweep is over warps per block. |
| FGmw | `blk128`, and `blk 64` at HQC-5 | The warps of one block cooperate on a single operation, four at HQC-1 and HQC-3 and two at HQC-5, so the block size is fixed by the algorithm at each level and there is a single row. |
| BMMA, BMMAw | `S<splits>,TB<blocks>` | The tensor-core tile configuration. |

A cell printed as `--` is a configuration that could not run at that batch size.
Every (configuration, N) pair is launched once before the measurement begins.
A pair whose launch returns an error is dropped, so no number is ever reported for a configuration that did not run.

The `>>> ... PEAK throughput` line under each table is the throughput quoted in the paper.
The same line also gives the single-shot latency at N = 1.
A latency view of the table follows, printed by `bench_latency.py` as batch-wall latency in milliseconds.
Its `best` row names the fastest configuration at every batch size.

---

## 4. Correctness

`sh run_all_kat.sh` prints `SUMMARY: 15 passed, 0 failed`.
Each cell:

1. runs the 100 NIST vectors one at a time, regenerates `PQCkemKAT_*.rsp`, and diffs it **byte for
byte** against the golden file in `kem/kat/`;
2. re-runs the same 100 vectors as **one batched launch** and compares public keys, secret keys,
ciphertexts and shared secrets against the per-vector results, which catches batch-indexing bugs;
3. prints the first vector's `seed` and `ss` from the golden file and from the GPU-generated file, side
by side, so the match can be seen directly.

The multiplier benches verify against the CPU reference before timing and print both sides.

### Constant-time scope

The implementation is written to avoid secret-dependent memory addresses and branches, with one exception, the rejection loop of the specification's secret-key sampler.
The rejection loop is `vect_generate_random_support1` in `kem_dev/vector_dev.cuh` of every cell, as in the HQC reference implementation.
Section 5.2 of the paper names the same exception.

---

## 5. Performance summary

The numbers below are those of Tables 8, 11 and 12 of the paper.
Multiplication is the standalone polynomial multiplication peak in thousands per second, from Table 8 for the RTX 4090.
KEM throughput is in thousands of operations per second, given as kernel-only / end-to-end, from Table 11 for the RTX 4090.
The RTX 3090, Jetson AGX Orin, CPU and HIGH rows take both from Table 12.
Latency is the single-shot N = 1 latency in milliseconds for keygen / encaps / decaps.
In the HQC-1 rows and in the RTX 3090 and Jetson rows it is the latency of Table 12, which `make bench` prints on its `PEAK` line.
In the HQC-3 and HQC-5 rows it is the kernel time of Table 11, measured inside the end-to-end run that `make e2e` performs.

The artifact reproduces Tables 8, 11 and 12, the representative results of the paper:

| Paper | Command | Output |
|---|---|---|
| Table 8 | `make run` in `kem/polymul/hqc-*/{CG,FG,FGmw,BMMA}` | peak throughput and N = 1 latency of each multiplier; for BMMA the N = 1 latency is the `kernel-only` entry at N = 1 of `[Table R]` |
| Table 11, kernel-only throughput | `sh run_all_bench.sh`, or `make bench` in one cell | the `>>> ... PEAK throughput` line |
| Table 11, end-to-end throughput and the N = 1 latency pairs | `sh run_all_e2e.sh`, or `make e2e` in one cell | `e2e_ms` and `ker_ms` of each batch size |
| Table 12, rows of the five variants | as for Tables 8 and 11, with `SM=sm_86` on the RTX 3090 and `SM=sm_87` on the Jetson AGX Orin | as for Tables 8 and 11, except that the N = 1 latency is that of the `PEAK` line of `make bench` |

The N = 1 latencies of Tables 11 and 12 are the same kernel-only latency measured by these two harnesses under different conditions and in different runs, and the clock and temperature of a GPU vary from run to run, so their values differ while the order of the variants is the same.
The latencies of Table 8 are kernel-only, so host-side packing and transfers are outside the timed region.
At HQC-1 the BMMA multiplication runs for a few microseconds, so its N = 1 latency varies with the platform and from run to run, and under WSL2 on our RTX 4090 it ranged from 10 to 17 µs.

RTX 4090, all three levels:

| Level | Variant | Mult. (k/s) | keygen | encaps | decaps | N=1 latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| HQC-1 | **CG** | **3,828** | **2,170 / 1,429** | **1,243 / 909** | **972 / 758** | 2.738 / 4.989 / 8.090 |
| HQC-1 | BMMA | 1,940 | 1,391 / 1,031 | 747 / 546 | 508 / 407 | 0.707 / 1.181 / 2.994 |
| HQC-1 | BMMAw | 1,940 | 1,028 / 862 | 804 / 629 | 364 / 317 | **0.254 / 0.272 / 1.012** |
| HQC-1 | FG | 1,653 | 778 / 617 | 371 / 334 | 181 / 172 | 0.435 / 0.693 / 1.399 |
| HQC-1 | FGmw | 2,022 | 658 / 538 | 258 / 224 | 109 / 105 | 0.354 / 0.500 / 1.186 |
| HQC-3 | **CG** | **961** | **640 / 500** | **411 / 301** | **278 / 238** | 7.98 / 15.12 / 23.52 |
| HQC-3 | BMMA | 498 | 400 / 328 | 209 / 173 | 143 / 125 | 2.35 / 4.05 / 7.04 |
| HQC-3 | BMMAw | 498 | 337 / 298 | 228 / 202 | 116 / 108 | **0.57 / 0.42 / 2.15** |
| HQC-3 | FG | 426 | 144 / 136 | 95 / 89 | 46 / 44 | 0.91 / 1.37 / 2.83 |
| HQC-3 | FGmw | 508 | 156 / 146 | 103 / 97 | 48 / 46 | 0.84 / 1.26 / 2.70 |
| HQC-5 | **CG** | **825** | **379 / 306** | **199 / 145** | **140 / 102** | 6.57 / 14.56 / 23.86 |
| HQC-5 | BMMA | 196 | 171 / 142 | 87 / 76 | 59 / 53 | 4.64 / 6.56 / 12.04 |
| HQC-5 | BMMAw | 196 | 155 / 135 | 94 / 83 | 51 / 46 | **0.91 / 0.61 / 3.11** |
| HQC-5 | FG | 176 | 76 / 69 | 47 / 44 | 21 / 20 | 1.71 / 2.69 / 5.92 |
| HQC-5 | FGmw | 312 | 91 / 83 | 58 / 54 | 23 / 23 | 1.42 / 2.19 / 5.31 |

The end-to-end throughput is that of Table 11, from a run of the end-to-end harness on 2026-06-23.

RTX 3090 and Jetson AGX Orin at HQC-1, the same five variants built with the `SM` override:

| Device | Variant | Mult. (k/s) | keygen | encaps | decaps | N=1 latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | **CG** | **1,330** | **1,051 / 806** | **522 / 422** | **364 / 325** | 3.61 / 6.56 / 10.82 |
| RTX 3090 | BMMA | 915 | 732 / 633 | 372 / 339 | 249 / 233 | 0.96 / 1.58 / 4.12 |
| RTX 3090 | BMMAw | 915 | 582 / 535 | 376 / 346 | 166 / 160 | **0.36 / 0.33 / 1.37** |
| RTX 3090 | FG | 783 | 336 / 311 | 165 / 157 | 79 / 78 | 0.60 / 0.94 / 1.92 |
| RTX 3090 | FGmw | 917 | 295 / 271 | 115 / 109 | 47 / 46 | 0.50 / 0.68 / 1.62 |
| Jetson Orin | **CG** | **257** | **194 / 185** | **104 / 101** | **69 / 67** | 7.43 / 13.25 / 22.54 |
| Jetson Orin | BMMA | 77 | 65 / 64 | 34 / 33 | 23 / 22 | 2.15 / 3.58 / 9.34 |
| Jetson Orin | BMMAw | 77 | 53 / 52 | 33 / 33 | 14 / 14 | **0.75 / 0.69 / 2.93** |
| Jetson Orin | FG | 75 | 46 / 45 | 22 / 21 | 8.5 / 8.4 | 1.25 / 1.93 / 4.10 |
| Jetson Orin | FGmw | 82 | 24 / 23 | 16 / 16 | 6.8 / 6.8 | 1.04 / 1.46 / 3.58 |

Use `SM=sm_86` for the RTX 3090 and `SM=sm_87` for the Jetson AGX Orin.
The software baselines at HQC-1 on one core of the host CPU, and the prior GPU implementation on the same RTX 4090, are listed for scale:

| Implementation | Device | Mult. (k/s) | keygen | encaps | decaps | N=1 latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| Reference C | i7-13700K, 1 core | 2 | 1.6 | 0.8 | 0.5 | 0.625 / 1.250 / 2.000 |
| AVX2 | i7-13700K, 1 core | 220 | 72 | 38 | 16 | 0.014 / 0.026 / 0.063 |
| HIGH, prior GPU work | RTX 4090 | 1,318 | 917 | 587 | 374 | not reported |

CG owns batch throughput at every level and on every device.
Latency belongs to the tensor-core path.
BMMA is the fastest single multiplication, and BMMAw the fastest single KEM operation, because BMMAw also runs the non-multiplication stages across a warp.
Absolute throughput falls with the smaller SM count and memory bandwidth of the RTX 3090 and the Jetson AGX Orin.

Throughput is the batch size divided by that batch's kernel time at saturation.
A peak is the best (configuration, batch) point of a sweep.
The kernel-only benchmark `make bench` of every cell measures all configurations round-robin within a round, to reduce clock-state bias between configurations, and reports the median.
The end-to-end benchmark `make e2e` prints for each batch the median over nine repetitions of the wall-clock time including the transfers, `e2e_ms`, and of the kernel time measured in the same repetitions, `ker_ms`, and the end-to-end throughput is the batch size divided by `e2e_ms`.
Within a repetition the kernel time comes from a second launch, and the two medians are taken separately, so at N = 1 `ker_ms` can exceed `e2e_ms` by measurement error.

---

## 6. License

The code written for this work is released under the Apache License 2.0, whose full text is in `LICENSE`.
Copyright 2026 DongCheon Kim, JunHyeok Choi, Wai Kong Lee, and Seog Chung Seo.
The HQC reference implementation in `cpu_baseline/hqc-next-release/` is released into the public domain by its authors, as stated in its own `LICENSE`, and the reference routines each KEM cell builds from under `kem/` are derived from it.
