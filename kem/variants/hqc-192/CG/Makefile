# HQC-3 CG — GPU-resident HQC KEM (1 thread = 1 KEM op)

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra
CC      ?= gcc
HCFLAGS := -O3 -std=c99 -w

BUILD   := build
KEM     := kem
DEV_INC := -I. -I$(KEM)/ref -I$(KEM)/ref/hqc-3 -I$(KEM)/common/hqc-3
GOLD    := ../../../kat/hqc-192/PQCkemKAT_4602.rsp

MULSRC := gft_mul_vi.cu btfy_ffft.cu bitconversion.cu encode.cu gfmul_fft.cu \
          karat_mult.cuh karat_mult_r16.cuh
DEVHDRS := kem_dev/hqc3_kem_device.cuh kem_dev/symmetric_dev.cuh kem_dev/vector_dev.cuh \
           kem_dev/fips202_dev.cuh kem_dev/code_dev.cuh kem_dev/parsing_dev.cuh \
           kem_dev/reed_muller_dev.cuh kem_dev/reed_solomon_dev.cuh
ALLDEV := $(DEVHDRS) hqc3_cg_mul_thread.cuh $(MULSRC) \
          hqc3_cg_keygen.cu hqc3_cg_encaps.cu hqc3_cg_decaps.cu

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/hqc3_cg_kem_all.o: hqc3_cg_kem_all.cu $(ALLDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -c hqc3_cg_kem_all.cu -o $@

$(BUILD)/symmetric.o: $(KEM)/common/symmetric.c | $(BUILD)
	$(CC) $(HCFLAGS) -I$(KEM)/common -I$(KEM)/common/hqc-3 -I$(KEM)/ref -I$(KEM)/ref/hqc-3 -I$(KEM)/fips202 -c $< -o $@
$(BUILD)/fips202.o: $(KEM)/fips202/fips202.c | $(BUILD)
	$(CC) $(HCFLAGS) -I$(KEM)/fips202 -c $< -o $@

$(BUILD)/kat_gpu: kat_gpu.cu $(BUILD)/hqc3_cg_kem_all.o $(BUILD)/symmetric.o $(BUILD)/fips202.o | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -c kat_gpu.cu -o $(BUILD)/kat_gpu.o
	$(NVCC) $(NVFLAGS) -o $@ $(BUILD)/kat_gpu.o $(BUILD)/hqc3_cg_kem_all.o $(BUILD)/symmetric.o $(BUILD)/fips202.o

kat: $(BUILD)/kat_gpu
	@echo "=== HQC-3 CG GPU-RESIDENT KEM-KAT (1 thread = 1 op) — regenerate .rsp, diff vs golden ==="
	@mkdir -p $(BUILD)/katrun
	@cd $(BUILD)/katrun && ../kat_gpu
	@if diff -q $(GOLD) $(BUILD)/katrun/PQCkemKAT_4602.rsp >/dev/null; then \
	    echo "KAT PASS: generated .rsp == golden (byte-identical)"; \
	else \
	    echo "KAT FAIL"; diff -u $(GOLD) $(BUILD)/katrun/PQCkemKAT_4602.rsp | head -30; exit 1; \
	fi
	@echo "  first KAT vector (count = 0): input seed and output ss, golden vs GPU-generated"; \
	 grep -m1 "^seed" $(GOLD) | cut -c1-70 | sed "s/^/    golden : /"; grep -m1 "^seed" $(BUILD)/katrun/PQCkemKAT_4602.rsp | cut -c1-70 | sed "s/^/    GPU    : /"; \
	 grep -m1 "^ss =" $(GOLD) | sed "s/^/    golden : /"; grep -m1 "^ss =" $(BUILD)/katrun/PQCkemKAT_4602.rsp | sed "s/^/    GPU    : /"

$(BUILD)/hqc3_kem_api.o: hqc3_kem_api.c hqc3_kem.h | $(BUILD)
	$(CC) $(HCFLAGS) -I. -c hqc3_kem_api.c -o $@

LIB := $(BUILD)/libhqc3_cg_res.a
$(LIB): $(BUILD)/hqc3_cg_kem_all.o $(BUILD)/hqc3_kem_api.o
	ar rcs $@ $^
lib: $(LIB)

$(BUILD)/demo_kem: demo_kem.c hqc3_kem.h $(LIB)
	$(CC) $(HCFLAGS) -I. -c demo_kem.c -o $(BUILD)/demo_kem.o
	$(NVCC) $(NVFLAGS) -o $@ $(BUILD)/demo_kem.o $(LIB)
demo: $(BUILD)/demo_kem
	./$(BUILD)/demo_kem

clean:
	rm -rf $(BUILD)

.PHONY: lib demo kat bench e2e clean

.DEFAULT_GOAL := kat

$(BUILD)/bench_kem: bench_kem.cu $(ALLDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ bench_kem.cu
bench: $(BUILD)/bench_kem
	./$(BUILD)/bench_kem
$(BUILD)/e2e_bench: e2e_bench.cu $(ALLDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ e2e_bench.cu
e2e: $(BUILD)/e2e_bench
	./$(BUILD)/e2e_bench
