# HQC-1 BMMAw — GPU-resident HQC KEM (phase pipeline with warp-parallel non-multiplication stages)

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra
CC      ?= gcc
HCFLAGS := -O3 -std=c99 -w

BUILD   := build
KEM     := kem
DEV_INC := -I. -I$(KEM)/ref -I$(KEM)/ref/hqc-1 -I$(KEM)/common/hqc-1
GOLD    := ../../../kat/hqc-128/PQCkemKAT_2321.rsp

DEVHDRS := kem_dev/hqc1_kem_device.cuh kem_dev/symmetric_dev.cuh kem_dev/vector_dev.cuh \
           kem_dev/fips202_dev.cuh kem_dev/code_dev.cuh kem_dev/parsing_dev.cuh \
           kem_dev/reed_muller_dev.cuh kem_dev/reed_solomon_dev.cuh
MULDEV  := keccak_warp.cuh hqc1_rm_warp.cuh bmma_sample_buf.cuh hqc1_bmma_mul_dev.cuh hqc128_polymul_tcopt_tb.cu bench_cpu_ref.cuh

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/hqc1_bmma_resident.o: hqc1_bmma_resident.cu $(DEVHDRS) $(MULDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -c hqc1_bmma_resident.cu -o $@

$(BUILD)/symmetric.o: $(KEM)/common/symmetric.c | $(BUILD)
	$(CC) $(HCFLAGS) -I$(KEM)/common -I$(KEM)/common/hqc-1 -I$(KEM)/ref -I$(KEM)/ref/hqc-1 -I$(KEM)/fips202 -c $< -o $@
$(BUILD)/fips202.o: $(KEM)/fips202/fips202.c | $(BUILD)
	$(CC) $(HCFLAGS) -I$(KEM)/fips202 -c $< -o $@

$(BUILD)/kat_gpu: kat_gpu.cu $(BUILD)/hqc1_bmma_resident.o $(BUILD)/symmetric.o $(BUILD)/fips202.o | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -c kat_gpu.cu -o $(BUILD)/kat_gpu.o
	$(NVCC) $(NVFLAGS) -o $@ $(BUILD)/kat_gpu.o $(BUILD)/hqc1_bmma_resident.o $(BUILD)/symmetric.o $(BUILD)/fips202.o

kat: $(BUILD)/kat_gpu
	@echo "=== HQC-1 BMMAw GPU-RESIDENT KEM-KAT (phase pipeline) — regenerate .rsp, diff vs golden ==="
	@mkdir -p $(BUILD)/katrun
	@cd $(BUILD)/katrun && ../kat_gpu
	@if diff -q $(GOLD) $(BUILD)/katrun/PQCkemKAT_2321.rsp >/dev/null; then \
	    echo "KAT PASS: generated .rsp == golden (byte-identical)"; \
	else \
	    echo "KAT FAIL"; diff -u $(GOLD) $(BUILD)/katrun/PQCkemKAT_2321.rsp | head -30; exit 1; \
	fi
	@echo "  first KAT vector (count = 0): input seed and output ss, golden vs GPU-generated"; \
	 grep -m1 "^seed" $(GOLD) | cut -c1-70 | sed "s/^/    golden : /"; grep -m1 "^seed" $(BUILD)/katrun/PQCkemKAT_2321.rsp | cut -c1-70 | sed "s/^/    GPU    : /"; \
	 grep -m1 "^ss =" $(GOLD) | sed "s/^/    golden : /"; grep -m1 "^ss =" $(BUILD)/katrun/PQCkemKAT_2321.rsp | sed "s/^/    GPU    : /"

$(BUILD)/hqc1_kem_api.o: hqc1_kem_api.c hqc1_kem.h | $(BUILD)
	$(CC) $(HCFLAGS) -I. -c hqc1_kem_api.c -o $@

LIB := $(BUILD)/libhqc1_bmmaw_res.a
$(LIB): $(BUILD)/hqc1_bmma_resident.o $(BUILD)/hqc1_kem_api.o
	ar rcs $@ $^
lib: $(LIB)

$(BUILD)/demo_kem: demo_kem.c hqc1_kem.h $(LIB)
	$(CC) $(HCFLAGS) -I. -c demo_kem.c -o $(BUILD)/demo_kem.o
	$(NVCC) $(NVFLAGS) -o $@ $(BUILD)/demo_kem.o $(LIB)
demo: $(BUILD)/demo_kem
	./$(BUILD)/demo_kem

clean:
	rm -rf $(BUILD)

.PHONY: lib demo kat bench e2e clean batchtest

.DEFAULT_GOAL := kat

$(BUILD)/bench_kem: bench_kem.cu $(DEVHDRS) $(MULDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ bench_kem.cu
bench: $(BUILD)/bench_kem
	./$(BUILD)/bench_kem
$(BUILD)/e2e_bench: e2e_bench.cu $(DEVHDRS) $(MULDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ e2e_bench.cu
e2e: $(BUILD)/e2e_bench
	./$(BUILD)/e2e_bench

$(BUILD)/batchtest: batchtest.cu $(BUILD)/hqc1_bmma_resident.o | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ batchtest.cu $(BUILD)/hqc1_bmma_resident.o
batchtest: $(BUILD)/batchtest
	./$(BUILD)/batchtest
