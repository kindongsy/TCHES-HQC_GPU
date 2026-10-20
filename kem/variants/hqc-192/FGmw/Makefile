# HQC-3 FGmw — GPU-resident HQC KEM (1 block of 4 warps = 1 KEM op)

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra
BUILD   := build
$(BUILD):
	@mkdir -p $(BUILD)
CC      ?= gcc
KEM     := kem
FIPS    := $(KEM)/fips202
KEM_INC := -I$(KEM)/common -I$(KEM)/common/hqc-3 -I$(KEM)/ref -I$(KEM)/ref/hqc-3 -I$(KEM)/fips202
DEV_INC := -I. -I$(KEM)/ref -I$(KEM)/ref/hqc-3 -I$(KEM)/common/hqc-3
HCFLAGS := -O3 -std=c99 -w
$(BUILD)/hk/%.o: %.c | $(BUILD)
	@mkdir -p $(dir $@)
	$(CC) $(HCFLAGS) $(KEM_INC) -c $< -o $@
DEVHDRS := kem_dev/hqc3_kem_device.cuh kem_dev/symmetric_dev.cuh kem_dev/vector_dev.cuh kem_dev/fips202_dev.cuh

ALLDEV := $(DEVHDRS) kem_dev/code_dev.cuh kem_dev/parsing_dev.cuh hqc3_mul_block.cuh hqc3_rm_block.cuh keccak_warp.cuh \
          hqc3_keygen.cu hqc3_encaps.cu hqc3_decaps.cu
$(BUILD)/hqc3_kem_all.o: hqc3_kem_all.cu $(ALLDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -c hqc3_kem_all.cu -o $@
$(BUILD)/hqc3_kem_api.o: hqc3_kem_api.c hqc3_kem.h | $(BUILD)
	$(CC) $(HCFLAGS) -I. -c hqc3_kem_api.c -o $@

LIB := $(BUILD)/libhqc3_fgmw_kem.a
$(LIB): $(BUILD)/hqc3_kem_all.o $(BUILD)/hqc3_kem_api.o
	ar rcs $@ $^

lib: $(LIB)

$(BUILD)/demo_kem: demo_kem.c hqc3_kem.h $(LIB)
	$(CC) -O3 -std=c99 -w -I. -c demo_kem.c -o $(BUILD)/demo_kem.o
	$(NVCC) $(NVFLAGS) -o $@ $(BUILD)/demo_kem.o $(LIB)

demo: $(BUILD)/demo_kem
	./$(BUILD)/demo_kem

GOLD := ../../../kat/hqc-192/PQCkemKAT_4602.rsp
$(BUILD)/kat_gpu: kat_gpu.cu $(BUILD)/hqc3_kem_all.o $(BUILD)/hk/$(KEM)/common/symmetric.o $(BUILD)/hk/$(KEM)/fips202/fips202.o | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -c kat_gpu.cu -o $(BUILD)/kat_gpu.o
	$(NVCC) $(NVFLAGS) -o $@ $(BUILD)/kat_gpu.o $(BUILD)/hqc3_kem_all.o $(BUILD)/hk/$(KEM)/common/symmetric.o $(BUILD)/hk/$(KEM)/fips202/fips202.o

$(BUILD)/bench_kem: bench_kem.cu $(ALLDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ bench_kem.cu

bench: $(BUILD)/bench_kem
	./$(BUILD)/bench_kem
$(BUILD)/e2e_bench: e2e_bench.cu $(ALLDEV) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ e2e_bench.cu
e2e: $(BUILD)/e2e_bench
	./$(BUILD)/e2e_bench

kat: $(BUILD)/kat_gpu
	@echo "=== HQC-3 FG GPU KEM-KAT (1 block = 1 op) — regenerate .rsp and diff vs golden ==="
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

clean:
	rm -rf $(BUILD)

.PHONY: lib demo kat bench e2e clean
.PHONY: lib demo kat bench e2e clean

.DEFAULT_GOAL := kat
