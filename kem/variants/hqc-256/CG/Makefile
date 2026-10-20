# HQC-5 CG — GPU-resident HQC KEM (1 thread = 1 KEM op)

NVCC    ?= nvcc
CC      ?= gcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM)
HCFLAGS ?= -O3 -std=c99 -w
KI      := -Ikem/common -Ikem/common/hqc-5 -Ikem/ref -Ikem/ref/hqc-5 -Ikem/fips202
DEV_INC := -I. -Ikem/ref -Ikem/ref/hqc-5 -Ikem/common/hqc-5 -Ikem/fips202
GOLD    := ../../../kat/hqc-256/PQCkemKAT_7333.rsp
BUILD   := build

$(BUILD):
	@mkdir -p $(BUILD)
$(BUILD)/symmetric.o: kem/common/symmetric.c | $(BUILD)
	$(CC) $(HCFLAGS) $(KI) -c $< -o $@
$(BUILD)/fips202.o: kem/fips202/fips202.c | $(BUILD)
	$(CC) $(HCFLAGS) -Ikem/fips202 -c $< -o $@
$(BUILD)/kem_all.o: hqc5_cg_kem_all.cu $(wildcard *.cu *.cuh kem_dev/*.cuh) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -c $< -o $@
$(BUILD)/kat_gpu.o: kat_gpu.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -c $< -o $@

$(BUILD)/kat_gpu: $(BUILD)/kat_gpu.o $(BUILD)/kem_all.o $(BUILD)/symmetric.o $(BUILD)/fips202.o
	$(NVCC) $(NVFLAGS) -o $@ $^
kat: $(BUILD)/kat_gpu
	@mkdir -p $(BUILD)/katrun && cd $(BUILD)/katrun && ../kat_gpu >/dev/null
	@if diff -q $(GOLD) $(BUILD)/katrun/PQCkemKAT_7333.rsp >/dev/null; then \
	    echo "KAT PASS: generated .rsp == golden (byte-identical)"; \
	else echo "KAT FAIL"; diff -u $(GOLD) $(BUILD)/katrun/PQCkemKAT_7333.rsp | head -20; exit 1; fi
	@echo "  first KAT vector (count = 0): input seed and output ss, golden vs GPU-generated"; \
	 grep -m1 "^seed" $(GOLD) | cut -c1-70 | sed "s/^/    golden : /"; grep -m1 "^seed" $(BUILD)/katrun/PQCkemKAT_7333.rsp | cut -c1-70 | sed "s/^/    GPU    : /"; \
	 grep -m1 "^ss =" $(GOLD) | sed "s/^/    golden : /"; grep -m1 "^ss =" $(BUILD)/katrun/PQCkemKAT_7333.rsp | sed "s/^/    GPU    : /"

$(BUILD)/bench_kem: bench_kem.cu $(wildcard *.cu *.cuh kem_dev/*.cuh) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ bench_kem.cu
bench: $(BUILD)/bench_kem
	./$(BUILD)/bench_kem
$(BUILD)/hqc5_kem_api.o: hqc5_kem_api.c hqc5_kem.h | $(BUILD)
	$(CC) $(HCFLAGS) -I. -c hqc5_kem_api.c -o $@
LIB := $(BUILD)/libhqc5_cg_res.a
$(LIB): $(BUILD)/kem_all.o $(BUILD)/hqc5_kem_api.o
	ar rcs $@ $^
lib: $(LIB)
$(BUILD)/demo_kem: demo_kem.c hqc5_kem.h $(LIB)
	$(CC) $(HCFLAGS) -I. -c demo_kem.c -o $(BUILD)/demo_kem.o
	$(NVCC) $(NVFLAGS) -o $@ $(BUILD)/demo_kem.o $(LIB)
demo: $(BUILD)/demo_kem
	./$(BUILD)/demo_kem
$(BUILD)/e2e_bench: e2e_bench.cu $(wildcard *.cu *.cuh kem_dev/*.cuh) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEV_INC) -o $@ e2e_bench.cu
e2e: $(BUILD)/e2e_bench
	./$(BUILD)/e2e_bench

clean:
	rm -rf $(BUILD)
.PHONY: lib demo kat bench e2e clean

.DEFAULT_GOAL := kat
