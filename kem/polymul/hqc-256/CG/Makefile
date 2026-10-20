# radix-4 CG (HQC-5) — best-performance CG: radix-4 butterfly fusion (FFT pass DRAM halved)

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM)
BUILD   := build

$(BUILD):
	@mkdir -p $(BUILD)
all: $(BUILD)/polymul

$(BUILD)/polymul: main_bench.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) -Xcompiler -Wall,-Wextra -I. -o $@ main_bench.cu

run: $(BUILD)/polymul
	./$(BUILD)/polymul

mul: test_diff.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. -o $(BUILD)/test_diff test_diff.cu && ./$(BUILD)/test_diff

clean:
	rm -rf $(BUILD)
.PHONY: all run mul clean

.DEFAULT_GOAL := run
