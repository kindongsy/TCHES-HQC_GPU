# 02b_FG_FAFFT_multiwarp / Makefile  (HQC-3, n=35851)

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra

BUILD := build
TARGET    := $(BUILD)/polymul
ENTRY     := main_bench.cu

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(TARGET): $(ENTRY) | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. -o $@ $(ENTRY)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)

.PHONY: all run clean
