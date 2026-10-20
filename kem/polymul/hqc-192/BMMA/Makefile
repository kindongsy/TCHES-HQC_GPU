# polymul/hqc-192/BMMA

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra

BUILD   := build
TARGET  := $(BUILD)/polymul
ENTRY   := hqc192_polymul_tcopt_tb.cu
HEADERS := bench_cpu_ref.cuh

all: $(TARGET)

$(BUILD):
	@mkdir -p $(BUILD)

$(TARGET): $(ENTRY) $(HEADERS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. -o $@ $(ENTRY)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)

.PHONY: all run clean
