# Self-contained build of the BS SB Tower KA-R16 HQC-128

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra

BUILD   := build
TARGET  := $(BUILD)/polymul

all: $(TARGET)

$(BUILD):
	@mkdir -p $(BUILD)

ENTRY   := main_bench.cu

DEVICE_SRCS := \
    hqc128_polymul.cu   \
    gft_mul_vi.cu       \
    btfy_ffft.cu        \
    bitconversion.cu    \
    encode.cu           \
    gfmul_fft.cu

HEADERS := \
    bench_cpu_ref.cuh   \
    bitconversion.cuh   \
    btfy_consts_gft.cuh \
    btfy_ffft.cuh       \
    cuda_compat.cuh     \
    encode.cuh          \
    gfmul_fft.cuh       \
    gft_mul_vi.cuh      \
    gfv_tower.cuh       \
    karat_mult.cuh      \
    karat_mult_r16.cuh  \
    parameters.cuh

$(TARGET): $(ENTRY) $(DEVICE_SRCS) $(HEADERS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. -o $@ $(ENTRY)

run: $(TARGET)
	./$(TARGET)

$(BUILD)/hqc1_r4_ab: hqc1_r4_ab.cu $(wildcard *.cu *.cuh) | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. -o $@ hqc1_r4_ab.cu
radix_verify: $(BUILD)/hqc1_r4_ab
	./$(BUILD)/hqc1_r4_ab

clean:
	rm -rf $(BUILD)

.PHONY: all run radix_verify clean
