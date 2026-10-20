# FG FAFFT 1-warp (1 warp = 1 polymul, lane-parallel SIMT), HQC-3 (n=35851)

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra

BUILD := build
TARGET    := $(BUILD)/polymul

ENTRY := main_bench.cu

DEVICE_SRCS := \
    hqc192_polymul.cu   \
    gft_mul_vi.cu       \
    btfy_ffft.cu        \
    bitconversion.cu    \
    encode.cu           \
    gfmul_fft.cu

HEADERS := \
    bitconversion.cuh   \
    btfy_consts_gft.cuh \
    btfy_ffft.cuh       \
    cuda_compat.cuh     \
    encode.cuh          \
    gfmul_fft.cuh       \
    gft_mul_vi.cuh      \
    gfv_tower.cuh       \
    karat_mult_r16.cuh  \
    bc_warp_hqc3.cuh    \
    bmul_warp_hqc3.cuh  \
    parameters.cuh

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(TARGET): $(ENTRY) $(DEVICE_SRCS) $(HEADERS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. -o $@ $(ENTRY)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)

.PHONY: all run clean
