# HQC-5 FG FAFFT multi-warp (1 polymul = 1 block x 2 warps), n = 57637

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra
DEFS    ?= -DHQC5_HAVE_A

BUILD   := build
TARGET  := $(BUILD)/polymul
ENTRY   := main_bench.cu

DEVICE_SRCS := \
    hqc5_polymul_mw.cu  \
    gft_mul_vi.cu       \
    btfy_ffft.cu        \
    bitconversion.cu    \
    encode.cu           \
    gfmul_fft.cu

HEADERS := \
  bitconversion.cuh   btfy_consts_gft.cuh \
    btfy_ffft.cuh          cuda_compat.cuh     encode.cuh          \
    gfmul_fft.cuh          gft_mul_vi.cuh      gfv_tower.cuh       \
    bc_warp_hqc3.cuh       bmul_warp_hqc3.cuh  parameters.cuh

all: $(TARGET)

$(BUILD):
	@mkdir -p $(BUILD)

$(TARGET): $(ENTRY) $(DEVICE_SRCS) $(HEADERS) | $(BUILD)
	$(NVCC) $(NVFLAGS) $(DEFS) -I. -o $@ $(ENTRY)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)

.PHONY: all run clean
