# FG FAFFT multi-warp release (v2): 4-warp cooperative + 2-warp cross + dispatch

NVCC    ?= nvcc
SM      ?= sm_89
NVFLAGS ?= -O3 -arch=$(SM) -Xcompiler -Wall,-Wextra

BUILD := build
TARGET    := $(BUILD)/polymul

ENTRY := main_bench.cu

LOCAL_SRCS := \
    hqc128_polymul_dispatch.cu \
    hqc128_polymul_4warp.cu       \
    hqc128_polymul_cross2warp.cu  \
    gft_mul_vi.cu                 \
    btfy_ffft.cu                  \
    bitconversion.cu              \
    encode.cu                     \
    gfmul_fft.cu

LOCAL_HEADERS := \
    bench_cpu_ref.cuh             \
    bitconversion.cuh             \
    btfy_consts_gft.cuh           \
    btfy_ffft.cuh                 \
    cuda_compat.cuh               \
    encode.cuh                    \
    gfmul_fft.cuh                 \
    gft_mul_vi.cuh                \
    gfv_tower.cuh                 \
    karat_mult.cuh                \
    karat_mult_r16.cuh            \
    parameters.cuh

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(TARGET): $(ENTRY) $(LOCAL_SRCS) $(LOCAL_HEADERS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. -o $@ $(ENTRY)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)

.PHONY: all run clean
