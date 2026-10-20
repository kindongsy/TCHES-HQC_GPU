# Self-checking example of the INT1 tensor-core instruction used by the BMMA variants

SM ?= sm_80
all: int_mma_example
int_mma_example: int_mma_example.cu
	nvcc -O2 -arch=$(SM) $< -o $@
run: int_mma_example
	./int_mma_example
clean:
	rm -f int_mma_example
