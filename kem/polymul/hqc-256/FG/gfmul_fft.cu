#include "parameters.cuh"
#include <stddef.h>
#include <stdint.h>
#include "encode.cuh"
#include "btfy_ffft.cuh"
#include "bitconversion.cuh"
#include "gfmul_fft.cuh"

#include <string.h>

void HD bmul2_2048_to_4096_prepare(uint32_t * a_out, const uint8_t * a_in)
{
	uint32_t a0[16384 / 32];

	memcpy(a0, a_in, 2048);
	bc_1_16384(a0);

	uint32_t temp[16];
	for (int i = 0; i < ((32768 / 32) / 32); i++) {
		for (int j = 0; j < 16; j++) temp[j] = a0[((32768 / 32) / 32)*j + i];
				encode_trunc_fft(a_out + i * 32, temp);
	}

	btfy_32768(a_out);
}

void HD bmul2_2048_to_4096_mul(uint8_t * c, const uint32_t * a, const uint32_t * b)
{
	uint32_t a0[32768 / 32];
	uint32_t * c32 = (uint32_t*)c;

	for (int i = 0; i < (32768 / 32); i += 32) { gf232v_mul(a0 + i, a + i, b + i); }

	ibtfy_32768(a0);

	uint32_t temp[32];
	for (int i = 0; i < (32768 / 32); i += 32) {
				decode_trunc_fft(temp, a0 + i);
		for (int j = 0; j < 32; j++) c32[((32768 / 32) / 32)*j + i / 32] = temp[j];
	}

	ibc_1_32768(c32);

}

void HD bmul2_2048_to_4096(uint8_t * c, const uint8_t * a, const uint8_t * b)
{
	uint32_t a_u32[32768 / 32];
	uint32_t b_u32[32768 / 32];

	bmul2_2048_to_4096_prepare(a_u32, a);
	bmul2_2048_to_4096_prepare(b_u32, b);

	bmul2_2048_to_4096_mul(c, a_u32, b_u32);
}

/* Warp-parallel pipeline. */
__device__ void bmul2_2048_to_4096_prepare_warp(uint32_t * a_out, const uint8_t * a_in,
                                                uint32_t * d_tmp1, uint32_t * d_tmp2)
{
	const unsigned lane = threadIdx.x & 31u;

	{
		uint32_t *a0 = d_tmp1;
		const uint32_t *src = (const uint32_t *)a_in;
		for (int i = (int)lane; i < (2048 / 4); i += 32) a0[i] = src[i];
		for (int i = (2048 / 4) + (int)lane; i < (16384 / 32); i += 32) a0[i] = 0;
	}
	__syncwarp();
	bc_1_16384_warp(d_tmp1);
	__syncwarp();

	{
		uint32_t *a0 = d_tmp1;
		uint32_t temp[16];
		const int i = (int)lane;
		#pragma unroll
		for (int j = 0; j < 16; j++) temp[j] = a0[((32768 / 32) / 32)*j + i];
		encode_trunc_fft(a_out + i * 32, temp);
	}
	__syncwarp();

	btfy_32768_warp(a_out, d_tmp1, d_tmp2);
	__syncwarp();
}

__device__ void bmul2_2048_to_4096_mul_warp(uint8_t * c, const uint32_t * a, const uint32_t * b,
                                            uint32_t * d_scratch)
{
	const unsigned lane = threadIdx.x & 31u;
	uint32_t * c32 = (uint32_t*)c;

	{
		const int i = (int)lane * 32;
		gf232v_mul(d_scratch + i, a + i, b + i);
	}
	__syncwarp();

	ibtfy_32768_warp(d_scratch, (uint32_t*)a, (uint32_t*)b);
	__syncwarp();

	{
		uint32_t temp[32];
		const int i = (int)lane * 32;
		decode_trunc_fft(temp, d_scratch + i);
		#pragma unroll
		for (int j = 0; j < 32; j++) c32[((32768 / 32) / 32)*j + i / 32] = temp[j];
	}
	__syncwarp();

	ibc_1_32768_warp(c32);
}

__device__ void bmul2_2048_to_4096_warp(uint8_t * c, const uint8_t * a, const uint8_t * b,
                                        uint32_t * a_u32, uint32_t * b_u32,
                                        uint32_t * d_scratch)
{
	bmul2_2048_to_4096_prepare_warp(a_u32, a, d_scratch, b_u32);

	bmul2_2048_to_4096_prepare_warp(b_u32, b, d_scratch, (uint32_t*)c);

	bmul2_2048_to_4096_mul_warp(c, a_u32, b_u32, d_scratch);
}
