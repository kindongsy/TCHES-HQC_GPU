#include "parameters.cuh"
#include "bitconversion.cuh"
#include <stddef.h>
#include <stdint.h>

void HD bc_1_256(uint32_t *poly, unsigned n_256bit)
{
	for (int i = n_256bit; i > 0; i--) {
		uint32_t p0 = poly[0];
		uint32_t p1 = poly[1];
		uint32_t p2 = poly[2];
		uint32_t p3 = poly[3];
		uint32_t p4 = poly[4];
		uint32_t p5 = poly[5];
		uint32_t p6 = poly[6];
		uint32_t p7 = poly[7];

		p4 ^= p7 >> 24;
		p3 ^= (p7 << 8) ^ (p6 >> 24);
		p2 ^= (p6 << 8) ^ (p5 >> 24);
		p1 ^= (p5 << 8) ^ (p4 >> 24);
		p0 ^= (p4 << 8);
		p2 ^= p3 >> 28;
		p1 ^= (p3 << 4) ^ (p2 >> 28);
		p0 ^= (p2 << 4);

		p6 ^= p7 >> 28;
		p5 ^= (p7 << 4) ^ (p6 >> 28);
		p4 ^= (p6 << 4);
		p1 ^= p1 >> 30;
		p3 ^= p3 >> 30;
		p5 ^= p5 >> 30;
		p7 ^= p7 >> 30;
		p0 ^= p1 << 2;
		p2 ^= p3 << 2;
		p4 ^= p5 << 2;
		p6 ^= p7 << 2;

		p0 ^= ((p0 & 0x80000000) >> 15);
		p1 ^= ((p1 & 0x80000000) >> 15);
		p2 ^= ((p2 & 0x80000000) >> 15);
		p3 ^= ((p3 & 0x80000000) >> 15);
		p4 ^= ((p4 & 0x80000000) >> 15);
		p5 ^= ((p5 & 0x80000000) >> 15);
		p6 ^= ((p6 & 0x80000000) >> 15);
		p7 ^= ((p7 & 0x80000000) >> 15);
		p0 ^= ((p0 & 0x7fff0000) >> 15);
		p1 ^= ((p1 & 0x7fff0000) >> 15);
		p2 ^= ((p2 & 0x7fff0000) >> 15);
		p3 ^= ((p3 & 0x7fff0000) >> 15);
		p4 ^= ((p4 & 0x7fff0000) >> 15);
		p5 ^= ((p5 & 0x7fff0000) >> 15);
		p6 ^= ((p6 & 0x7fff0000) >> 15);
		p7 ^= ((p7 & 0x7fff0000) >> 15);

		p4 ^= p7;
		p3 ^= p6;
		p2 ^= p5;
		p1 ^= p4;
		p2 ^= p3 >> 16;
		p1 ^= (p3 << 16) ^ (p2 >> 16);
		p0 ^= (p2 << 16);
		p6 ^= p7 >> 16;
		p5 ^= (p7 << 16) ^ (p6 >> 16);
		p4 ^= (p6 << 16);
		p5 ^= p7;
		p4 ^= p6;
		p3 ^= p5;
		p2 ^= p4;
		p1 ^= p1 >> 16;
		p3 ^= p3 >> 16;
		p5 ^= p5 >> 16;
		p7 ^= p7 >> 16;
		p0 ^= p1 << 16;
		p2 ^= p3 << 16;
		p4 ^= p5 << 16;
		p6 ^= p7 << 16;
		p0 ^= (p0 & 0xc000c000) >> 6;
		p1 ^= (p1 & 0xc000c000) >> 6;
		p2 ^= (p2 & 0xc000c000) >> 6;
		p3 ^= (p3 & 0xc000c000) >> 6;
		p4 ^= (p4 & 0xc000c000) >> 6;
		p5 ^= (p5 & 0xc000c000) >> 6;
		p6 ^= (p6 & 0xc000c000) >> 6;
		p7 ^= (p7 & 0xc000c000) >> 6;
		p0 ^= (p0 & 0x3f003f00) >> 6;
		p1 ^= (p1 & 0x3f003f00) >> 6;
		p2 ^= (p2 & 0x3f003f00) >> 6;
		p3 ^= (p3 & 0x3f003f00) >> 6;
		p4 ^= (p4 & 0x3f003f00) >> 6;
		p5 ^= (p5 & 0x3f003f00) >> 6;
		p6 ^= (p6 & 0x3f003f00) >> 6;
		p7 ^= (p7 & 0x3f003f00) >> 6;
		p0 ^= ((p0 & 0x80808080) >> 3);
		p1 ^= ((p1 & 0x80808080) >> 3);
		p2 ^= ((p2 & 0x80808080) >> 3);
		p3 ^= ((p3 & 0x80808080) >> 3);
		p4 ^= ((p4 & 0x80808080) >> 3);
		p5 ^= ((p5 & 0x80808080) >> 3);
		p6 ^= ((p6 & 0x80808080) >> 3);
		p7 ^= ((p7 & 0x80808080) >> 3);
		p0 ^= ((p0 & 0x70707070) >> 3);
		p1 ^= ((p1 & 0x70707070) >> 3);
		p2 ^= ((p2 & 0x70707070) >> 3);
		p3 ^= ((p3 & 0x70707070) >> 3);
		p4 ^= ((p4 & 0x70707070) >> 3);
		p5 ^= ((p5 & 0x70707070) >> 3);
		p6 ^= ((p6 & 0x70707070) >> 3);
		p7 ^= ((p7 & 0x70707070) >> 3);

		p0 ^= ((p0 & 0xf000f000) >> 4);
		p1 ^= ((p1 & 0xf000f000) >> 4);
		p2 ^= ((p2 & 0xf000f000) >> 4);
		p3 ^= ((p3 & 0xf000f000) >> 4);
		p4 ^= ((p4 & 0xf000f000) >> 4);
		p5 ^= ((p5 & 0xf000f000) >> 4);
		p6 ^= ((p6 & 0xf000f000) >> 4);
		p7 ^= ((p7 & 0xf000f000) >> 4);
		p0 ^= ((p0 & 0x0f000f00) >> 4);
		p1 ^= ((p1 & 0x0f000f00) >> 4);
		p2 ^= ((p2 & 0x0f000f00) >> 4);
		p3 ^= ((p3 & 0x0f000f00) >> 4);
		p4 ^= ((p4 & 0x0f000f00) >> 4);
		p5 ^= ((p5 & 0x0f000f00) >> 4);
		p6 ^= ((p6 & 0x0f000f00) >> 4);
		p7 ^= ((p7 & 0x0f000f00) >> 4);

		p0 ^= ((p0 & 0x88888888) >> 1);
		p1 ^= ((p1 & 0x88888888) >> 1);
		p2 ^= ((p2 & 0x88888888) >> 1);
		p3 ^= ((p3 & 0x88888888) >> 1);
		p4 ^= ((p4 & 0x88888888) >> 1);
		p5 ^= ((p5 & 0x88888888) >> 1);
		p6 ^= ((p6 & 0x88888888) >> 1);
		p7 ^= ((p7 & 0x88888888) >> 1);
		p0 ^= ((p0 & 0x44444444) >> 1);
		p1 ^= ((p1 & 0x44444444) >> 1);
		p2 ^= ((p2 & 0x44444444) >> 1);
		p3 ^= ((p3 & 0x44444444) >> 1);
		p4 ^= ((p4 & 0x44444444) >> 1);
		p5 ^= ((p5 & 0x44444444) >> 1);
		p6 ^= ((p6 & 0x44444444) >> 1);
		p7 ^= ((p7 & 0x44444444) >> 1);

		poly[0] = p0;
		poly[1] = p1;
		poly[2] = p2;
		poly[3] = p3;
		poly[4] = p4;
		poly[5] = p5;
		poly[6] = p6;
		poly[7] = p7;
		poly += 8;
	}
}

void HD ibc_1_256(uint32_t *poly, unsigned n_256bit)
{

	for (int i = n_256bit; i > 0; i--) {
		uint32_t p0 = poly[0];
		uint32_t p1 = poly[1];
		uint32_t p2 = poly[2];
		uint32_t p3 = poly[3];
		uint32_t p4 = poly[4];
		uint32_t p5 = poly[5];
		uint32_t p6 = poly[6];
		uint32_t p7 = poly[7];

		p0 ^= ((p0 & 0xcccccccc) >> 1);
		p1 ^= ((p1 & 0xcccccccc) >> 1);
		p2 ^= ((p2 & 0xcccccccc) >> 1);
		p3 ^= ((p3 & 0xcccccccc) >> 1);
		p4 ^= ((p4 & 0xcccccccc) >> 1);
		p5 ^= ((p5 & 0xcccccccc) >> 1);
		p6 ^= ((p6 & 0xcccccccc) >> 1);
		p7 ^= ((p7 & 0xcccccccc) >> 1);

		p0 ^= ((p0 & 0xff00ff00) >> 4);
		p1 ^= ((p1 & 0xff00ff00) >> 4);
		p2 ^= ((p2 & 0xff00ff00) >> 4);
		p3 ^= ((p3 & 0xff00ff00) >> 4);
		p4 ^= ((p4 & 0xff00ff00) >> 4);
		p5 ^= ((p5 & 0xff00ff00) >> 4);
		p6 ^= ((p6 & 0xff00ff00) >> 4);
		p7 ^= ((p7 & 0xff00ff00) >> 4);

		p0 ^= ((p0 & 0xf0f0f0f0) >> 3);
		p1 ^= ((p1 & 0xf0f0f0f0) >> 3);
		p2 ^= ((p2 & 0xf0f0f0f0) >> 3);
		p3 ^= ((p3 & 0xf0f0f0f0) >> 3);
		p4 ^= ((p4 & 0xf0f0f0f0) >> 3);
		p5 ^= ((p5 & 0xf0f0f0f0) >> 3);
		p6 ^= ((p6 & 0xf0f0f0f0) >> 3);
		p7 ^= ((p7 & 0xf0f0f0f0) >> 3);

		p0 ^= ((p0 & 0xff00ff00) >> 6);
		p1 ^= ((p1 & 0xff00ff00) >> 6);
		p2 ^= ((p2 & 0xff00ff00) >> 6);
		p3 ^= ((p3 & 0xff00ff00) >> 6);
		p4 ^= ((p4 & 0xff00ff00) >> 6);
		p5 ^= ((p5 & 0xff00ff00) >> 6);
		p6 ^= ((p6 & 0xff00ff00) >> 6);
		p7 ^= ((p7 & 0xff00ff00) >> 6);

		p0 ^= p1 << 16;
		p2 ^= p3 << 16;
		p4 ^= p5 << 16;
		p6 ^= p7 << 16;

		p1 ^= p1 >> 16;
		p3 ^= p3 >> 16;
		p5 ^= p5 >> 16;
		p7 ^= p7 >> 16;

		p3 ^= p5;
		p2 ^= p4;

		p5 ^= p7;
		p4 ^= p6;

		p0 ^= (p2 << 16);
		p1 ^= (p3 << 16) ^ (p2 >> 16);
		p2 ^= p3 >> 16;

		p4 ^= (p6 << 16);
		p5 ^= (p7 << 16) ^ (p6 >> 16);
		p6 ^= p7 >> 16;

		p1 ^= p4;
		p2 ^= p5;
		p3 ^= p6;
		p4 ^= p7;

		p0 ^= ((p0 & 0xffff0000) >> 15);
		p1 ^= ((p1 & 0xffff0000) >> 15);
		p2 ^= ((p2 & 0xffff0000) >> 15);
		p3 ^= ((p3 & 0xffff0000) >> 15);
		p4 ^= ((p4 & 0xffff0000) >> 15);
		p5 ^= ((p5 & 0xffff0000) >> 15);
		p6 ^= ((p6 & 0xffff0000) >> 15);
		p7 ^= ((p7 & 0xffff0000) >> 15);

		p0 ^= p1 << 2;
		p2 ^= p3 << 2;
		p4 ^= p5 << 2;
		p6 ^= p7 << 2;

		p1 ^= p1 >> 30;
		p3 ^= p3 >> 30;
		p5 ^= p5 >> 30;
		p7 ^= p7 >> 30;

		p0 ^= (p2 << 4);
		p1 ^= (p3 << 4) ^ (p2 >> 28);
		p2 ^= p3 >> 28;

		p4 ^= (p6 << 4);
		p5 ^= (p7 << 4) ^ (p6 >> 28);
		p6 ^= p7 >> 28;

		p0 ^= (p4 << 8);
		p1 ^= (p5 << 8) ^ (p4 >> 24);
		p2 ^= (p6 << 8) ^ (p5 >> 24);
		p3 ^= (p7 << 8) ^ (p6 >> 24);
		p4 ^= p7 >> 24;

		poly[0] = p0;
		poly[1] = p1;
		poly[2] = p2;
		poly[3] = p3;
		poly[4] = p4;
		poly[5] = p5;
		poly[6] = p6;
		poly[7] = p7;

		poly += 8;
	}
}

static HD
void cvt_to_fft_256_16384(uint32_t *poly)
{
	const unsigned w = 16384;

	uint32_t *ptr;
#define DEG_H 8192
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 4096
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 1024
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 512
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

}

static HD
void icvt_to_poly_256_16384(uint32_t *poly)
{
	const unsigned w = 16384;

	uint32_t *ptr;

#define DEG_H 512
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 1024
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 4096
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

}

static HD
void cvt_to_fft_256_32768(uint32_t *poly)
{
	const unsigned w = 32768;

	uint32_t *ptr;
#define DEG_H 16384
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 4096
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 1024
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 512
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L
}

static HD
void icvt_to_poly_256_32768(uint32_t *poly)
{
	const unsigned w = 32768;

	uint32_t *ptr;

#define DEG_H 512
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 1024
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 4096
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

}

static HD
void cvt_to_fft_256_65536(uint32_t *poly)
{
	const unsigned w = 65536;

	uint32_t *ptr;
#define DEG_H 32768
#define DEG_L 2048
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 4096
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 32768
#define DEG_L 8192
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 32768
#define DEG_L 16384
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 1024
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 512
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L
}

static HD
void icvt_to_poly_256_65536(uint32_t *poly)
{
	const unsigned w = 65536;
	uint32_t *ptr;

#define DEG_H 512
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 1024
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 2048
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 32768
#define DEG_L 16384
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 4096
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 32768
#define DEG_L 8192
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 4096
#define DEG_L 256
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 512
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 1024
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 32768
#define DEG_L 2048
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L
}

static HD
void repr_s8_1_16384(uint32_t *poly)
{
	uint32_t *ptr;
	for (int i = (8192 / 32) - 4; i >= 0; i -= 4) {
		uint32_t p0 = poly[i + (8192 / 32)];
		uint32_t p1 = poly[i + (8192 / 32) + 1];
		uint32_t p2 = poly[i + (8192 / 32) + 2];
		uint32_t p3 = poly[i + (8192 / 32) + 3];
		uint32_t q0 = poly[i + 1];
		uint32_t q1 = poly[i + 1 + 1];
		uint32_t q2 = poly[i + 1 + 2];
		uint32_t q3 = poly[i + 1 + 3];
		poly[i + 1] = q0 ^ p0;
		poly[i + 1 + 1] = q1 ^ p1;
		poly[i + 1 + 2] = q2 ^ p2;
		poly[i + 1 + 3] = q3 ^ p3;
	}
	ptr = poly;
	for (int j = (16384 / 8192); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (4096 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (4096 / 32) + 3];
			uint32_t p2 = ptr[i + (4096 / 32) + 2];
			uint32_t p1 = ptr[i + (4096 / 32) + 1];
			uint32_t p0 = ptr[i + (4096 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 16) ^ (leftover << 16);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 16) ^ (p3 << 16);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 16) ^ (p2 << 16);
			ptr[i + 1] = q0 ^ (p0 >> 16) ^ (p1 << 16);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 16);
		ptr += (8192 / 32);
	}

	ptr = poly;
	for (int j = (16384 / 4096); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (2048 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (2048 / 32) + 3];
			uint32_t p2 = ptr[i + (2048 / 32) + 2];
			uint32_t p1 = ptr[i + (2048 / 32) + 1];
			uint32_t p0 = ptr[i + (2048 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 24) ^ (leftover << 8);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 24) ^ (p3 << 8);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 24) ^ (p2 << 8);
			ptr[i + 1] = q0 ^ (p0 >> 24) ^ (p1 << 8);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 8);
		ptr += (4096 / 32);
	}

	ptr = poly;
	for (int j = (16384 / 2048); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (1024 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (1024 / 32) + 3];
			uint32_t p2 = ptr[i + (1024 / 32) + 2];
			uint32_t p1 = ptr[i + (1024 / 32) + 1];
			uint32_t p0 = ptr[i + (1024 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 28) ^ (leftover << 4);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 28) ^ (p3 << 4);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 28) ^ (p2 << 4);
			ptr[i + 1] = q0 ^ (p0 >> 28) ^ (p1 << 4);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 4);
		ptr += (2048 / 32);
	}

	ptr = poly;
	for (int j = (16384 / 1024); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (512 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (512 / 32) + 3];
			uint32_t p2 = ptr[i + (512 / 32) + 2];
			uint32_t p1 = ptr[i + (512 / 32) + 1];
			uint32_t p0 = ptr[i + (512 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 30) ^ (leftover << 2);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 30) ^ (p3 << 2);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 30) ^ (p2 << 2);
			ptr[i + 1] = q0 ^ (p0 >> 30) ^ (p1 << 2);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 2);
		ptr += (1024 / 32);
	}

	ptr = poly;
	for (int j = (16384 / 512); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (256 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (256 / 32) + 3];
			uint32_t p2 = ptr[i + (256 / 32) + 2];
			uint32_t p1 = ptr[i + (256 / 32) + 1];
			uint32_t p0 = ptr[i + (256 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 31) ^ (leftover << 1);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 31) ^ (p3 << 1);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 31) ^ (p2 << 1);
			ptr[i + 1] = q0 ^ (p0 >> 31) ^ (p1 << 1);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 1);
		ptr += (512 / 32);
	}
}

static HD
void irepr_s8_1_16384(uint32_t *poly)
{
	uint32_t *ptr;

	ptr = poly;
	for (int j = (16384 / 512); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (256 / 32); i += 4) {
			uint32_t p3 = ptr[i + (256 / 32) + 3];
			uint32_t p2 = ptr[i + (256 / 32) + 2];
			uint32_t p1 = ptr[i + (256 / 32) + 1];
			uint32_t p0 = ptr[i + (256 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 31) ^ (p3 << 1);
			ptr[i + 2] = q2 ^ (p1 >> 31) ^ (p2 << 1);
			ptr[i + 1] = q1 ^ (p0 >> 31) ^ (p1 << 1);
			ptr[i] = q0 ^ (leftover >> 31) ^ (p0 << 1);
			leftover = p3;
		}
		ptr[(256 / 32)] ^= (leftover >> 31);
		ptr += (512 / 32);
	}

	ptr = poly;
	for (int j = (16384 / 1024); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (512 / 32); i += 4) {
			uint32_t p3 = ptr[i + (512 / 32) + 3];
			uint32_t p2 = ptr[i + (512 / 32) + 2];
			uint32_t p1 = ptr[i + (512 / 32) + 1];
			uint32_t p0 = ptr[i + (512 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 30) ^ (p3 << 2);
			ptr[i + 2] = q2 ^ (p1 >> 30) ^ (p2 << 2);
			ptr[i + 1] = q1 ^ (p0 >> 30) ^ (p1 << 2);
			ptr[i] = q0 ^ (leftover >> 30) ^ (p0 << 2);
			leftover = p3;
		}
		ptr[(512 / 32)] ^= (leftover >> 30);
		ptr += (1024 / 32);
	}

	ptr = poly;
	for (int j = (16384 / 2048); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (1024 / 32); i += 4) {
			uint32_t p3 = ptr[i + (1024 / 32) + 3];
			uint32_t p2 = ptr[i + (1024 / 32) + 2];
			uint32_t p1 = ptr[i + (1024 / 32) + 1];
			uint32_t p0 = ptr[i + (1024 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 28) ^ (p3 << 4);
			ptr[i + 2] = q2 ^ (p1 >> 28) ^ (p2 << 4);
			ptr[i + 1] = q1 ^ (p0 >> 28) ^ (p1 << 4);
			ptr[i] = q0 ^ (leftover >> 28) ^ (p0 << 4);
			leftover = p3;
		}
		ptr[(1024 / 32)] ^= (leftover >> 28);
		ptr += (2048 / 32);
	}

	ptr = poly;
	for (int j = (16384 / 4096); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (2048 / 32); i += 4) {
			uint32_t p3 = ptr[i + (2048 / 32) + 3];
			uint32_t p2 = ptr[i + (2048 / 32) + 2];
			uint32_t p1 = ptr[i + (2048 / 32) + 1];
			uint32_t p0 = ptr[i + (2048 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 24) ^ (p3 << 8);
			ptr[i + 2] = q2 ^ (p1 >> 24) ^ (p2 << 8);
			ptr[i + 1] = q1 ^ (p0 >> 24) ^ (p1 << 8);
			ptr[i] = q0 ^ (leftover >> 24) ^ (p0 << 8);
			leftover = p3;
		}
		ptr[(2048 / 32)] ^= (leftover >> 24);
		ptr += (4096 / 32);
	}

	ptr = poly;
	for (int j = (16384 / 8192); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (4096 / 32); i += 4) {
			uint32_t p3 = ptr[i + (4096 / 32) + 3];
			uint32_t p2 = ptr[i + (4096 / 32) + 2];
			uint32_t p1 = ptr[i + (4096 / 32) + 1];
			uint32_t p0 = ptr[i + (4096 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 16) ^ (p3 << 16);
			ptr[i + 2] = q2 ^ (p1 >> 16) ^ (p2 << 16);
			ptr[i + 1] = q1 ^ (p0 >> 16) ^ (p1 << 16);
			ptr[i] = q0 ^ (leftover >> 16) ^ (p0 << 16);
			leftover = p3;
		}
		ptr[(4096 / 32)] ^= (leftover >> 16);
		ptr += (8192 / 32);
	}

	for (int i = 0; i < (8192 / 32); i += 4) {
		uint32_t p0 = poly[i + (8192 / 32)];
		uint32_t p1 = poly[i + (8192 / 32) + 1];
		uint32_t p2 = poly[i + (8192 / 32) + 2];
		uint32_t p3 = poly[i + (8192 / 32) + 3];
		uint32_t q0 = poly[i + 1];
		uint32_t q1 = poly[i + 1 + 1];
		uint32_t q2 = poly[i + 1 + 2];
		uint32_t q3 = poly[i + 1 + 3];
		poly[i + 1] = q0 ^ p0;
		poly[i + 1 + 1] = q1 ^ p1;
		poly[i + 1 + 2] = q2 ^ p2;
		poly[i + 1 + 3] = q3 ^ p3;
	}

}

static HD
void repr_s8_1_32768(uint32_t *poly)
{
	const unsigned w = 32768;
	uint32_t *ptr;

#define DEG_H 16384
#define DEG_L 64
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 32
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

	ptr = poly;
	for (int j = (w / 8192); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (4096 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (4096 / 32) + 3];
			uint32_t p2 = ptr[i + (4096 / 32) + 2];
			uint32_t p1 = ptr[i + (4096 / 32) + 1];
			uint32_t p0 = ptr[i + (4096 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 16) ^ (leftover << 16);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 16) ^ (p3 << 16);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 16) ^ (p2 << 16);
			ptr[i + 1] = q0 ^ (p0 >> 16) ^ (p1 << 16);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 16);
		ptr += (8192 / 32);
	}

	ptr = poly;
	for (int j = (w / 4096); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (2048 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (2048 / 32) + 3];
			uint32_t p2 = ptr[i + (2048 / 32) + 2];
			uint32_t p1 = ptr[i + (2048 / 32) + 1];
			uint32_t p0 = ptr[i + (2048 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 24) ^ (leftover << 8);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 24) ^ (p3 << 8);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 24) ^ (p2 << 8);
			ptr[i + 1] = q0 ^ (p0 >> 24) ^ (p1 << 8);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 8);
		ptr += (4096 / 32);
	}

	ptr = poly;
	for (int j = (w / 2048); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (1024 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (1024 / 32) + 3];
			uint32_t p2 = ptr[i + (1024 / 32) + 2];
			uint32_t p1 = ptr[i + (1024 / 32) + 1];
			uint32_t p0 = ptr[i + (1024 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 28) ^ (leftover << 4);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 28) ^ (p3 << 4);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 28) ^ (p2 << 4);
			ptr[i + 1] = q0 ^ (p0 >> 28) ^ (p1 << 4);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 4);
		ptr += (2048 / 32);
	}

	ptr = poly;
	for (int j = (w / 1024); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (512 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (512 / 32) + 3];
			uint32_t p2 = ptr[i + (512 / 32) + 2];
			uint32_t p1 = ptr[i + (512 / 32) + 1];
			uint32_t p0 = ptr[i + (512 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 30) ^ (leftover << 2);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 30) ^ (p3 << 2);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 30) ^ (p2 << 2);
			ptr[i + 1] = q0 ^ (p0 >> 30) ^ (p1 << 2);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 2);
		ptr += (1024 / 32);
	}

	ptr = poly;
	for (int j = (w / 512); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (256 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (256 / 32) + 3];
			uint32_t p2 = ptr[i + (256 / 32) + 2];
			uint32_t p1 = ptr[i + (256 / 32) + 1];
			uint32_t p0 = ptr[i + (256 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 31) ^ (leftover << 1);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 31) ^ (p3 << 1);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 31) ^ (p2 << 1);
			ptr[i + 1] = q0 ^ (p0 >> 31) ^ (p1 << 1);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 1);
		ptr += (512 / 32);
	}
}

static HD
void irepr_s8_1_32768(uint32_t *poly)
{
	const unsigned w = 32768;
	uint32_t *ptr;

	ptr = poly;
	for (int j = (w / 512); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (256 / 32); i += 4) {
			uint32_t p3 = ptr[i + (256 / 32) + 3];
			uint32_t p2 = ptr[i + (256 / 32) + 2];
			uint32_t p1 = ptr[i + (256 / 32) + 1];
			uint32_t p0 = ptr[i + (256 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 31) ^ (p3 << 1);
			ptr[i + 2] = q2 ^ (p1 >> 31) ^ (p2 << 1);
			ptr[i + 1] = q1 ^ (p0 >> 31) ^ (p1 << 1);
			ptr[i] = q0 ^ (leftover >> 31) ^ (p0 << 1);
			leftover = p3;
		}
		ptr[(256 / 32)] ^= (leftover >> 31);
		ptr += (512 / 32);
	}

	ptr = poly;
	for (int j = (w / 1024); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (512 / 32); i += 4) {
			uint32_t p3 = ptr[i + (512 / 32) + 3];
			uint32_t p2 = ptr[i + (512 / 32) + 2];
			uint32_t p1 = ptr[i + (512 / 32) + 1];
			uint32_t p0 = ptr[i + (512 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 30) ^ (p3 << 2);
			ptr[i + 2] = q2 ^ (p1 >> 30) ^ (p2 << 2);
			ptr[i + 1] = q1 ^ (p0 >> 30) ^ (p1 << 2);
			ptr[i] = q0 ^ (leftover >> 30) ^ (p0 << 2);
			leftover = p3;
		}
		ptr[(512 / 32)] ^= (leftover >> 30);
		ptr += (1024 / 32);
	}

	ptr = poly;
	for (int j = (w / 2048); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (1024 / 32); i += 4) {
			uint32_t p3 = ptr[i + (1024 / 32) + 3];
			uint32_t p2 = ptr[i + (1024 / 32) + 2];
			uint32_t p1 = ptr[i + (1024 / 32) + 1];
			uint32_t p0 = ptr[i + (1024 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 28) ^ (p3 << 4);
			ptr[i + 2] = q2 ^ (p1 >> 28) ^ (p2 << 4);
			ptr[i + 1] = q1 ^ (p0 >> 28) ^ (p1 << 4);
			ptr[i] = q0 ^ (leftover >> 28) ^ (p0 << 4);
			leftover = p3;
		}
		ptr[(1024 / 32)] ^= (leftover >> 28);
		ptr += (2048 / 32);
	}

	ptr = poly;
	for (int j = (w / 4096); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (2048 / 32); i += 4) {
			uint32_t p3 = ptr[i + (2048 / 32) + 3];
			uint32_t p2 = ptr[i + (2048 / 32) + 2];
			uint32_t p1 = ptr[i + (2048 / 32) + 1];
			uint32_t p0 = ptr[i + (2048 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 24) ^ (p3 << 8);
			ptr[i + 2] = q2 ^ (p1 >> 24) ^ (p2 << 8);
			ptr[i + 1] = q1 ^ (p0 >> 24) ^ (p1 << 8);
			ptr[i] = q0 ^ (leftover >> 24) ^ (p0 << 8);
			leftover = p3;
		}
		ptr[(2048 / 32)] ^= (leftover >> 24);
		ptr += (4096 / 32);
	}

	ptr = poly;
	for (int j = (w / 8192); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (4096 / 32); i += 4) {
			uint32_t p3 = ptr[i + (4096 / 32) + 3];
			uint32_t p2 = ptr[i + (4096 / 32) + 2];
			uint32_t p1 = ptr[i + (4096 / 32) + 1];
			uint32_t p0 = ptr[i + (4096 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 16) ^ (p3 << 16);
			ptr[i + 2] = q2 ^ (p1 >> 16) ^ (p2 << 16);
			ptr[i + 1] = q1 ^ (p0 >> 16) ^ (p1 << 16);
			ptr[i] = q0 ^ (leftover >> 16) ^ (p0 << 16);
			leftover = p3;
		}
		ptr[(4096 / 32)] ^= (leftover >> 16);
		ptr += (8192 / 32);
	}

#define DEG_H 8192
#define DEG_L 32
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 64
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

}

static HD
void repr_s8_1_65536(uint32_t *poly)
{
	const unsigned w = 65536;
	uint32_t *ptr;

#define DEG_H 32768
#define DEG_L 128
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 64
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 8192
#define DEG_L 32
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = (DEG_H / 32) - 4; i >= 0; i -= 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

	ptr = poly;
	for (int j = (w / 8192); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (4096 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (4096 / 32) + 3];
			uint32_t p2 = ptr[i + (4096 / 32) + 2];
			uint32_t p1 = ptr[i + (4096 / 32) + 1];
			uint32_t p0 = ptr[i + (4096 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 16) ^ (leftover << 16);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 16) ^ (p3 << 16);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 16) ^ (p2 << 16);
			ptr[i + 1] = q0 ^ (p0 >> 16) ^ (p1 << 16);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 16);
		ptr += (8192 / 32);
	}

	ptr = poly;
	for (int j = (w / 4096); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (2048 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (2048 / 32) + 3];
			uint32_t p2 = ptr[i + (2048 / 32) + 2];
			uint32_t p1 = ptr[i + (2048 / 32) + 1];
			uint32_t p0 = ptr[i + (2048 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 24) ^ (leftover << 8);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 24) ^ (p3 << 8);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 24) ^ (p2 << 8);
			ptr[i + 1] = q0 ^ (p0 >> 24) ^ (p1 << 8);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 8);
		ptr += (4096 / 32);
	}

	ptr = poly;
	for (int j = (w / 2048); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (1024 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (1024 / 32) + 3];
			uint32_t p2 = ptr[i + (1024 / 32) + 2];
			uint32_t p1 = ptr[i + (1024 / 32) + 1];
			uint32_t p0 = ptr[i + (1024 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 28) ^ (leftover << 4);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 28) ^ (p3 << 4);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 28) ^ (p2 << 4);
			ptr[i + 1] = q0 ^ (p0 >> 28) ^ (p1 << 4);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 4);
		ptr += (2048 / 32);
	}

	ptr = poly;
	for (int j = (w / 1024); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (512 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (512 / 32) + 3];
			uint32_t p2 = ptr[i + (512 / 32) + 2];
			uint32_t p1 = ptr[i + (512 / 32) + 1];
			uint32_t p0 = ptr[i + (512 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 30) ^ (leftover << 2);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 30) ^ (p3 << 2);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 30) ^ (p2 << 2);
			ptr[i + 1] = q0 ^ (p0 >> 30) ^ (p1 << 2);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 2);
		ptr += (1024 / 32);
	}

	ptr = poly;
	for (int j = (w / 512); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = (256 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr[i + (256 / 32) + 3];
			uint32_t p2 = ptr[i + (256 / 32) + 2];
			uint32_t p1 = ptr[i + (256 / 32) + 1];
			uint32_t p0 = ptr[i + (256 / 32)];
			uint32_t q3 = ptr[i + 1 + 3];
			uint32_t q2 = ptr[i + 1 + 2];
			uint32_t q1 = ptr[i + 1 + 1];
			uint32_t q0 = ptr[i + 1];

			ptr[i + 1 + 3] = q3 ^ (p3 >> 31) ^ (leftover << 1);
			ptr[i + 1 + 2] = q2 ^ (p2 >> 31) ^ (p3 << 1);
			ptr[i + 1 + 1] = q1 ^ (p1 >> 31) ^ (p2 << 1);
			ptr[i + 1] = q0 ^ (p0 >> 31) ^ (p1 << 1);
			leftover = p0;
		}
		ptr[0] ^= (leftover << 1);
		ptr += (512 / 32);
	}
}

static HD
void irepr_s8_1_65536(uint32_t *poly)
{
	const unsigned w = 65536;
	uint32_t *ptr;

	ptr = poly;
	for (int j = (w / 512); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (256 / 32); i += 4) {
			uint32_t p3 = ptr[i + (256 / 32) + 3];
			uint32_t p2 = ptr[i + (256 / 32) + 2];
			uint32_t p1 = ptr[i + (256 / 32) + 1];
			uint32_t p0 = ptr[i + (256 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 31) ^ (p3 << 1);
			ptr[i + 2] = q2 ^ (p1 >> 31) ^ (p2 << 1);
			ptr[i + 1] = q1 ^ (p0 >> 31) ^ (p1 << 1);
			ptr[i] = q0 ^ (leftover >> 31) ^ (p0 << 1);
			leftover = p3;
		}
		ptr[(256 / 32)] ^= (leftover >> 31);
		ptr += (512 / 32);
	}

	ptr = poly;
	for (int j = (w / 1024); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (512 / 32); i += 4) {
			uint32_t p3 = ptr[i + (512 / 32) + 3];
			uint32_t p2 = ptr[i + (512 / 32) + 2];
			uint32_t p1 = ptr[i + (512 / 32) + 1];
			uint32_t p0 = ptr[i + (512 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 30) ^ (p3 << 2);
			ptr[i + 2] = q2 ^ (p1 >> 30) ^ (p2 << 2);
			ptr[i + 1] = q1 ^ (p0 >> 30) ^ (p1 << 2);
			ptr[i] = q0 ^ (leftover >> 30) ^ (p0 << 2);
			leftover = p3;
		}
		ptr[(512 / 32)] ^= (leftover >> 30);
		ptr += (1024 / 32);
	}

	ptr = poly;
	for (int j = (w / 2048); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (1024 / 32); i += 4) {
			uint32_t p3 = ptr[i + (1024 / 32) + 3];
			uint32_t p2 = ptr[i + (1024 / 32) + 2];
			uint32_t p1 = ptr[i + (1024 / 32) + 1];
			uint32_t p0 = ptr[i + (1024 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 28) ^ (p3 << 4);
			ptr[i + 2] = q2 ^ (p1 >> 28) ^ (p2 << 4);
			ptr[i + 1] = q1 ^ (p0 >> 28) ^ (p1 << 4);
			ptr[i] = q0 ^ (leftover >> 28) ^ (p0 << 4);
			leftover = p3;
		}
		ptr[(1024 / 32)] ^= (leftover >> 28);
		ptr += (2048 / 32);
	}

	ptr = poly;
	for (int j = (w / 4096); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (2048 / 32); i += 4) {
			uint32_t p3 = ptr[i + (2048 / 32) + 3];
			uint32_t p2 = ptr[i + (2048 / 32) + 2];
			uint32_t p1 = ptr[i + (2048 / 32) + 1];
			uint32_t p0 = ptr[i + (2048 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 24) ^ (p3 << 8);
			ptr[i + 2] = q2 ^ (p1 >> 24) ^ (p2 << 8);
			ptr[i + 1] = q1 ^ (p0 >> 24) ^ (p1 << 8);
			ptr[i] = q0 ^ (leftover >> 24) ^ (p0 << 8);
			leftover = p3;
		}
		ptr[(2048 / 32)] ^= (leftover >> 24);
		ptr += (4096 / 32);
	}

	ptr = poly;
	for (int j = (w / 8192); j > 0; j--) {
		uint32_t leftover = 0;
		for (int i = 0; i < (4096 / 32); i += 4) {
			uint32_t p3 = ptr[i + (4096 / 32) + 3];
			uint32_t p2 = ptr[i + (4096 / 32) + 2];
			uint32_t p1 = ptr[i + (4096 / 32) + 1];
			uint32_t p0 = ptr[i + (4096 / 32)];
			uint32_t q3 = ptr[i + 3];
			uint32_t q2 = ptr[i + 2];
			uint32_t q1 = ptr[i + 1];
			uint32_t q0 = ptr[i];

			ptr[i + 3] = q3 ^ (p2 >> 16) ^ (p3 << 16);
			ptr[i + 2] = q2 ^ (p1 >> 16) ^ (p2 << 16);
			ptr[i + 1] = q1 ^ (p0 >> 16) ^ (p1 << 16);
			ptr[i] = q0 ^ (leftover >> 16) ^ (p0 << 16);
			leftover = p3;
		}
		ptr[(4096 / 32)] ^= (leftover >> 16);
		ptr += (8192 / 32);
	}

#define DEG_H 8192
#define DEG_L 32
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 16384
#define DEG_L 64
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

#define DEG_H 32768
#define DEG_L 128
	ptr = poly;
	for (int j = (w / (DEG_H * 2)); j > 0; j--) {
		for (int i = 0; i < (DEG_H / 32); i += 4) {
			uint32_t p0 = ptr[i + (DEG_H / 32)];
			uint32_t p1 = ptr[i + (DEG_H / 32) + 1];
			uint32_t p2 = ptr[i + (DEG_H / 32) + 2];
			uint32_t p3 = ptr[i + (DEG_H / 32) + 3];
			uint32_t q0 = ptr[i + (DEG_L / 32)];
			uint32_t q1 = ptr[i + (DEG_L / 32) + 1];
			uint32_t q2 = ptr[i + (DEG_L / 32) + 2];
			uint32_t q3 = ptr[i + (DEG_L / 32) + 3];
			ptr[i + (DEG_L / 32)] = q0 ^ p0;
			ptr[i + (DEG_L / 32) + 1] = q1 ^ p1;
			ptr[i + (DEG_L / 32) + 2] = q2 ^ p2;
			ptr[i + (DEG_L / 32) + 3] = q3 ^ p3;
		}
		ptr += (DEG_H * 2 / 32);
	}
#undef DEG_H
#undef DEG_L

}

void HD bc_1_16384(uint32_t *poly)
{
	repr_s8_1_16384(poly);

	cvt_to_fft_256_16384(poly);

	bc_1_256(poly, 16384 / 256);
}

void HD ibc_1_16384(uint32_t *poly)
{
	ibc_1_256(poly, 16384 / 256);

	icvt_to_poly_256_16384(poly);

	irepr_s8_1_16384(poly);
}

void HD bc_1_32768(uint32_t *poly)
{
	repr_s8_1_32768(poly);

	cvt_to_fft_256_32768(poly);

	bc_1_256(poly, 32768 / 256);
}

void HD ibc_1_32768(uint32_t *poly)
{
	ibc_1_256(poly, 32768 / 256);

	icvt_to_poly_256_32768(poly);

	irepr_s8_1_32768(poly);
}

void HD bc_1_65536(uint32_t *poly)
{
	repr_s8_1_65536(poly);

	cvt_to_fft_256_65536(poly);

	bc_1_256(poly, 65536 / 256);
}

void HD ibc_1_65536(uint32_t *poly)
{
	ibc_1_256(poly, 65536 / 256);

	icvt_to_poly_256_65536(poly);

	irepr_s8_1_65536(poly);
}

static HD
void repr_s16_1_131072(uint32_t *poly)
{
	uint32_t *ptr;
	uint32_t tmp = 0;
	ptr = poly;
	for (int i = 2048 - 4; i >= 0; i -= 4) {
		uint32_t p3 = ptr[i + 2048 + 3];
		uint32_t p2 = ptr[i + 2048 + 2];
		uint32_t p1 = ptr[i + 2048 + 1];
		uint32_t p0 = ptr[i + 2048];
		uint32_t q3 = ptr[i + 1 + 3];
		uint32_t q2 = ptr[i + 1 + 2];
		uint32_t q1 = ptr[i + 1 + 1];
		uint32_t q0 = ptr[i + 1];

		ptr[i + 1 + 3] = q3 ^ (p3 >> 31) ^ (tmp << 1);
		ptr[i + 1 + 2] = q2 ^ (p2 >> 31) ^ (p3 << 1);
		ptr[i + 1 + 1] = q1 ^ (p1 >> 31) ^ (p2 << 1);
		ptr[i + 1] = q0 ^ (p0 >> 31) ^ (p1 << 1);
		tmp = p0;
	}
	ptr[0] ^= (tmp << 1);
}

static HD
void irepr_s16_1_131072(uint32_t *poly)
{
	uint32_t *ptr;
	uint32_t tmp = 0;
	ptr = poly;
	for (int i = 0; i < 2048; i += 4) {
		uint32_t p3 = ptr[i + 2048 + 3];
		uint32_t p2 = ptr[i + 2048 + 2];
		uint32_t p1 = ptr[i + 2048 + 1];
		uint32_t p0 = ptr[i + 2048];
		uint32_t q3 = ptr[i + 3];
		uint32_t q2 = ptr[i + 2];
		uint32_t q1 = ptr[i + 1];
		uint32_t q0 = ptr[i];

		ptr[i + 3] = q3 ^ (p3 << 1) ^ (p2 >> 31);
		ptr[i + 2] = q2 ^ (p2 << 1) ^ (p1 >> 31);
		ptr[i + 1] = q1 ^ (p1 << 1) ^ (p0 >> 31);
		ptr[i] = q0 ^ (p0 << 1) ^ (tmp >> 31);
		tmp = p3;
	}
	ptr[2048] ^= (tmp >> 31);
}

void HD bc_1_131072(uint32_t *poly)
{
	repr_s16_1_131072(poly);

	bc_1_65536(poly);
	bc_1_65536(poly + 2048);
}

void HD ibc_1_131072(uint32_t *poly)
{
	ibc_1_65536(poly);
	ibc_1_65536(poly + 2048);

	irepr_s16_1_131072(poly);
}

__device__ void bc_1_256_warp(uint32_t *poly_base, unsigned n_256bit)
{
	const unsigned lane = threadIdx.x & 31u;

	for (unsigned blk = lane; blk < n_256bit; blk += 32) {
		uint32_t *poly = poly_base + blk * 8;
		uint32_t p0 = poly[0];
		uint32_t p1 = poly[1];
		uint32_t p2 = poly[2];
		uint32_t p3 = poly[3];
		uint32_t p4 = poly[4];
		uint32_t p5 = poly[5];
		uint32_t p6 = poly[6];
		uint32_t p7 = poly[7];

		p4 ^= p7 >> 24;
		p3 ^= (p7 << 8) ^ (p6 >> 24);
		p2 ^= (p6 << 8) ^ (p5 >> 24);
		p1 ^= (p5 << 8) ^ (p4 >> 24);
		p0 ^= (p4 << 8);
		p2 ^= p3 >> 28;
		p1 ^= (p3 << 4) ^ (p2 >> 28);
		p0 ^= (p2 << 4);
		p6 ^= p7 >> 28;
		p5 ^= (p7 << 4) ^ (p6 >> 28);
		p4 ^= (p6 << 4);
		p1 ^= p1 >> 30;
		p3 ^= p3 >> 30;
		p5 ^= p5 >> 30;
		p7 ^= p7 >> 30;
		p0 ^= p1 << 2;
		p2 ^= p3 << 2;
		p4 ^= p5 << 2;
		p6 ^= p7 << 2;
		p0 ^= ((p0 & 0x80000000) >> 15);
		p1 ^= ((p1 & 0x80000000) >> 15);
		p2 ^= ((p2 & 0x80000000) >> 15);
		p3 ^= ((p3 & 0x80000000) >> 15);
		p4 ^= ((p4 & 0x80000000) >> 15);
		p5 ^= ((p5 & 0x80000000) >> 15);
		p6 ^= ((p6 & 0x80000000) >> 15);
		p7 ^= ((p7 & 0x80000000) >> 15);
		p0 ^= ((p0 & 0x7fff0000) >> 15);
		p1 ^= ((p1 & 0x7fff0000) >> 15);
		p2 ^= ((p2 & 0x7fff0000) >> 15);
		p3 ^= ((p3 & 0x7fff0000) >> 15);
		p4 ^= ((p4 & 0x7fff0000) >> 15);
		p5 ^= ((p5 & 0x7fff0000) >> 15);
		p6 ^= ((p6 & 0x7fff0000) >> 15);
		p7 ^= ((p7 & 0x7fff0000) >> 15);
		p4 ^= p7;
		p3 ^= p6;
		p2 ^= p5;
		p1 ^= p4;
		p2 ^= p3 >> 16;
		p1 ^= (p3 << 16) ^ (p2 >> 16);
		p0 ^= (p2 << 16);
		p6 ^= p7 >> 16;
		p5 ^= (p7 << 16) ^ (p6 >> 16);
		p4 ^= (p6 << 16);
		p5 ^= p7;
		p4 ^= p6;
		p3 ^= p5;
		p2 ^= p4;
		p1 ^= p1 >> 16;
		p3 ^= p3 >> 16;
		p5 ^= p5 >> 16;
		p7 ^= p7 >> 16;
		p0 ^= p1 << 16;
		p2 ^= p3 << 16;
		p4 ^= p5 << 16;
		p6 ^= p7 << 16;
		p0 ^= (p0 & 0xc000c000) >> 6;
		p1 ^= (p1 & 0xc000c000) >> 6;
		p2 ^= (p2 & 0xc000c000) >> 6;
		p3 ^= (p3 & 0xc000c000) >> 6;
		p4 ^= (p4 & 0xc000c000) >> 6;
		p5 ^= (p5 & 0xc000c000) >> 6;
		p6 ^= (p6 & 0xc000c000) >> 6;
		p7 ^= (p7 & 0xc000c000) >> 6;
		p0 ^= (p0 & 0x3f003f00) >> 6;
		p1 ^= (p1 & 0x3f003f00) >> 6;
		p2 ^= (p2 & 0x3f003f00) >> 6;
		p3 ^= (p3 & 0x3f003f00) >> 6;
		p4 ^= (p4 & 0x3f003f00) >> 6;
		p5 ^= (p5 & 0x3f003f00) >> 6;
		p6 ^= (p6 & 0x3f003f00) >> 6;
		p7 ^= (p7 & 0x3f003f00) >> 6;
		p0 ^= ((p0 & 0x80808080) >> 3);
		p1 ^= ((p1 & 0x80808080) >> 3);
		p2 ^= ((p2 & 0x80808080) >> 3);
		p3 ^= ((p3 & 0x80808080) >> 3);
		p4 ^= ((p4 & 0x80808080) >> 3);
		p5 ^= ((p5 & 0x80808080) >> 3);
		p6 ^= ((p6 & 0x80808080) >> 3);
		p7 ^= ((p7 & 0x80808080) >> 3);
		p0 ^= ((p0 & 0x70707070) >> 3);
		p1 ^= ((p1 & 0x70707070) >> 3);
		p2 ^= ((p2 & 0x70707070) >> 3);
		p3 ^= ((p3 & 0x70707070) >> 3);
		p4 ^= ((p4 & 0x70707070) >> 3);
		p5 ^= ((p5 & 0x70707070) >> 3);
		p6 ^= ((p6 & 0x70707070) >> 3);
		p7 ^= ((p7 & 0x70707070) >> 3);
		p0 ^= ((p0 & 0xf000f000) >> 4);
		p1 ^= ((p1 & 0xf000f000) >> 4);
		p2 ^= ((p2 & 0xf000f000) >> 4);
		p3 ^= ((p3 & 0xf000f000) >> 4);
		p4 ^= ((p4 & 0xf000f000) >> 4);
		p5 ^= ((p5 & 0xf000f000) >> 4);
		p6 ^= ((p6 & 0xf000f000) >> 4);
		p7 ^= ((p7 & 0xf000f000) >> 4);
		p0 ^= ((p0 & 0x0f000f00) >> 4);
		p1 ^= ((p1 & 0x0f000f00) >> 4);
		p2 ^= ((p2 & 0x0f000f00) >> 4);
		p3 ^= ((p3 & 0x0f000f00) >> 4);
		p4 ^= ((p4 & 0x0f000f00) >> 4);
		p5 ^= ((p5 & 0x0f000f00) >> 4);
		p6 ^= ((p6 & 0x0f000f00) >> 4);
		p7 ^= ((p7 & 0x0f000f00) >> 4);
		p0 ^= ((p0 & 0x88888888) >> 1);
		p1 ^= ((p1 & 0x88888888) >> 1);
		p2 ^= ((p2 & 0x88888888) >> 1);
		p3 ^= ((p3 & 0x88888888) >> 1);
		p4 ^= ((p4 & 0x88888888) >> 1);
		p5 ^= ((p5 & 0x88888888) >> 1);
		p6 ^= ((p6 & 0x88888888) >> 1);
		p7 ^= ((p7 & 0x88888888) >> 1);
		p0 ^= ((p0 & 0x44444444) >> 1);
		p1 ^= ((p1 & 0x44444444) >> 1);
		p2 ^= ((p2 & 0x44444444) >> 1);
		p3 ^= ((p3 & 0x44444444) >> 1);
		p4 ^= ((p4 & 0x44444444) >> 1);
		p5 ^= ((p5 & 0x44444444) >> 1);
		p6 ^= ((p6 & 0x44444444) >> 1);
		p7 ^= ((p7 & 0x44444444) >> 1);

		poly[0] = p0;
		poly[1] = p1;
		poly[2] = p2;
		poly[3] = p3;
		poly[4] = p4;
		poly[5] = p5;
		poly[6] = p6;
		poly[7] = p7;
	}
	__syncwarp();
}

__device__ void ibc_1_256_warp(uint32_t *poly_base, unsigned n_256bit)
{
	const unsigned lane = threadIdx.x & 31u;

	for (unsigned blk = lane; blk < n_256bit; blk += 32) {
		uint32_t *poly = poly_base + blk * 8;
		uint32_t p0 = poly[0];
		uint32_t p1 = poly[1];
		uint32_t p2 = poly[2];
		uint32_t p3 = poly[3];
		uint32_t p4 = poly[4];
		uint32_t p5 = poly[5];
		uint32_t p6 = poly[6];
		uint32_t p7 = poly[7];

		p0 ^= ((p0 & 0xcccccccc) >> 1);
		p1 ^= ((p1 & 0xcccccccc) >> 1);
		p2 ^= ((p2 & 0xcccccccc) >> 1);
		p3 ^= ((p3 & 0xcccccccc) >> 1);
		p4 ^= ((p4 & 0xcccccccc) >> 1);
		p5 ^= ((p5 & 0xcccccccc) >> 1);
		p6 ^= ((p6 & 0xcccccccc) >> 1);
		p7 ^= ((p7 & 0xcccccccc) >> 1);

		p0 ^= ((p0 & 0xff00ff00) >> 4);
		p1 ^= ((p1 & 0xff00ff00) >> 4);
		p2 ^= ((p2 & 0xff00ff00) >> 4);
		p3 ^= ((p3 & 0xff00ff00) >> 4);
		p4 ^= ((p4 & 0xff00ff00) >> 4);
		p5 ^= ((p5 & 0xff00ff00) >> 4);
		p6 ^= ((p6 & 0xff00ff00) >> 4);
		p7 ^= ((p7 & 0xff00ff00) >> 4);

		p0 ^= ((p0 & 0xf0f0f0f0) >> 3);
		p1 ^= ((p1 & 0xf0f0f0f0) >> 3);
		p2 ^= ((p2 & 0xf0f0f0f0) >> 3);
		p3 ^= ((p3 & 0xf0f0f0f0) >> 3);
		p4 ^= ((p4 & 0xf0f0f0f0) >> 3);
		p5 ^= ((p5 & 0xf0f0f0f0) >> 3);
		p6 ^= ((p6 & 0xf0f0f0f0) >> 3);
		p7 ^= ((p7 & 0xf0f0f0f0) >> 3);

		p0 ^= ((p0 & 0xff00ff00) >> 6);
		p1 ^= ((p1 & 0xff00ff00) >> 6);
		p2 ^= ((p2 & 0xff00ff00) >> 6);
		p3 ^= ((p3 & 0xff00ff00) >> 6);
		p4 ^= ((p4 & 0xff00ff00) >> 6);
		p5 ^= ((p5 & 0xff00ff00) >> 6);
		p6 ^= ((p6 & 0xff00ff00) >> 6);
		p7 ^= ((p7 & 0xff00ff00) >> 6);

		p0 ^= p1 << 16;
		p2 ^= p3 << 16;
		p4 ^= p5 << 16;
		p6 ^= p7 << 16;

		p1 ^= p1 >> 16;
		p3 ^= p3 >> 16;
		p5 ^= p5 >> 16;
		p7 ^= p7 >> 16;

		p3 ^= p5;
		p2 ^= p4;

		p5 ^= p7;
		p4 ^= p6;

		p0 ^= (p2 << 16);
		p1 ^= (p3 << 16) ^ (p2 >> 16);
		p2 ^= p3 >> 16;

		p4 ^= (p6 << 16);
		p5 ^= (p7 << 16) ^ (p6 >> 16);
		p6 ^= p7 >> 16;

		p1 ^= p4;
		p2 ^= p5;
		p3 ^= p6;
		p4 ^= p7;

		p0 ^= ((p0 & 0xffff0000) >> 15);
		p1 ^= ((p1 & 0xffff0000) >> 15);
		p2 ^= ((p2 & 0xffff0000) >> 15);
		p3 ^= ((p3 & 0xffff0000) >> 15);
		p4 ^= ((p4 & 0xffff0000) >> 15);
		p5 ^= ((p5 & 0xffff0000) >> 15);
		p6 ^= ((p6 & 0xffff0000) >> 15);
		p7 ^= ((p7 & 0xffff0000) >> 15);

		p0 ^= p1 << 2;
		p2 ^= p3 << 2;
		p4 ^= p5 << 2;
		p6 ^= p7 << 2;

		p1 ^= p1 >> 30;
		p3 ^= p3 >> 30;
		p5 ^= p5 >> 30;
		p7 ^= p7 >> 30;

		p0 ^= (p2 << 4);
		p1 ^= (p3 << 4) ^ (p2 >> 28);
		p2 ^= p3 >> 28;

		p4 ^= (p6 << 4);
		p5 ^= (p7 << 4) ^ (p6 >> 28);
		p6 ^= p7 >> 28;

		p0 ^= (p4 << 8);
		p1 ^= (p5 << 8) ^ (p4 >> 24);
		p2 ^= (p6 << 8) ^ (p5 >> 24);
		p3 ^= (p7 << 8) ^ (p6 >> 24);
		p4 ^= p7 >> 24;

		poly[0] = p0;
		poly[1] = p1;
		poly[2] = p2;
		poly[3] = p3;
		poly[4] = p4;
		poly[5] = p5;
		poly[6] = p6;
		poly[7] = p7;
	}
	__syncwarp();
}

/* lane-parallel repr_s8_1_16384. */
__device__ void repr_s8_1_16384_warp(uint32_t *poly)
{
	const unsigned lane = threadIdx.x & 31u;

	for (int idx = (int)lane; idx < 63; idx += 32) {
		int i = (idx + 1) * 4;
		uint32_t p0 = poly[i + (8192 / 32)];
		uint32_t p1 = poly[i + (8192 / 32) + 1];
		uint32_t p2 = poly[i + (8192 / 32) + 2];
		uint32_t p3 = poly[i + (8192 / 32) + 3];
		uint32_t q0 = poly[i + 1];
		uint32_t q1 = poly[i + 1 + 1];
		uint32_t q2 = poly[i + 1 + 2];
		uint32_t q3 = poly[i + 1 + 3];
		poly[i + 1] = q0 ^ p0;
		poly[i + 1 + 1] = q1 ^ p1;
		poly[i + 1 + 2] = q2 ^ p2;
		poly[i + 1 + 3] = q3 ^ p3;
	}
	__syncwarp();
	if (lane == 0) {
		int i = 0;
		uint32_t p0 = poly[i + (8192 / 32)];
		uint32_t p1 = poly[i + (8192 / 32) + 1];
		uint32_t p2 = poly[i + (8192 / 32) + 2];
		uint32_t p3 = poly[i + (8192 / 32) + 3];
		uint32_t q0 = poly[i + 1];
		uint32_t q1 = poly[i + 1 + 1];
		uint32_t q2 = poly[i + 1 + 2];
		uint32_t q3 = poly[i + 1 + 3];
		poly[i + 1] = q0 ^ p0;
		poly[i + 1 + 1] = q1 ^ p1;
		poly[i + 1 + 2] = q2 ^ p2;
		poly[i + 1 + 3] = q3 ^ p3;
	}
	__syncwarp();

	if (lane < 2) {
		uint32_t *ptr_l = poly + lane * (8192 / 32);
		uint32_t leftover = 0;
		for (int i = (4096 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr_l[i + (4096 / 32) + 3];
			uint32_t p2 = ptr_l[i + (4096 / 32) + 2];
			uint32_t p1 = ptr_l[i + (4096 / 32) + 1];
			uint32_t p0 = ptr_l[i + (4096 / 32)];
			uint32_t q3 = ptr_l[i + 1 + 3];
			uint32_t q2 = ptr_l[i + 1 + 2];
			uint32_t q1 = ptr_l[i + 1 + 1];
			uint32_t q0 = ptr_l[i + 1];
			ptr_l[i + 1 + 3] = q3 ^ (p3 >> 16) ^ (leftover << 16);
			ptr_l[i + 1 + 2] = q2 ^ (p2 >> 16) ^ (p3 << 16);
			ptr_l[i + 1 + 1] = q1 ^ (p1 >> 16) ^ (p2 << 16);
			ptr_l[i + 1] = q0 ^ (p0 >> 16) ^ (p1 << 16);
			leftover = p0;
		}
		ptr_l[0] ^= (leftover << 16);
	}
	__syncwarp();

	if (lane < 4) {
		uint32_t *ptr_l = poly + lane * (4096 / 32);
		uint32_t leftover = 0;
		for (int i = (2048 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr_l[i + (2048 / 32) + 3];
			uint32_t p2 = ptr_l[i + (2048 / 32) + 2];
			uint32_t p1 = ptr_l[i + (2048 / 32) + 1];
			uint32_t p0 = ptr_l[i + (2048 / 32)];
			uint32_t q3 = ptr_l[i + 1 + 3];
			uint32_t q2 = ptr_l[i + 1 + 2];
			uint32_t q1 = ptr_l[i + 1 + 1];
			uint32_t q0 = ptr_l[i + 1];
			ptr_l[i + 1 + 3] = q3 ^ (p3 >> 24) ^ (leftover << 8);
			ptr_l[i + 1 + 2] = q2 ^ (p2 >> 24) ^ (p3 << 8);
			ptr_l[i + 1 + 1] = q1 ^ (p1 >> 24) ^ (p2 << 8);
			ptr_l[i + 1] = q0 ^ (p0 >> 24) ^ (p1 << 8);
			leftover = p0;
		}
		ptr_l[0] ^= (leftover << 8);
	}
	__syncwarp();

	if (lane < 8) {
		uint32_t *ptr_l = poly + lane * (2048 / 32);
		uint32_t leftover = 0;
		for (int i = (1024 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr_l[i + (1024 / 32) + 3];
			uint32_t p2 = ptr_l[i + (1024 / 32) + 2];
			uint32_t p1 = ptr_l[i + (1024 / 32) + 1];
			uint32_t p0 = ptr_l[i + (1024 / 32)];
			uint32_t q3 = ptr_l[i + 1 + 3];
			uint32_t q2 = ptr_l[i + 1 + 2];
			uint32_t q1 = ptr_l[i + 1 + 1];
			uint32_t q0 = ptr_l[i + 1];
			ptr_l[i + 1 + 3] = q3 ^ (p3 >> 28) ^ (leftover << 4);
			ptr_l[i + 1 + 2] = q2 ^ (p2 >> 28) ^ (p3 << 4);
			ptr_l[i + 1 + 1] = q1 ^ (p1 >> 28) ^ (p2 << 4);
			ptr_l[i + 1] = q0 ^ (p0 >> 28) ^ (p1 << 4);
			leftover = p0;
		}
		ptr_l[0] ^= (leftover << 4);
	}
	__syncwarp();

	if (lane < 16) {
		uint32_t *ptr_l = poly + lane * (1024 / 32);
		uint32_t leftover = 0;
		for (int i = (512 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr_l[i + (512 / 32) + 3];
			uint32_t p2 = ptr_l[i + (512 / 32) + 2];
			uint32_t p1 = ptr_l[i + (512 / 32) + 1];
			uint32_t p0 = ptr_l[i + (512 / 32)];
			uint32_t q3 = ptr_l[i + 1 + 3];
			uint32_t q2 = ptr_l[i + 1 + 2];
			uint32_t q1 = ptr_l[i + 1 + 1];
			uint32_t q0 = ptr_l[i + 1];
			ptr_l[i + 1 + 3] = q3 ^ (p3 >> 30) ^ (leftover << 2);
			ptr_l[i + 1 + 2] = q2 ^ (p2 >> 30) ^ (p3 << 2);
			ptr_l[i + 1 + 1] = q1 ^ (p1 >> 30) ^ (p2 << 2);
			ptr_l[i + 1] = q0 ^ (p0 >> 30) ^ (p1 << 2);
			leftover = p0;
		}
		ptr_l[0] ^= (leftover << 2);
	}
	__syncwarp();

	{
		uint32_t *ptr_l = poly + lane * (512 / 32);
		uint32_t leftover = 0;
		for (int i = (256 / 32) - 4; i >= 0; i -= 4) {
			uint32_t p3 = ptr_l[i + (256 / 32) + 3];
			uint32_t p2 = ptr_l[i + (256 / 32) + 2];
			uint32_t p1 = ptr_l[i + (256 / 32) + 1];
			uint32_t p0 = ptr_l[i + (256 / 32)];
			uint32_t q3 = ptr_l[i + 1 + 3];
			uint32_t q2 = ptr_l[i + 1 + 2];
			uint32_t q1 = ptr_l[i + 1 + 1];
			uint32_t q0 = ptr_l[i + 1];
			ptr_l[i + 1 + 3] = q3 ^ (p3 >> 31) ^ (leftover << 1);
			ptr_l[i + 1 + 2] = q2 ^ (p2 >> 31) ^ (p3 << 1);
			ptr_l[i + 1 + 1] = q1 ^ (p1 >> 31) ^ (p2 << 1);
			ptr_l[i + 1] = q0 ^ (p0 >> 31) ^ (p1 << 1);
			leftover = p0;
		}
		ptr_l[0] ^= (leftover << 1);
	}
	__syncwarp();
}

/* lane-parallel irepr_s8_1_32768. */
__device__ void irepr_s8_1_32768_warp(uint32_t *poly)
{
	const unsigned lane = threadIdx.x & 31u;
	const unsigned w = 32768;

	for (int j = (int)lane; j < (int)(w / 512); j += 32) {
		uint32_t *ptr_l = poly + j * (512 / 32);
		uint32_t leftover = 0;
		for (int i = 0; i < (256 / 32); i += 4) {
			uint32_t p3 = ptr_l[i + (256 / 32) + 3];
			uint32_t p2 = ptr_l[i + (256 / 32) + 2];
			uint32_t p1 = ptr_l[i + (256 / 32) + 1];
			uint32_t p0 = ptr_l[i + (256 / 32)];
			uint32_t q3 = ptr_l[i + 3];
			uint32_t q2 = ptr_l[i + 2];
			uint32_t q1 = ptr_l[i + 1];
			uint32_t q0 = ptr_l[i];
			ptr_l[i + 3] = q3 ^ (p2 >> 31) ^ (p3 << 1);
			ptr_l[i + 2] = q2 ^ (p1 >> 31) ^ (p2 << 1);
			ptr_l[i + 1] = q1 ^ (p0 >> 31) ^ (p1 << 1);
			ptr_l[i] = q0 ^ (leftover >> 31) ^ (p0 << 1);
			leftover = p3;
		}
		ptr_l[(256 / 32)] ^= (leftover >> 31);
	}
	__syncwarp();

	{
		int j = (int)lane;
		if (j < (int)(w / 1024)) {
			uint32_t *ptr_l = poly + j * (1024 / 32);
			uint32_t leftover = 0;
			for (int i = 0; i < (512 / 32); i += 4) {
				uint32_t p3 = ptr_l[i + (512 / 32) + 3];
				uint32_t p2 = ptr_l[i + (512 / 32) + 2];
				uint32_t p1 = ptr_l[i + (512 / 32) + 1];
				uint32_t p0 = ptr_l[i + (512 / 32)];
				uint32_t q3 = ptr_l[i + 3];
				uint32_t q2 = ptr_l[i + 2];
				uint32_t q1 = ptr_l[i + 1];
				uint32_t q0 = ptr_l[i];
				ptr_l[i + 3] = q3 ^ (p2 >> 30) ^ (p3 << 2);
				ptr_l[i + 2] = q2 ^ (p1 >> 30) ^ (p2 << 2);
				ptr_l[i + 1] = q1 ^ (p0 >> 30) ^ (p1 << 2);
				ptr_l[i] = q0 ^ (leftover >> 30) ^ (p0 << 2);
				leftover = p3;
			}
			ptr_l[(512 / 32)] ^= (leftover >> 30);
		}
	}
	__syncwarp();

	if (lane < (w / 2048)) {
		uint32_t *ptr_l = poly + lane * (2048 / 32);
		uint32_t leftover = 0;
		for (int i = 0; i < (1024 / 32); i += 4) {
			uint32_t p3 = ptr_l[i + (1024 / 32) + 3];
			uint32_t p2 = ptr_l[i + (1024 / 32) + 2];
			uint32_t p1 = ptr_l[i + (1024 / 32) + 1];
			uint32_t p0 = ptr_l[i + (1024 / 32)];
			uint32_t q3 = ptr_l[i + 3];
			uint32_t q2 = ptr_l[i + 2];
			uint32_t q1 = ptr_l[i + 1];
			uint32_t q0 = ptr_l[i];
			ptr_l[i + 3] = q3 ^ (p2 >> 28) ^ (p3 << 4);
			ptr_l[i + 2] = q2 ^ (p1 >> 28) ^ (p2 << 4);
			ptr_l[i + 1] = q1 ^ (p0 >> 28) ^ (p1 << 4);
			ptr_l[i] = q0 ^ (leftover >> 28) ^ (p0 << 4);
			leftover = p3;
		}
		ptr_l[(1024 / 32)] ^= (leftover >> 28);
	}
	__syncwarp();

	if (lane < (w / 4096)) {
		uint32_t *ptr_l = poly + lane * (4096 / 32);
		uint32_t leftover = 0;
		for (int i = 0; i < (2048 / 32); i += 4) {
			uint32_t p3 = ptr_l[i + (2048 / 32) + 3];
			uint32_t p2 = ptr_l[i + (2048 / 32) + 2];
			uint32_t p1 = ptr_l[i + (2048 / 32) + 1];
			uint32_t p0 = ptr_l[i + (2048 / 32)];
			uint32_t q3 = ptr_l[i + 3];
			uint32_t q2 = ptr_l[i + 2];
			uint32_t q1 = ptr_l[i + 1];
			uint32_t q0 = ptr_l[i];
			ptr_l[i + 3] = q3 ^ (p2 >> 24) ^ (p3 << 8);
			ptr_l[i + 2] = q2 ^ (p1 >> 24) ^ (p2 << 8);
			ptr_l[i + 1] = q1 ^ (p0 >> 24) ^ (p1 << 8);
			ptr_l[i] = q0 ^ (leftover >> 24) ^ (p0 << 8);
			leftover = p3;
		}
		ptr_l[(2048 / 32)] ^= (leftover >> 24);
	}
	__syncwarp();

	if (lane < (w / 8192)) {
		uint32_t *ptr_l = poly + lane * (8192 / 32);
		uint32_t leftover = 0;
		for (int i = 0; i < (4096 / 32); i += 4) {
			uint32_t p3 = ptr_l[i + (4096 / 32) + 3];
			uint32_t p2 = ptr_l[i + (4096 / 32) + 2];
			uint32_t p1 = ptr_l[i + (4096 / 32) + 1];
			uint32_t p0 = ptr_l[i + (4096 / 32)];
			uint32_t q3 = ptr_l[i + 3];
			uint32_t q2 = ptr_l[i + 2];
			uint32_t q1 = ptr_l[i + 1];
			uint32_t q0 = ptr_l[i];
			ptr_l[i + 3] = q3 ^ (p2 >> 16) ^ (p3 << 16);
			ptr_l[i + 2] = q2 ^ (p1 >> 16) ^ (p2 << 16);
			ptr_l[i + 1] = q1 ^ (p0 >> 16) ^ (p1 << 16);
			ptr_l[i] = q0 ^ (leftover >> 16) ^ (p0 << 16);
			leftover = p3;
		}
		ptr_l[(4096 / 32)] ^= (leftover >> 16);
	}
	__syncwarp();

	{
		const int total = 2 * 64;
		for (int idx = (int)lane; idx < total; idx += 32) {
			int j = idx / 64;
			int i = (idx % 64) * 4;
			uint32_t *ptr_l = poly + j * (16384 / 32);
			uint32_t p0 = ptr_l[i + (8192 / 32)];
			uint32_t p1 = ptr_l[i + (8192 / 32) + 1];
			uint32_t p2 = ptr_l[i + (8192 / 32) + 2];
			uint32_t p3 = ptr_l[i + (8192 / 32) + 3];
			uint32_t q0 = ptr_l[i + (32 / 32)];
			uint32_t q1 = ptr_l[i + (32 / 32) + 1];
			uint32_t q2 = ptr_l[i + (32 / 32) + 2];
			uint32_t q3 = ptr_l[i + (32 / 32) + 3];
			ptr_l[i + (32 / 32)] = q0 ^ p0;
			ptr_l[i + (32 / 32) + 1] = q1 ^ p1;
			ptr_l[i + (32 / 32) + 2] = q2 ^ p2;
			ptr_l[i + (32 / 32) + 3] = q3 ^ p3;
		}
	}
	__syncwarp();

	{
		for (int idx = (int)lane; idx < 128; idx += 32) {
			int i = idx * 4;
			uint32_t p0 = poly[i + (16384 / 32)];
			uint32_t p1 = poly[i + (16384 / 32) + 1];
			uint32_t p2 = poly[i + (16384 / 32) + 2];
			uint32_t p3 = poly[i + (16384 / 32) + 3];
			uint32_t q0 = poly[i + (64 / 32)];
			uint32_t q1 = poly[i + (64 / 32) + 1];
			uint32_t q2 = poly[i + (64 / 32) + 2];
			uint32_t q3 = poly[i + (64 / 32) + 3];
			poly[i + (64 / 32)] = q0 ^ p0;
			poly[i + (64 / 32) + 1] = q1 ^ p1;
			poly[i + (64 / 32) + 2] = q2 ^ p2;
			poly[i + (64 / 32) + 3] = q3 ^ p3;
		}
	}
	__syncwarp();
}

__device__ void bc_1_16384_warp(uint32_t *poly)
{
	repr_s8_1_16384_warp(poly);
	cvt_to_fft_256_16384_warp(poly);
	bc_1_256_warp(poly, 16384 / 256);
}

__device__ void ibc_1_32768_warp(uint32_t *poly)
{
	ibc_1_256_warp(poly, 32768 / 256);
	icvt_to_poly_256_32768_warp(poly);
	irepr_s8_1_32768_warp(poly);
}

template <int DH32, int DL32, int J_COUNT>
static __device__ __forceinline__ void cvt_layer_warp(uint32_t *poly)
{
	const unsigned lane = threadIdx.x & 31u;

	constexpr int phase1_per_j = (DH32 - DL32) / 4;
	constexpr int phase1_total = phase1_per_j * J_COUNT;
	constexpr int stride       = DH32 * 2;

	for (int t = (int)lane; t < phase1_total; t += 32) {
		int j   = t / phase1_per_j;
		int k   = t - j * phase1_per_j;
		int i   = DL32 + k * 4;
		uint32_t *p = poly + j * stride;
		uint32_t p0 = p[i + DH32 + 0];
		uint32_t p1 = p[i + DH32 + 1];
		uint32_t p2 = p[i + DH32 + 2];
		uint32_t p3 = p[i + DH32 + 3];
		uint32_t q0 = p[i + DL32 + 0];
		uint32_t q1 = p[i + DL32 + 1];
		uint32_t q2 = p[i + DL32 + 2];
		uint32_t q3 = p[i + DL32 + 3];
		p[i + DL32 + 0] = q0 ^ p0;
		p[i + DL32 + 1] = q1 ^ p1;
		p[i + DL32 + 2] = q2 ^ p2;
		p[i + DL32 + 3] = q3 ^ p3;
	}
	__syncwarp();

	constexpr int phase2_per_j = DL32 / 4;
	constexpr int phase2_total = phase2_per_j * J_COUNT;

	for (int t = (int)lane; t < phase2_total; t += 32) {
		int j   = t / phase2_per_j;
		int k   = t - j * phase2_per_j;
		int i   = k * 4;
		uint32_t *p = poly + j * stride;
		uint32_t p0 = p[i + DH32 + 0];
		uint32_t p1 = p[i + DH32 + 1];
		uint32_t p2 = p[i + DH32 + 2];
		uint32_t p3 = p[i + DH32 + 3];
		uint32_t q0 = p[i + DL32 + 0];
		uint32_t q1 = p[i + DL32 + 1];
		uint32_t q2 = p[i + DL32 + 2];
		uint32_t q3 = p[i + DL32 + 3];
		p[i + DL32 + 0] = q0 ^ p0;
		p[i + DL32 + 1] = q1 ^ p1;
		p[i + DL32 + 2] = q2 ^ p2;
		p[i + DL32 + 3] = q3 ^ p3;
	}
	__syncwarp();
}

template <int DH32, int DL32, int J_COUNT>
static __device__ __forceinline__ void icvt_layer_warp(uint32_t *poly)
{
	const unsigned lane = threadIdx.x & 31u;
	constexpr int per_j  = DH32 / 4;
	constexpr int total  = per_j * J_COUNT;
	constexpr int stride = DH32 * 2;

	for (int t = (int)lane; t < total; t += 32) {
		int j   = t / per_j;
		int k   = t - j * per_j;
		int i   = k * 4;
		uint32_t *p = poly + j * stride;
		uint32_t p0 = p[i + DH32 + 0];
		uint32_t p1 = p[i + DH32 + 1];
		uint32_t p2 = p[i + DH32 + 2];
		uint32_t p3 = p[i + DH32 + 3];
		uint32_t q0 = p[i + DL32 + 0];
		uint32_t q1 = p[i + DL32 + 1];
		uint32_t q2 = p[i + DL32 + 2];
		uint32_t q3 = p[i + DL32 + 3];
		p[i + DL32 + 0] = q0 ^ p0;
		p[i + DL32 + 1] = q1 ^ p1;
		p[i + DL32 + 2] = q2 ^ p2;
		p[i + DL32 + 3] = q3 ^ p3;
	}
	__syncwarp();
}

__device__ void cvt_to_fft_256_16384_warp(uint32_t *poly)
{
	cvt_layer_warp<256, 16,  1>(poly);
	cvt_layer_warp<128,  8,  2>(poly);
	cvt_layer_warp<256, 128, 1>(poly);
	cvt_layer_warp< 64, 16,  4>(poly);
	cvt_layer_warp< 32,  8,  8>(poly);
	cvt_layer_warp< 64, 32,  4>(poly);
	cvt_layer_warp< 16,  8, 16>(poly);
}

__device__ void icvt_to_poly_256_32768_warp(uint32_t *poly)
{
	icvt_layer_warp< 16,   8, 32>(poly);
	icvt_layer_warp< 64,  32,  8>(poly);
	icvt_layer_warp< 32,   8, 16>(poly);
	icvt_layer_warp< 64,  16,  8>(poly);
	icvt_layer_warp<256, 128,  2>(poly);
	icvt_layer_warp<512, 128,  1>(poly);
	icvt_layer_warp<128,   8,  4>(poly);
	icvt_layer_warp<256,  16,  2>(poly);
	icvt_layer_warp<512,  32,  1>(poly);
}
