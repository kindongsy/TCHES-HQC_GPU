#include "btfy_ffft.cuh"

#include "btfy_consts_gft.cuh"

#include "gfv_tower.cuh"

#include "gft_mul_vi.cuh"

HD_STATIC_VAR void (* gft_mul_vi [12]) (uint32_t * x, const uint32_t * y);

#define SWAPMOVE(A, B, mask, n, tmp) \
do { \
    (tmp) = (((uint32_t)(B) ^ ((uint32_t)(A) >> (n))) & (uint32_t)(mask)); \
    (B) ^= (tmp); \
    (A) ^= ((tmp) << (n)); \
} while (0)

static HD void btfy_layer( uint32_t* data, int datalen , int si )
{
  int blk_size = 1<<(si+1);
  int len = 1<<si;
  int count = 0;
  uint32_t temp[32];
  uint32_t temp2[32];

  int k=0;
  {
    uint32_t *data_k = data+k;
    for(int i=0;i<len;i+=32) {
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) {
        data_k[i+j] ^= temp2[j];
        data_k[len+i+j] ^= data_k[i+j];
      }
    }
    k += blk_size;
    count++;
  }
  if(k<datalen) {
    uint32_t *data_k = data+k;
    for(int i=0;i<len;i+=32) {
      gf232v_mul_0x2(temp,&data_k[len+i]);
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) {
        data_k[i+j] ^= temp[j]^temp2[j];
        data_k[len+i+j] ^= data_k[i+j];
      }
    }
    k += blk_size;
    count++;
  }
  if(k<datalen) {
    uint32_t *data_k = data+k;
    for(int i=0;i<len;i+=32) {
      gf232v_mul_0x5(temp,&data_k[len+i]);
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) {
        data_k[i+j] ^= temp[j]^temp2[j];
        data_k[len+i+j] ^= data_k[i+j];
      }
    }
    k += blk_size;
    count++;
  }
  for(;k<datalen;k+=blk_size) {
    uint32_t si_a = s0_gft[count++];
    uint32_t *data_k = data+k;
    if( 16 > si_a )
    for(int i=0;i<len;i+=32) {
      gf232v_mulscalar_gf16(temp,&data_k[len+i],si_a);
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) {
        data_k[i+j] ^= temp[j]^temp2[j];
        data_k[len+i+j] ^= data_k[i+j];
      }
    }
    else
    for(int i=0;i<len;i+=32) {
      gf232v_mulscalar_gf256(temp,&data_k[len+i],si_a);
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) {
        data_k[i+j] ^= temp[j]^temp2[j];
        data_k[len+i+j] ^= data_k[i+j];
      }
    }
  }

}

#include <stdio.h>

static HD void btfy_layer_s4( uint32_t*data, int datalen )
{
  uint32_t tmp[32];
  uint32_t tmp2[32];
  uint32_t temp;

  const uint32_t *ptr;
  int pi;

  int i = 0;
  ptr = s4_gf16_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) {
      SWAPMOVE(data[i + j], data[i + 32 + j], 0x0000ffff, 16, temp);
    }
    gf232v_mul_gf16( tmp , data+i+32 , ptr+(pi<<2) );
    (*gft_mul_vi[4])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    if( (++pi) >= S4_GF16_NUMX32 ) break;
  }

  ptr = s4_gf256_vec;
  pi = 0;
  while(i<datalen) {
	  
    for(int j=0;j<32;j++) {
  	  SWAPMOVE(data[i + j], data[i + 32 + j], 0x0000ffff, 16, temp);
  }
    gf232v_mul_gf256( tmp , data+i+32 , ptr+(pi<<3) );
    (*gft_mul_vi[4])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    ++pi;
  }
}

static HD void btfy_layer_s3( uint32_t*data, int datalen )
{
	uint32_t tmp[32];
	uint32_t tmp2[32];
  uint32_t temp;

	const uint32_t *ptr;
	int pi;

	int i = 0;
	ptr = s3_gf256_vec;
	pi = 0;
	while (i < datalen) {
		for (int j = 0; j < 32; j++) {
			SWAPMOVE(data[i + j], data[i + 32 + j], 0x00ff00ff, 8, temp);
		}
		gf232v_mul_gf256(tmp, data + i + 32, ptr + (pi << 3));
		(*gft_mul_vi[3])(tmp2, data + i + 32);
		for (int j = 0; j < 32; j++) {
			data[i + j] ^= tmp[j] ^ tmp2[j];
			data[i + 32 + j] ^= data[i + j];
		}
		i += 64;
		if ((++pi) >= S3_GF256_NUMX32) break;
	}

	ptr = s3_gf216_vec;
	pi = 0;
	while (i < datalen) {

		for (int j = 0; j < 32; j++) {
			SWAPMOVE(data[i + j], data[i + 32 + j], 0x00ff00ff, 8, temp);
		}
		gf232v_mul_gf216(tmp, data + i + 32, ptr + (pi << 4));
		(*gft_mul_vi[3])(tmp2, data + i + 32);
		for (int j = 0; j < 32; j++) {
			data[i + j] ^= tmp[j] ^ tmp2[j];
			data[i + 32 + j] ^= data[i + j];
		}
		i += 64;
		++pi;
	}
}

static HD void btfy_layer_s2( uint32_t*data, int datalen )
{
  uint32_t tmp[32];
  uint32_t tmp2[32];

  uint32_t temp;

  const uint32_t *ptr;
  int pi;

  int i = 0;
  ptr = s2_gf256_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x0f0f0f0f, 4, temp);
    }
    gf232v_mul_gf256( tmp , data+i+32 , ptr+(pi<<3) );
    (*gft_mul_vi[2])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    if( (++pi) >= S2_GF256_NUMX32 ) break;
  }

  ptr = s2_gf216_vec;
  pi = 0;
  while(i<datalen) {
	  
    for(int j=0;j<32;j++) {
      SWAPMOVE(data[i + j], data[i + 32 + j], 0x0f0f0f0f, 4, temp);
    }
    gf232v_mul_gf216( tmp , data+i+32 , ptr+(pi<<4) );
    (*gft_mul_vi[2])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    ++pi;
  }
}

static HD void btfy_layer_s1( uint32_t*data, int datalen )
{
  uint32_t tmp[32];
  uint32_t tmp2[32];
  uint32_t temp;

  const uint32_t *ptr;
  int pi;

  int i = 0;
  ptr = s1_gf256_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) {
      SWAPMOVE(data[i + j], data[i + 32 + j], 0x33333333, 2, temp);
    }
    gf232v_mul_gf256( tmp , data+i+32 , ptr+(pi<<3) );
    (*gft_mul_vi[1])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    if( (++pi) >= S1_GF256_NUMX32 ) break;
  }

  ptr = s1_gf216_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) {
      SWAPMOVE(data[i + j], data[i + 32 + j], 0x33333333, 2, temp);
	  }
    gf232v_mul_gf216( tmp , data+i+32 , ptr+(pi<<4) );
    (*gft_mul_vi[1])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    ++pi;
  }
}

static HD void btfy_layer_s0( uint32_t*data, int datalen )
{
  uint32_t tmp[32];
  uint32_t tmp2[32];
  uint32_t temp;

  const uint32_t *ptr;
  int pi;

  int i = 0;
  ptr = s0_gf256_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) {
	    SWAPMOVE(data[i + j], data[i + 32 + j], 0x55555555, 1, temp);
    }
    gf232v_mul_gf256( tmp , data+i+32 , ptr+(pi<<3) );
    (*gft_mul_vi[0])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    if( (++pi) >= S0_GF256_NUMX32 ) break;
  }

  ptr = s0_gf216_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x55555555, 1, temp);
    }
    gf232v_mul_gf216( tmp , data+i+32 , ptr+(pi<<4) );
    (*gft_mul_vi[0])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    ++pi;
  }
}

void btfy_32768( uint32_t * poly )
{
  int datalen = 1024;

  gft_mul_vi[0] = gft_mul_v26;
  gft_mul_vi[1] = gft_mul_v25;
  gft_mul_vi[2] = gft_mul_v24;
  gft_mul_vi[3] = gft_mul_v23;
  gft_mul_vi[4] = gft_mul_v22;
  gft_mul_vi[5] = gft_mul_v21;
  gft_mul_vi[6] = gft_mul_v20;
  gft_mul_vi[7] = gft_mul_v19;
  gft_mul_vi[8] = gft_mul_v18;
  gft_mul_vi[9] = gft_mul_v17;

  btfy_layer( poly , datalen , 9 );
  btfy_layer( poly , datalen , 8 );
  btfy_layer( poly , datalen , 7 );
  btfy_layer( poly , datalen , 6 );
  btfy_layer( poly , datalen , 5 );

  btfy_layer_s4( poly , datalen );
  btfy_layer_s3( poly , datalen );
  btfy_layer_s2( poly , datalen );
  btfy_layer_s1( poly , datalen );
  btfy_layer_s0( poly , datalen );
}

void btfy_65536( uint32_t * poly )
{
  int datalen = 2048;

  gft_mul_vi[0] = gft_mul_v27;
  gft_mul_vi[1] = gft_mul_v26;
  gft_mul_vi[2] = gft_mul_v25;
  gft_mul_vi[3] = gft_mul_v24;
  gft_mul_vi[4] = gft_mul_v23;
  gft_mul_vi[5] = gft_mul_v22;
  gft_mul_vi[6] = gft_mul_v21;
  gft_mul_vi[7] = gft_mul_v20;
  gft_mul_vi[8] = gft_mul_v19;
  gft_mul_vi[9] = gft_mul_v18;
  gft_mul_vi[10] = gft_mul_v17;

  btfy_layer( poly , datalen , 10 );
  btfy_layer( poly , datalen , 9 );
  btfy_layer( poly , datalen , 8 );
  btfy_layer( poly , datalen , 7 );
  btfy_layer( poly , datalen , 6 );
  btfy_layer( poly , datalen , 5 );

  btfy_layer_s4( poly , datalen );
  btfy_layer_s3( poly , datalen );
  btfy_layer_s2( poly , datalen );
  btfy_layer_s1( poly , datalen );
  btfy_layer_s0( poly , datalen );
}

void btfy_131072(uint32_t * poly)
{
	int datalen = 4096;

	gft_mul_vi[0] = gft_mul_v28;
	gft_mul_vi[1] = gft_mul_v27;
	gft_mul_vi[2] = gft_mul_v26;
	gft_mul_vi[3] = gft_mul_v25;
	gft_mul_vi[4] = gft_mul_v24;
	gft_mul_vi[5] = gft_mul_v23;
	gft_mul_vi[6] = gft_mul_v22;
	gft_mul_vi[7] = gft_mul_v21;
	gft_mul_vi[8] = gft_mul_v20;
	gft_mul_vi[9] = gft_mul_v19;
	gft_mul_vi[10] = gft_mul_v18;
	gft_mul_vi[11] = gft_mul_v17;

	btfy_layer(poly, datalen, 11);
	btfy_layer(poly, datalen, 10);
	btfy_layer(poly, datalen, 9);
	btfy_layer(poly, datalen, 8);
	btfy_layer(poly, datalen, 7);
	btfy_layer(poly, datalen, 6);
	btfy_layer(poly, datalen, 5);

	btfy_layer_s4(poly, datalen);
	btfy_layer_s3(poly, datalen);
	btfy_layer_s2(poly, datalen);
	btfy_layer_s1(poly, datalen);
	btfy_layer_s0(poly, datalen);
}

static HD void ibtfy_layer( uint32_t* data, int datalen , int si )
{
  int blk_size = 1<<(si+1);
  int len = 1<<si;
  int count = 0;
  uint32_t temp[32];
  uint32_t temp2[32];

  int k=0;
  {
    uint32_t *data_k = data+k;
    for(int i=0;i<len;i+=32) {
      for(int j=0;j<32;j++) { data_k[len+i+j] ^= data_k[i+j]; }
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) { data_k[i+j] ^= temp2[j]; }
    }
    k += blk_size;
    count++;
  }
  if(k<datalen) {
    uint32_t *data_k = data+k;
    for(int i=0;i<len;i+=32) {
      for(int j=0;j<32;j++) { data_k[len+i+j] ^= data_k[i+j]; }
      gf232v_mul_0x2(temp,&data_k[len+i]);
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) { data_k[i+j] ^= temp[j]^temp2[j]; }
    }
    k += blk_size;
    count++;
  }
  if(k<datalen) {
    uint32_t *data_k = data+k;
    for(int i=0;i<len;i+=32) {
      for(int j=0;j<32;j++) { data_k[len+i+j] ^= data_k[i+j]; }
      gf232v_mul_0x5(temp,&data_k[len+i]);
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) { data_k[i+j] ^= temp[j]^temp2[j]; }
    }
    k += blk_size;
    count++;
  }

  for(;k<datalen;k+=blk_size) {
    uint32_t si_a = s0_gft[count++];

    uint32_t *data_k = data+k;
    if( 16 > si_a )
    for(int i=0;i<len;i+=32) {
      for(int j=0;j<32;j++) { data_k[len+i+j] ^= data_k[i+j]; }
      gf232v_mulscalar_gf16(temp,&data_k[len+i],si_a);
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) { data_k[i+j] ^= temp[j]^temp2[j]; }
    }
    else
    for(int i=0;i<len;i+=32) {
      for(int j=0;j<32;j++) { data_k[len+i+j] ^= data_k[i+j]; }
      gf232v_mulscalar_gf256(temp,&data_k[len+i],si_a);
      (*gft_mul_vi[si])( temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) { data_k[i+j] ^= temp[j]^temp2[j]; }
    }
  }
 
}

static HD void ibtfy_layer_s4( uint32_t*data, int datalen )
{
  uint32_t tmp[32];
  uint32_t tmp2[32];
  uint32_t temp;

  const uint32_t *ptr;
  int pi;

  int i = 0;
  ptr = s4_gf16_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) { data[i+32+j] ^= data[i+j]; }
    gf232v_mul_gf16( tmp , data+i+32 , ptr+(pi<<2) );
    (*gft_mul_vi[4])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x0000ffff, 16, temp);
    }

    i+=64;
    if( (++pi) >= S4_GF16_NUMX32 ) break;
  }

  ptr = s4_gf256_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) { data[i+32+j] ^= data[i+j]; }
    gf232v_mul_gf256( tmp , data+i+32 , ptr+(pi<<3) );
    (*gft_mul_vi[4])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x0000ffff, 16, temp);
    }

    i+=64;
    ++pi;
  }
}

static HD void ibtfy_layer_s3( uint32_t*data, int datalen )
{
	uint32_t tmp[32];
	uint32_t tmp2[32];
	uint32_t temp;

	const uint32_t *ptr;
	int pi;

	int i = 0;
	ptr = s3_gf256_vec;
	pi = 0;
	while (i < datalen) {
		for (int j = 0; j < 32; j++) { data[i + 32 + j] ^= data[i + j]; }
		gf232v_mul_gf256(tmp, data + i + 32, ptr + (pi << 3));
		(*gft_mul_vi[3])(tmp2, data + i + 32);
		for (int j = 0; j < 32; j++) { data[i + j] ^= tmp[j] ^ tmp2[j]; }

		for (int j = 0; j < 32; j++) {
			SWAPMOVE(data[i + j], data[i + 32 + j], 0x00ff00ff, 8, temp);
		}

		i += 64;
		if ((++pi) >= S3_GF256_NUMX32) break;
	}

	ptr = s3_gf216_vec;
	pi = 0;
	while (i < datalen) {
		for (int j = 0; j < 32; j++) { data[i + 32 + j] ^= data[i + j]; }
		gf232v_mul_gf216(tmp, data + i + 32, ptr + (pi << 4));
		(*gft_mul_vi[3])(tmp2, data + i + 32);
		for (int j = 0; j < 32; j++) { data[i + j] ^= tmp[j] ^ tmp2[j]; }

		for (int j = 0; j < 32; j++) {
			SWAPMOVE(data[i + j], data[i + 32 + j], 0x00ff00ff, 8, temp);
		}

		i += 64;
		++pi;
	}
}

static HD void ibtfy_layer_s2( uint32_t*data, int datalen )
{
  uint32_t tmp[32];
  uint32_t tmp2[32];
  uint32_t temp;

  const uint32_t *ptr;
  int pi;

  int i = 0;
  ptr = s2_gf256_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) { data[i+32+j] ^= data[i+j]; }
    gf232v_mul_gf256( tmp , data+i+32 , ptr+(pi<<3) );
    (*gft_mul_vi[2])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x0f0f0f0f, 4, temp);
    }

    i+=64;
    if( (++pi) >= S2_GF256_NUMX32 ) break;
  }

  ptr = s2_gf216_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) { data[i+32+j] ^= data[i+j]; }
    gf232v_mul_gf216( tmp , data+i+32 , ptr+(pi<<4) );
    (*gft_mul_vi[2])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
	    SWAPMOVE(data[i + j], data[i + 32 + j], 0x0f0f0f0f, 4, temp);
    }

    i+=64;
    ++pi;
  }
}

static HD void ibtfy_layer_s1( uint32_t*data, int datalen )
{
  uint32_t tmp[32];
  uint32_t tmp2[32];
  uint32_t temp;

  const uint32_t *ptr;
  int pi;

  int i = 0;
  ptr = s1_gf256_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) { data[i+32+j] ^= data[i+j]; }
    gf232v_mul_gf256( tmp , data+i+32 , ptr+(pi<<3) );
    (*gft_mul_vi[1])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x33333333, 2, temp);
    }

    i+=64;
    if( (++pi) >= S1_GF256_NUMX32 ) break;
  }

  ptr = s1_gf216_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) { data[i+32+j] ^= data[i+j]; }
    gf232v_mul_gf216( tmp , data+i+32 , ptr+(pi<<4) );
    (*gft_mul_vi[1])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x33333333, 2, temp);
    }

    i+=64;
    ++pi;
  }
}

static HD void ibtfy_layer_s0( uint32_t*data, int datalen )
{
  uint32_t tmp[32];
  uint32_t tmp2[32];
  uint32_t temp;

  const uint32_t *ptr;
  int pi;

  int i = 0;
  ptr = s0_gf256_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) { data[i+32+j] ^= data[i+j]; }
    gf232v_mul_gf256( tmp , data+i+32 , ptr+(pi<<3) );
    (*gft_mul_vi[0])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x55555555, 1, temp);
    }

    i+=64;
    if( (++pi) >= S0_GF256_NUMX32 ) break;
  }

  ptr = s0_gf216_vec;
  pi = 0;
  while(i<datalen) {
    for(int j=0;j<32;j++) { data[i+32+j] ^= data[i+j]; }
    gf232v_mul_gf216( tmp , data+i+32 , ptr+(pi<<4) );
    (*gft_mul_vi[0])( tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
	    SWAPMOVE(data[i + j], data[i + 32 + j], 0x55555555, 1, temp);
    }

    i+=64;
    ++pi;
  }
}

void ibtfy_32768( uint32_t * poly )
{
  int datalen = 1024;

  gft_mul_vi[0] = gft_mul_v26;
  gft_mul_vi[1] = gft_mul_v25;
  gft_mul_vi[2] = gft_mul_v24;
  gft_mul_vi[3] = gft_mul_v23;
  gft_mul_vi[4] = gft_mul_v22;
  gft_mul_vi[5] = gft_mul_v21;
  gft_mul_vi[6] = gft_mul_v20;
  gft_mul_vi[7] = gft_mul_v19;
  gft_mul_vi[8] = gft_mul_v18;
  gft_mul_vi[9] = gft_mul_v17;

  ibtfy_layer_s0( poly , datalen );
  ibtfy_layer_s1( poly , datalen );
  ibtfy_layer_s2( poly , datalen );
  ibtfy_layer_s3( poly , datalen );
  ibtfy_layer_s4( poly , datalen );

  ibtfy_layer( poly , datalen , 5 );
  ibtfy_layer( poly , datalen , 6 );
  ibtfy_layer( poly , datalen , 7 );
  ibtfy_layer( poly , datalen , 8 );
  ibtfy_layer( poly , datalen , 9 );
}

void ibtfy_65536( uint32_t * poly )
{
  int datalen = 2048;

  gft_mul_vi[0] = gft_mul_v27;
  gft_mul_vi[1] = gft_mul_v26;
  gft_mul_vi[2] = gft_mul_v25;
  gft_mul_vi[3] = gft_mul_v24;
  gft_mul_vi[4] = gft_mul_v23;
  gft_mul_vi[5] = gft_mul_v22;
  gft_mul_vi[6] = gft_mul_v21;
  gft_mul_vi[7] = gft_mul_v20;
  gft_mul_vi[8] = gft_mul_v19;
  gft_mul_vi[9] = gft_mul_v18;
  gft_mul_vi[10] = gft_mul_v17;

  ibtfy_layer_s0( poly , datalen );
  ibtfy_layer_s1( poly , datalen );
  ibtfy_layer_s2( poly , datalen );
  ibtfy_layer_s3( poly , datalen );
  ibtfy_layer_s4( poly , datalen );

  ibtfy_layer( poly , datalen , 5 );
  ibtfy_layer( poly , datalen , 6 );
  ibtfy_layer( poly , datalen , 7 );
  ibtfy_layer( poly , datalen , 8 );
  ibtfy_layer( poly , datalen , 9 );
  ibtfy_layer( poly , datalen , 10 );
}

void ibtfy_131072(uint32_t * poly)
{
	int datalen = 4096;

	gft_mul_vi[0] = gft_mul_v28;
	gft_mul_vi[1] = gft_mul_v27;
	gft_mul_vi[2] = gft_mul_v26;
	gft_mul_vi[3] = gft_mul_v25;
	gft_mul_vi[4] = gft_mul_v24;
	gft_mul_vi[5] = gft_mul_v23;
	gft_mul_vi[6] = gft_mul_v22;
	gft_mul_vi[7] = gft_mul_v21;
	gft_mul_vi[8] = gft_mul_v20;
	gft_mul_vi[9] = gft_mul_v19;
	gft_mul_vi[10] = gft_mul_v18;
	gft_mul_vi[11] = gft_mul_v17;

	ibtfy_layer_s0(poly, datalen);
	ibtfy_layer_s1(poly, datalen);
	ibtfy_layer_s2(poly, datalen);
	ibtfy_layer_s3(poly, datalen);
	ibtfy_layer_s4(poly, datalen);

	ibtfy_layer(poly, datalen, 5);
	ibtfy_layer(poly, datalen, 6);
	ibtfy_layer(poly, datalen, 7);
	ibtfy_layer(poly, datalen, 8);
	ibtfy_layer(poly, datalen, 9);
	ibtfy_layer(poly, datalen, 10);
	ibtfy_layer(poly, datalen, 11);
}

__device__ static void (*gft_mul_vi_32k[12])(uint32_t*, const uint32_t*);

__device__ static void gft_mul_vi_32k_init(void) {
    gft_mul_vi_32k[0] = gft_mul_v26;
    gft_mul_vi_32k[1] = gft_mul_v25;
    gft_mul_vi_32k[2] = gft_mul_v24;
    gft_mul_vi_32k[3] = gft_mul_v23;
    gft_mul_vi_32k[4] = gft_mul_v22;
    gft_mul_vi_32k[5] = gft_mul_v21;
    gft_mul_vi_32k[6] = gft_mul_v20;
    gft_mul_vi_32k[7] = gft_mul_v19;
    gft_mul_vi_32k[8] = gft_mul_v18;
    gft_mul_vi_32k[9] = gft_mul_v17;
}

/* HQC-3 65536-point: gft_mul_vi[si] = gft_mul_v(27-si), one level higher than the 32768-point table. */
__device__ static void gft_mul_vi_64k_init(void) {
    gft_mul_vi_32k[0]  = gft_mul_v27;
    gft_mul_vi_32k[1]  = gft_mul_v26;
    gft_mul_vi_32k[2]  = gft_mul_v25;
    gft_mul_vi_32k[3]  = gft_mul_v24;
    gft_mul_vi_32k[4]  = gft_mul_v23;
    gft_mul_vi_32k[5]  = gft_mul_v22;
    gft_mul_vi_32k[6]  = gft_mul_v21;
    gft_mul_vi_32k[7]  = gft_mul_v20;
    gft_mul_vi_32k[8]  = gft_mul_v19;
    gft_mul_vi_32k[9]  = gft_mul_v18;
    gft_mul_vi_32k[10] = gft_mul_v17;
}

__device__ static
void btfy_layer_parallel_32k(uint32_t* data, int datalen, int si,
                             uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const int blk_size = 1 << (si + 1);
    const int len = 1 << si;
    const int blocks_per_batch = datalen / blk_size;
    const int vecs_per_block = blk_size >> 5;
    const uint32_t tid = threadIdx.x & 31u;
    int k = 0;

    for (int v = (int)tid; v < datalen / 32; v += 32) {
        (*gft_mul_vi_32k[si])(d_tmp1 + 32 * v, &data[32 * v]);
        const int blk_id = v / vecs_per_block;
        uint32_t scalar = s0_gft[blk_id];
        if (scalar < 16) {
            gf232v_mulscalar_gf16(d_tmp2 + 32 * v, &data[32 * v], scalar);
        } else {
            gf232v_mulscalar_gf256(d_tmp2 + 32 * v, &data[32 * v], scalar);
        }
    }
    __syncwarp();

    for (int cnt = 0; cnt < blocks_per_batch; cnt++) {
        uint32_t* data_k = data + k;
        for (int i = 0; i < len; i += 32) {
            data_k[i + tid] ^= d_tmp1[blk_size * cnt + len + i + tid]
                              ^ d_tmp2[blk_size * cnt + len + i + tid];
            data_k[len + i + tid] ^= data_k[i + tid];
        }
        k += blk_size;
    }
    __syncwarp();
}

__device__ static
void btfy_layer_parallel_s4_32k(uint32_t* data, int datalen,
                                uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        uint32_t data_l = (data[i + tid] & ~MASK_S4) | (data[i + 32 + tid] << 16);
        uint32_t data_h = (data[i + tid] >> 16) | (data[i + 32 + tid] & MASK_S4);
        data[i + tid] = data_l;
        data[i + 32 + tid] = data_h;
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[4])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S4_GF16_NUMX32) {
            gf232v_mul_gf16(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                            s4_gf16_vec + (blk << 2));
        } else {
            int idx = blk - S4_GF16_NUMX32;
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s4_gf256_vec + (idx << 3));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();
}

__device__ static
void btfy_layer_parallel_s3_32k(uint32_t* data, int datalen,
                                uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        uint32_t data_l = (data[i + tid] & ~MASK_S3) | ((data[i + 32 + tid] & ~MASK_S3) << 8);
        uint32_t data_h = ((data[i + tid] & MASK_S3) >> 8) | (data[i + 32 + tid] & MASK_S3);
        data[i + tid] = data_l;
        data[i + 32 + tid] = data_h;
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[3])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S3_GF256_NUMX32) {
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s3_gf256_vec + (blk << 3));
        } else {
            int idx = blk - S3_GF256_NUMX32;
            gf232v_mul_gf216(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s3_gf216_vec + (idx << 4));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();
}

__device__ static
void btfy_layer_parallel_s2_32k(uint32_t* data, int datalen,
                                uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        uint32_t data_l = (data[i + tid] & ~MASK_S2) | ((data[i + 32 + tid] & ~MASK_S2) << 4);
        uint32_t data_h = ((data[i + tid] & MASK_S2) >> 4) | (data[i + 32 + tid] & MASK_S2);
        data[i + tid] = data_l;
        data[i + 32 + tid] = data_h;
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[2])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S2_GF256_NUMX32) {
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s2_gf256_vec + (blk << 3));
        } else {
            int idx = blk - S2_GF256_NUMX32;
            gf232v_mul_gf216(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s2_gf216_vec + (idx << 4));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();
}

__device__ static
void btfy_layer_parallel_s1_32k(uint32_t* data, int datalen,
                                uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        uint32_t data_l = (data[i + tid] & ~MASK_S1) | ((data[i + 32 + tid] & ~MASK_S1) << 2);
        uint32_t data_h = ((data[i + tid] & MASK_S1) >> 2) | (data[i + 32 + tid] & MASK_S1);
        data[i + tid] = data_l;
        data[i + 32 + tid] = data_h;
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[1])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S1_GF256_NUMX32) {
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s1_gf256_vec + (blk << 3));
        } else {
            int idx = blk - S1_GF256_NUMX32;
            gf232v_mul_gf216(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s1_gf216_vec + (idx << 4));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();
}

__device__ static
void btfy_layer_parallel_s0_32k(uint32_t* data, int datalen,
                                uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        uint32_t data_l = (data[i + tid] & ~MASK_S0) | ((data[i + 32 + tid] & ~MASK_S0) << 1);
        uint32_t data_h = ((data[i + tid] & MASK_S0) >> 1) | (data[i + 32 + tid] & MASK_S0);
        data[i + tid] = data_l;
        data[i + 32 + tid] = data_h;
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[0])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S0_GF256_NUMX32) {
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s0_gf256_vec + (blk << 3));
        } else {
            int idx = blk - S0_GF256_NUMX32;
            gf232v_mul_gf216(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s0_gf216_vec + (idx << 4));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();
}

__device__ void btfy_32768_warp(uint32_t * poly, uint32_t * d_tmp1, uint32_t * d_tmp2)
{
    int datalen = 1024;

    gft_mul_vi_32k_init();

    btfy_layer_parallel_32k(poly, datalen, 9, d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 8, d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 7, d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 6, d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 5, d_tmp1, d_tmp2);

    btfy_layer_parallel_s4_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s3_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s2_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s1_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s0_32k(poly, datalen, d_tmp1, d_tmp2);
}

__device__ static
void ibtfy_layer_parallel_32k(uint32_t* data, int datalen, int si,
                              uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const int blk_size = 1 << (si + 1);
    const int len = 1 << si;
    const int blocks_per_batch = datalen / blk_size;
    const int vecs_per_block = blk_size >> 5;
    const uint32_t tid = threadIdx.x & 31u;
    int k = 0;

    for (int cnt = 0; cnt < blocks_per_batch; cnt++) {
        const int off = blk_size * cnt;
        for (int i = 0; i < len; i += 32) {
            data[off + len + i + tid] ^= data[off + i + tid];
        }
    }
    __syncwarp();

    for (int v = (int)tid; v < datalen / 32; v += 32) {
        (*gft_mul_vi_32k[si])(d_tmp1 + 32 * v, &data[32 * v]);
        const int blk_id = v / vecs_per_block;
        uint32_t scalar = s0_gft[blk_id];
        if (scalar < 16) {
            gf232v_mulscalar_gf16(d_tmp2 + 32 * v, &data[32 * v], scalar);
        } else {
            gf232v_mulscalar_gf256(d_tmp2 + 32 * v, &data[32 * v], scalar);
        }
    }
    __syncwarp();

    for (int cnt = 0; cnt < blocks_per_batch; cnt++) {
        uint32_t* data_k = data + k;
        for (int i = 0; i < len; i += 32) {
            data_k[i + tid] ^= d_tmp1[blk_size * cnt + len + i + tid]
                              ^ d_tmp2[blk_size * cnt + len + i + tid];
        }
        k += blk_size;
    }
    __syncwarp();
}

__device__ static
void ibtfy_layer_parallel_s0_32k(uint32_t* data, int datalen,
                                 uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[0])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S0_GF256_NUMX32) {
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s0_gf256_vec + (blk << 3));
        } else {
            int idx = blk - S0_GF256_NUMX32;
            gf232v_mul_gf216(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s0_gf216_vec + (idx << 4));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        uint32_t lo = data[i + tid];
        uint32_t hi = data[i + 32 + tid];
        data[i + tid]      = (lo & ~MASK_S0) | ((hi & ~MASK_S0) << 1);
        data[i + 32 + tid] = ((lo & MASK_S0) >> 1) | (hi & MASK_S0);
    }
    __syncwarp();
}

__device__ static
void ibtfy_layer_parallel_s1_32k(uint32_t* data, int datalen,
                                 uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[1])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S1_GF256_NUMX32) {
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s1_gf256_vec + (blk << 3));
        } else {
            int idx = blk - S1_GF256_NUMX32;
            gf232v_mul_gf216(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s1_gf216_vec + (idx << 4));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        uint32_t lo = data[i + tid];
        uint32_t hi = data[i + 32 + tid];
        data[i + tid]      = (lo & ~MASK_S1) | ((hi & ~MASK_S1) << 2);
        data[i + 32 + tid] = ((lo & MASK_S1) >> 2) | (hi & MASK_S1);
    }
    __syncwarp();
}

__device__ static
void ibtfy_layer_parallel_s2_32k(uint32_t* data, int datalen,
                                 uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[2])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S2_GF256_NUMX32) {
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s2_gf256_vec + (blk << 3));
        } else {
            int idx = blk - S2_GF256_NUMX32;
            gf232v_mul_gf216(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s2_gf216_vec + (idx << 4));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        uint32_t lo = data[i + tid];
        uint32_t hi = data[i + 32 + tid];
        data[i + tid]      = (lo & ~MASK_S2) | ((hi & ~MASK_S2) << 4);
        data[i + 32 + tid] = ((lo & MASK_S2) >> 4) | (hi & MASK_S2);
    }
    __syncwarp();
}

__device__ static
void ibtfy_layer_parallel_s3_32k(uint32_t* data, int datalen,
                                 uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[3])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S3_GF256_NUMX32) {
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s3_gf256_vec + (blk << 3));
        } else {
            int idx = blk - S3_GF256_NUMX32;
            gf232v_mul_gf216(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s3_gf216_vec + (idx << 4));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        uint32_t lo = data[i + tid];
        uint32_t hi = data[i + 32 + tid];
        data[i + tid]      = (lo & ~MASK_S3) | ((hi & ~MASK_S3) << 8);
        data[i + 32 + tid] = ((lo & MASK_S3) >> 8) | (hi & MASK_S3);
    }
    __syncwarp();
}

__device__ static
void ibtfy_layer_parallel_s4_32k(uint32_t* data, int datalen,
                                 uint32_t* d_tmp1, uint32_t* d_tmp2)
{
    const uint32_t tid = threadIdx.x & 31u;

    for (int i = 0; i < datalen; i += 64) {
        data[i + 32 + tid] ^= data[i + tid];
    }
    __syncwarp();

    for (int blk = (int)tid; blk < (int)(datalen / 64); blk += 32) {
        (*gft_mul_vi_32k[4])(d_tmp2 + 32 * blk, data + 64 * blk + 32);
        if (blk < S4_GF16_NUMX32) {
            gf232v_mul_gf16(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                            s4_gf16_vec + (blk << 2));
        } else {
            int idx = blk - S4_GF16_NUMX32;
            gf232v_mul_gf256(d_tmp1 + 32 * blk, data + 64 * blk + 32,
                             s4_gf256_vec + (idx << 3));
        }
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        data[i + tid] ^= d_tmp1[i / 2 + tid] ^ d_tmp2[i / 2 + tid];
    }
    __syncwarp();

    for (int i = 0; i < datalen; i += 64) {
        uint32_t data_l = (data[i + tid] & ~MASK_S4) | (data[i + 32 + tid] << 16);
        uint32_t data_h = (data[i + tid] >> 16) | (data[i + 32 + tid] & MASK_S4);
        data[i + tid] = data_l;
        data[i + 32 + tid] = data_h;
    }
    __syncwarp();
}

__device__ void ibtfy_32768_warp(uint32_t * poly, uint32_t * d_tmp1, uint32_t * d_tmp2)
{
    int datalen = 1024;

    gft_mul_vi_32k_init();

    ibtfy_layer_parallel_s0_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s1_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s2_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s3_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s4_32k(poly, datalen, d_tmp1, d_tmp2);

    ibtfy_layer_parallel_32k(poly, datalen, 5, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 6, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 7, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 8, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 9, d_tmp1, d_tmp2);
}

/* ------------------------------------------------------------------------ HQC-3 65536-point warp butterfly (datalen=2048). */
__device__ static void gft_mul_vi_128k_init(void) {
    gft_mul_vi_32k[0]  = gft_mul_v28;
    gft_mul_vi_32k[1]  = gft_mul_v27;
    gft_mul_vi_32k[2]  = gft_mul_v26;
    gft_mul_vi_32k[3]  = gft_mul_v25;
    gft_mul_vi_32k[4]  = gft_mul_v24;
    gft_mul_vi_32k[5]  = gft_mul_v23;
    gft_mul_vi_32k[6]  = gft_mul_v22;
    gft_mul_vi_32k[7]  = gft_mul_v21;
    gft_mul_vi_32k[8]  = gft_mul_v20;
    gft_mul_vi_32k[9]  = gft_mul_v19;
    gft_mul_vi_32k[10] = gft_mul_v18;
    gft_mul_vi_32k[11] = gft_mul_v17;
}

__device__ void btfy_65536_warp(uint32_t * poly, uint32_t * d_tmp1, uint32_t * d_tmp2)
{
    int datalen = 2048;
    gft_mul_vi_64k_init();

    btfy_layer_parallel_32k(poly, datalen, 10, d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 9,  d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 8,  d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 7,  d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 6,  d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 5,  d_tmp1, d_tmp2);

    btfy_layer_parallel_s4_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s3_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s2_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s1_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s0_32k(poly, datalen, d_tmp1, d_tmp2);
}

__device__ void ibtfy_65536_warp(uint32_t * poly, uint32_t * d_tmp1, uint32_t * d_tmp2)
{
    int datalen = 2048;
    gft_mul_vi_64k_init();

    ibtfy_layer_parallel_s0_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s1_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s2_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s3_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s4_32k(poly, datalen, d_tmp1, d_tmp2);

    ibtfy_layer_parallel_32k(poly, datalen, 5,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 6,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 7,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 8,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 9,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 10, d_tmp1, d_tmp2);
}

__device__ void btfy_131072_warp(uint32_t * poly, uint32_t * d_tmp1, uint32_t * d_tmp2)
{
    int datalen = 4096;
    gft_mul_vi_128k_init();
    btfy_layer_parallel_32k(poly, datalen, 11, d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 10, d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 9,  d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 8,  d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 7,  d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 6,  d_tmp1, d_tmp2);
    btfy_layer_parallel_32k(poly, datalen, 5,  d_tmp1, d_tmp2);
    btfy_layer_parallel_s4_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s3_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s2_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s1_32k(poly, datalen, d_tmp1, d_tmp2);
    btfy_layer_parallel_s0_32k(poly, datalen, d_tmp1, d_tmp2);
}

__device__ void ibtfy_131072_warp(uint32_t * poly, uint32_t * d_tmp1, uint32_t * d_tmp2)
{
    int datalen = 4096;
    gft_mul_vi_128k_init();
    ibtfy_layer_parallel_s0_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s1_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s2_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s3_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_s4_32k(poly, datalen, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 5,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 6,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 7,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 8,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 9,  d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 10, d_tmp1, d_tmp2);
    ibtfy_layer_parallel_32k(poly, datalen, 11, d_tmp1, d_tmp2);
}
