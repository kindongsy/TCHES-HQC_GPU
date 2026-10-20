#include "btfy_ffft.cuh"

#include "btfy_consts_gft.cuh"

#include "gfv_tower.cuh"

#include "gft_mul_vi.cuh"

static HD __forceinline__
void dispatch_gft_fn(int fn, uint32_t *o, const uint32_t *in)
{
    switch (fn) {
        case 17: gft_mul_v17(o, in);
        break;
        case 18: gft_mul_v18(o, in);
        break;
        case 19: gft_mul_v19(o, in);
        break;
        case 20: gft_mul_v20(o, in);
        break;
        case 21: gft_mul_v21(o, in);
        break;
        case 22: gft_mul_v22(o, in);
        break;
        case 23: gft_mul_v23(o, in);
        break;
        case 24: gft_mul_v24(o, in);
        break;
        case 25: gft_mul_v25(o, in);
        break;
        case 26: gft_mul_v26(o, in);
        break;
        case 27: gft_mul_v27(o, in);
        break;
        case 28: gft_mul_v28(o, in);
        break;
    }
}

#define SWAPMOVE(A, B, mask, n, tmp) \
do { \
    (tmp) = (((uint32_t)(B) ^ ((uint32_t)(A) >> (n))) & (uint32_t)(mask)); \
    (B) ^= (tmp); \
    (A) ^= ((tmp) << (n)); \
} while (0)

template<int BASE> static HD void btfy_layer( uint32_t* data, int datalen , int si )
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
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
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
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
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
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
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
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) {
        data_k[i+j] ^= temp[j]^temp2[j];
        data_k[len+i+j] ^= data_k[i+j];
      }
    }
    else
    for(int i=0;i<len;i+=32) {
      gf232v_mulscalar_gf256(temp,&data_k[len+i],si_a);
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) {
        data_k[i+j] ^= temp[j]^temp2[j];
        data_k[len+i+j] ^= data_k[i+j];
      }
    }
  }

}

#include <stdio.h>

template<int BASE> static HD void btfy_layer_s4( uint32_t*data, int datalen )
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
    dispatch_gft_fn(BASE - 4, tmp2 , data+i+32 );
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
    dispatch_gft_fn(BASE - 4, tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    ++pi;
  }
}

template<int BASE> static HD void btfy_layer_s3( uint32_t*data, int datalen )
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
		dispatch_gft_fn(BASE - 3, tmp2, data + i + 32);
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
		dispatch_gft_fn(BASE - 3, tmp2, data + i + 32);
		for (int j = 0; j < 32; j++) {
			data[i + j] ^= tmp[j] ^ tmp2[j];
			data[i + 32 + j] ^= data[i + j];
		}
		i += 64;
		++pi;
	}

}

template<int BASE> static HD void btfy_layer_s2( uint32_t*data, int datalen )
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
    dispatch_gft_fn(BASE - 2, tmp2 , data+i+32 );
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
    dispatch_gft_fn(BASE - 2, tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    ++pi;
  }
}

template<int BASE> static HD void btfy_layer_s1( uint32_t*data, int datalen )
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
    dispatch_gft_fn(BASE - 1, tmp2 , data+i+32 );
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
    dispatch_gft_fn(BASE - 1, tmp2 , data+i+32 );
    for(int j=0;j<32;j++) {
      data[i+j] ^= tmp[j]^tmp2[j];
      data[i+32+j] ^= data[i+j];
    }
    i+=64;
    ++pi;
  }
}

template<int BASE> static HD void btfy_layer_s0( uint32_t*data, int datalen )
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
    dispatch_gft_fn(BASE - 0, tmp2 , data+i+32 );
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
    dispatch_gft_fn(BASE - 0, tmp2 , data+i+32 );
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
  const int B = 26;

  btfy_layer<B>( poly , datalen , 9 );
  btfy_layer<B>( poly , datalen , 8 );
  btfy_layer<B>( poly , datalen , 7 );
  btfy_layer<B>( poly , datalen , 6 );
  btfy_layer<B>( poly , datalen , 5 );

  btfy_layer_s4<B>( poly , datalen );
  btfy_layer_s3<B>( poly , datalen );
  btfy_layer_s2<B>( poly , datalen );
  btfy_layer_s1<B>( poly , datalen );
  btfy_layer_s0<B>( poly , datalen );
}

void btfy_65536( uint32_t * poly )
{
  int datalen = 2048;
  const int B = 27;

  btfy_layer<B>( poly , datalen , 10 );
  btfy_layer<B>( poly , datalen , 9 );
  btfy_layer<B>( poly , datalen , 8 );
  btfy_layer<B>( poly , datalen , 7 );
  btfy_layer<B>( poly , datalen , 6 );
  btfy_layer<B>( poly , datalen , 5 );

  btfy_layer_s4<B>( poly , datalen );
  btfy_layer_s3<B>( poly , datalen );
  btfy_layer_s2<B>( poly , datalen );
  btfy_layer_s1<B>( poly , datalen );
  btfy_layer_s0<B>( poly , datalen );
}

template<int B> static HD __forceinline__ void bf_pair_f(uint32_t* lo, uint32_t* hi, int si, int blk){
    uint32_t t[32], s[32];
    dispatch_gft_fn(B-si, t, hi);
    if(blk==0){ for(int j=0;j<32;j++) lo[j]^=t[j]; }
    else if(blk==1){ gf232v_mul_0x2(s,hi); for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    else if(blk==2){ gf232v_mul_0x5(s,hi); for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    else { uint32_t si_a=s0_gft[blk]; if(si_a<16) gf232v_mulscalar_gf16(s,hi,si_a); else gf232v_mulscalar_gf256(s,hi,si_a);
           for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    for(int j=0;j<32;j++) hi[j]^=lo[j];
}
template<int B> static HD void btfy_r4f(uint32_t* data, int datalen, int si){
    int len_hi=1<<si, len_lo=1<<(si-1), blk_hi=1<<(si+1);
    int Bsi=0;
    for(int k=0;k<datalen;k+=blk_hi){
        for(int i=0;i<len_lo;i+=32){
            uint32_t e0[32],e1[32],e2[32],e3[32];
            for(int j=0;j<32;j++){ e0[j]=data[k+i+j]; e1[j]=data[k+len_lo+i+j]; e2[j]=data[k+len_hi+i+j]; e3[j]=data[k+len_hi+len_lo+i+j]; }
            bf_pair_f<B>(e0,e2,si,Bsi);
            bf_pair_f<B>(e1,e3,si,Bsi);
            bf_pair_f<B>(e0,e1,si-1,2*Bsi);
            bf_pair_f<B>(e2,e3,si-1,2*Bsi+1);
            for(int j=0;j<32;j++){ data[k+i+j]=e0[j]; data[k+len_lo+i+j]=e1[j]; data[k+len_hi+i+j]=e2[j]; data[k+len_hi+len_lo+i+j]=e3[j]; }
        }
        Bsi++;
    }
}
void btfy_131072(uint32_t * poly)
{
	const int B = 28;
	int datalen = 4096;
	btfy_r4f<B>(poly, datalen, 11);
	btfy_r4f<B>(poly, datalen, 9);
	btfy_r4f<B>(poly, datalen, 7);
	btfy_layer<B>(poly, datalen, 5);
	btfy_layer_s4<B>(poly, datalen);
	btfy_layer_s3<B>(poly, datalen);
	btfy_layer_s2<B>(poly, datalen);
	btfy_layer_s1<B>(poly, datalen);
	btfy_layer_s0<B>(poly, datalen);
}

template<int BASE> static HD void ibtfy_layer( uint32_t* data, int datalen , int si )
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
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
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
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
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
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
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
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) { data_k[i+j] ^= temp[j]^temp2[j]; }
    }
    else
    for(int i=0;i<len;i+=32) {
      for(int j=0;j<32;j++) { data_k[len+i+j] ^= data_k[i+j]; }
      gf232v_mulscalar_gf256(temp,&data_k[len+i],si_a);
      dispatch_gft_fn(BASE - si, temp2 , &data_k[len+i] );
      for(int j=0;j<32;j++) { data_k[i+j] ^= temp[j]^temp2[j]; }
    }
  }
 
}

template<int BASE> static HD void ibtfy_layer_s4( uint32_t*data, int datalen )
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
    dispatch_gft_fn(BASE - 4, tmp2 , data+i+32 );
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
    dispatch_gft_fn(BASE - 4, tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x0000ffff, 16, temp);
    }

    i+=64;
    ++pi;
  }
}

template<int BASE> static HD void ibtfy_layer_s3( uint32_t*data, int datalen )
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
		dispatch_gft_fn(BASE - 3, tmp2, data + i + 32);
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
		dispatch_gft_fn(BASE - 3, tmp2, data + i + 32);
		for (int j = 0; j < 32; j++) { data[i + j] ^= tmp[j] ^ tmp2[j]; }

		for (int j = 0; j < 32; j++) {
			SWAPMOVE(data[i + j], data[i + 32 + j], 0x00ff00ff, 8, temp);
		}

		i += 64;
		++pi;
	}

}

template<int BASE> static HD void ibtfy_layer_s2( uint32_t*data, int datalen )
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
    dispatch_gft_fn(BASE - 2, tmp2 , data+i+32 );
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
    dispatch_gft_fn(BASE - 2, tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
	    SWAPMOVE(data[i + j], data[i + 32 + j], 0x0f0f0f0f, 4, temp);
    }

    i+=64;
    ++pi;
  }
}

template<int BASE> static HD void ibtfy_layer_s1( uint32_t*data, int datalen )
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
    dispatch_gft_fn(BASE - 1, tmp2 , data+i+32 );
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
    dispatch_gft_fn(BASE - 1, tmp2 , data+i+32 );
    for(int j=0;j<32;j++) { data[i+j] ^= tmp[j]^tmp2[j]; }

    for(int j=0;j<32;j++) {
		  SWAPMOVE(data[i + j], data[i + 32 + j], 0x33333333, 2, temp);
    }

    i+=64;
    ++pi;
  }
}

template<int BASE> static HD void ibtfy_layer_s0( uint32_t*data, int datalen )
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
    dispatch_gft_fn(BASE - 0, tmp2 , data+i+32 );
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
    dispatch_gft_fn(BASE - 0, tmp2 , data+i+32 );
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
  const int B = 26;

  ibtfy_layer_s0<B>( poly , datalen );
  ibtfy_layer_s1<B>( poly , datalen );
  ibtfy_layer_s2<B>( poly , datalen );
  ibtfy_layer_s3<B>( poly , datalen );
  ibtfy_layer_s4<B>( poly , datalen );

  ibtfy_layer<B>( poly , datalen , 5 );
  ibtfy_layer<B>( poly , datalen , 6 );
  ibtfy_layer<B>( poly , datalen , 7 );
  ibtfy_layer<B>( poly , datalen , 8 );
  ibtfy_layer<B>( poly , datalen , 9 );
}

void ibtfy_65536( uint32_t * poly )
{
  int datalen = 2048;
  const int B = 27;

  ibtfy_layer_s0<B>( poly , datalen );
  ibtfy_layer_s1<B>( poly , datalen );
  ibtfy_layer_s2<B>( poly , datalen );
  ibtfy_layer_s3<B>( poly , datalen );
  ibtfy_layer_s4<B>( poly , datalen );

  ibtfy_layer<B>( poly , datalen , 5 );
  ibtfy_layer<B>( poly , datalen , 6 );
  ibtfy_layer<B>( poly , datalen , 7 );
  ibtfy_layer<B>( poly , datalen , 8 );
  ibtfy_layer<B>( poly , datalen , 9 );
  ibtfy_layer<B>( poly , datalen , 10 );
}

template<int B> static HD __forceinline__ void ibf_pair_f(uint32_t* lo, uint32_t* hi, int si, int blk){
    uint32_t t[32], s[32];
    for(int j=0;j<32;j++) hi[j]^=lo[j];
    dispatch_gft_fn(B-si, t, hi);
    if(blk==0){ for(int j=0;j<32;j++) lo[j]^=t[j]; }
    else if(blk==1){ gf232v_mul_0x2(s,hi); for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    else if(blk==2){ gf232v_mul_0x5(s,hi); for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
    else { uint32_t si_a=s0_gft[blk]; if(si_a<16) gf232v_mulscalar_gf16(s,hi,si_a); else gf232v_mulscalar_gf256(s,hi,si_a);
           for(int j=0;j<32;j++) lo[j]^=s[j]^t[j]; }
}
template<int B> static HD void ibtfy_r4f(uint32_t* data, int datalen, int si){
    int len_si=1<<si, len_si1=1<<(si+1), blk=1<<(si+2);
    int B1=0;
    for(int k=0;k<datalen;k+=blk){
        for(int i=0;i<len_si;i+=32){
            uint32_t e0[32],e1[32],e2[32],e3[32];
            for(int j=0;j<32;j++){ e0[j]=data[k+i+j]; e1[j]=data[k+len_si+i+j]; e2[j]=data[k+len_si1+i+j]; e3[j]=data[k+len_si1+len_si+i+j]; }
            ibf_pair_f<B>(e0,e1,si,2*B1);
            ibf_pair_f<B>(e2,e3,si,2*B1+1);
            ibf_pair_f<B>(e0,e2,si+1,B1);
            ibf_pair_f<B>(e1,e3,si+1,B1);
            for(int j=0;j<32;j++){ data[k+i+j]=e0[j]; data[k+len_si+i+j]=e1[j]; data[k+len_si1+i+j]=e2[j]; data[k+len_si1+len_si+i+j]=e3[j]; }
        }
        B1++;
    }
}
void ibtfy_131072(uint32_t * poly)
{
	const int B = 28;
	int datalen = 4096;
	ibtfy_layer_s0<B>(poly, datalen);
	ibtfy_layer_s1<B>(poly, datalen);
	ibtfy_layer_s2<B>(poly, datalen);
	ibtfy_layer_s3<B>(poly, datalen);
	ibtfy_layer_s4<B>(poly, datalen);
	ibtfy_r4f<B>(poly, datalen, 5);
	ibtfy_r4f<B>(poly, datalen, 7);
	ibtfy_r4f<B>(poly, datalen, 9);
	ibtfy_layer<B>(poly, datalen, 11);
}
