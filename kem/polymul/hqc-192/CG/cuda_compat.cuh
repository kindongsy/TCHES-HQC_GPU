
#ifndef CUDA_COMPAT_H
#define CUDA_COMPAT_H

#ifdef __CUDACC__

#define HD          __host__ __device__
#define DEVICE_FUNC __device__
#define GLOBAL_FUNC __global__
#define DEVICE_DATA __device__
#define CONSTANT_DATA __device__ __constant__

#ifdef __CUDA_ARCH__
#define HD_STATIC_DATA __device__ static const
#define HD_STATIC_VAR  __device__ static
#else
#define HD_STATIC_DATA static const
#define HD_STATIC_VAR  static
#endif

#else

#define HD
#define DEVICE_FUNC
#define GLOBAL_FUNC
#define DEVICE_DATA
#define CONSTANT_DATA
#define HD_STATIC_DATA static const

#endif

#endif
