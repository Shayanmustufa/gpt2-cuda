// Owner: Saad Hussain (F3) — device-side FP16 load/store helpers (CUDA files only)
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace gpt2::kernels {

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ void put(float& dst, float v) { dst = v; }
__device__ __forceinline__ void put(__half& dst, float v) { dst = __float2half(v); }  // round to nearest even

// Loads VEC consecutive weights with one wide, aligned access and converts them to FP32.
template <int VEC>
__device__ __forceinline__ void load_vec(const float* p, float (&v)[VEC]) {
    if constexpr (VEC == 4) {
        const float4 f = *reinterpret_cast<const float4*>(p);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
#pragma unroll
        for (int i = 0; i < VEC; ++i) v[i] = p[i];
    }
}

template <int VEC>
__device__ __forceinline__ void load_vec(const __half* p, float (&v)[VEC]) {
    if constexpr (VEC == 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);  // 8 halves in one 16-byte load
        const unsigned int w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h = *reinterpret_cast<const __half2*>(&w[i]);
            const float2 f = __half22float2(h);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < VEC; ++i) v[i] = __half2float(p[i]);
    }
}

}  // namespace gpt2::kernels
