// Owner: Saad Hussain (F3) / Shayan Mustafa (F4) — FP16 stretch goal (decision Q9)
// FP16 storage helpers. FP16 values are passed through host headers as raw 16-bit patterns (unsigned short) so that
// plain C++ files never need cuda_fp16.h. Only STORAGE is FP16: every kernel converts to FP32 on load and does all
// arithmetic in FP32.
#pragma once

#include <cuda_runtime.h>

namespace gpt2::kernels {

using half_bits = unsigned short;

// out[r*ld + c] = (half) in[r*cols + c]; columns cols..ld-1 are zero padding (ld >= cols).
void float_to_half(const float* in, half_bits* out, int rows, int cols, int ld, cudaStream_t stream = 0);
// out[r*cols + c] = (float) in[r*ld + c]
void half_to_float(const half_bits* in, float* out, int rows, int cols, int ld, cudaStream_t stream = 0);

}  // namespace gpt2::kernels
