// Owner: Syed Farhan Ali (F1)
// GPU-resident weights: the whole payload in one device allocation, plus a transposed copy of wte
// ([d, V]) built on the GPU so the tied LM head is an ordinary [in, out] matmul (decision D2).
#pragma once

#include <string>

#include "loader/weights.h"

namespace gpt2 {

// FP16 copies of one block's weight matrices (raw 16-bit patterns, [in, out] layout, row stride = columns).
struct HalfLayer {
    const unsigned short *attn_w = nullptr, *attnproj_w = nullptr, *fc_w = nullptr, *fcproj_w = nullptr;
};

struct DeviceWeights {
    ModelConfig cfg;
    float* d_data = nullptr;   // all parameters (payload order), device memory
    float* d_wte_t = nullptr;  // [d, V] transposed token embedding = LM head weight
    ParamPtrs params;          // device pointers into d_data
    // FP16 mode (convert_to_half): matrices + LM head live in d_half; d_data keeps only wte, wpe, LayerNorm, biases.
    unsigned short* d_half = nullptr;
    std::vector<HalfLayer> half;
    const unsigned short* half_lm_head = nullptr;  // [d, lm_ld], columns V..lm_ld-1 are zero padding
    int lm_ld = 0;                                 // V rounded up to 8 so each row supports 16-byte loads
    size_t bytes = 0;          // d_data + d_wte_t
    double upload_ms = 0.0;    // disk -> GPU time

    DeviceWeights() = default;
    DeviceWeights(const DeviceWeights&) = delete;
    DeviceWeights& operator=(const DeviceWeights&) = delete;
    DeviceWeights(DeviceWeights&& o) noexcept { *this = std::move(o); }
    DeviceWeights& operator=(DeviceWeights&& o) noexcept;
    ~DeviceWeights();
};

// Streams the file to the GPU through a pinned staging buffer (no full host copy) and builds wte^T.
DeviceWeights load_device_weights(const std::string& path);

// Converts the weight matrices and the LM head to FP16 and frees the FP32 copies. The matrix pointers in w.params become
// null: an accidental FP32 use fails loudly instead of reading freed memory.
void convert_to_half(DeviceWeights& w);

// out[c, r] = in[r, c] for a row-major [rows, cols] matrix. Shared-memory tiled (coalesced reads AND writes).
void transpose_gpu(const float* d_in, float* d_out, int rows, int cols);

}  // namespace gpt2
