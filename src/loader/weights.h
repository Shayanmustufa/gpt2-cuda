// Owner: Syed Farhan Ali (F1)
// Weight file format (docs/05-plan.md §3.1) and host-side loading.
//
//   header : 256 x int32  [magic, version, n_layer, n_head, d_model, n_ctx, vocab, dtype, nparam_lo, nparam_hi, eps_bits]
//   payload: FP32 tensors in the order given by param_layout(), HF Conv1D [in, out] layout.
//
// The same pointer struct (ParamPtrs) is used by the CPU and GPU backends; only the base pointer differs
// (host memory vs device memory).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "common/model_config.h"

namespace gpt2 {

constexpr int32_t kWeightsMagic = 0x47505432;
constexpr int32_t kWeightsVersion = 1;
constexpr int kHeaderInts = 256;
constexpr size_t kHeaderBytes = kHeaderInts * sizeof(int32_t);

struct TensorInfo {
    std::string name;            // e.g. "wte", "h3.attn_w", "lnf_b"
    std::vector<int64_t> shape;  // e.g. {768, 2304}
    size_t offset = 0;           // in floats, from the start of the payload
    size_t numel = 0;
};

// Pointers to one transformer block's parameters (all [in, out] row-major).
struct LayerParams {
    const float* ln1_w;       // [d]
    const float* ln1_b;       // [d]
    const float* attn_w;      // [d, 3d]   fused Q|K|V projection
    const float* attn_b;      // [3d]
    const float* attnproj_w;  // [d, d]
    const float* attnproj_b;  // [d]
    const float* ln2_w;       // [d]
    const float* ln2_b;       // [d]
    const float* fc_w;        // [d, 4d]
    const float* fc_b;        // [4d]
    const float* fcproj_w;    // [4d, d]
    const float* fcproj_b;    // [d]
};

struct ParamPtrs {
    const float* wte = nullptr;  // [V, d]  token embedding (also the tied LM head, transposed)
    const float* wpe = nullptr;  // [n_ctx, d]
    std::vector<LayerParams> layers;
    const float* lnf_w = nullptr;  // [d]
    const float* lnf_b = nullptr;  // [d]
};

// Ordered tensor list. MUST match tools/export_weights.py::tensor_plan().
std::vector<TensorInfo> param_layout(const ModelConfig& cfg);
size_t total_params(const ModelConfig& cfg);

// Resolve every parameter pointer from a contiguous base (host or device memory).
ParamPtrs bind_params(const ModelConfig& cfg, const float* base);

// Read + validate the header only. Throws std::runtime_error on a bad/mismatched file.
ModelConfig read_header(const std::string& path);

// Whole model in host memory (CPU backends, verification).
struct HostWeights {
    ModelConfig cfg;
    std::vector<float> data;  // all parameters, payload order
    ParamPtrs params;         // points into data
};
HostWeights load_host_weights(const std::string& path);

// Opens the file, validates the header + file size, and returns it positioned at the start of the payload.
// Used by the GPU loader to stream the payload in chunks (a 6 GB XL model never needs a full host copy).
std::FILE* open_weights_payload(const std::string& path, ModelConfig* cfg_out);

}  // namespace gpt2
