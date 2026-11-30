// Owner: Syed Farhan Ali (F1)
#include "loader/device_weights.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "common/cuda_check.h"
#include "common/timer.h"
#include "kernels/half.h"

namespace gpt2 {

namespace {

constexpr int kTile = 32;      // 32x32 tile
constexpr int kBlockRows = 8;  // each thread copies kTile / kBlockRows = 4 elements

// Classic tiled transpose (PMPP ch. on memory coalescing): a warp reads a row of the tile from global memory
// (coalesced), the block writes the tile transposed from shared memory (coalesced). The +1 column of padding
// shifts each row by one bank so reading a tile *column* from shared memory has no bank conflicts.
__global__ void transpose_kernel(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
    __shared__ float tile[kTile][kTile + 1];
    int c = blockIdx.x * kTile + threadIdx.x;
    int r = blockIdx.y * kTile + threadIdx.y;
    for (int j = 0; j < kTile; j += kBlockRows) {
        if (c < cols && r + j < rows) tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(r + j) * cols + c];
    }
    __syncthreads();
    int oc = blockIdx.y * kTile + threadIdx.x;  // output column = input row
    int orow = blockIdx.x * kTile + threadIdx.y;
    for (int j = 0; j < kTile; j += kBlockRows) {
        if (oc < rows && orow + j < cols) out[(size_t)(orow + j) * rows + oc] = tile[threadIdx.x][threadIdx.y + j];
    }
}

}  // namespace

void transpose_gpu(const float* d_in, float* d_out, int rows, int cols) {
    dim3 block(kTile, kBlockRows);
    dim3 grid(ceil_div(cols, kTile), ceil_div(rows, kTile));
    transpose_kernel<<<grid, block>>>(d_in, d_out, rows, cols);
    CUDA_CHECK_LAST();
}

DeviceWeights& DeviceWeights::operator=(DeviceWeights&& o) noexcept {
    if (this != &o) {
        std::swap(cfg, o.cfg);
        std::swap(d_data, o.d_data);
        std::swap(d_wte_t, o.d_wte_t);
        std::swap(params, o.params);
        std::swap(d_half, o.d_half);
        std::swap(half, o.half);
        std::swap(half_lm_head, o.half_lm_head);
        std::swap(lm_ld, o.lm_ld);
        std::swap(bytes, o.bytes);
        std::swap(upload_ms, o.upload_ms);
    }
    return *this;
}

DeviceWeights::~DeviceWeights() {
    if (d_data) cudaFree(d_data);
    if (d_wte_t) cudaFree(d_wte_t);
    if (d_half) cudaFree(d_half);
}

DeviceWeights load_device_weights(const std::string& path) {
    WallTimer timer;
    DeviceWeights w;
    std::FILE* f = open_weights_payload(path, &w.cfg);
    const size_t n = total_params(w.cfg);
    const size_t wte_n = static_cast<size_t>(w.cfg.vocab_size) * w.cfg.d_model;
    CUDA_CHECK(cudaMalloc(&w.d_data, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&w.d_wte_t, wte_n * sizeof(float)));
    w.bytes = (n + wte_n) * sizeof(float);

    // Double-buffered pinned staging: while chunk i is copied host->GPU (async), chunk i+1 is read from disk
    // into the other buffer. Pinned memory is required for truly asynchronous DMA copies.
    const size_t chunk = size_t(16) << 20;  // 16M floats = 64 MB
    float* staging[2];
    cudaEvent_t copied[2];
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaMallocHost(&staging[i], chunk * sizeof(float)));
        CUDA_CHECK(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(copied[i], stream));
    }
    int slot = 0;
    for (size_t done = 0; done < n; done += chunk, slot ^= 1) {
        const size_t count = std::min(chunk, n - done);
        CUDA_CHECK(cudaEventSynchronize(copied[slot]));  // the previous copy out of this buffer has finished
        if (std::fread(staging[slot], sizeof(float), count, f) != count) {
            std::fclose(f);
            throw std::runtime_error("short read in " + path);
        }
        CUDA_CHECK(cudaMemcpyAsync(w.d_data + done, staging[slot], count * sizeof(float), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaEventRecord(copied[slot], stream));
    }
    std::fclose(f);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaFreeHost(staging[i]));
        CUDA_CHECK(cudaEventDestroy(copied[i]));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));

    w.params = bind_params(w.cfg, w.d_data);
    transpose_gpu(w.params.wte, w.d_wte_t, w.cfg.vocab_size, w.cfg.d_model);  // [V,d] -> [d,V]
    CUDA_CHECK(cudaDeviceSynchronize());
    w.upload_ms = timer.elapsed_ms();
    return w;
}

void convert_to_half(DeviceWeights& w) {
    const ModelConfig& c = w.cfg;
    auto is_matrix = [](const TensorInfo& t) {
        const size_t dot = t.name.find('.');
        if (dot == std::string::npos) return false;  // wte / wpe / lnf stay FP32
        const std::string s = t.name.substr(dot + 1);
        return s == "attn_w" || s == "attnproj_w" || s == "fc_w" || s == "fcproj_w";
    };
    const auto layout = param_layout(c);
    w.lm_ld = (c.vocab_size + 7) / 8 * 8;
    size_t n_half = static_cast<size_t>(c.d_model) * w.lm_ld, n_keep = 0;
    for (const auto& t : layout) (is_matrix(t) ? n_half : n_keep) += t.numel;

    float* d_keep = nullptr;
    CUDA_CHECK(cudaMalloc(&w.d_half, n_half * sizeof(unsigned short)));
    CUDA_CHECK(cudaMalloc(&d_keep, n_keep * sizeof(float)));
    w.half.assign(c.n_layer, HalfLayer{});
    ParamPtrs np;
    np.layers.assign(c.n_layer, LayerParams{});  // all matrix pointers null
    unsigned short* h = w.d_half;
    float* k = d_keep;
    for (const auto& t : layout) {
        const float* src = w.d_data + t.offset;
        const size_t dot = t.name.find('.');
        const int l = dot == std::string::npos ? -1 : std::stoi(t.name.substr(1, dot - 1));
        const std::string s = dot == std::string::npos ? t.name : t.name.substr(dot + 1);
        if (is_matrix(t)) {
            kernels::float_to_half(src, h, static_cast<int>(t.shape[0]), static_cast<int>(t.shape[1]),
                                   static_cast<int>(t.shape[1]));
            HalfLayer& H = w.half[l];
            (s == "attn_w" ? H.attn_w : s == "attnproj_w" ? H.attnproj_w : s == "fc_w" ? H.fc_w : H.fcproj_w) = h;
            h += t.numel;  // every matrix width is a multiple of 8, so the next one stays 16-byte aligned
            continue;
        }
        CUDA_CHECK(cudaMemcpy(k, src, t.numel * sizeof(float), cudaMemcpyDeviceToDevice));
        if (s == "wte") np.wte = k;
        else if (s == "wpe") np.wpe = k;
        else if (s == "lnf_w") np.lnf_w = k;
        else if (s == "lnf_b") np.lnf_b = k;
        else {
            LayerParams& L = np.layers[l];
            (s == "ln1_w" ? L.ln1_w : s == "ln1_b" ? L.ln1_b : s == "attn_b" ? L.attn_b : s == "attnproj_b" ? L.attnproj_b
             : s == "ln2_w" ? L.ln2_w : s == "ln2_b" ? L.ln2_b : s == "fc_b" ? L.fc_b : L.fcproj_b) = k;
        }
        k += t.numel;
    }
    kernels::float_to_half(w.d_wte_t, h, c.d_model, c.vocab_size, w.lm_ld);
    w.half_lm_head = h;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(w.d_data));
    CUDA_CHECK(cudaFree(w.d_wte_t));
    w.d_data = d_keep;
    w.d_wte_t = nullptr;
    w.params = std::move(np);
    w.bytes = n_half * sizeof(unsigned short) + n_keep * sizeof(float);
}

}  // namespace gpt2
