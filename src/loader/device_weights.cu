// Owner: Syed Farhan Ali (F1)
#include "loader/device_weights.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "common/cuda_check.h"
#include "common/timer.h"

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
        std::swap(bytes, o.bytes);
        std::swap(upload_ms, o.upload_ms);
    }
    return *this;
}

DeviceWeights::~DeviceWeights() {
    if (d_data) cudaFree(d_data);
    if (d_wte_t) cudaFree(d_wte_t);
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

}  // namespace gpt2
