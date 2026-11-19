// Owner: shared (Phase 0)
// Toolchain smoke test: prints device properties and runs a trivial kernel, checking the result on the host.
#include <cmath>
#include <cstdio>
#include <vector>

#include "common/cuda_check.h"

__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    int mem_clock_khz = 0, bus_width = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, device));
    double peak_bw = 2.0 * mem_clock_khz * 1e3 * (bus_width / 8.0) / 1e9;  // DDR: 2 transfers / clock

    std::printf("Device       : %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("SMs          : %d\n", prop.multiProcessorCount);
    std::printf("Global mem   : %.1f GB\n", prop.totalGlobalMem / 1e9);
    std::printf("L2 cache     : %.1f MB\n", prop.l2CacheSize / 1048576.0);
    std::printf("Smem / block : %zu KB (opt-in max %zu KB)\n", prop.sharedMemPerBlock / 1024,
                prop.sharedMemPerBlockOptin / 1024);
    std::printf("Peak DRAM BW : %.1f GB/s (theoretical)\n", peak_bw);

    const int n = 1 << 20;
    std::vector<float> ha(n), hb(n), hc(n);
    for (int i = 0; i < n; ++i) { ha[i] = 0.5f * i; hb[i] = 2.0f; }
    float *da, *db, *dc;
    CUDA_CHECK(cudaMalloc(&da, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&db, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dc, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(da, ha.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, hb.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    vector_add<<<ceil_div(n, 256), 256>>>(da, db, dc, n);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpy(hc.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost));
    int errors = 0;
    for (int i = 0; i < n; ++i) errors += (hc[i] != ha[i] + hb[i]);
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dc));
    std::printf("vector_add   : %s (%d mismatches)\n", errors == 0 ? "PASS" : "FAIL", errors);
    return errors == 0 ? 0 : 1;
}
