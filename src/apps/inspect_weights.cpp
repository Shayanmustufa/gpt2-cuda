// Owner: Syed Farhan Ali (F1)
// inspect_weights.exe — loader verification (Phase 1 acceptance):
//   1. header/config + layout summary
//   2. host load: per-tensor checksums vs <model>.checksums.txt written by tools/export_weights.py
//      (count, float64 sum, float64 |sum|, exact bit patterns of first and last element)
//   3. --gpu: stream to GPU, copy back and compare bit-for-bit with the host copy; check the GPU transpose
//      of wte against a CPU transpose (must be bit-exact: a transpose only moves data)
// Usage: inspect_weights.exe <model.bin> [--gpu]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/cuda_check.h"
#include "common/timer.h"
#include "loader/device_weights.h"
#include "loader/weights.h"

namespace {

struct Checksum {
    size_t numel;
    double sum, abs_sum;
    uint32_t first_bits, last_bits;
};

std::unordered_map<std::string, Checksum> read_checksums(const std::string& path) {
    std::unordered_map<std::string, Checksum> out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open checksum file " + path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string name, first, last;
        Checksum c{};
        ss >> name >> c.numel >> c.sum >> c.abs_sum >> first >> last;
        c.first_bits = static_cast<uint32_t>(std::stoul(first, nullptr, 16));
        c.last_bits = static_cast<uint32_t>(std::stoul(last, nullptr, 16));
        out[name] = c;
    }
    return out;
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: inspect_weights.exe <model.bin> [--gpu]\n");
        return 1;
    }
    const std::string path = argv[1];
    const bool gpu = argc > 2 && std::string(argv[2]) == "--gpu";
    try {
        WallTimer t;
        gpt2::HostWeights hw = gpt2::load_host_weights(path);
        const double load_ms = t.elapsed_ms();
        const auto& c = hw.cfg;
        const auto layout = gpt2::param_layout(c);
        std::printf("%s\n  n_layer=%d n_head=%d d_model=%d head_dim=%d n_ctx=%d vocab=%d eps=%g\n", path.c_str(),
                    c.n_layer, c.n_head, c.d_model, c.head_dim(), c.n_ctx, c.vocab_size, c.ln_eps);
        std::printf("  %zu tensors, %zu params (%.3f GB), host load %.0f ms (%.2f GB/s)\n", layout.size(),
                    hw.data.size(), hw.data.size() * 4 / 1e9, load_ms, hw.data.size() * 4 / 1e6 / load_ms);

        // ---- checksums
        std::string ck_path = path.substr(0, path.size() - 4) + ".checksums.txt";
        auto expected = read_checksums(ck_path);
        int bad = 0;
        for (const auto& ti : layout) {
            auto it = expected.find(ti.name);
            if (it == expected.end()) { std::printf("  MISSING checksum for %s\n", ti.name.c_str()); ++bad; continue; }
            const float* p = hw.data.data() + ti.offset;
            double sum = 0, abs_sum = 0;
            for (size_t i = 0; i < ti.numel; ++i) { sum += p[i]; abs_sum += std::fabs(p[i]); }
            const Checksum& e = it->second;
            // float64 sums of the same values in a different order agree to ~1e-12 relative
            const bool ok = e.numel == ti.numel && bits(p[0]) == e.first_bits && bits(p[ti.numel - 1]) == e.last_bits &&
                            std::fabs(sum - e.sum) <= 1e-9 * e.abs_sum + 1e-9 &&
                            std::fabs(abs_sum - e.abs_sum) <= 1e-9 * e.abs_sum + 1e-9;
            if (!ok && ++bad <= 5) std::printf("  CHECKSUM MISMATCH %s (sum %.17g vs %.17g)\n", ti.name.c_str(), sum, e.sum);
        }
        std::printf("  checksums: %zu/%zu tensors match %s\n", layout.size() - bad, layout.size(), bad ? "FAIL" : "OK");

        // ---- GPU upload + transpose
        bool gpu_ok = true;
        if (gpu) {
            gpt2::DeviceWeights dw = gpt2::load_device_weights(path);
            std::printf("  gpu: %.3f GB allocated (incl. wte^T), disk->GPU %.0f ms (%.2f GB/s)\n", dw.bytes / 1e9,
                        dw.upload_ms, total_params(c) * 4 / 1e6 / dw.upload_ms);
            std::vector<float> back(hw.data.size());
            CUDA_CHECK(cudaMemcpy(back.data(), dw.d_data, back.size() * 4, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(back.data(), hw.data.data(), back.size() * 4) == 0;
            std::printf("  gpu round-trip: %s\n", same ? "bit-exact OK" : "MISMATCH FAIL");

            const int V = c.vocab_size, d = c.d_model;
            std::vector<float> wte_t(static_cast<size_t>(V) * d);
            CUDA_CHECK(cudaMemcpy(wte_t.data(), dw.d_wte_t, wte_t.size() * 4, cudaMemcpyDeviceToHost));
            size_t tbad = 0;
            for (int r = 0; r < V; ++r)
                for (int col = 0; col < d; ++col)
                    tbad += bits(wte_t[static_cast<size_t>(col) * V + r]) != bits(hw.params.wte[static_cast<size_t>(r) * d + col]);
            std::printf("  wte transpose [%d,%d]->[%d,%d]: %s (%zu mismatches)\n", V, d, d, V, tbad ? "FAIL" : "bit-exact OK", tbad);
            gpu_ok = same && tbad == 0;
        }
        const bool pass = bad == 0 && gpu_ok;
        std::printf("%s\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
