// Owner: Syed Farhan Ali (F9)
// Tensor dumper for layer-by-layer verification against PyTorch (docs/05-plan.md §3.3).
// Each tensor is written as raw little-endian FP32 to <dir>/<name>.bin and listed in <dir>/manifest.txt
// as "<name> <dim0> <dim1> ...". verify/dump_reference.py writes the PyTorch side in the same format and
// verify/compare.py compares the two directories.
#pragma once

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpt2 {

class Dumper {
public:
    // only: if not empty, every other tensor is ignored
    explicit Dumper(std::string dir, std::string only = {}) : dir_(std::move(dir)), only_(std::move(only)) {
        std::filesystem::create_directories(dir_);
        manifest_ = std::fopen((dir_ + "/manifest.txt").c_str(), "w");
        if (!manifest_) throw std::runtime_error("cannot create " + dir_ + "/manifest.txt");
    }
    ~Dumper() {
        if (manifest_) std::fclose(manifest_);
    }
    Dumper(const Dumper&) = delete;
    Dumper& operator=(const Dumper&) = delete;

    bool wants(const std::string& name) const { return only_.empty() || only_ == name; }

    // `data` must be HOST memory holding prod(shape) floats.
    void dump(const std::string& name, const float* data, const std::vector<int>& shape) {
        if (!wants(name)) return;
        size_t n = 1;
        for (int s : shape) n *= static_cast<size_t>(s);
        std::FILE* f = std::fopen((dir_ + "/" + name + ".bin").c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write dump " + name);
        std::fwrite(data, sizeof(float), n, f);
        std::fclose(f);
        std::fprintf(manifest_, "%s", name.c_str());
        for (int s : shape) std::fprintf(manifest_, " %d", s);
        std::fprintf(manifest_, "\n");
        std::fflush(manifest_);
    }

private:
    std::string dir_, only_;
    std::FILE* manifest_ = nullptr;
};

}  // namespace gpt2
