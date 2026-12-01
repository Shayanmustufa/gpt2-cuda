// Owner: Syed Farhan Ali (F1)
#include "loader/weights.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace gpt2 {

namespace {

struct LayerTensor {
    const char* name;
    int64_t a, b;  // shape multipliers of d: {a*d} or {a*d, b*d}; b == 0 means 1-D
};
// File order inside one block. MUST match tools/export_weights.py::LAYER_TENSORS.
constexpr LayerTensor kLayerTensors[] = {
    {"ln1_w", 1, 0},      {"ln1_b", 1, 0},    {"attn_w", 1, 3},   {"attn_b", 3, 0},
    {"attnproj_w", 1, 1}, {"attnproj_b", 1, 0}, {"ln2_w", 1, 0},  {"ln2_b", 1, 0},
    {"fc_w", 1, 4},       {"fc_b", 4, 0},     {"fcproj_w", 4, 1}, {"fcproj_b", 1, 0},
};

int64_t file_size(std::FILE* f) {
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t size = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    int64_t size = static_cast<int64_t>(ftello(f));
    fseeko(f, 0, SEEK_SET);
#endif
    return size;
}

}  // namespace

std::vector<TensorInfo> param_layout(const ModelConfig& c) {
    const int64_t d = c.d_model;
    std::vector<TensorInfo> out;
    size_t offset = 0;
    auto add = [&](std::string name, std::vector<int64_t> shape) {
        size_t n = 1;
        for (int64_t s : shape) n *= static_cast<size_t>(s);
        out.push_back({std::move(name), std::move(shape), offset, n});
        offset += n;
    };
    add("wte", {c.vocab_size, d});
    add("wpe", {c.n_ctx, d});
    for (int l = 0; l < c.n_layer; ++l) {
        for (const auto& t : kLayerTensors) {
            std::string name = "h" + std::to_string(l) + "." + t.name;
            if (t.b == 0) add(name, {t.a * d});
            else add(name, {t.a * d, t.b * d});
        }
    }
    add("lnf_w", {d});
    add("lnf_b", {d});
    return out;
}

size_t total_params(const ModelConfig& c) {
    const size_t d = c.d_model;
    const size_t per_layer = 2 * d + (d * 3 * d + 3 * d) + (d * d + d) + 2 * d + (d * 4 * d + 4 * d) + (4 * d * d + d);
    return static_cast<size_t>(c.vocab_size) * d + static_cast<size_t>(c.n_ctx) * d + c.n_layer * per_layer + 2 * d;
}

ParamPtrs bind_params(const ModelConfig& c, const float* base) {
    ParamPtrs p;
    const size_t d = c.d_model;
    const float* ptr = base;
    auto take = [&](size_t n) { const float* r = ptr; ptr += n; return r; };
    p.wte = take(static_cast<size_t>(c.vocab_size) * d);
    p.wpe = take(static_cast<size_t>(c.n_ctx) * d);
    p.layers.resize(c.n_layer);
    for (auto& L : p.layers) {
        L.ln1_w = take(d);
        L.ln1_b = take(d);
        L.attn_w = take(d * 3 * d);
        L.attn_b = take(3 * d);
        L.attnproj_w = take(d * d);
        L.attnproj_b = take(d);
        L.ln2_w = take(d);
        L.ln2_b = take(d);
        L.fc_w = take(d * 4 * d);
        L.fc_b = take(4 * d);
        L.fcproj_w = take(4 * d * d);
        L.fcproj_b = take(d);
    }
    p.lnf_w = take(d);
    p.lnf_b = take(d);
    if (static_cast<size_t>(ptr - base) != total_params(c)) throw std::logic_error("bind_params: layout mismatch");
    return p;
}

std::FILE* open_weights_payload(const std::string& path, ModelConfig* cfg_out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open weights file: " + path);
    const int64_t size = file_size(f);
    int32_t h[kHeaderInts];
    if (std::fread(h, sizeof(int32_t), kHeaderInts, f) != static_cast<size_t>(kHeaderInts)) {
        std::fclose(f);
        throw std::runtime_error("weights file too short for header: " + path);
    }
    auto fail = [&](const std::string& why) {
        std::fclose(f);
        throw std::runtime_error(path + ": " + why);
    };
    if (h[0] != kWeightsMagic) fail("bad magic (not a GPT-2 weight file)");
    if (h[1] != kWeightsVersion) fail("unsupported version " + std::to_string(h[1]));
    if (h[7] != 0) fail("unsupported dtype " + std::to_string(h[7]) + " (only fp32)");
    ModelConfig c;
    c.n_layer = h[2];
    c.n_head = h[3];
    c.d_model = h[4];
    c.n_ctx = h[5];
    c.vocab_size = h[6];
    std::memcpy(&c.ln_eps, &h[10], sizeof(float));
    if (c.n_layer <= 0 || c.n_head <= 0 || c.d_model <= 0 || c.n_ctx <= 0 || c.vocab_size <= 0 ||
        c.d_model % c.n_head != 0)
        fail("invalid config in header");
    const uint64_t nparams = static_cast<uint32_t>(h[8]) | (static_cast<uint64_t>(h[9]) << 32);
    if (nparams != total_params(c)) fail("param count in header does not match config");
    const int64_t expected = static_cast<int64_t>(kHeaderBytes + nparams * sizeof(float));
    if (size != expected)
        fail("file size " + std::to_string(size) + " != expected " + std::to_string(expected));
    *cfg_out = c;
    return f;
}

ModelConfig read_header(const std::string& path) {
    ModelConfig c;
    std::fclose(open_weights_payload(path, &c));
    return c;
}

HostWeights load_host_weights(const std::string& path) {
    HostWeights w;
    std::FILE* f = open_weights_payload(path, &w.cfg);
    w.data.resize(total_params(w.cfg));
    const size_t chunk = size_t(16) << 20;  // read directly into place, 64 MB at a time
    for (size_t done = 0; done < w.data.size();) {
        size_t n = std::min(chunk, w.data.size() - done);
        if (std::fread(w.data.data() + done, sizeof(float), n, f) != n) {
            std::fclose(f);
            throw std::runtime_error("short read in " + path);
        }
        done += n;
    }
    std::fclose(f);
    w.params = bind_params(w.cfg, w.data.data());
    return w;
}

}  // namespace gpt2
