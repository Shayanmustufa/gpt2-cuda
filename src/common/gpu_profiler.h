// Owner: all members (F10)
// Per-kernel time breakdown with CUDA events (--profile). Events bracket each named operation on the (single)
// default stream; times are accumulated per (phase, name), where phase = prefill (T > 1) or decode (T == 1).
// Recording events adds a little overhead, so use --profile for the BREAKDOWN, not for headline tok/s.
#pragma once

#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "common/cuda_check.h"

namespace gpt2 {

class GpuProfiler {
public:
    bool enabled = false;

    ~GpuProfiler() {
        for (auto e : pool_) cudaEventDestroy(e);
    }

    class Scope {
    public:
        Scope(GpuProfiler& p, const char* name) : p_(p.enabled ? &p : nullptr) {
            if (p_) p_->begin(name);
        }
        ~Scope() {
            if (p_) p_->end();
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        GpuProfiler* p_;
    };

    // Call when the device has finished the step (after the token copy).
    void collect(bool decode) {
        if (!enabled) return;
        for (auto& r : pending_) {
            float ms = 0;
            CUDA_CHECK(cudaEventSynchronize(r.b));
            CUDA_CHECK(cudaEventElapsedTime(&ms, r.a, r.b));
            auto& acc = total_[decode][r.name];
            acc.first += ms;
            acc.second += 1;
        }
        pending_.clear();
        used_ = 0;
        steps_[decode] += 1;
    }

    std::string report() const {
        std::string out;
        char line[160];
        for (int dec = 0; dec < 2; ++dec) {
            if (!steps_[dec]) continue;
            double sum = 0;
            for (auto& kv : total_[dec]) sum += kv.second.first;
            std::snprintf(line, sizeof line, "\n[profile] %s: %d step(s), %.3f ms/step in kernels\n",
                          dec ? "decode" : "prefill", steps_[dec], sum / steps_[dec]);
            out += line;
            std::multimap<double, std::string, std::greater<double>> by_time;
            for (auto& kv : total_[dec]) by_time.emplace(kv.second.first, kv.first);
            for (auto& [ms, name] : by_time) {
                const int calls = total_[dec].at(name).second;
                std::snprintf(line, sizeof line, "  %-16s %8.3f ms/step  %5.1f%%  %6.1f ops/step  %8.2f us/op\n",
                              name.c_str(), ms / steps_[dec], 100.0 * ms / sum,
                              static_cast<double>(calls) / steps_[dec], 1000.0 * ms / calls);
                out += line;
            }
        }
        return out;
    }

private:
    struct Rec {
        std::string name;
        cudaEvent_t a, b;
    };
    cudaEvent_t next_event() {
        if (used_ == pool_.size()) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            pool_.push_back(e);
        }
        return pool_[used_++];
    }
    void begin(const char* name) {
        Rec r{name, next_event(), next_event()};
        CUDA_CHECK(cudaEventRecord(r.a));
        pending_.push_back(r);
    }
    void end() { CUDA_CHECK(cudaEventRecord(pending_.back().b)); }

    std::vector<cudaEvent_t> pool_;
    size_t used_ = 0;
    std::vector<Rec> pending_;
    std::map<std::string, std::pair<double, int>> total_[2];
    int steps_[2] = {0, 0};
};

}  // namespace gpt2
