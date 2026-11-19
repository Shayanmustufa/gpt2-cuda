// Owner: shared (all members)
// Wall-clock timer for host code (CPU baselines, end-to-end timings).
// GPU kernels are timed with CUDA events instead (see src/common/gpu_timer.h).
#pragma once

#include <chrono>

class WallTimer {
public:
    WallTimer() : start_(Clock::now()) {}
    void reset() { start_ = Clock::now(); }
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_;
};
