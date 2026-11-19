// Owner: Shayan Mustafa (F7)
// Host-side RNG for sampling (decision Q22). One uniform number per generated token is drawn on the HOST and
// passed to the sampler (CPU function or GPU kernel), so CPU and GPU backends see the identical random stream
// for the same --seed.
#pragma once

#include <cstdint>

namespace gpt2 {

// xorshift64* (Vigna 2016): tiny, fast, good enough statistical quality for sampling.
class Rng {
public:
    explicit Rng(uint64_t seed) : state_(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() {
        state_ ^= state_ >> 12;
        state_ ^= state_ << 25;
        state_ ^= state_ >> 27;
        return state_ * 0x2545F4914F6CDD1Dull;
    }
    // Uniform float in [0, 1) with 24 random bits (exactly representable in float32).
    float uniform() { return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f); }

private:
    uint64_t state_;
};

}  // namespace gpt2
