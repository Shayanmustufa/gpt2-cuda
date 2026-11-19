// Owner: Syed Farhan Ali (F2)
// GPT-2 byte-level BPE tokenizer, fully in C++ (decision Q14). Bit-exact with tiktoken's "gpt2" encoding.
//
// encode(text):
//   1. pre-tokenize: split UTF-8 text into chunks with GPT-2's pattern (hand-written, no regex library)
//        's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//   2. BPE each chunk: start from one token per byte, repeatedly merge the adjacent pair with the lowest
//      merge rank (rank == merged token id for GPT-2) until no pair is mergeable.
// decode(ids): concatenate each token's raw bytes.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gpt2 {

// Byte spans [begin, end) of the pre-tokenizer chunks. Exposed for testing.
std::vector<std::pair<size_t, size_t>> pretokenize(std::string_view utf8);

class Tokenizer {
public:
    // Loads models/bin/gpt2-tokenizer.bin. Throws std::runtime_error on failure.
    explicit Tokenizer(const std::string& path);

    // Plain text -> ids. "<|endoftext|>" in the text is treated as ordinary text (= tiktoken encode_ordinary).
    std::vector<int> encode(std::string_view utf8) const;
    // Same, but the literal "<|endoftext|>" becomes the special EOT token (= tiktoken encode(allowed_special=all)).
    std::vector<int> encode_with_special(std::string_view utf8) const;

    std::string decode(const std::vector<int>& ids) const;
    const std::string& token_bytes(int id) const { return vocab_.at(static_cast<size_t>(id)); }

    int vocab_size() const { return static_cast<int>(vocab_.size()); }
    int eot_id() const { return eot_id_; }

private:
    void bpe(std::string_view chunk, std::vector<int>& out) const;
    static uint64_t pair_key(int a, int b) { return (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b); }

    std::vector<std::string> vocab_;                // id -> raw bytes
    std::unordered_map<uint64_t, int> merges_;      // (left, right) -> merged id (== rank)
    int byte_token_[256] = {};                      // byte value -> its single-byte token id
    int eot_id_ = -1;
};

// Streams decoded token bytes to a FILE, holding back incomplete UTF-8 sequences so a multi-byte character
// split across two tokens is never printed half-way (the Windows console would show garbage).
class Utf8Streamer {
public:
    explicit Utf8Streamer(std::FILE* out) : out_(out) {}
    void write(const std::string& bytes);
    void flush();  // emits any remaining bytes (even if incomplete)

private:
    std::FILE* out_;
    std::string pending_;
};

}  // namespace gpt2
