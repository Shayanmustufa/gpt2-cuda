// Owner: Syed Farhan Ali (F2)
#include "tokenizer/tokenizer.h"

#include <climits>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace gpt2 {

namespace {
constexpr int32_t kTokMagic = 0x32455042;  // "BPE2"
constexpr int32_t kTokVersion = 1;
constexpr std::string_view kEotText = "<|endoftext|>";
}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open tokenizer file: " + path);
    auto fail = [&](const std::string& why) {
        std::fclose(f);
        throw std::runtime_error(path + ": " + why);
    };
    int32_t h[8];
    if (std::fread(h, sizeof(int32_t), 8, f) != 8) fail("truncated header");
    if (h[0] != kTokMagic) fail("bad magic (not a tokenizer file)");
    if (h[1] != kTokVersion) fail("unsupported version");
    const int vocab_size = h[2], n_merges = h[3];
    eot_id_ = h[4];

    vocab_.resize(static_cast<size_t>(vocab_size));
    for (auto& tok : vocab_) {
        uint8_t len;
        if (std::fread(&len, 1, 1, f) != 1) fail("truncated vocab");
        tok.resize(len);
        if (len && std::fread(tok.data(), 1, len, f) != len) fail("truncated vocab");
    }
    merges_.reserve(static_cast<size_t>(n_merges) * 2);
    for (int i = 0; i < n_merges; ++i) {
        int32_t m[3];
        if (std::fread(m, sizeof(int32_t), 3, f) != 3) fail("truncated merges");
        merges_.emplace(pair_key(m[0], m[1]), m[2]);
    }
    std::fclose(f);

    std::memset(byte_token_, -1, sizeof(byte_token_));
    for (int id = 0; id < vocab_size; ++id)
        if (vocab_[id].size() == 1) byte_token_[static_cast<uint8_t>(vocab_[id][0])] = id;
    for (int b = 0; b < 256; ++b)
        if (byte_token_[b] < 0) throw std::runtime_error(path + ": missing single-byte token");
}

void Tokenizer::bpe(std::string_view chunk, std::vector<int>& out) const {
    std::vector<int> parts;
    parts.reserve(chunk.size());
    for (char ch : chunk) parts.push_back(byte_token_[static_cast<uint8_t>(ch)]);
    // Repeatedly merge the adjacent pair with the lowest rank (leftmost on ties). A merge can only create
    // pairs with HIGHER rank (a token is always created after its parts), so this equals GPT-2's reference BPE.
    while (parts.size() > 1) {
        int best_rank = INT_MAX;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            auto it = merges_.find(pair_key(parts[i], parts[i + 1]));
            if (it != merges_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_rank == INT_MAX) break;
        parts[best_i] = best_rank;  // rank == merged token id
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_i) + 1);
    }
    out.insert(out.end(), parts.begin(), parts.end());
}

std::vector<int> Tokenizer::encode(std::string_view text) const {
    std::vector<int> ids;
    ids.reserve(text.size() / 3 + 1);
    for (auto [b, e] : pretokenize(text)) bpe(text.substr(b, e - b), ids);
    return ids;
}

std::vector<int> Tokenizer::encode_with_special(std::string_view text) const {
    std::vector<int> ids;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t hit = text.find(kEotText, pos);
        std::string_view piece = text.substr(pos, hit == std::string_view::npos ? std::string_view::npos : hit - pos);
        for (auto [b, e] : pretokenize(piece)) bpe(piece.substr(b, e - b), ids);
        if (hit == std::string_view::npos) break;
        ids.push_back(eot_id_);
        pos = hit + kEotText.size();
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string s;
    for (int id : ids) s += vocab_.at(static_cast<size_t>(id));
    return s;
}

void Utf8Streamer::write(const std::string& bytes) {
    pending_ += bytes;
    // Find the longest prefix that ends on a complete UTF-8 character.
    size_t cut = pending_.size();
    for (size_t back = 1; back <= 3 && back <= pending_.size(); ++back) {
        const auto b = static_cast<uint8_t>(pending_[pending_.size() - back]);
        if ((b & 0xC0) == 0x80) continue;  // continuation byte: keep looking for the lead byte
        const size_t need = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
        if (need > back) cut = pending_.size() - back;  // lead byte whose sequence is not complete yet
        break;
    }
    if (cut > 0) {
        std::fwrite(pending_.data(), 1, cut, out_);
        std::fflush(out_);
        pending_.erase(0, cut);
    }
}

void Utf8Streamer::flush() {
    if (!pending_.empty()) std::fwrite(pending_.data(), 1, pending_.size(), out_);
    pending_.clear();
    std::fflush(out_);
}

}  // namespace gpt2
