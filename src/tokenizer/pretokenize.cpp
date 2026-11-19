// Owner: Syed Farhan Ali (F2)
// Hand-written equivalent of GPT-2's pre-tokenizer regex (tiktoken "gpt2" pattern):
//
//     's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//
// The regex engine tries the alternatives left-to-right at each position and takes the first that matches
// (leftmost-first, not longest). We reproduce that order exactly:
//   1. contractions: an apostrophe followed by s|t|re|ve|m|ll|d (lower-case only, like GPT-2)
//   2-4. an optional single ASCII space, then a maximal run of letters / numbers / "other" characters
//   5. \s+(?!\S): a whitespace run that is NOT followed by a non-space. If the run is followed by text, the
//      regex backtracks one character, leaving the last space to attach to the next word (" word").
//   6. \s+: fallback for a single whitespace char directly before text (e.g. "\n" before "Hello").
#include <algorithm>
#include <cstdint>

#include "tokenizer/tokenizer.h"

namespace gpt2 {

namespace {

struct CodepointRange {
    uint32_t lo, hi;
};
#include "tokenizer/unicode_tables.inc"

enum class Cat : uint8_t { Letter, Number, Space, Other };

template <size_t N>
bool in_ranges(const CodepointRange (&table)[N], uint32_t cp) {
    const CodepointRange* end = table + N;
    const CodepointRange* it = std::upper_bound(table, end, cp, [](uint32_t v, const CodepointRange& r) { return v < r.lo; });
    return it != table && cp <= (it - 1)->hi;
}

// Unicode White_Space property (what \s means in tiktoken's Rust regex). Note: Python's str.isspace() differs
// (it also includes U+001C..U+001F), which is exactly why this list is explicit.
bool is_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

Cat classify(uint32_t cp) {
    if (cp < 0x80) {  // ASCII fast path
        if ((cp | 0x20) >= 'a' && (cp | 0x20) <= 'z') return Cat::Letter;
        if (cp >= '0' && cp <= '9') return Cat::Number;
        if (is_space(cp)) return Cat::Space;
        return Cat::Other;
    }
    if (is_space(cp)) return Cat::Space;
    if (in_ranges(kLetterRanges, cp)) return Cat::Letter;
    if (in_ranges(kNumberRanges, cp)) return Cat::Number;
    return Cat::Other;
}

// Decodes one UTF-8 code point starting at s[i]. Invalid/truncated sequences decode as one "byte" (U+FFFD-like,
// classified Other) so arbitrary bytes never crash the tokenizer.
uint32_t decode_utf8(std::string_view s, size_t i, size_t* len) {
    const auto b0 = static_cast<uint8_t>(s[i]);
    int n = b0 < 0x80 ? 1 : (b0 >> 5) == 0x6 ? 2 : (b0 >> 4) == 0xE ? 3 : (b0 >> 3) == 0x1E ? 4 : 0;
    if (n == 0 || i + n > s.size()) { *len = 1; return 0xFFFD; }
    uint32_t cp = n == 1 ? b0 : n == 2 ? (b0 & 0x1F) : n == 3 ? (b0 & 0x0F) : (b0 & 0x07);
    for (int k = 1; k < n; ++k) {
        const auto b = static_cast<uint8_t>(s[i + k]);
        if ((b & 0xC0) != 0x80) { *len = 1; return 0xFFFD; }
        cp = (cp << 6) | (b & 0x3F);
    }
    *len = static_cast<size_t>(n);
    return cp;
}

struct Cp {
    uint32_t cp;
    Cat cat;
    size_t off;  // byte offset in the input
};

}  // namespace

std::vector<std::pair<size_t, size_t>> pretokenize(std::string_view text) {
    std::vector<Cp> cps;
    cps.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        size_t len;
        uint32_t cp = decode_utf8(text, i, &len);
        cps.push_back({cp, classify(cp), i});
        i += len;
    }
    const size_t n = cps.size();
    auto byte_at = [&](size_t k) { return k < n ? cps[k].off : text.size(); };
    auto run_end = [&](size_t k, Cat cat) {  // first index >= k whose category differs
        while (k < n && cps[k].cat == cat) ++k;
        return k;
    };

    std::vector<std::pair<size_t, size_t>> out;
    size_t i = 0;
    while (i < n) {
        size_t end = i;
        const uint32_t c = cps[i].cp;

        // 1. contractions
        if (c == '\'' && i + 1 < n) {
            const uint32_t c1 = cps[i + 1].cp;
            const uint32_t c2 = i + 2 < n ? cps[i + 2].cp : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') end = i + 2;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) end = i + 3;
        }
        // 2-4. optional ASCII space + run of one non-space category
        if (end == i) {
            if (c == ' ' && i + 1 < n && cps[i + 1].cat != Cat::Space) {
                end = run_end(i + 1, cps[i + 1].cat);
            } else if (cps[i].cat != Cat::Space) {
                end = run_end(i, cps[i].cat);
            }
        }
        // 5-6. whitespace
        if (end == i) {
            const size_t j = run_end(i, Cat::Space);
            if (j == n) end = j;               // run reaches end of text
            else if (j - i >= 2) end = j - 1;  // \s+(?!\S): leave the last space for the next chunk
            else end = j;                      // \s+ : single whitespace char before text
        }
        out.emplace_back(byte_at(i), byte_at(end));
        i = end;
    }
    return out;
}

}  // namespace gpt2
