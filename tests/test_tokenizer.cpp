// Owner: Syed Farhan Ali (F2, F9)
// Differential test: our C++ tokenizer vs tiktoken ground truth (tests/data/tokenizer_cases.bin).
// Checks, for every case: encode(text) == tiktoken ids, and decode(ids) == text (exact bytes).
// Usage: test_tokenizer.exe [tokenizer.bin] [cases.bin]
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/timer.h"
#include "tokenizer/tokenizer.h"

namespace {

std::string escape(const std::string& s, size_t max_len = 60) {
    std::string out;
    for (unsigned char c : s.substr(0, max_len)) {
        if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\r') out += "\\r";
        else if (c < 0x20 || c == 0x7f) { char buf[8]; std::snprintf(buf, sizeof buf, "\\x%02x", c); out += buf; }
        else out += static_cast<char>(c);
    }
    return s.size() > max_len ? out + "..." : out;
}

void print_ids(const char* label, const std::vector<int>& ids) {
    std::printf("    %s (%zu):", label, ids.size());
    for (size_t i = 0; i < ids.size() && i < 24; ++i) std::printf(" %d", ids[i]);
    std::printf(ids.size() > 24 ? " ...\n" : "\n");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tok_path = argc > 1 ? argv[1] : "models/bin/gpt2-tokenizer.bin";
    const std::string cases_path = argc > 2 ? argv[2] : "tests/data/tokenizer_cases.bin";
    try {
        gpt2::Tokenizer tok(tok_path);
        std::FILE* f = std::fopen(cases_path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + cases_path + " (run tools/gen_tokenizer_cases.py)");
        int32_t hdr[2];
        if (std::fread(hdr, 4, 2, f) != 2 || hdr[0] != 0x31434B54) throw std::runtime_error("bad cases file");

        int n_fail_enc = 0, n_fail_dec = 0;
        size_t n_tokens = 0, n_bytes = 0;
        double enc_ms = 0;
        for (int c = 0; c < hdr[1]; ++c) {
            uint32_t len, n_ids;
            if (std::fread(&len, 4, 1, f) != 1) throw std::runtime_error("truncated cases file");
            std::string text(len, '\0');
            if (len && std::fread(text.data(), 1, len, f) != len) throw std::runtime_error("truncated cases file");
            if (std::fread(&n_ids, 4, 1, f) != 1) throw std::runtime_error("truncated cases file");
            std::vector<int> expected(n_ids);
            if (n_ids && std::fread(expected.data(), 4, n_ids, f) != n_ids) throw std::runtime_error("truncated");

            WallTimer t;
            std::vector<int> got = tok.encode(text);
            enc_ms += t.elapsed_ms();
            n_tokens += expected.size();
            n_bytes += text.size();
            if (got != expected) {
                if (++n_fail_enc <= 10) {
                    std::printf("  ENCODE MISMATCH case %d: \"%s\"\n", c, escape(text).c_str());
                    print_ids("expected", expected);
                    print_ids("got     ", got);
                }
            }
            if (tok.decode(expected) != text) {
                if (++n_fail_dec <= 10) std::printf("  DECODE MISMATCH case %d: \"%s\"\n", c, escape(text).c_str());
            }
        }
        std::fclose(f);

        // encode_with_special: the literal "<|endoftext|>" must become the EOT id.
        const std::vector<int> sp = tok.encode_with_special("a<|endoftext|>b");
        const bool special_ok = sp.size() == 3 && sp[1] == tok.eot_id();

        std::printf("cases: %d | tokens: %zu | bytes: %zu | encode: %.1f ms (%.1f MB/s)\n", hdr[1], n_tokens,
                    n_bytes, enc_ms, n_bytes / 1e3 / (enc_ms > 0 ? enc_ms : 1));
        std::printf("encode mismatches: %d | decode mismatches: %d | special-token test: %s\n", n_fail_enc,
                    n_fail_dec, special_ok ? "ok" : "FAIL");
        const bool pass = n_fail_enc == 0 && n_fail_dec == 0 && special_ok;
        std::printf("%s\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
