// Owner: shared (all members)
// Command-line options shared by gpt2_cpu.exe / gpt2_cpu_omp.exe / gpt2.exe (docs/05-plan.md §4.5).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/sampling_params.h"

namespace gpt2 {

struct CliArgs {
    std::string model = "models/bin/gpt2-small.bin";
    std::string tokenizer = "models/bin/gpt2-tokenizer.bin";
    std::string prompt;            // --prompt / --prompt-file
    std::vector<int> ids;          // --ids 1,2,3 (overrides prompt)
    int max_new = 64;
    bool ignore_eot = false;
    SamplingParams sampling;
    std::string dump_dir;          // --dump DIR: verification forward pass only
    int threads = 0;               // OpenMP threads (0 = default)
    bool quiet = false;            // don't stream text
    int repeat = 1;                // run the same generation N times in this process (benchmarks)
    bool json = false;             // print one machine-readable JSON line with results
    std::string matmul = "tiled_regk";  // GPU only: naive | tiled | tiled_reg | tiled_regk | cublas
    std::string attention = "fused";   // GPU only: unfused | fused
    bool fuse = true;                  // GPU only: fused linear epilogues (tiled_reg / tiled_regk)
    bool profile = false;              // GPU only: per-kernel time breakdown
    std::string dtype = "fp32";        // GPU only: fp32 | fp16 (weights + KV cache) | fp16w (weights only); arithmetic is FP32
    std::string dump_only;             // with --dump: write only this tensor
};

inline void print_usage(const char* exe) {
    std::fprintf(stderr,
        "usage: %s [options]\n"
        "  --model PATH|small|medium|large|xl   weights (default models/bin/gpt2-small.bin)\n"
        "  --tokenizer PATH                     (default models/bin/gpt2-tokenizer.bin)\n"
        "  --prompt TEXT | --prompt-file PATH | --ids 1,2,3\n"
        "  --max-new N            tokens to generate (default 64)\n"
        "  --greedy               argmax decoding\n"
        "  --temperature F        (default 1.0)\n"
        "  --top-k K              (default 40; 0 = full vocabulary)\n"
        "  --seed S               (default 42)\n"
        "  --ignore-eot           keep generating after <|endoftext|>\n"
        "  --dump DIR             dump every intermediate tensor of one forward pass (verification)\n"
        "  --threads N            OpenMP threads (OpenMP build only)\n"
        "  --matmul naive|tiled|tiled_reg|tiled_regk|cublas   GPU matmul/GEMV kernels (default tiled_regk)\n"
        "  --attention unfused|fused   GPU attention kernels (default fused)\n"
        "  --no-fuse              separate bias/GELU/residual kernels instead of fused epilogues (GPU)\n"
        "  --dtype fp32|fp16|fp16w   storage: fp16 = weights + KV cache, fp16w = weights only (GPU)\n"
        "  --dump-only NAME       with --dump: write only tensor NAME (e.g. logits)\n"
        "  --profile              per-kernel GPU time breakdown\n"
        "  --quiet                don't print generated text\n"
        "  --repeat N             repeat the generation N times in one process (one JSON line each)\n"
        "  --json                 print a JSON result line\n", exe);
}

inline std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(std::stoi(item));
    return out;
}

// args[0] is the program name. Throws std::invalid_argument on bad input.
inline CliArgs parse_args(const std::vector<std::string>& args) {
    CliArgs a;
    auto need = [&](size_t& i) -> const std::string& {
        if (i + 1 >= args.size()) throw std::invalid_argument("missing value for " + args[i]);
        return args[++i];
    };
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& k = args[i];
        if (k == "--model") {
            a.model = need(i);
            if (a.model == "small" || a.model == "medium" || a.model == "large" || a.model == "xl")
                a.model = "models/bin/gpt2-" + a.model + ".bin";
        } else if (k == "--tokenizer") a.tokenizer = need(i);
        else if (k == "--prompt") a.prompt = need(i);
        else if (k == "--prompt-file") {
            std::ifstream f(need(i), std::ios::binary);
            if (!f) throw std::invalid_argument("cannot read prompt file " + args[i]);
            a.prompt.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            // Windows editors and PowerShell 5 write a UTF-8 byte-order mark; it is not part of the prompt.
            if (a.prompt.compare(0, 3, "\xEF\xBB\xBF") == 0) a.prompt.erase(0, 3);
            // Same for the single line break text files end with ("...is\r\n" would change what the model predicts).
            if (!a.prompt.empty() && a.prompt.back() == '\n') a.prompt.pop_back();
            if (!a.prompt.empty() && a.prompt.back() == '\r') a.prompt.pop_back();
        } else if (k == "--ids") a.ids = parse_ids(need(i));
        else if (k == "--max-new") a.max_new = std::stoi(need(i));
        else if (k == "--greedy") a.sampling.greedy = true;
        else if (k == "--temperature") a.sampling.temperature = std::stof(need(i));
        else if (k == "--top-k") a.sampling.top_k = std::stoi(need(i));
        else if (k == "--seed") a.sampling.seed = std::stoull(need(i));
        else if (k == "--ignore-eot") a.ignore_eot = true;
        else if (k == "--dump") a.dump_dir = need(i);
        else if (k == "--threads") a.threads = std::stoi(need(i));
        else if (k == "--matmul") a.matmul = need(i);
        else if (k == "--attention") a.attention = need(i);
        else if (k == "--no-fuse") a.fuse = false;
        else if (k == "--profile") a.profile = true;
        else if (k == "--dtype") a.dtype = need(i);
        else if (k == "--dump-only") a.dump_only = need(i);
        else if (k == "--quiet") a.quiet = true;
        else if (k == "--repeat") a.repeat = std::stoi(need(i));
        else if (k == "--json") a.json = true;
        else throw std::invalid_argument("unknown option " + k);
    }
    if (a.prompt.empty() && a.ids.empty()) throw std::invalid_argument("need --prompt, --prompt-file or --ids");
    if (a.max_new < 0) throw std::invalid_argument("--max-new must be >= 0");
    return a;
}

}  // namespace gpt2
