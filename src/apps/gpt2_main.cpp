// Owner: Saad Hussain (F6)
// gpt2.exe — GPU inference engine CLI (same options as gpt2_cpu.exe, see common/args.h).
// PHASE 4: supports --dump (full GPU verification forward pass). Generation: Phase 5.
#include <cstdio>
#include <string>

#include "common/args.h"
#include "common/cli_utf8.h"
#include "common/cuda_check.h"
#include "engine/gpu_model.h"
#include "tokenizer/tokenizer.h"

using namespace gpt2;

int main(int argc, char** argv) {
    enable_utf8_console();
    CliArgs args;
    try {
        args = parse_args(utf8_args(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        print_usage(argv[0]);
        return 1;
    }
    try {
        GpuOptions opt;
        opt.matmul = kernels::parse_matmul_impl(args.matmul);
        GpuModel model(args.model, opt);
        Tokenizer tok(args.tokenizer);
        const std::vector<int> prompt = args.ids.empty() ? tok.encode(args.prompt) : args.ids;
        std::fprintf(stderr, "[%s] %s: %.2f GB on GPU, loaded in %.0f ms | prompt %zu tokens\n", model.name().c_str(),
                     args.model.c_str(), model.weights().bytes / 1e9, model.weights().upload_ms, prompt.size());

        if (!args.dump_dir.empty()) {
            Dumper dumper(args.dump_dir);
            model.dump_forward(prompt.data(), static_cast<int>(prompt.size()), dumper);
            std::fprintf(stderr, "dumped forward pass to %s\n", args.dump_dir.c_str());
            return 0;
        }
        std::fprintf(stderr, "error: GPU text generation arrives in Phase 5 (use --dump, or gpt2_cpu.exe)\n");
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
