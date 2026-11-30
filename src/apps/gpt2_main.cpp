// Owner: Saad Hussain (F6)
// gpt2.exe — GPU inference engine CLI (same options as gpt2_cpu.exe, see common/args.h).
//   gpt2.exe --model small --prompt "Once upon a time" --max-new 100 --temperature 0.8 --top-k 40
//   gpt2.exe --model xl --prompt-file p.txt --greedy --json
//   gpt2.exe --ids 464,2068 --dump verify/out/x            (verification forward pass)
#include <cstdio>
#include <stdexcept>

#include "apps/cli_runner.h"
#include "common/cli_utf8.h"
#include "common/timer.h"
#include "engine/gpu_model.h"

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
        if (args.attention != "fused" && args.attention != "unfused")
            throw std::invalid_argument("--attention must be unfused or fused");
        opt.fused_attention = args.attention == "fused";
        opt.fuse_linear = args.fuse;
        opt.profile = args.profile;
        if (args.dtype != "fp32" && args.dtype != "fp16" && args.dtype != "fp16w")
            throw std::invalid_argument("--dtype must be fp32, fp16 or fp16w");
        opt.fp16 = args.dtype != "fp32";
        opt.fp16_kv = args.dtype == "fp16";
        WallTimer load_timer;
        GpuModel model(args.model, opt);
        Tokenizer tok(args.tokenizer);
        const double load_ms = load_timer.elapsed_ms();
        return run_cli(model, tok, args, load_ms);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
