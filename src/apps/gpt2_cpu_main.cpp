// Owner: Shayan Mustafa (F8)
// gpt2_cpu.exe (serial) / gpt2_cpu_omp.exe (OpenMP, Phase 6): text generation on the CPU.
//   gpt2_cpu.exe --model small --prompt "Once upon a time" --max-new 50 --temperature 0.8
//   gpt2_cpu.exe --ids 464,2068 --dump verify/out/x        (verification forward pass)
#include <cstdio>

#include "apps/cli_runner.h"
#include "common/cli_utf8.h"
#include "common/timer.h"
#include "cpu/cpu_model.h"
#include "loader/weights.h"

#ifdef _OPENMP
#include <omp.h>
#endif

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
#ifdef _OPENMP
        if (args.threads > 0) omp_set_num_threads(args.threads);
#endif
        WallTimer load_timer;
        HostWeights weights = load_host_weights(args.model);
        Tokenizer tok(args.tokenizer);
        const double load_ms = load_timer.elapsed_ms();
        cpu::CpuModel model(weights);
        return run_cli(model, tok, args, load_ms);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
