// Owner: Shayan Mustafa (F8)
// gpt2_cpu.exe (serial) / gpt2_cpu_omp.exe (OpenMP, Phase 6): text generation on the CPU.
//   gpt2_cpu.exe --model small --prompt "Once upon a time" --max-new 50 --temperature 0.8
//   gpt2_cpu.exe --ids 464,2068 --dump verify/out/x        (verification forward pass)
#include <cstdio>
#include <string>

#include "common/args.h"
#include "common/cli_utf8.h"
#include "common/json_util.h"
#include "common/timer.h"
#include "cpu/cpu_model.h"
#include "engine/generate.h"
#include "loader/weights.h"
#include "tokenizer/tokenizer.h"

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

        const std::vector<int> prompt = args.ids.empty() ? tok.encode(args.prompt) : args.ids;

        if (!args.dump_dir.empty()) {
            Dumper dumper(args.dump_dir);
            WallTimer t;
            model.dump_forward(prompt.data(), static_cast<int>(prompt.size()), dumper);
            std::fprintf(stderr, "dumped forward pass of %zu tokens to %s (%.0f ms)\n", prompt.size(),
                         args.dump_dir.c_str(), t.elapsed_ms());
            return 0;
        }

        GenerateOptions opt;
        opt.max_new_tokens = args.max_new;
        opt.stop_at_eot = !args.ignore_eot;
        opt.eot_id = tok.eot_id();
        opt.sampling = args.sampling;

        Utf8Streamer out(stdout);
        if (!args.quiet) {
            out.write(tok.decode(prompt));
        }
        GenerateResult r = generate(model, prompt, opt, [&](int id) {
            if (!args.quiet) out.write(tok.token_bytes(id));
        });
        if (!args.quiet) {
            out.flush();
            std::printf("\n");
        }

        const double decode_ms = r.decode_ms_total();
        std::fprintf(stderr,
                     "\n[%s] %s | load %.0f ms | prompt %d tok | prefill %.1f ms | %zu new tok | decode %.2f ms/tok "
                     "(%.1f tok/s)\n",
                     model.name().c_str(), args.model.c_str(), load_ms, r.prompt_len, r.prefill_ms, r.tokens.size(),
                     r.step_ms.empty() ? 0.0 : decode_ms / r.step_ms.size(), r.decode_tok_per_s());
        if (args.json) {
            std::printf("{\"backend\":%s,\"model\":%s,\"prompt_len\":%d,\"new_tokens\":%zu,"
                        "\"prefill_ms\":%.4f,\"decode_ms_total\":%.4f,\"decode_tok_per_s\":%.4f,"
                        "\"step_ms\":%s,\"tokens\":%s}\n",
                        json_str(model.name()).c_str(), json_str(args.model).c_str(), r.prompt_len, r.tokens.size(),
                        r.prefill_ms, decode_ms, r.decode_tok_per_s(), json_array(r.step_ms).c_str(),
                        json_array(r.tokens).c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
