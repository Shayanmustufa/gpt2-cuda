// Owner: Saad Hussain (F6)
// Shared main-program logic for gpt2.exe (GPU) and gpt2_cpu(.exe/_omp.exe): tokenize, then either dump a
// verification forward pass or generate with streaming output + timing stats. Both executables therefore
// behave identically; only the backend differs.
#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "common/args.h"
#include "common/dump.h"
#include "common/json_util.h"
#include "engine/backend.h"
#include "engine/generate.h"
#include "tokenizer/tokenizer.h"

namespace gpt2 {

inline int run_cli(InferenceBackend& model, const Tokenizer& tok, const CliArgs& args, double load_ms) {
    const std::vector<int> prompt = args.ids.empty() ? tok.encode(args.prompt) : args.ids;

    if (!args.dump_dir.empty()) {
        Dumper dumper(args.dump_dir, args.dump_only);
        model.dump_forward(prompt.data(), static_cast<int>(prompt.size()), dumper);
        std::fprintf(stderr, "[%s] dumped forward pass of %zu tokens to %s\n", model.name().c_str(), prompt.size(),
                     args.dump_dir.c_str());
        return 0;
    }

    GenerateOptions opt;
    opt.max_new_tokens = args.max_new;
    opt.stop_at_eot = !args.ignore_eot;
    opt.eot_id = tok.eot_id();
    opt.sampling = args.sampling;

    for (int rep = 0; rep < args.repeat; ++rep) {
        Utf8Streamer out(stdout);
        if (!args.quiet) out.write(tok.decode(prompt));
        const GenerateResult r = generate(model, prompt, opt, [&](int id) {
            if (!args.quiet) out.write(tok.token_bytes(id));
        });
        if (!args.quiet) {
            out.flush();
            std::printf("\n");
        }

        const double decode_ms = r.decode_ms_total();
        const double ms_per_tok = r.step_ms.empty() ? 0.0 : decode_ms / r.step_ms.size();
        std::fprintf(stderr,
                     "\n[%s] %s | load %.0f ms | prompt %d tok | prefill %.2f ms (%.0f tok/s) | %zu new tok | "
                     "decode %.3f ms/tok (%.1f tok/s)\n",
                     model.name().c_str(), args.model.c_str(), load_ms, r.prompt_len, r.prefill_ms,
                     r.prefill_ms > 0 ? r.prompt_len * 1000.0 / r.prefill_ms : 0.0, r.tokens.size(), ms_per_tok,
                     r.decode_tok_per_s());
        if (args.json) {
            std::printf("{\"backend\":%s,\"model\":%s,\"prompt_len\":%d,\"new_tokens\":%zu,"
                        "\"prefill_ms\":%.4f,\"decode_ms_total\":%.4f,\"decode_tok_per_s\":%.4f,"
                        "\"step_ms\":%s,\"tokens\":%s}\n",
                        json_str(model.name()).c_str(), json_str(args.model).c_str(), r.prompt_len, r.tokens.size(),
                        r.prefill_ms, decode_ms, r.decode_tok_per_s(), json_array(r.step_ms).c_str(),
                        json_array(r.tokens).c_str());
        }
    }
    std::fputs(model.profile_report().c_str(), stderr);
    return 0;
}

}  // namespace gpt2
