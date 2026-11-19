// Owner: Saad Hussain (F6)
#include "engine/generate.h"

#include <cstdio>
#include <stdexcept>
#include <string>

#include "common/rng.h"
#include "common/timer.h"

namespace gpt2 {

double GenerateResult::decode_ms_total() const {
    double s = 0;
    for (double v : step_ms) s += v;
    return s;
}

double GenerateResult::decode_tok_per_s() const {
    const double ms = decode_ms_total();
    return ms > 0 ? step_ms.size() * 1000.0 / ms : 0.0;
}

GenerateResult generate(InferenceBackend& backend, const std::vector<int>& prompt, const GenerateOptions& opt,
                        const std::function<void(int)>& on_token) {
    const int n_ctx = backend.config().n_ctx;
    const int P = static_cast<int>(prompt.size());
    if (P == 0) throw std::invalid_argument("empty prompt");
    if (P > n_ctx)
        throw std::invalid_argument("prompt has " + std::to_string(P) + " tokens; context is " + std::to_string(n_ctx));

    GenerateResult r;
    r.prompt_len = P;
    int max_new = opt.max_new_tokens;
    if (P + max_new > n_ctx) {  // total sequence (prompt + generated) must fit in the context window
        max_new = n_ctx - P;
        r.clamped = true;
        std::fprintf(stderr, "[warn] prompt (%d) + max_new_tokens (%d) > n_ctx (%d): generating %d tokens\n", P,
                     opt.max_new_tokens, n_ctx, max_new);
    }
    if (max_new <= 0) return r;

    Rng rng(opt.sampling.seed);
    backend.reset();
    r.tokens.reserve(max_new);

    WallTimer t;
    int next = backend.step(prompt.data(), P, opt.sampling, rng.uniform());
    r.prefill_ms = t.elapsed_ms();
    r.tokens.push_back(next);
    if (on_token) on_token(next);

    while (static_cast<int>(r.tokens.size()) < max_new && !(opt.stop_at_eot && next == opt.eot_id)) {
        t.reset();
        next = backend.step(&next, 1, opt.sampling, rng.uniform());
        r.step_ms.push_back(t.elapsed_ms());
        r.tokens.push_back(next);
        if (on_token) on_token(next);
    }
    return r;
}

}  // namespace gpt2
