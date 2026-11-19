// Owner: Syed Farhan Ali (F2)
// tokenize.exe — encode text to GPT-2 token ids (and show each token), or decode ids back to text.
//   tokenize.exe "Hello world"            -> ids + per-token breakdown
//   tokenize.exe --decode 15496 995       -> text
#include <cstdio>
#include <cstdlib>
#include <string>

#include "common/cli_utf8.h"
#include "tokenizer/tokenizer.h"

int main(int argc, char** argv) {
    enable_utf8_console();
    const auto args = utf8_args(argc, argv);
    std::string tok_path = "models/bin/gpt2-tokenizer.bin";
    bool decode = false;
    std::string text;
    std::vector<int> ids;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--tokenizer" && i + 1 < args.size()) tok_path = args[++i];
        else if (args[i] == "--decode") decode = true;
        else if (decode) ids.push_back(std::atoi(args[i].c_str()));
        else text += (text.empty() ? "" : " ") + args[i];
    }
    if (args.size() < 2) {
        std::fprintf(stderr, "usage: tokenize.exe [--tokenizer path] <text>  |  tokenize.exe --decode <id> ...\n");
        return 1;
    }
    try {
        gpt2::Tokenizer tok(tok_path);
        if (decode) {
            std::string s = tok.decode(ids);
            std::fwrite(s.data(), 1, s.size(), stdout);
            std::printf("\n");
            return 0;
        }
        ids = tok.encode(text);
        std::printf("%zu tokens:", ids.size());
        for (int id : ids) std::printf(" %d", id);
        std::printf("\n");
        for (int id : ids) {
            const std::string& b = tok.token_bytes(id);
            std::printf("  %6d  [", id);
            std::fwrite(b.data(), 1, b.size(), stdout);
            std::printf("]\n");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
