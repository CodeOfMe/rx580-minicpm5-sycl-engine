// m5_oracle.cpp - standalone CPU oracle for the MiniCPM5 core: loads the model, runs the
// greedy generate loop over a prompt given as token ids and prints the same PROMPT_IDS /
// GEN_IDS lines as the golden tool, so the two streams can be diffed directly.
//
//   m5_oracle -m MODEL.gguf --tokens "0,19301" -n 2 [-c 512]
#include "m5_cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string model;
    std::vector<int32_t> prompt;
    int n_gen = 48;
    int64_t n_ctx = 512;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) {
            model = argv[++i];
        } else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) {
            const std::string s = argv[++i];
            for (size_t j = 0; j < s.size();) {
                while (j < s.size() && (s[j] == ',' || s[j] == ' ' || s[j] == '\t')) ++j;
                if (j >= s.size()) break;
                char * end = nullptr;
                const long v = std::strtol(s.c_str() + j, &end, 10);
                if (end == s.c_str() + j) break;
                prompt.push_back((int32_t) v);
                j = (size_t)(end - s.c_str());
            }
        } else if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            n_gen = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "-c") && i + 1 < argc) {
            n_ctx = atoll(argv[++i]);
        } else {
            fprintf(stderr, "unknown arg %s\n", argv[i]);
            return 1;
        }
    }
    if (model.empty() || prompt.empty()) {
        fprintf(stderr, "need -m and --tokens\n");
        return 1;
    }
    m5::Model m;
    std::string err;
    if (!m5::m5_load(model, m, err)) {
        fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const m5::Geometry & g = m.geo;
    fprintf(stderr,
            "loaded %s: %lld layers (dense lead %lld), n_embd %lld, heads %lld/%lld x %lld, "
            "experts %lld top-%lld + %lld shared (ff %lld), rope base %g dim %lld, "
            "rms_eps %g, norm %d scale %g, gating %lld, vocab %lld\n",
            model.c_str(), (long long) g.n_layers, (long long) g.n_dense_lead, (long long) g.n_embd,
            (long long) g.n_head, (long long) g.n_head_kv, (long long) g.head_dim,
            (long long) g.n_expert, (long long) g.top_k, (long long) g.n_expert_shared,
            (long long) g.n_ff_exp, (double) g.rope_base, (long long) g.rope_dim,
            (double) g.rms_eps, (int) g.exp_weights_norm, (double) g.exp_weights_scale,
            (long long) g.gating_func, (long long) g.n_vocab);
    std::vector<int32_t> out;
    if (!m5::m5_generate(m, prompt, n_gen, n_ctx, out, err)) {
        fprintf(stderr, "generate failed: %s\n", err.c_str());
        return 1;
    }
    printf("PROMPT_IDS:");
    for (int32_t t : prompt) printf(" %d", t);
    printf("\n");
    for (int32_t t : out) printf("GEN_IDS:%d\n", t);
    fflush(stdout);
    return 0;
}
