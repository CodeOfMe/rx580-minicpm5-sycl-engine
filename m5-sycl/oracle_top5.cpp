// oracle_top5.cpp - the CPU oracle with per-step TOP5 logits printed (hi48_top5 format),
// to measure the oracle's own top1-top2 margin at a divergence point. Calls m5_step
// directly (same loop shape as m5_generate / the engine's greedy branch) so the numbers
// are the oracle's exact ones.
#include "m5_cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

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
    m5::KVCache kv;
    if (!m5::kv_init(kv, g.n_layers, g.n_head_kv * g.head_dim, n_ctx, err)) {
        fprintf(stderr, "kv: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> logits((size_t) g.n_vocab);

    printf("PROMPT_IDS:");
    for (int32_t t : prompt) printf(" %d", t);
    printf("\n");
    for (size_t i = 0; i < prompt.size(); ++i)
        if (!m5::m5_step(m, kv, prompt[i], logits.data(), err)) {
            fprintf(stderr, "prefill: %s\n", err.c_str());
            return 1;
        }
    for (int gen = 0; gen < n_gen; ++gen) {
        // top-5 by insertion (n_vocab is ~150k; 5 slots is trivial)
        int idx[5] = {0, 0, 0, 0, 0};
        float val[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for (int64_t i = 0; i < g.n_vocab; ++i) {
            const float v = logits[(size_t) i];
            if (v <= val[4]) continue;
            int sl = 4;
            while (sl > 0 && val[sl - 1] < v) { val[sl] = val[sl - 1]; idx[sl] = idx[sl - 1]; --sl; }
            val[sl] = v; idx[sl] = (int) i;
        }
        const int32_t best = idx[0];
        printf("GEN_IDS:%d\n", best);
        printf("TOP5:");
        for (int sl = 0; sl < 5; ++sl) printf(" %d:%.7f", idx[sl], (double) val[sl]);
        printf("\n");
        fflush(stdout);
        if (gen + 1 < n_gen) {
            if (kv.n_past >= kv.n_ctx) break;
            if (!m5::m5_step(m, kv, best, logits.data(), err)) {
                fprintf(stderr, "decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    return 0;
}