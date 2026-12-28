// m5_teacher.cpp - teacher-forced rank check: prefill the prompt, then feed the GOLDEN
// token ids one by one; at each position report where the golden id ranks in my logits.
// A sound fp32 distribution puts the golden id at rank 1 nearly always (golden itself is
// a q8_1-approximate path, so an occasional rank 2-5 is expected noise, not a bug).
//
//   m5_teacher -m MODEL.gguf --tokens PROMPT_IDS --teacher GOLDEN_IDS_FILE
#include "m5_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string model, teacher_file;
    std::vector<int32_t> prompt;
    int64_t n_ctx = 512;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) {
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
        } else if (!strcmp(argv[i], "--teacher") && i + 1 < argc) teacher_file = argv[++i];
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) n_ctx = atoll(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if (model.empty() || prompt.empty() || teacher_file.empty()) {
        fprintf(stderr, "need -m, --tokens and --teacher\n");
        return 1;
    }
    std::vector<int32_t> golden;
    {
        FILE * f = fopen(teacher_file.c_str(), "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", teacher_file.c_str()); return 1; }
        char line[256];
        while (fgets(line, sizeof line, f)) {
            if (!strncmp(line, "GEN_IDS:", 8)) golden.push_back((int32_t) strtol(line + 8, nullptr, 10));
        }
        fclose(f);
    }

    m5::Model m;
    std::string err;
    if (!m5::m5_load(model, m, err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    const m5::Geometry & g = m.geo;

    m5::KVCache kv;
    if (!m5::kv_init(kv, g.n_layers, g.n_head_kv * g.head_dim, n_ctx, err)) {
        fprintf(stderr, "kv: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> logits((size_t) g.n_vocab);
    for (size_t i = 0; i < prompt.size(); ++i)
        if (!m5::m5_step(m, kv, prompt[i], logits.data(), err)) { fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }

    std::vector<int> hist(64, 0);
    int top1 = 0, top5 = 0, top10 = 0;
    bool dump_top5 = getenv("M5_DUMP_TOP5") != nullptr;
    for (size_t s = 0; s < golden.size(); ++s) {
        const int32_t gtid = golden[s];
        // rank of the golden id in my distribution: 1 + count(strictly greater)
        int greater = 0;
        for (int64_t i = 0; i < g.n_vocab; ++i)
            if (logits[(size_t) i] > logits[(size_t) gtid]) ++greater;
        const int rank = greater + 1;
        if (rank == 1) ++top1;
        if (rank <= 5) ++top5;
        if (rank <= 10) ++top10;
        hist[(std::min)(rank, 63)]++;
        printf("STEP %zu: golden=%d my_rank=%d\n", s, gtid, rank);
        if (dump_top5) {
            int idx[5] = {0, 0, 0, 0, 0};
            float val[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int64_t i = 0; i < g.n_vocab; ++i) {
                const float v = logits[(size_t) i];
                if (v <= val[4]) continue;
                int sl = 4;
                while (sl > 0 && val[sl - 1] < v) {
                    val[sl] = val[sl - 1]; idx[sl] = idx[sl - 1];
                    --sl;
                }
                val[sl] = v; idx[sl] = (int) i;
            }
            printf("MYTOP5:");
            for (int sl = 0; sl < 5; ++sl) printf(" %d:%.6f", idx[sl], (double) val[sl]);
            printf("\n");
        }
        if (!m5::m5_step(m, kv, gtid, logits.data(), err)) { fprintf(stderr, "teacher step: %s\n", err.c_str()); return 1; }
    }
    printf("\n== summary: %zu steps, rank1=%d (%.1f%%), rank<=5=%d, rank<=10=%d ==\n",
           golden.size(), top1, 100.0 * top1 / (double) golden.size(), top5, top10);
    printf("rank histogram (rank:count, capped at 63):\n");
    for (int r = 0; r < 64; ++r) if (hist[r]) printf("  %d: %d\n", r, hist[r]);
    return 0;
}
