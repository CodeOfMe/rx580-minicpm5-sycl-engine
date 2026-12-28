// m5_p4_main.cpp - Tesla P4 (CUDA) runner CLI for MiniCPM5-15B-A2.5B.
//
//   m5_p4 -m MODEL.gguf --tokens "0,19301" -n 2 [-c 512] [--budget-mib N] [--time]
//   m5_p4 -m MODEL.gguf --tokens "0,19301" --teacher GOLDEN_IDS_FILE [-c 512]
//
// Greedy mode prints PROMPT_IDS/GEN_IDS lines (same format as the CPU oracle and the
// golden tool, so outputs can be diffed). Teacher mode feeds the golden ids and reports
// where each golden id ranks in the GPU's logits - the validation metric for the GPU
// ports (agreement with the CPU oracle is statistical, not bitwise).
#include "m5_cuda.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::vector<int32_t> parse_ids(const std::string & s) {
    std::vector<int32_t> v;
    for (size_t j = 0; j < s.size();) {
        while (j < s.size() && (s[j] == ',' || s[j] == ' ' || s[j] == '\t')) ++j;
        if (j >= s.size()) break;
        char * end = nullptr;
        const long x = std::strtol(s.c_str() + j, &end, 10);
        if (end == s.c_str() + j) break;
        v.push_back((int32_t) x);
        j = (size_t)(end - s.c_str());
    }
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model, teacher_file;
    std::vector<int32_t> prompt;
    int n_gen = 48;
    int64_t n_ctx = 512;
    int64_t budget_mib = 0;  // 0 = auto
    bool do_time = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) prompt = parse_ids(argv[++i]);
        else if (!strcmp(argv[i], "--teacher") && i + 1 < argc) teacher_file = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) n_ctx = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--budget-mib") && i + 1 < argc) budget_mib = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--time")) do_time = true;
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if (model.empty() || prompt.empty()) { fprintf(stderr, "need -m and --tokens\n"); return 1; }

    m5::GpuRunner r;
    std::string err;
    if (!m5::m5_cuda_load(model, n_ctx, budget_mib, r, err)) {
        fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    fprintf(stderr, "m5_p4: loaded, ctx=%lld, host MoE layers=%lld\n",
            (long long) n_ctx, (long long) r.n_host_moe);

    int rc = 0;
    if (!teacher_file.empty()) {
        // ---- teacher-forced rank check against a golden ids file
        std::vector<int32_t> golden;
        FILE * f = fopen(teacher_file.c_str(), "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", teacher_file.c_str()); return 1; }
        char line[256];
        while (fgets(line, sizeof line, f))
            if (!strncmp(line, "GEN_IDS:", 8)) golden.push_back((int32_t) strtol(line + 8, nullptr, 10));
        fclose(f);
        for (size_t i = 0; i < prompt.size(); ++i)
            if (!m5::m5_cuda_step(r, prompt[i], err)) { fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        std::vector<int> hist(64, 0);
        int top1 = 0, top5 = 0, top10 = 0;
        for (size_t s = 0; s < golden.size(); ++s) {
            const int32_t gtid = golden[s];
            int greater = 0;
            for (int64_t i = 0; i < r.model.geo.n_vocab; ++i)
                if (r.h_logits[(size_t) i] > r.h_logits[(size_t) gtid]) ++greater;
            const int rank = greater + 1;
            if (rank == 1) ++top1;
            if (rank <= 5) ++top5;
            if (rank <= 10) ++top10;
            hist[(std::min)(rank, 63)]++;
            printf("STEP %zu: golden=%d gpu_rank=%d\n", s, gtid, rank);
            if (!m5::m5_cuda_step(r, gtid, err)) { fprintf(stderr, "teacher step: %s\n", err.c_str()); rc = 1; break; }
        }
        printf("\n== GPU teacher: %zu steps, rank1=%d (%.1f%%), rank<=5=%d, rank<=10=%d ==\n",
               golden.size(), top1, 100.0 * top1 / (double) std::max<size_t>(golden.size(), 1), top5, top10);
        for (int rr = 0; rr < 64; ++rr) if (hist[rr]) printf("  rank %d: %d\n", rr, hist[rr]);
    } else {
        // ---- greedy generation, optionally timed phase by phase
        printf("PROMPT_IDS:");
        for (int32_t t : prompt) printf(" %d", t);
        printf("\n");
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < prompt.size(); ++i)
            if (!m5::m5_cuda_step(r, prompt[i], err)) { fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        auto t1 = std::chrono::steady_clock::now();
        std::vector<int32_t> out;
        for (int gen = 0; gen < n_gen; ++gen) {
            if (getenv("M5_DBG3")) {
                int idx[5] = {0,0,0,0,0};
                float val[5] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
                for (int64_t i = 0; i < r.model.geo.n_vocab; ++i) {
                    const float v = r.h_logits[(size_t) i];
                    if (v <= val[4]) continue;
                    int sl = 4;
                    while (sl > 0 && val[sl - 1] < v) { val[sl] = val[sl-1]; idx[sl] = idx[sl-1]; --sl; }
                    val[sl] = v; idx[sl] = (int) i;
                }
                fprintf(stderr, "GPU top5:");
                for (int sl = 0; sl < 5; ++sl) fprintf(stderr, " %d:%.6f", idx[sl], (double) val[sl]);
                fprintf(stderr, "\n");
            }
            int32_t best = 0;
            float bv = r.h_logits[0];
            for (int64_t i = 1; i < r.model.geo.n_vocab; ++i)
                if (r.h_logits[(size_t) i] > bv) { bv = r.h_logits[(size_t) i]; best = (int32_t) i; }
            out.push_back(best);
            printf("GEN_IDS:%d\n", best);
            if (gen + 1 < n_gen) {
                if (r.n_past >= r.n_ctx) break;
                if (!m5::m5_cuda_step(r, best, err)) { fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
            }
        }
        auto t2 = std::chrono::steady_clock::now();
        fflush(stdout);
        if (do_time) {
            const double pf = std::chrono::duration<double>(t1 - t0).count();
            const double dc = std::chrono::duration<double>(t2 - t1).count();
            fprintf(stderr, "TIMING prefill %zu tokens in %.3f s (%.2f tok/s); decode %zu tokens in %.3f s (%.2f tok/s)\n",
                    prompt.size(), pf, prompt.size() / std::max(pf, 1e-9), out.size(), dc, out.size() / std::max(dc, 1e-9));
        }
    }
    m5::m5_cuda_free(r);
    return rc;
}
