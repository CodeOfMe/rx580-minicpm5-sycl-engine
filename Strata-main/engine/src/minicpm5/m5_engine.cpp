// m5_engine.cpp - the MiniCPM5-15B-A2.5B engine path: strata::minicpm5::run(), the entry point the
// family switch at the top of program/generate.cpp calls for a minicpm5_moe model.
//
// It drives the Tesla-P4-class CUDA runner (m5_cuda.cu): the model is mmap'd, everything that fits in
// VRAM is uploaded, and the trailing MoE layers whose experts do not fit spill to mapped host memory
// and are streamed per layer (layered loading) - the GPU does all of the math, the host only feeds it.
//
//   strata --model MODEL.gguf --tokens "0,19301" --max-new 48 [--context 512] [--budget-mib N] [--time]
//   strata --model MODEL.gguf --tokens "0,19301" --teacher GOLDEN_IDS_FILE
//
// Greedy mode prints PROMPT_IDS / GEN_IDS lines (the oracle-comparable format), so a run can be diffed
// against the CPU oracle; teacher mode feeds the golden ids and reports where each ranks in the GPU's
// logits (the port-validation metric). The same entry point backs the standalone runner and the engine.

#include "strata/minicpm5/engine.hpp"

#include "m5_cuda.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::minicpm5 {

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

// True if argv[i] names one of the accepted spellings of a value flag; the value is argv[i+1].
bool has_flag(int argc, char ** argv, int i, const char * long_name, const char * short_name) {
    return (std::strcmp(argv[i], long_name) == 0) || (short_name && std::strcmp(argv[i], short_name) == 0);
}

}  // namespace

int run(int argc, char ** argv) {
    std::string model, teacher_file;
    std::vector<int32_t> prompt;
    int n_gen = 48;
    int64_t n_ctx = 512;
    int64_t budget_mib = 0;  // 0 = auto
    bool do_time = false;
    for (int i = 1; i < argc; ++i) {
        if (has_flag(argc, argv, i, "--model", "-m") && i + 1 < argc) model = argv[++i];
        else if (has_flag(argc, argv, i, "--tokens", nullptr) && i + 1 < argc) prompt = parse_ids(argv[++i]);
        else if (has_flag(argc, argv, i, "--teacher", nullptr) && i + 1 < argc) teacher_file = argv[++i];
        else if (has_flag(argc, argv, i, "--max-new", "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (has_flag(argc, argv, i, "--context", "-c") && i + 1 < argc) n_ctx = atoll(argv[++i]);
        else if (has_flag(argc, argv, i, "--budget-mib", nullptr) && i + 1 < argc) budget_mib = atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--time") == 0) do_time = true;
        // engine-level flags this path does not use are ignored rather than rejected
    }
    if (model.empty() || prompt.empty()) {
        fprintf(stderr, "minicpm5: need --model MODEL.gguf and --tokens IDS\n");
        return 1;
    }

    // The engine preloads every one of its CUDA kernel modules before this path is reached
    // (main() sets CUDA_MODULE_LOADING=EAGER so the expert cache cannot starve a later module
    // load). MiniCPM5 carries its own small kernel set and never launches the engine's, so on
    // this path that preload is ~60 MiB of dead VRAM - an entire expert layer's worth, enough to
    // drop the residency budget by one layer and cost ~5% of decode speed. Force CUDA's lazy
    // loading (what the standalone runner does by default) for this path: only the modules
    // minicpm5 actually launches are ever made resident, and the saved VRAM goes back to the
    // expert arena. Overwrite is intentional - EAGER has no benefit here either way.
#if defined(_WIN32)
    _putenv_s("CUDA_MODULE_LOADING", "LAZY");
#else
    setenv("CUDA_MODULE_LOADING", "LAZY", 1);
#endif

    m5::GpuRunner r;
    std::string err;
    if (!m5::m5_cuda_load(model, n_ctx, budget_mib, r, err)) {
        fprintf(stderr, "minicpm5: load failed: %s\n", err.c_str());
        return 1;
    }
    fprintf(stderr, "minicpm5: loaded, ctx=%lld, host MoE layers=%lld\n",
            (long long) n_ctx, (long long) r.n_host_moe);

    int rc = 0;
    if (!teacher_file.empty()) {
        // ---- teacher-forced rank check against a golden ids file
        std::vector<int32_t> golden;
        FILE * f = fopen(teacher_file.c_str(), "r");
        if (!f) { fprintf(stderr, "minicpm5: cannot open %s\n", teacher_file.c_str()); return 1; }
        char line[256];
        while (fgets(line, sizeof line, f))
            if (!strncmp(line, "GEN_IDS:", 8)) golden.push_back((int32_t) strtol(line + 8, nullptr, 10));
        fclose(f);
        for (size_t i = 0; i < prompt.size(); ++i)
            if (!m5::m5_cuda_step(r, prompt[i], err)) { fprintf(stderr, "minicpm5: prefill: %s\n", err.c_str()); return 1; }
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
            if (!m5::m5_cuda_step(r, gtid, err)) { fprintf(stderr, "minicpm5: teacher step: %s\n", err.c_str()); rc = 1; break; }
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
            if (!m5::m5_cuda_step(r, prompt[i], err)) { fprintf(stderr, "minicpm5: prefill: %s\n", err.c_str()); return 1; }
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
                if (!m5::m5_cuda_step(r, best, err)) { fprintf(stderr, "minicpm5: decode: %s\n", err.c_str()); return 1; }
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

}  // namespace strata::minicpm5