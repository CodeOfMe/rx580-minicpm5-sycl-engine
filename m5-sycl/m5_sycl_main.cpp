// m5_sycl_main.cpp - standalone CLI for the MiniCPM5-15B-A2.5B RX 580 (SYCL) runner.
//
// Mirrors the P4 engine path's greedy mode (m5_engine.cpp): prompt ids in, PROMPT_IDS /
// GEN_IDS lines out - the oracle-comparable format, so a run diffs against the CPU oracle's
// output - and prefill/decode timings to stderr with --time. The RX 580 holds the whole
// 8.49 GiB model resident (m5_sycl.hpp), so there is no budget flag here.
//
//   m5_sycl --model MODEL.gguf --tokens "0,19301" --max-new 48 [--context 512] [--time]

#include "m5_sycl.hpp"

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

// True if argv[i] names one of the accepted spellings of a value flag; the value is argv[i+1].
bool has_flag(int argc, char ** argv, int i, const char * long_name, const char * short_name) {
    return (std::strcmp(argv[i], long_name) == 0) || (short_name && std::strcmp(argv[i], short_name) == 0);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model;
    std::vector<int32_t> prompt;
    int n_gen = 48;
    int64_t n_ctx = 512;
    bool do_time = false;
    for (int i = 1; i < argc; ++i) {
        if (has_flag(argc, argv, i, "--model", "-m") && i + 1 < argc) model = argv[++i];
        else if (has_flag(argc, argv, i, "--tokens", nullptr) && i + 1 < argc) prompt = parse_ids(argv[++i]);
        else if (has_flag(argc, argv, i, "--max-new", "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (has_flag(argc, argv, i, "--context", "-c") && i + 1 < argc) n_ctx = atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--time") == 0) do_time = true;
    }
    if (model.empty() || prompt.empty()) {
        fprintf(stderr, "m5_sycl: need --model MODEL.gguf and --tokens IDS\n");
        return 1;
    }

    m5::GpuRunner r;
    std::string err;
    if (!m5::m5_sycl_load(model, n_ctx, r, err)) {
        fprintf(stderr, "m5_sycl: load failed: %s\n", err.c_str());
        return 1;
    }

    // ---- greedy generation, streamed in the oracle-comparable format
    printf("PROMPT_IDS:");
    for (int32_t t : prompt) printf(" %d", t);
    printf("\n");
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < prompt.size(); ++i)
        if (!m5::m5_sycl_step(r, prompt[i], err)) {
            fprintf(stderr, "m5_sycl: prefill: %s\n", err.c_str());
            return 1;
        }
    auto t1 = std::chrono::steady_clock::now();
    std::vector<int32_t> out;
    const bool dbg3 = getenv("M5_DBG3") != nullptr;
    for (int gen = 0; gen < n_gen; ++gen) {
        const int32_t best = r.h_argmax[0];
        out.push_back(best);
        printf("GEN_IDS:%d\n", best);
        if (dbg3) {   // top-5 logits at this step (hi48_top5 format, for oracle comparison)
            int idx[5] = {0, 0, 0, 0, 0};
            float val[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int64_t i = 0; i < r.model.geo.n_vocab; ++i) {
                const float v = r.h_logits[(size_t) i];
                if (v <= val[4]) continue;
                int sl = 4;
                while (sl > 0 && val[sl - 1] < v) { val[sl] = val[sl - 1]; idx[sl] = idx[sl - 1]; --sl; }
                val[sl] = v; idx[sl] = (int) i;
            }
            printf("TOP5:");
            for (int sl = 0; sl < 5; ++sl) printf(" %d:%.7f", idx[sl], (double) val[sl]);
            printf("\n");
        }
        if (gen + 1 < n_gen) {
            if (r.n_past >= r.n_ctx) break;
            if (!m5::m5_sycl_step(r, best, err)) {
                fprintf(stderr, "m5_sycl: decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    auto t2 = std::chrono::steady_clock::now();
    fflush(stdout);
    if (do_time) {
        const double pf = std::chrono::duration<double>(t1 - t0).count();
        const double dc = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "TIMING prefill %zu tokens in %.3f s (%.2f tok/s); decode %zu tokens in %.3f s (%.2f tok/s)\n",
                prompt.size(), pf, prompt.size() / (pf > 1e-9 ? pf : 1e-9),
                out.size(), dc, out.size() / (dc > 1e-9 ? dc : 1e-9));
    }
    m5::m5_sycl_free(r);
    return 0;
}