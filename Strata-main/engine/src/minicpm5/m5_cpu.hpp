// m5_cpu.hpp - MiniCPM5-15B-A2.5B (minicpm5_moe) portable CPU core: GGUF-in-place loading,
// Q4_K/Q6_K/F32 decode GEMV, the layer pipeline and a greedy generate loop. Correctness
// reference the GPU backends are validated against; the math follows llama.cpp's
// minicpm5-moe.cpp graph and the ggml CPU op formulas (fp32 compute, fp16 KV storage,
// double-accumulated rms norm, rope base from the file).
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace m5 {

// GGUF tensor data types this core handles (MiniCPM5's Q4_K_M recipe uses exactly these).
enum class QT : uint32_t { F32 = 0, Q4_K = 12, Q6_K = 14 };

struct Tensor {
    std::string name;
    QT type = QT::F32;
    int64_t shape[3] = {0, 0, 0};
    int ndim = 0;
    uint64_t rel_off = 0;           // offset relative to the data section, as stored in the file
    const void * data = nullptr;    // resolved against the mapping by the loader
    size_t bytes = 0;
};

struct Geometry {
    int64_t n_layers = 0;         // block_count (every layer is a trunk layer)
    int64_t n_embd = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;         // attention.key_length == attention.value_length
    int64_t n_expert = 0;
    int64_t top_k = 0;            // expert_used_count
    int64_t n_ff_exp = 0;         // expert_feed_forward_length
    int64_t n_expert_shared = 0;  // expert_shared_count
    int64_t n_dense_lead = 0;     // leading_dense_block_count
    int64_t n_vocab = 0;
    float rope_base = 0.0f;       // rope.freq_base
    int64_t rope_dim = 0;         // rope.dimension_count
    float rms_eps = 0.0f;         // attention.layer_norm_rms_epsilon
    bool exp_weights_norm = false;
    float exp_weights_scale = 0.0f;
    int64_t gating_func = -1;     // expert_gating_func (2 = sigmoid)
};

// Per-layer tensor pointers (size n_layers) plus the globals. Every pointer is non-null
// for the tensors the layer carries; the loader checks shapes and types.
// Owns the mmap of a model file for as long as the Model lives (tensor pointers point
// inside it). One per Model; the loader fills it.
struct FileMap {
    void * base = nullptr;
    size_t len = 0;
    int fd = -1;
    ~FileMap() {
        if (base && len) {
            ::munmap(base, len);
        }
        if (fd >= 0) ::close(fd);
        base = nullptr; len = 0; fd = -1;
    }
};

struct Model {
    Geometry geo;
    std::string path;
    FileMap map;                        // owns the mapping the tensor pointers live in
    std::vector<Tensor> tensors;
    const Tensor * token_embd = nullptr;   // (n_embd, n_vocab)
    const Tensor * output_norm = nullptr;  // (n_embd,)
    const Tensor * output = nullptr;       // (n_embd, n_vocab)
    std::vector<const Tensor *> attn_norm, attn_q, attn_k, attn_v, attn_gate, attn_output, ffn_norm;
    std::vector<const Tensor *> ffn_gate_inp, exp_probs_b;              // router (MoE layers)
    std::vector<const Tensor *> ffn_gate_exps, ffn_up_exps, ffn_down_exps;  // packed experts
    std::vector<const Tensor *> ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    std::vector<const Tensor *> ffn_gate, ffn_up, ffn_down;            // dense FFN (layer 0)
};

// Loads and validates the model; false + err on any problem.
bool m5_load(const std::string & path, Model & m, std::string & err);

// Block dequantizers, exposed for the unit test against ggml's references and for the
// CPU expert-pool reuse; `blk` is one Q4_K (144 B) / Q6_K (210 B) block, `y` 256 floats.
void dequant_block_q4k(const uint8_t * blk, float * y);
void dequant_block_q6k(const uint8_t * blk, float * y);

// Workspace for the CPU MoE FFN (router + routed experts + shared expert).
struct MoEScratch {
    std::vector<float> scores, probs, ga, au, sout;
    std::vector<int64_t> sel;
    std::vector<float> wts;
    void alloc(const Geometry & g) {
        scores.resize((size_t) g.n_expert);
        probs.resize((size_t) g.n_expert);
        sel.resize((size_t) g.top_k);
        wts.resize((size_t) g.top_k);
        const int64_t maxff = std::max<int64_t>(g.n_ff_exp, 8192);
        ga.resize((size_t) maxff);
        au.resize((size_t) maxff);
        sout.resize((size_t) g.n_embd);
    }
};

// One MoE layer's FFN entirely on CPU: DeepSeek-V3-style router (unbiased sigmoid probs,
// +bias for the top-k selection only, weights normalized with the 2^-14 clamp and scaled
// by expert_weights_scale), the routed experts in selection order, then the unweighted
// shared expert. Writes n_embd floats to ffn_out. Single source of truth: the CPU oracle
// and the GPU runners' host-overflow layers both call this.
void m5_host_moe_ffn(const Model & m, int64_t layer, const float * h2, float * ffn_out,
                     MoEScratch & s, bool & ok, std::string & err);

// KV cache: per layer K and V of [n_ctx][n_head_kv*head_dim] stored as fp16 (the golden
// reference stores fp16 KV; the round trip is part of matching its numbers).
struct KVCache {
    int64_t n_ctx = 0;
    int64_t n_layers = 0;
    int64_t kv_dim = 0;
    int64_t n_past = 0;
    std::vector<uint16_t> k, v;  // [layer*n_ctx + pos][kv_dim], fp16
};

bool kv_init(KVCache & kv, int64_t n_layers, int64_t kv_dim, int64_t n_ctx, std::string & err);
void kv_reset(KVCache & kv);

// One forward step for a single token: feeds `token` at position kv.n_past, appends its
// K/V to the cache and writes the next-token logits (n_vocab floats).
bool m5_step(const Model & m, KVCache & kv, int32_t token, float * logits, std::string & err);

// Greedy loop over a token-id prompt: prefill then n_gen generated ids appended to `out`.
bool m5_generate(const Model & m, const std::vector<int32_t> & prompt, int n_gen,
                 int64_t n_ctx, std::vector<int32_t> & out, std::string & err);

}  // namespace m5
