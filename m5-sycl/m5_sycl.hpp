// m5_sycl.hpp - MiniCPM5-15B-A2.5B on the RX 580 (SYCL/OpenCL via clvk-rusticl-radv).
//
// Mirrors the Tesla-P4 CUDA runner (m5_cuda.hpp), simplified for the RX 580's 16 GiB: the whole
// 8.49 GiB model is resident, so there is NO expert spill - no staging ring, no pinned host
// copies, no CPU-host MoE path (all of that lived in the P4 runner for the 8 GiB card).
//
// Device memory is SYCL usm. The in-order queue lives INSIDE m5_sycl.cpp so this header stays
// plain C++ (the CLI needs no SYCL); the RX 580 hangs on out-of-order completion (de-risk probe
// m5-sycl/risk_pipeline.cpp). build_sycl.sh uses -ffp-model=precise so kernels check bitwise
// against the oracle. m5_gguf.cpp / m5_compute.cpp are reused unchanged from the P4 work.
#pragma once

#include "m5_cpu.hpp"   // Model / Tensor / MoEScratch, reused from the P4 work

#include <cstdint>
#include <string>
#include <vector>

namespace m5 {

// Per-layer usm pointers to the uploaded quantised weights. On the RX 580 every layer is
// resident, so none are null (the P4 runner nulled the spilled layers' pointers).
struct LayerDev {
    const uint8_t * attn_norm = nullptr, * attn_q = nullptr, * attn_k = nullptr;
    const uint8_t * attn_v = nullptr, * attn_gate = nullptr, * attn_output = nullptr;
    const uint8_t * ffn_norm = nullptr;
    const uint8_t * ffn_gate_inp = nullptr, * exp_probs_b = nullptr;
    const uint8_t * ffn_gate_exps = nullptr, * ffn_up_exps = nullptr, * ffn_down_exps = nullptr;
    const uint8_t * ffn_gate_shexp = nullptr, * ffn_up_shexp = nullptr, * ffn_down_shexp = nullptr;
    const uint8_t * ffn_gate = nullptr, * ffn_up = nullptr, * ffn_down = nullptr;
    int attn_v_qt = 1;      // 1 = Q4_K, 2 = Q6_K (attn_v is the per-layer mixed one)
    int down_exps_qt = 1;
    int down_shexp_qt = 1;
    int dense_down_qt = 2;
    size_t down_exps_expert_bytes = 0, down_shexp_bytes = 0;
};

struct DevModel {
    std::vector<LayerDev> layers;
    const uint8_t * token_embd = nullptr;
    const uint8_t * output_norm = nullptr;
    const uint8_t * output = nullptr;
};
struct GpuRunner {
    Model model;                       // CPU side: mmap + tensor table (weights stay mapped)
    DevModel dev_model;                // usm pointers to the uploaded weights
    int64_t n_ctx = 0;
    int64_t n_past = 0;

    // device (usm) activation + KV buffers - same layout as the P4 path (fp16 KV, fp32 acts)
    float * d_kv_k = nullptr, * d_kv_v = nullptr;   // [n_layers][n_ctx][kv_dim], fp16-rounded values
    float * d_x = nullptr;             // residual stream, one slot
    float * d_h = nullptr, * d_h2 = nullptr;
    float * d_q = nullptr, * d_g = nullptr;
    float * d_attn = nullptr, * d_o = nullptr;
    float * d_kcur = nullptr, * d_vcur = nullptr;
    float * d_ga = nullptr, * d_au = nullptr;  // expert gate/up DOT scratch - the SwiGLU runs
    // Permuted copies for the 64-lane sub-block Q4 dot (M5_PERM_X=1): each 256-value block is
    // reordered [blk][k=0..3][sb=0..7][c=0..7] so every lane reads 4 contiguous q bytes and
    // four coalesced x values with one shared sub-block scale/min pair.
    float * d_h_perm = nullptr, * d_h2_perm = nullptr;
    float * d_attn_perm = nullptr, * d_au_perm = nullptr;
    float * d_h_q6 = nullptr, * d_au_q6 = nullptr;   // Q6_K transposed input buffers
    float * d_downs = nullptr;          // [top_k][n_embd] on the host (bitwise path: every
    float * d_shared_down = nullptr;    // transcendental/division runs on the host with glibc)
    float * d_ffn = nullptr;
    float * d_router = nullptr;         // [n_expert] router logits (host routing reads them back)
    int * d_router_counter = nullptr;   // [1] grid-fused router arrival counter
    int64_t * d_sel = nullptr;          // [top_k]
    float * d_wts = nullptr;            // [top_k]
    float * d_rms_mean = nullptr;       // [1] rmsnorm mean out; the host computes its scale
    double * d_rms_part = nullptr;      // [8] fused RMSNorm cross-subgroup partial sums/scale
    float * d_rope_cos = nullptr, * d_rope_sin = nullptr;  // [n_ctx][head_dim/2] host-built
    float * d_scores = nullptr;         // [n_head][n_ctx+1] attention scores (host softmax)
    float * d_logits = nullptr;         // [n_vocab]
    int32_t * d_argmax = nullptr;       // [1] device argmax result
    int32_t * h_argmax = nullptr;       // [1] host copy of device argmax
    // host handshake buffers - the bitwise path moves these across per layer (see m5_sycl.cpp)
    float * h_logits = nullptr;         // [n_vocab] full logits copy (only if M5_HOST_LOGITS/M5_DBG3)
    float * h_rms_mean = nullptr;       // [1]
    float * h_router = nullptr;         // [n_expert]
    float * h_probs = nullptr;          // [n_expert] router sigmoid probs scratch
    int64_t * h_sel = nullptr;          // [top_k]
    float * h_wts = nullptr;            // [top_k]
    float * h_ga = nullptr, * h_au = nullptr;  // [max(top_k*n_ff_exp, dense ff)] expert dots
    float * h_scores = nullptr;         // [n_head][n_ctx+1]
    float * h_attn = nullptr, * h_gate = nullptr;  // [n_head*head_dim] gated-attention scratch
    std::vector<const void *> dev_ptr;  // per-tensor usm pointers (all resident on the RX 580)
};

// Loads the model, uploads every weight (the RX 580 holds all 8.49 GiB), allocates the KV cache
// and activation buffers. n_ctx caps the context for this run.
bool m5_sycl_load(const std::string & model_path, int64_t n_ctx, GpuRunner & r, std::string & err);
void m5_sycl_free(GpuRunner & r);

// One step for a single token; on success the next-token logits are in r.h_logits.
bool m5_sycl_step(GpuRunner & r, int32_t token, std::string & err);

// Greedy loop over a token-id prompt (prefill then n_gen generated ids appended to out).
bool m5_sycl_generate(GpuRunner & r, const std::vector<int32_t> & prompt, int n_gen,
                      std::vector<int32_t> & out, std::string & err);

}  // namespace m5
