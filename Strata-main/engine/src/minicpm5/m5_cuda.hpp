// m5_cuda.hpp - Tesla P4 (CUDA) runner for MiniCPM5: GPU kernels for everything that
// fits in VRAM, host (CPU oracle code) for the expert layers that do not. See m5_cuda.cu.
#pragma once

#include "m5_cpu.hpp"

#include <string>
#include <vector>

namespace m5 {

// Per-layer device pointers (null when the layer's routed experts live on the CPU).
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
    void * arena = nullptr;
    size_t arena_used = 0;
};

struct GpuRunner {
    Model model;                       // CPU side: mmap + tensor table (host tensors stay mapped)
    DevModel dev_model;                // device-side pointers (uploaded at load)
    int64_t n_ctx = 0;
    int64_t n_past = 0;
    int64_t n_host_moe = 0;            // trailing MoE layers computed on the CPU
    std::vector<char> layer_is_host;   // per layer: 1 = MoE FFN on CPU
    size_t dev_bytes = 0;

    // device buffers (typed: the kernels take real pointer types)
    uint16_t * d_kv_k = nullptr;       // fp16 [n_layers][n_ctx][kv_dim]
    uint16_t * d_kv_v = nullptr;
    float * d_x = nullptr;             // fp32 activations, one slot each
    float * d_h = nullptr;
    float * d_h2 = nullptr;
    float * d_q = nullptr;
    float * d_g = nullptr;
    float * d_attn = nullptr;
    float * d_o = nullptr;
    float * d_kcur = nullptr;
    float * d_vcur = nullptr;
    float * d_act = nullptr;            // expert activation scratch (ff wide)
    float * d_downs = nullptr;          // [top_k][n_embd] expert down outputs
    float * d_shared_act = nullptr;
    float * d_shared_down = nullptr;
    float * d_ffn = nullptr;            // [n_embd] FFN output for the residual
    float * d_router = nullptr;         // [n_expert] router logits
    float * d_probs = nullptr;          // [n_expert] unbiased probs
    int64_t * d_sel = nullptr;          // [top_k] expert ids
    float * d_wts = nullptr;            // [top_k] weights
    float * d_logits = nullptr;         // [n_vocab]
    float * h_logits = nullptr;         // host copy of d_logits
    // VRAM staging + pinned ring for the spilled layers' routed experts (bulk-DMA'd
    // once per layer per token; the grouped kernels then read staging slot-indexed)
    uint8_t * d_stage_g = nullptr;      // [top_k][ge_bytes]
    uint8_t * d_stage_u = nullptr;
    uint8_t * d_stage_d = nullptr;      // [top_k][max spilled down-expert bytes]
    uint8_t * h_ring_g = nullptr;
    uint8_t * h_ring_u = nullptr;
    uint8_t * h_ring_d = nullptr;

    // per-tensor device pointers, parallel to model.tensors (null = host-resident only)
    std::vector<const void *> dev_ptr;
    MoEScratch moe;                    // host scratch for the CPU expert path
    std::vector<float> h_h2, h_ffn;    // host transfer buffers for host layers
};

// Loads the model, uploads everything that fits (vram_budget_mib caps the device expert
// bytes; the trailing MoE layers spill to the CPU), allocates the KV cache and activation
// buffers. n_ctx caps the context for this run.
bool m5_cuda_load(const std::string & model_path, int64_t n_ctx, int64_t vram_budget_mib,
                  GpuRunner & r, std::string & err);
void m5_cuda_free(GpuRunner & r);

// One step for a single token; on success the next-token logits are in r.h_logits.
bool m5_cuda_step(GpuRunner & r, int32_t token, std::string & err);

// Greedy loop over a token-id prompt (prefill then n_gen generated ids appended to out).
bool m5_cuda_generate(GpuRunner & r, const std::vector<int32_t> & prompt, int n_gen,
                      std::vector<int32_t> & out, std::string & err);

}  // namespace m5
