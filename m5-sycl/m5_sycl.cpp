// m5_sycl.cpp - MiniCPM5-15B-A2.5B on the RX 580: SYCL device path (kernels + GpuRunner).
//
// Port of the Tesla-P4 CUDA runner (m5_cuda.cu) to SYCL/OpenCL for the RX 580 (Polaris/gfx803)
// via clvk-rusticl-radv. Two differences from the P4 path, both forced by the de-risk probes
// (m5-sycl/risk_*.cpp) and the card itself:
//   * every queue is in-order - the RX 580 hangs on out-of-order completion;
//   * the whole 8.49 GiB model is resident (16 GiB card), so there is no expert spill: no
//     staging ring, no pinned host copies, no CPU-host MoE path.
// The GGUF reader (m5_gguf.cpp) and the fp32 CPU oracle (m5_compute.cpp) are reused unchanged;
// a kernel is correct when its output matches the oracle bitwise (-ffp-model=precise).
#include "m5_sycl.hpp"
#include "m5_expf.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace m5 {

// The single in-order queue every kernel and copy runs on. Created by m5_sycl_load; the RX 580
// only completes in-order submissions reliably (risk_pipeline.cpp: out-of-order hangs forever).
static sycl::queue * g_q = nullptr;

// M5_PROF=1: per-launcher host-side wall timing. Every launcher waits_and_throw before
// returning (in-order queue), so its span is kernel + submission; the per-phase sums show
// where a decode step actually goes. Printed by m5_sycl_free.
static bool g_prof = false;
static const char * const g_prof_names[] = {
    "embed", "rmsnorm_sum", "rmsnorm_apply", "rmsnorm_fused", "qkvg_proj", "gemv_f32",
    "gemv_q4k", "gemv_q6k", "rope", "rope_kv", "kv_write", "attn_scores", "attn_out",
    "attn_fused", "router_fused", "gu_dot", "gu_dot_grouped", "down_grouped", "combine",
    "handshake_d2h", "handshake_host", "handshake_h2d", "logits_d2h", "silu_device", "gate_device", nullptr};
static double g_prof_ms[26] = {0};
static double g_gpu_prof_ms[26] = {0};
static bool g_gpu_prof = false;
static bool g_host_logits = false;
static uint64_t g_last_gpu_ns = 0;
static int64_t g_prof_calls[26] = {0};
static double g_prof_step_ms = 0;
static int64_t g_prof_steps = 0;
// Experimental wave64 paths. Keep the known-good serial path as the default; isolate
// Q4 GEMV, Q6 GEMV, and grouped MoE so each numerical path can be gated independently.
static bool g_wave64_q4 = false;
static bool g_wave64_q6 = false;
static bool g_wave64_router = false;
static bool g_wave64_rms = false;
static bool g_wave64_attn = false;
static bool g_wave64_attn_scores = false;
static bool g_wave64_attn_out = false;
static bool g_wave64_gu = false;
static bool g_wave64_gu_single = false;
static bool g_wave64_down = false;
static bool g_device_silu = false;
static bool g_device_gate = false;
static bool g_device_rms = false;
static bool g_fused_proj = false;
static bool g_fused_ropekv = false;
static bool g_fused_attn = false;
static bool g_fused_combine = false;
static bool g_fused_router = false;
static bool g_device_router_select = false;
static bool g_router_grid_fused = false;
static bool g_fused_rms_post = false;
static bool g_fused_gu_shared = false;
static bool g_wave64_small = false;
static bool g_fused_down_all = false;
static bool g_fused_proj_rope = false;
static bool g_skip_kernel_waits = false;
static bool g_perm_x = false;
static int g_perm_mask = 0;
static bool g_rope_in_attn = false;
static bool g_sep_silu = false;
static bool g_sep_gate = false;
static bool g_attn128 = false;
#define M5_PAR_WAIT(expr) do { \
    sycl::event _m5_ev = (expr); \
    if (g_gpu_prof) { \
        _m5_ev.wait_and_throw(); \
        const auto _st = _m5_ev.get_profiling_info<sycl::info::event_profiling::command_start>(); \
        const auto _en = _m5_ev.get_profiling_info<sycl::info::event_profiling::command_end>(); \
        if (_en > _st) g_last_gpu_ns += (uint64_t)(_en - _st); \
    } else if (!g_skip_kernel_waits) _m5_ev.wait_and_throw(); \
} while (0)
static int g_wave_group = 64;
static int g_rms_group = 64;
static inline size_t wave_global_size(int64_t nout) {
    const size_t local = (size_t) g_wave_group;
    const size_t elems = (size_t) nout * 64u;
    return ((elems + local - 1u) / local) * local;
}

// Reorder a vector within each 256-value block: original index bits [sb:3][c:3][k:2]
// (index = sb*32 + c*4 + k) -> [k:2][sb:3][c:3] (index = k*64 + sb*8 + c).
static inline int64_t m5_perm_idx(int64_t i) {
    return i;
}

// Q6_K input layout: within each 256-value block, original [half:1][k:4][t:32]
// (index = half*128 + k*32 + t) -> [lane:64][k:4] (index = lane*4 + k) so each lane's
// four x values are contiguous and loaded with two 64-bit loads.
static inline int64_t m5_q6_perm_idx(int64_t i) {
    return (i & ~(int64_t) 255) | (((i >> 7) & 1) << 7) | ((i & 31) << 2) | ((i >> 5) & 3);
}

// Correctly-rounded float division and square root for device-side bitwise math.
// Probe math_probe6: 0 mismatches vs glibc over 1M random inputs each. The initial
// hardware approximation is corrected by exact float*float products in double (<=49 bits).
static inline uint32_t f32_bits(float x) {
    uint32_t b; std::memcpy(&b, &x, 4); return b;
}
static inline float f32_from_u32_bits(uint32_t b) {
    float x; std::memcpy(&x, &b, 4); return x;
}
static inline bool f32_is_finite(float x) { return (f32_bits(x) & 0x7f800000u) != 0x7f800000u; }
static inline float f32_next_toward(float x, int dir) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7fffffffu) == 0u) return f32_from_u32_bits((dir > 0 ? 0u : 0x80000000u) | 1u);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    const bool pos = (u >> 31) == 0;
    if (pos) u = (dir > 0) ? (u + 1u) : (u - 1u);
    else     u = (dir > 0) ? (u - 1u) : (u + 1u);
    return f32_from_u32_bits(u);
}
static inline float m5_exact_div(float a, float b) {
    // Correctly-rounded float division == glibc's. Since a/b in double is within half a
    // double ULP, rounding it to float gives the nearest float q or its immediate neighbour
    // toward the true quotient; resolving against the exact midpoint removes double-rounding
    // in a single step (verified 0 mismatches vs the old iterative corrrection over 40M
    // random/edge cases: test_div.cpp). Much cheaper on the RX 580's 1/16-rate FP64 pipe.
    if (!f32_is_finite(a) || !f32_is_finite(b) || b == 0.0f || a == 0.0f) return a / b;
    const float q = (float) ((double) a / (double) b);
    if (!f32_is_finite(q) || q == 0.0f) return q;
    const int sgnb = (b < 0.0f) ? -1 : 1;
    const double rem = (double) a - (double) q * (double) b;
    if (rem == 0.0) return q;
    const int dir = (rem > 0.0) ? sgnb : -sgnb;
    const float qn = f32_next_toward(q, dir);
    if (!f32_is_finite(qn)) return q;
    const double mid = ((double) q + (double) qn) * 0.5;
    const double diff = (double) a - mid * (double) b;
    const int rel = (diff > 0.0) ? sgnb : (diff < 0.0 ? -sgnb : 0);
    if (rel == 0) return (f32_bits(q) & 1u) ? qn : q;
    return ((rel > 0) == (dir > 0)) ? qn : q;
}
static inline uint64_t m5_isqrt64(uint64_t n) {
    uint64_t res = 0, bit = 1ULL << 48;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) { n -= res + bit; res = (res >> 1) + bit; }
        else res >>= 1;
        bit >>= 2;
    }
    return res;
}
static inline float m5_exact_sqrt(float x) {
    if (!f32_is_finite(x) || x <= 0.0f) {
        if (x == 0.0f) return x;
        return sqrt(x);
    }
    const uint32_t b = f32_bits(x);
    const int e = (int) ((b >> 23) & 0xffu);
    if (e == 0) return sqrtf(x);
    const int k = e - 127;
    const int p = (k - (k & 1)) / 2;
    const bool even = (k & 1) == 0;
    const uint64_t m = (uint64_t) ((b & 0x7fffffu) | 0x800000u);
    const uint64_t B = (even ? (m << 1) : m) << (even ? 22 : 24);
    uint64_t R = m5_isqrt64(B);
    if (B > R * R + R) R += 1;
    if (R >= (1ULL << 24)) return f32_from_u32_bits((uint32_t) (127 + p + 1) << 23);
    return f32_from_u32_bits(((uint32_t) (127 + p) << 23) | ((uint32_t) R & 0x7fffffu));
}
static inline float m5_swiglu_exact(float ga, float up) {
    return m5_exact_div(ga, 1.0f + m5_expf(-ga)) * up;
}
static inline float m5_sigmoid_exact(float gv) {
    return m5_exact_div(1.0f, 1.0f + m5_expf(-gv));
}
// Last-subgroup post-RMSNorm: after every output-column subgroup has written its residual
// element, the final arriving subgroup computes the next RMSNorm (64-lane double reduction
// + exact sqrt/div + apply) and resets the arrival counter.
static inline void m5_post_rms_arrive(const float * x, const float * w, float eps, float * y,
                                      float * y_perm, int64_t n, int lane,
                                      sycl::sub_group sg, int * counter) {
    int is_last = 0;
    if (lane == 0) {
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> cnt(*counter);
        const int old = cnt.fetch_add(1);
        if (old == (int) (n - 1)) {
            cnt.store(0);
            is_last = 1;
        }
    }
    is_last = sycl::select_from_group(sg, is_last, 0);
    if (!is_last) return;
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    double part = 0.0;
    for (int64_t i = lane; i < n; i += 64) {
        const float v = x[i];
        part += (double) (v * v);
    }
    const double sum = sycl::reduce_over_group(sg, part, sycl::plus<double>());
    const float mean = (float) (sum / (double) n);
    const float scale = m5_exact_div(1.0f, m5_exact_sqrt(mean + eps));
    for (int64_t i = lane; i < n; i += 64) {
        const float val = x[i] * scale * w[i];
        y[i] = val;
        if (y_perm && y_perm != y) y_perm[m5_perm_idx(i)] = val;
    }
}
static int64_t prof_now() {
    if (!g_prof) return 0;
    return std::chrono::steady_clock::now().time_since_epoch().count();
}
static void prof_acc(const char * name, int64_t start_ns) {
    if (!g_prof) return;
    for (int i = 0; g_prof_names[i]; ++i)
        if (std::strcmp(name, g_prof_names[i]) == 0) {
            g_prof_ms[i] += (double)(prof_now() - start_ns) / 1e6;
            if (g_gpu_prof) { g_gpu_prof_ms[i] += (double) g_last_gpu_ns / 1e6; g_last_gpu_ns = 0; }
            ++g_prof_calls[i];
            return;
        }
}

namespace {

// usm device allocation, checked. Weights and activations live in device usm; only the final
// logits are copied back to a host buffer.
template <typename T>
static T * usm_alloc(int64_t count, std::string & err, const char * what) {
    T * p = static_cast<T *>(sycl::malloc_device(sizeof(T) * (size_t) count, *g_q));
    if (p == nullptr) { err = std::string("usm alloc failed: ") + what; return nullptr; }
    return p;
}

// One tensor's destination in the upload plan; (nullptr, nullptr) entries are skipped.
struct Upload { const Tensor * t; const void ** dst; };

}  // namespace
// Quant-tag helper (mirrors the P4 runner): 1 = Q4_K, 2 = Q6_K. LayerDev stores these small
// tags, not the QT enum, because the kernels switch on them.
static int qt_of(const Tensor * t) { return (t && t->type == QT::Q6_K) ? 2 : 1; }

static inline float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    const uint32_t nbits = sign | (((e + 112u) << 23) | (m << 13));
    const float subv = (float) m * 0x1.0p-24f;
    uint32_t sbits; std::memcpy(&sbits, &subv, 4); sbits |= sign;
    const uint32_t msub = (uint32_t) -(int) (e == 0u);
    uint32_t bits = (nbits & ~msub) | (sbits & msub);
    const uint32_t minf = (uint32_t) -(int) (e == 31u);
    if (minf) bits = sign | 0x7F800000u | (m << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}

// ------------------------------------------------------------- load
//
// m5_cuda_load minus everything the 8 GiB P4 needed for spill (budget search, staging ring,
// pinned host mirrors, CPU-host MoE): the RX 580 holds the whole model, so every tensor goes
// into one usm arena and no layer is null. Quant layouts are validated loudly, as on P4.
bool m5_sycl_load(const std::string & model_path, int64_t n_ctx, GpuRunner & r, std::string & err) {
    // Every device USM allocation in this runner is read/written by kernels (weights, KV cache,
    // activations, scratch). clvk's default <2 MiB cutoff puts small buffers (router weights,
    // shared-expert weights, attention K/V, activation vectors) in host-visible GTT over PCIe;
    // forcing device-local VRAM for all non-host-flagged buffers is ~35% faster end-to-end.
    if (!getenv("CLVK_SMALL_GTT_MB")) setenv("CLVK_SMALL_GTT_MB", "0", 1);
    g_prof = getenv("M5_PROF") != nullptr;   // per-launcher wall timing (see prof_acc)
    g_gpu_prof = getenv("M5_GPU_PROF") != nullptr;
    if (g_gpu_prof) g_prof = true;
    g_host_logits = getenv("M5_HOST_LOGITS") != nullptr || getenv("M5_DBG3") != nullptr;
    g_wave64_q4 = getenv("M5_WAVE64") != nullptr;
    g_wave64_q6 = getenv("M5_WAVE64_Q6") != nullptr;
    g_wave64_router = getenv("M5_WAVE64_ROUTER") != nullptr;
    g_wave64_rms = getenv("M5_WAVE64_RMS") != nullptr;
    g_wave64_attn = getenv("M5_WAVE64_ATTN") != nullptr;
    g_wave64_attn_scores = g_wave64_attn || getenv("M5_WAVE64_ATTN_SCORES") != nullptr;
    g_wave64_attn_out = g_wave64_attn || getenv("M5_WAVE64_ATTN_OUT") != nullptr;
    g_wave64_gu = getenv("M5_WAVE64_GU") != nullptr || getenv("M5_WAVE64_MOE") != nullptr;
    g_wave64_gu_single = getenv("M5_WAVE64_GU_SINGLE") != nullptr;
    g_wave64_down = getenv("M5_WAVE64_DOWN") != nullptr || getenv("M5_WAVE64_MOE") != nullptr;
    g_device_silu = getenv("M5_DEVICE_SILU") != nullptr;
    g_device_gate = getenv("M5_DEVICE_GATE") != nullptr;
    g_device_rms = getenv("M5_DEVICE_RMS") != nullptr;
    g_fused_proj = getenv("M5_FUSED_PROJ") != nullptr;
    g_fused_ropekv = getenv("M5_FUSED_ROPEKV") != nullptr;
    g_fused_attn = getenv("M5_FUSED_ATTN") != nullptr;
    g_fused_combine = getenv("M5_FUSED_COMBINE") != nullptr;
    g_fused_router = getenv("M5_FUSED_ROUTER") != nullptr;
    g_device_router_select = getenv("M5_DEVICE_ROUTER_SELECT") != nullptr;
    g_router_grid_fused = getenv("M5_ROUTER_GRID") != nullptr;
    g_fused_rms_post = getenv("M5_FUSED_RMS_POST") != nullptr;
    g_fused_gu_shared = getenv("M5_FUSED_GU_SHARED") != nullptr;
    g_wave64_small = getenv("M5_WAVE64_SMALL") != nullptr;
    g_fused_down_all = getenv("M5_FUSED_DOWN_ALL") != nullptr;
    g_fused_proj_rope = getenv("M5_FUSED_PROJ_ROPE") != nullptr;
    g_skip_kernel_waits = getenv("M5_SKIP_KERNEL_WAITS") != nullptr;
    if (g_skip_kernel_waits) setenv("CLVK_ASYNC_SUBMIT", "0", 1);
    g_perm_x = getenv("M5_PERM_X") != nullptr;
    g_perm_mask = g_perm_x ? 15 : 0;
    if (const char * pm = getenv("M5_PERM_MASK")) g_perm_mask = std::atoi(pm);
    g_rope_in_attn = getenv("M5_ROPE_IN_ATTN") != nullptr;
    g_sep_silu = getenv("M5_SEP_SILU") != nullptr;
    g_sep_gate = getenv("M5_SEP_GATE") != nullptr;
    g_attn128 = getenv("M5_ATTN128") != nullptr;
    g_wave_group = 64;
    if (const char * wg = getenv("M5_WAVE_GROUP")) {
        const int v = std::atoi(wg);
        if (v == 64 || v == 128 || v == 256) g_wave_group = v;
    }
    g_rms_group = 64;
    if (const char * rg = getenv("M5_RMS_GROUP")) {
        const int v = std::atoi(rg);
        if (v == 64 || v == 128 || v == 256) g_rms_group = v;
    }
    r = GpuRunner();
    try {
        if (g_gpu_prof)
            g_q = new sycl::queue{sycl::property_list{sycl::property::queue::in_order{},
                                                      sycl::property::queue::enable_profiling{}}};
        else
            g_q = new sycl::queue{sycl::property::queue::in_order{}};  // in-order: RX580 requirement
    } catch (sycl::exception const & e) {
        err = std::string("queue creation failed: ") + e.what();
        return false;
    }
    if (!m5_load(model_path, r.model, err)) return false;
    const Geometry & g = r.model.geo;
    {   // the kernels hardcode these quant layouts; refuse anything else loudly
        auto need = [&](const Tensor * t, QT want, const char * what) -> bool {
            if (!t) { err = std::string(what) + " is missing"; return false; }
            if (t->type != want) { err = std::string(what) + " has an unsupported type"; return false; }
            return true;
        };
        if (!need(r.model.token_embd, QT::Q4_K, "token_embd.weight")) return false;
        if (!need(r.model.output, QT::Q6_K, "output.weight")) return false;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (!need(r.model.attn_q[(size_t) l], QT::Q4_K, "attn_q")) return false;
            if (!need(r.model.attn_k[(size_t) l], QT::Q4_K, "attn_k")) return false;
            if (!need(r.model.attn_gate[(size_t) l], QT::Q4_K, "attn_gate")) return false;
            if (!need(r.model.attn_output[(size_t) l], QT::Q4_K, "attn_output")) return false;
            if (l < g.n_dense_lead) {
                if (!need(r.model.ffn_gate[(size_t) l], QT::Q4_K, "ffn_gate")) return false;
                if (!need(r.model.ffn_up[(size_t) l], QT::Q4_K, "ffn_up")) return false;
            } else {
                if (!need(r.model.ffn_gate_exps[(size_t) l], QT::Q4_K, "ffn_gate_exps")) return false;
                if (!need(r.model.ffn_up_exps[(size_t) l], QT::Q4_K, "ffn_up_exps")) return false;
                if (!need(r.model.ffn_gate_shexp[(size_t) l], QT::Q4_K, "ffn_gate_shexp")) return false;
                if (!need(r.model.ffn_up_shexp[(size_t) l], QT::Q4_K, "ffn_up_shexp")) return false;
            }
        }
    }
    r.n_ctx = n_ctx;
    r.n_past = 0;
    if (n_ctx < 64) { err = "n_ctx too small"; return false; }

    // ---- upload plan: every tensor -> a 256B-aligned slot in one usm arena (all resident)
    DevModel dm;
    dm.layers.assign((size_t) g.n_layers, LayerDev());
    std::vector<Upload> plan;
    plan.push_back({r.model.token_embd, (const void **) &dm.token_embd});
    plan.push_back({r.model.output_norm, (const void **) &dm.output_norm});
    plan.push_back({r.model.output, (const void **) &dm.output});
    for (int64_t l = 0; l < g.n_layers; ++l) {
        LayerDev & L = dm.layers[(size_t) l];
        plan.push_back({r.model.attn_norm[(size_t) l], (const void **) &L.attn_norm});
        plan.push_back({r.model.attn_q[(size_t) l], (const void **) &L.attn_q});
        plan.push_back({r.model.attn_k[(size_t) l], (const void **) &L.attn_k});
        plan.push_back({r.model.attn_v[(size_t) l], (const void **) &L.attn_v});
        L.attn_v_qt = qt_of(r.model.attn_v[(size_t) l]);
        plan.push_back({r.model.attn_gate[(size_t) l], (const void **) &L.attn_gate});
        plan.push_back({r.model.attn_output[(size_t) l], (const void **) &L.attn_output});
        plan.push_back({r.model.ffn_norm[(size_t) l], (const void **) &L.ffn_norm});
        if (l < g.n_dense_lead) {
            plan.push_back({r.model.ffn_gate[(size_t) l], (const void **) &L.ffn_gate});
            plan.push_back({r.model.ffn_up[(size_t) l], (const void **) &L.ffn_up});
            plan.push_back({r.model.ffn_down[(size_t) l], (const void **) &L.ffn_down});
            L.dense_down_qt = qt_of(r.model.ffn_down[(size_t) l]);
        } else {
            plan.push_back({r.model.ffn_gate_inp[(size_t) l], (const void **) &L.ffn_gate_inp});
            plan.push_back({r.model.exp_probs_b[(size_t) l], (const void **) &L.exp_probs_b});
            plan.push_back({r.model.ffn_gate_exps[(size_t) l], (const void **) &L.ffn_gate_exps});
            plan.push_back({r.model.ffn_up_exps[(size_t) l], (const void **) &L.ffn_up_exps});
            plan.push_back({r.model.ffn_down_exps[(size_t) l], (const void **) &L.ffn_down_exps});
            L.down_exps_qt = qt_of(r.model.ffn_down_exps[(size_t) l]);
            L.down_exps_expert_bytes = r.model.ffn_down_exps[(size_t) l]->bytes / (size_t) g.n_expert;
            if (L.down_exps_qt == 1) L.down_exps_expert_bytes = (L.down_exps_expert_bytes / 144u) * 192u;
            if (L.down_exps_qt == 2)
                L.down_exps_expert_bytes = (L.down_exps_expert_bytes / 210u) * 276u;
            plan.push_back({r.model.ffn_gate_shexp[(size_t) l], (const void **) &L.ffn_gate_shexp});
            plan.push_back({r.model.ffn_up_shexp[(size_t) l], (const void **) &L.ffn_up_shexp});
            plan.push_back({r.model.ffn_down_shexp[(size_t) l], (const void **) &L.ffn_down_shexp});
            L.down_shexp_qt = qt_of(r.model.ffn_down_shexp[(size_t) l]);
            L.down_shexp_bytes = r.model.ffn_down_shexp[(size_t) l]->bytes;
            if (L.down_shexp_qt == 1) L.down_shexp_bytes = (L.down_shexp_bytes / 144u) * 192u;
            if (L.down_shexp_qt == 2)
                L.down_shexp_bytes = (L.down_shexp_bytes / 210u) * 276u;
        }
    }

    // ---- upload every tensor into its OWN usm buffer. The RX580 driver caps a single buffer at
    // 2047 MiB and splits anything larger into chunks, but kernel-side base+offset arithmetic is
    // only reliable inside one buffer (shim.cpp: split allocations read wrong memory past chunk
    // 0). Every MiniCPM5 tensor is well under that cap, so per-tensor buffers stay exact - one
    // arena would be split and corrupt expert/attention weight reads.
    size_t total = 0;
    for (const Upload & up : plan) {
        if (!up.t) continue;
        size_t db = up.t->bytes;
        if (up.t->type == QT::Q4_K) {
            if (db % 144u) { err = "Q4_K tensor size not a multiple of 144"; return false; }
            db = (db / 144u) * 192u;
        } else if (up.t->type == QT::Q6_K) {
            if (db % 210u) { err = "Q6_K tensor size not a multiple of 210"; return false; }
            db = (db / 210u) * 276u;
        }
        total += db;
    }
    for (const Upload & up : plan) {
        const Tensor * t = up.t;
        if (!t) { *up.dst = nullptr; continue; }
        size_t dev_bytes = t->bytes;
        if (t->type == QT::Q4_K) dev_bytes = (t->bytes / 144u) * 192u;
        else if (t->type == QT::Q6_K) dev_bytes = (t->bytes / 210u) * 276u;
        if (dev_bytes > (2047u << 20)) {
            err = std::string("tensor exceeds the 2047 MiB single-buffer ceiling: ") + up.t->name;
            return false;
        }
        uint8_t * p = usm_alloc<uint8_t>((int64_t) dev_bytes, err, "weight tensor");
        if (!p) return false;
        try {
            if (t->type == QT::Q4_K) {
                // 144 -> 192B block: [0..127] qs, [128..191] 8*(float ds, float mm).
                if (t->bytes % 144u) { err = "Q4_K tensor size not a multiple of 144"; return false; }
                const size_t nblk = t->bytes / 144u;
                const uint8_t * src = (const uint8_t *) t->data;
                std::vector<uint8_t> tmp(dev_bytes);
                for (size_t bl = 0; bl < nblk; ++bl) {
                    const uint8_t * sblk = src + bl * 144u;
                    uint8_t * dblk = tmp.data() + bl * 192u;
                    std::memcpy(dblk, sblk + 16, 128);
                    const uint8_t * q = sblk + 4;
                    uint16_t d16, dm16;
                    std::memcpy(&d16, sblk, 2); std::memcpy(&dm16, sblk + 2, 2);
                    const float dh = host_f16_to_f32(d16), dmh = host_f16_to_f32(dm16);
                    for (int j = 0; j < 8; ++j) {
                        uint8_t sc, mn;
                        if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
                        else { sc = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
                               mn = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
                        const float ds = dh * (float) sc, mm = dmh * (float) mn;
                        std::memcpy(dblk + 128 + 8 * j, &ds, 4);
                        std::memcpy(dblk + 132 + 8 * j, &mm, 4);
                    }
                }
                g_q->memcpy(p, tmp.data(), dev_bytes).wait();
            } else if (t->type == QT::Q6_K) {
                // Repack each 210-byte Q6_K block to 276 bytes:
                //   [0..255]   signed int8 q values in [lane:64][k:4] order
                //   [256..271] 16 int8 scales (already [half][is] grouped 4 bytes)
                //   [272..273] d half, [274..275] padding
                // Each lane then loads its 4 weights with one uint32 load.
                if (t->bytes % 210u) { err = "Q6_K tensor size not a multiple of 210"; return false; }
                const size_t nblk = t->bytes / 210u;
                const uint8_t * src = (const uint8_t *) t->data;
                std::vector<uint8_t> tmp(dev_bytes, 0);
                for (size_t bl = 0; bl < nblk; ++bl) {
                    const uint8_t * sblk = src + bl * 210u;
                    uint8_t * dblk = tmp.data() + bl * 276u;
                    for (int half = 0; half < 2; ++half) {
                        const uint8_t * ql = sblk + half * 64;
                        const uint8_t * qh = sblk + 128 + half * 32;
                        for (int t = 0; t < 32; ++t) {
                            const int lane = half * 32 + t;
                            const int q0 = (((ql[t] & 0xF) | ((qh[t] & 3) << 4))) - 32;
                            const int q1 = (((ql[t + 32] & 0xF) | (((qh[t] >> 2) & 3) << 4))) - 32;
                            const int q2 = ((((ql[t] >> 4) & 0xF) | (((qh[t] >> 4) & 3) << 4))) - 32;
                            const int q3 = ((((ql[t + 32] >> 4) & 0xF) | (((qh[t] >> 6) & 3) << 4))) - 32;
                            dblk[lane * 4 + 0] = (uint8_t) (int8_t) q0;
                            dblk[lane * 4 + 1] = (uint8_t) (int8_t) q1;
                            dblk[lane * 4 + 2] = (uint8_t) (int8_t) q2;
                            dblk[lane * 4 + 3] = (uint8_t) (int8_t) q3;
                        }
                    }
                    const uint8_t * sc = sblk + 192;
                    for (int half = 0; half < 2; ++half) {
                        for (int is = 0; is < 2; ++is) {
                            uint8_t * dst = dblk + 256 + (half * 2 + is) * 4;
                            dst[0] = sc[half * 8 + is + 0];
                            dst[1] = sc[half * 8 + is + 2];
                            dst[2] = sc[half * 8 + is + 4];
                            dst[3] = sc[half * 8 + is + 6];
                        }
                    }
                    std::memcpy(dblk + 272, sblk + 208, 2);
                }
                g_q->memcpy(p, tmp.data(), dev_bytes).wait();
            } else {
                g_q->memcpy(p, t->data, t->bytes).wait();   // host mmap -> device usm
            }
        } catch (sycl::exception const & e) {
            err = std::string("weight upload failed: ") + e.what();
            return false;
        }
        *up.dst = p;
        r.dev_ptr.push_back(p);   // tracked so m5_sycl_free can release every weight buffer
    }
    r.dev_model = dm;
    fprintf(stderr, "m5_sycl: uploaded %zu MiB of weights in per-tensor buffers (all resident, RX 580 16 GiB)\n", total >> 20);

    // ---- KV cache (fp16) + activation buffers (usm device) - same layout as the P4 path
    const int64_t kvd = g.n_head_kv * g.head_dim;
    r.d_kv_k = usm_alloc<float>((int64_t) g.n_layers * n_ctx * kvd, err, "kv_k");
    r.d_kv_v = usm_alloc<float>((int64_t) g.n_layers * n_ctx * kvd, err, "kv_v");
    if (!r.d_kv_k || !r.d_kv_v) return false;
    const int64_t N = g.n_embd, HD = g.head_dim, NH = g.n_head, qd = NH * HD;
    auto af = [&](float ** p, int64_t n, const char * what) -> bool {
        *p = usm_alloc<float>(n, err, what);
        return *p != nullptr;
    };
    // The expert gate/up dot scratch must cover the widest consumer: the grouped routed path
    // (top_k * n_ff_exp) or the dense lead layer (its ffn_gate width).
    const int64_t gu_scratch = std::max<int64_t>(
        (g.top_k + 1) * g.n_ff_exp,
        g.n_dense_lead > 0 ? r.model.ffn_gate[(size_t) 0]->shape[1] : 0);
    if (!af(&r.d_x, N, "d_x") || !af(&r.d_h, N, "d_h") || !af(&r.d_h2, N, "d_h2")
        || !af(&r.d_q, qd, "d_q") || !af(&r.d_g, qd, "d_g") || !af(&r.d_attn, qd, "d_attn")
        || !af(&r.d_o, N, "d_o") || !af(&r.d_kcur, kvd, "d_kcur") || !af(&r.d_vcur, kvd, "d_vcur")
        || !af(&r.d_ffn, N, "d_ffn") || !af(&r.d_shared_down, N, "d_shared_down")
        || !af(&r.d_router, g.n_expert, "d_router") || !af(&r.d_wts, g.top_k, "d_wts")
        || !af(&r.d_logits, g.n_vocab, "d_logits")
        || !af(&r.d_ga, gu_scratch, "d_ga") || !af(&r.d_au, gu_scratch, "d_au")
        || !af(&r.d_rms_mean, 1, "d_rms_mean")
        || !af(&r.d_rope_cos, n_ctx * (HD / 2), "d_rope_cos")
        || !af(&r.d_rope_sin, n_ctx * (HD / 2), "d_rope_sin")
        || !af(&r.d_scores, (int64_t) g.n_head * (n_ctx + 1), "d_scores")
        || !af(&r.d_downs, g.top_k * N, "d_downs"))
        return false;
    // Identity permuted layout: the permuted buffers are just aliases of the normal vectors,
    // so producers skip the duplicate store and Q4 pair helpers read 4 contiguous floats per lane.
    r.d_h_perm = r.d_h;
    r.d_h2_perm = r.d_h2;
    r.d_attn_perm = r.d_attn;
    r.d_au_perm = r.d_au;
    r.d_h_q6 = usm_alloc<float>(N, err, "d_h_q6");
    r.d_au_q6 = usm_alloc<float>(gu_scratch, err, "d_au_q6");
    if (!r.d_h_q6 || !r.d_au_q6) return false;
    r.d_sel = usm_alloc<int64_t>(g.top_k, err, "d_sel");
    if (!r.d_sel) return false;
    r.d_argmax = usm_alloc<int32_t>(1, err, "d_argmax");
    if (!r.d_argmax) return false;
    r.d_rms_part = usm_alloc<double>(8, err, "d_rms_part");
    if (!r.d_rms_part) return false;
    r.d_router_counter = usm_alloc<int>(1, err, "d_router_counter");
    if (!r.d_router_counter) return false;
    { const int zero = 0; g_q->memcpy(r.d_router_counter, &zero, sizeof(int)).wait(); }

    // ---- rope tables, built ONCE on the host with glibc cosf/sinf. The oracle's rope_head
    // takes pair j's angle as (float)pos multiplied j times by powf(base, -2/n_dims) and
    // applies cosf/sinf to it; this reproduces that exact sequence, so the kernel reads
    // bitwise-identical trig instead of the backend's ~1-ULP device trig (math_probe).
    {
        const float ts = std::powf(g.rope_base, -2.0f / (float) HD);
        std::vector<float> tc((size_t) n_ctx * (HD / 2)), tsn((size_t) n_ctx * (HD / 2));
        for (int64_t pos = 0; pos < n_ctx; ++pos) {
            float theta = (float) pos;
            for (int64_t j = 0; j < HD / 2; ++j) {
                tc[(size_t) pos * (HD / 2) + (size_t) j] = std::cosf(theta);
                tsn[(size_t) pos * (HD / 2) + (size_t) j] = std::sinf(theta);
                theta *= ts;
            }
        }
        g_q->memcpy(r.d_rope_cos, tc.data(), tc.size() * sizeof(float)).wait();
        g_q->memcpy(r.d_rope_sin, tsn.data(), tsn.size() * sizeof(float)).wait();
    }

    // ---- host handshake buffers (the bitwise path: every transcendental/division runs here
    // with glibc, which is what the CPU oracle uses - see the host helpers in m5_sycl.cpp)
    auto hf = [&](float ** p, int64_t n, const char * what) -> bool {
        *p = (float *) std::malloc((size_t) n * sizeof(float));
        if (!*p) { err = std::string("host alloc failed: ") + what; return false; }
        return true;
    };
    if (!hf(&r.h_logits, g.n_vocab, "h_logits")
        || !hf(&r.h_rms_mean, 1, "h_rms_mean")
        || !hf(&r.h_router, g.n_expert, "h_router")
        || !hf(&r.h_probs, g.n_expert, "h_probs")
        || !hf(&r.h_wts, g.top_k, "h_wts")
        || !hf(&r.h_ga, gu_scratch, "h_ga") || !hf(&r.h_au, gu_scratch, "h_au")
        || !hf(&r.h_scores, (int64_t) g.n_head * (n_ctx + 1), "h_scores")
        || !hf(&r.h_attn, qd, "h_attn") || !hf(&r.h_gate, qd, "h_gate"))
        return false;
    r.h_sel = (int64_t *) std::malloc((size_t) g.top_k * sizeof(int64_t));
    if (!r.h_sel) { err = "host alloc failed: h_sel"; return false; }
    r.h_argmax = (int32_t *) std::malloc(sizeof(int32_t));
    if (!r.h_argmax) { err = "host alloc failed: h_argmax"; return false; }
    return true;
}

}  // namespace m5

namespace m5 {   // (reopened) kernel launchers - each submits one in-order SYCL kernel.

// RMSNorm, split for the bitwise path: math_probe showed the device's float/double sqrt and
// division are ~1-2 ULP synthetic approximations while x86's are correctly rounded (glibc's
// sqrtf IS the hardware sqrtss), and the oracle computes its scale on the CPU. So the device
// does the two halves it is proven bitwise at - the serial double sum of squares (mean out;
// math_probe3: bit-identical to the oracle) and the pure-multiply apply - and the host does
// the one scalar division+sqrt with glibc, exactly as the oracle does.
// Kernel 1: serial double sum -> mean = (float)(sum/n) into mean_out[0].
static void sycl_rmsnorm_sum(const float * x, float * mean_out, int64_t n, std::string & err) {
    const int64_t t_prof = prof_now();
    try {
        if (g_wave64_rms) {
            M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(64), sycl::range<1>(64)),
                              [=](sycl::nd_item<1> it) {
                const int lane = (int) it.get_local_id(0);
                double part = 0.0;
                for (int64_t i = lane; i < n; i += 64) {
                    const float v = x[i];
                    part += (double) (v * v);
                }
                const auto sg = it.get_sub_group();
                const double sum = sycl::reduce_over_group(sg, part, sycl::plus<double>());
                if (lane == 0) mean_out[0] = (float) (sum / (double) n);
            }));
            prof_acc("rmsnorm_sum", t_prof);
            return;
        }
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
            double sum = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const float v = x[i];
                sum += (double) (v * v);
            }
            mean_out[0] = (float) (sum / (double) n);
        }));
    } catch (sycl::exception const & e) { err = std::string("rmsnorm_sum: ") + e.what(); }
    prof_acc("rmsnorm_sum", t_prof);
}

// Kernel 2: y[i] = (x[i] * scale) * w[i] - the oracle's elementwise order, pure multiplies
// (bitwise on the device, math_probe5).
static void sycl_rmsnorm_apply(const float * x, const float * w, float scale, float * y,
                               int64_t n, std::string & err) {
    const int64_t t_prof = prof_now();
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            y[id[0]] = x[id[0]] * scale * w[id[0]];
        }));
    } catch (sycl::exception const & e) { err = std::string("rmsnorm_apply: ") + e.what(); }
    prof_acc("rmsnorm_apply", t_prof);
}

// Fused bitwise RMSNorm: same 64-lane double reduction as M5_WAVE64_RMS, then exact
// device sqrt/div for the scale and the elementwise apply in the same launch.
static void sycl_rmsnorm_fused(const float * x, const float * w, float eps, float * y,
                               int64_t n, double * part_buf, std::string & err,
                               float * y_perm = nullptr, float * y_q6 = nullptr) {
    const int64_t t_prof = prof_now();
    const int lsz = g_rms_group;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) lsz),
                                            sycl::range<1>((size_t) lsz)),
                          [=](sycl::nd_item<1> it) {
            const int lane = (int) it.get_local_id(0);
            double part = 0.0;
            for (int64_t i = lane; i < n; i += lsz) {
                const float v = x[i];
                part += (double) (v * v);
            }
            if (lsz == 64) {
                const auto sg = it.get_sub_group();
                const double sum = sycl::reduce_over_group(sg, part, sycl::plus<double>());
                const float mean = (float) (sum / (double) n);
                const float scale = m5_exact_div(1.0f, m5_exact_sqrt(mean + eps));
                for (int64_t i = lane; i < n; i += lsz) {
                    const float v = x[i] * scale * w[i];
                    y[i] = v;
                    if (y_perm && y_perm != y) y_perm[m5_perm_idx(i)] = v;
                    if (y_q6) y_q6[m5_q6_perm_idx(i)] = v;
                }
            } else {
                const auto sg = it.get_sub_group();
                const double ps = sycl::reduce_over_group(sg, part, sycl::plus<double>());
                const int nsub = lsz / 64;
                if ((lane & 63) == 0) part_buf[lane >> 6] = ps;
                sycl::group_barrier(it.get_group());
                if (lane == 0) {
                    double total = 0.0;
                    for (int s = 0; s < nsub; ++s) total += part_buf[s];
                    const float mean = (float) (total / (double) n);
                    part_buf[0] = (double) m5_exact_div(1.0f, m5_exact_sqrt(mean + eps));
                }
                sycl::group_barrier(it.get_group());
                const float scale = (float) part_buf[0];
                for (int64_t i = lane; i < n; i += lsz) {
                    const float v = x[i] * scale * w[i];
                    y[i] = v;
                    if (y_perm && y_perm != y) y_perm[m5_perm_idx(i)] = v;
                    if (y_q6) y_q6[m5_q6_perm_idx(i)] = v;
                }
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("rmsnorm_fused: ") + e.what(); }
    prof_acc("rmsnorm_fused", t_prof);
}

}  // namespace m5

namespace m5 {   // (reopened) dequant helpers - the validated risk_dequant.cpp logic, reused
                 // verbatim so a kernel matches the oracle bitwise. These run inside kernels.

// fp16 -> fp32 (exact, branchless). Q4_K / Q6_K blocks store d / dmin as half; attention
// KV values are rounded to half too. The branchy version was ~30% of the Q4 wave64 lane
// time on the RX 580 (uniform branch + inlined clz path); computing all three cases and
// selecting with masks is bit-exact for every uint16_t and much faster.
static inline float f16_to_f32(uint16_t h) {
    // Native cl_khr_fp16 conversion from bit pattern: verified bit-identical to the
    // branchless integer/mask version over all 65536 uint16 inputs (half_probe.cpp).
    return (float) sycl::bit_cast<sycl::half>(h);
}

// Weight-block headers share the exact same conversion; no inf/NaN special cases needed
// because the accepted Q4_K/Q6_K files were scanned to contain none, and the native
// conversion is exact for all finite halfs anyway.
static inline float f16_to_f32_hdr(uint16_t h) {
    return (float) sycl::bit_cast<sycl::half>(h);
}

// Small nonnegative integer (0..63) -> exact float using the 2^23 magic-bit trick.
static inline float small_u_to_f(uint32_t u) {
    uint32_t bits = 0x4B000000u | u;
    float f;
    std::memcpy(&f, &bits, 4);
    return f - 8388608.0f;
}

// Unpack the 6-bit scale / min pair for Q4_K sub-block j. The 8 pairs are stored in the
// same 12 scale bytes, repacked per block at upload time as 8 consecutive 12-bit values
// (v = scale | min<<6, LSB-first): a single 16-bit load + shift replaces the old three byte
// loads and bit shuffles in every Q4 wave64 inner loop. Host-side repack is in
// m5_sycl_load; original GGUF block layout is never modified on disk.
static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    uint16_t raw;
    const int bitpos = j * 12;
    std::memcpy(&raw, q + (bitpos >> 3), 2);
    const uint32_t v = (raw >> (bitpos & 7)) & 0xFFFu;
    *d = (uint8_t) (v & 63u);
    *m = (uint8_t) ((v >> 6) & 63u);
}

// Dequantise one weight w (0..255) of a transformed 192-byte Q4_K block.
static float q4k_weight(const uint8_t * blk, int w) {
    const int sb = w >> 5, t = w & 31;
    const int j = sb >> 1, high = sb & 1;
    const uint8_t qb = blk[32 * j + t];
    const int qv = high ? (qb >> 4) : (qb & 0xF);
    float ds, mm;
    std::memcpy(&ds, blk + 128 + 8 * sb, 4);
    std::memcpy(&mm, blk + 132 + 8 * sb, 4);
    return ds * small_u_to_f(qv) - mm;
}

// Token embedding: gather `token`'s row and dequantise Q4_K into x[0..n). One work-item per
// output element (naive, correctness-first); n is a multiple of 256 as the layout requires.
static void sycl_embed(const uint8_t * embd, int64_t n, int token, float * x, std::string & err) {
    const int64_t t_prof = prof_now();
    const int64_t nblk = n / 256;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const int64_t i = id[0];
            const uint8_t * row = embd + (size_t) token * (size_t) nblk * 192;
            x[i] = q4k_weight(row + (size_t)(i >> 8) * 192, (int)(i & 255));
        }));
    } catch (sycl::exception const & e) { err = std::string("embed: ") + e.what(); }
    prof_acc("embed", t_prof);
}

}  // namespace m5

namespace m5 {   // (reopened) Q6_K dequant + the GEMV that consumes all three quant paths

// (The per-weight q6k_weight helper was replaced by the hoisted q6k_block_dot below; the
// per-weight form is preserved in q6k_test.cpp as the bitwise reference.)

// ---------------------------------------------------------------- hoisted block dequant
//
// Phase B (speed): the naive kernels re-decode each block's d/minv/scales for EVERY weight
// (~15 of ~25 ops per Q4_K weight are redundant decode). This decodes the block parameters
// ONCE into private registers, then dequantises each weight with cheap nibble math. Verified
// bitwise-identical to the per-weight q4k_weight path (hoist_test: 0/32768 diffs) and ~6.8x
// faster - same values, same serial accumulation order (sub-block-major p-outer/t-inner visits
// weights 0..255 in order), so the oracle-exact path is preserved bit for bit.

// acc += (dequantised 192-byte Q4_K block) . xs[0..255]
static inline void q4k_block_dot(const uint8_t * blk, const float * xs, float & acc) {
    const uint8_t * qs = blk;
    for (int p = 0; p < 8; ++p) {
        float dsp, mmp;
        std::memcpy(&dsp, blk + 128 + 8 * p, 4);
        std::memcpy(&mmp, blk + 132 + 8 * p, 4);
        const uint8_t * qbase = qs + (size_t) 16 * (p - (p & 1));
        const int high = p & 1;
        for (int t = 0; t < 32; ++t) {
            const uint8_t qb = qbase[t];
            const float qv = high ? small_u_to_f(qb >> 4) : small_u_to_f(qb & 0xF);
            acc += (dsp * qv - mmp) * xs[p * 32 + t];
        }
    }
}

// acc += (dequantised 210-byte Q6_K block) . xs[0..255]. The oracle fills y[0..255]
// (dequant_block_q6k) then dots y in index order (gemv_col_q6k); y is q1-major (all q1, then
// q2, q3, q4, per half), so this runs 4 branchless passes per half in that order, with d
// decoded once. Verified bitwise-identical to the per-weight q6k_weight path (q6k_test:
// 0/8192 diffs).
// Q6_K scale repack: each (half, is) group's four int8 scales are stored contiguously
// at blk+192 + (half*2+is)*4, so a lane needs one 32-bit load instead of four strided byte
// loads. Repacked at upload time in m5_sycl_load.
static inline void q6k_load_scales(const uint8_t * blk, int half, int is, int8_t out[4]) {
    uint32_t sw;
    std::memcpy(&sw, blk + 192 + (size_t) (half * 2 + is) * 4, 4);
    out[0] = (int8_t) (sw & 0xFFu);
    out[1] = (int8_t) ((sw >> 8) & 0xFFu);
    out[2] = (int8_t) ((sw >> 16) & 0xFFu);
    out[3] = (int8_t) ((sw >> 24) & 0xFFu);
}

static inline uint32_t q6k_load_scales_u32(const uint8_t * blk, int half, int is) {
    uint32_t sw;
    std::memcpy(&sw, blk + 192 + (size_t) (half * 2 + is) * 4, 4);
    return sw;
}

static inline void q6k_block_dot(const uint8_t * blk, const float * xs, float & acc) {
    uint16_t d16; std::memcpy(&d16, blk + 208, 2);
    const float d = f16_to_f32(d16);
    const uint8_t * ql = blk, * qh = blk + 128;
    for (int half = 0; half < 2; ++half) {
        const uint8_t * qlo = ql + (size_t) half * 64;
        const uint8_t * qhi = qh + (size_t) half * 32;
        const float * xsb = xs + (size_t) half * 128;
        int8_t s0[4], s1[4];
        q6k_load_scales(blk, half, 0, s0);
        q6k_load_scales(blk, half, 1, s1);
        for (int l = 0; l < 32; ++l) {           // q1 -> weights 0..31
            const int is = l >> 4;
            const int8_t * sco = is ? s1 : s0;
            const int low = qlo[l] & 0xF, high = (qhi[l] >> 0) & 3;
            const int q = (low | (high << 4)) - 32;
            acc += (d * (float) sco[0] * (float) q) * xsb[l];
        }
        for (int l = 0; l < 32; ++l) {           // q2 -> weights 32..63
            const int is = l >> 4;
            const int8_t * sco = is ? s1 : s0;
            const int low = qlo[l + 32] & 0xF, high = (qhi[l] >> 2) & 3;
            const int q = (low | (high << 4)) - 32;
            acc += (d * (float) sco[1] * (float) q) * xsb[l + 32];
        }
        for (int l = 0; l < 32; ++l) {           // q3 -> weights 64..95
            const int is = l >> 4;
            const int8_t * sco = is ? s1 : s0;
            const int low = (qlo[l] >> 4) & 0xF, high = (qhi[l] >> 4) & 3;
            const int q = (low | (high << 4)) - 32;
            acc += (d * (float) sco[2] * (float) q) * xsb[l + 64];
        }
        for (int l = 0; l < 32; ++l) {           // q4 -> weights 96..127
            const int is = l >> 4;
            const int8_t * sco = is ? s1 : s0;
            const int low = (qlo[l + 32] >> 4) & 0xF, high = (qhi[l] >> 6) & 3;
            const int q = (low | (high << 4)) - 32;
            acc += (d * (float) sco[3] * (float) q) * xsb[l + 96];
        }
    }
}

// Experimental Q4_K wave64 dot. The RX 580 backend exposes 64-lane subgroups; lane
// (lane&31) owns one position in each 32-value Q4_K sub-block, while the two 32-lane
// halves split even/odd sub-blocks. The 64-lane subgroup reduces each output in one kernel.
// Accumulation order differs from the serial oracle, so this is opt-in and must pass
// end-to-end token gates before it can be considered for default use.
static inline float q4k_wave64_lane_dot(const uint8_t * col, int64_t nblk,
                                        const float * x, int lane);
static inline float u32_as_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

template <bool PERM>
static inline float q4k_wave64_lane_dot_pair(const uint8_t * c0, const uint8_t * c1,
                                             int64_t nblk, const float * h, const uint64_t * hp64,
                                             int lane, float & out1);
static inline float q4k_wave64_lane_dot_perm(const uint8_t * col, int64_t nblk,
                                             const float * xp, int lane);
template <bool PERM>
static void q4k_wave64_gemv_t(const uint8_t * w, int64_t a, int64_t b, const float * x,
                              float * y, float * residual, const float * combine_downs,
                              const float * combine_wts, int combine_top_k, int64_t combine_n,
                              std::string & err, const float * post_rms_w,
                              float * post_rms_y, float * post_rms_y_perm, float eps,
                              int * rms_counter, const float * x_perm) {
    const int64_t nblk = a / 256;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(b)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t j = gid >> 6;
            if (j >= b) return;
            const int lane = (int) (gid & 63);
            const uint8_t * col = w + (size_t) j * (size_t) nblk * 192;
            const float acc = PERM ? q4k_wave64_lane_dot_perm(col, nblk, x_perm, lane)
                                    : q4k_wave64_lane_dot(col, nblk, x, lane);
            const auto sg = it.get_sub_group();
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                if (combine_downs) {
                    float acc = 0.0f;
                    for (int i = 0; i < combine_top_k; ++i)
                        acc += combine_wts[i] * combine_downs[(size_t) i * (size_t) combine_n + (size_t) j];
                    acc += sum;
                    residual[j] += acc;
                } else if (residual) residual[j] += sum;
                else y[j] = sum;
            }
            if (post_rms_w)
                m5_post_rms_arrive(residual, post_rms_w, eps, post_rms_y, post_rms_y_perm,
                                   b, lane, sg, rms_counter);
        }));
    } catch (sycl::exception const & e) {
        err = std::string("q4k_wave64_gemv: ") + e.what();
    }
}

template <bool PERM>
static inline float q4k_wave64_lane_dot_pair(const uint8_t * c0, const uint8_t * c1,
                                             int64_t nblk, const float * h, const float * hp,
                                             int lane, float & out1);

// Paired Q4_K GEMV: one subgroup computes two adjacent output columns sharing x/sx.
// Per-column math and accumulation order are identical to q4k_wave64_gemv_t.
template <bool PERM>
static void q4k_wave64_gemv_pair_t(const uint8_t * w, int64_t a, int64_t b, const float * x,
                                   const float * x_perm, float * y, float * residual,
                                   std::string & err, const float * post_rms_w,
                                   float * post_rms_y, float * post_rms_y_perm, float eps,
                                   int * rms_counter) {
    const int64_t nblk = a / 256;
    const int64_t nout = b / 2;
    const uint64_t * xp64 = reinterpret_cast<const uint64_t *>(PERM ? x_perm : x);
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t out = gid >> 6;
            if (out >= nout) return;
            const int64_t j0 = 2 * out, j1 = j0 + 1;
            const int lane = (int) (gid & 63);
            const uint8_t * c0 = w + (size_t) j0 * (size_t) nblk * 192;
            const uint8_t * c1 = w + (size_t) j1 * (size_t) nblk * 192;
            float p1;
            const float p0 = q4k_wave64_lane_dot_pair<PERM>(c0, c1, nblk, x, xp64, lane, p1);
            const auto sg = it.get_sub_group();
            const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
            if (lane == 0) {
                if (residual) { residual[j0] += s0; residual[j1] += s1; }
                else { y[j0] = s0; y[j1] = s1; }
            }
            if (post_rms_w) {
                m5_post_rms_arrive(residual, post_rms_w, eps, post_rms_y, post_rms_y_perm,
                                   b, lane, sg, rms_counter);
                m5_post_rms_arrive(residual, post_rms_w, eps, post_rms_y, post_rms_y_perm,
                                   b, lane, sg, rms_counter);
            }
        }));
    } catch (sycl::exception const & e) {
        err = std::string("q4k_wave64_gemv_pair: ") + e.what();
    }
}

static void q4k_wave64_gemv(const uint8_t * w, int64_t a, int64_t b, const float * x,
                            float * y, float * residual, const float * combine_downs,
                            const float * combine_wts, int combine_top_k, int64_t combine_n,
                            std::string & err, const float * post_rms_w = nullptr,
                            float * post_rms_y = nullptr, float * post_rms_y_perm = nullptr,
                            float eps = 0.0f, int * rms_counter = nullptr,
                            const float * x_perm = nullptr) {
    if (!combine_downs && (b & 1) == 0) {
        if (x_perm)
            q4k_wave64_gemv_pair_t<true>(w, a, b, x, x_perm, y, residual, err, post_rms_w,
                                         post_rms_y, post_rms_y_perm, eps, rms_counter);
        else
            q4k_wave64_gemv_pair_t<false>(w, a, b, x, nullptr, y, residual, err, post_rms_w,
                                          post_rms_y, post_rms_y_perm, eps, rms_counter);
        return;
    }
    if (x_perm)
        q4k_wave64_gemv_t<true>(w, a, b, x, y, residual, combine_downs, combine_wts,
                                combine_top_k, combine_n, err, post_rms_w, post_rms_y,
                                post_rms_y_perm, eps, rms_counter, x_perm);
    else
        q4k_wave64_gemv_t<false>(w, a, b, x, y, residual, combine_downs, combine_wts,
                                 combine_top_k, combine_n, err, post_rms_w, post_rms_y,
                                 post_rms_y_perm, eps, rms_counter, nullptr);
}

static inline float q4k_wave64_lane_dot(const uint8_t * col, int64_t nblk,
                                        const float * x, int lane) {
    const int t = lane & 31, b = lane >> 5, nibshift = b * 4;
    float acc = 0.0f;
    for (int bl = 0; bl < (int) nblk; ++bl) {
        const uint8_t * blk = col + bl * 192;
        float ds0, mm0, ds1, mm1, ds2, mm2, ds3, mm3;
        std::memcpy(&ds0, blk + 128 + 8 * b, 4); std::memcpy(&mm0, blk + 132 + 8 * b, 4);
        std::memcpy(&ds1, blk + 128 + 8 * (b+2), 4); std::memcpy(&mm1, blk + 132 + 8 * (b+2), 4);
        std::memcpy(&ds2, blk + 128 + 8 * (b+4), 4); std::memcpy(&mm2, blk + 132 + 8 * (b+4), 4);
        std::memcpy(&ds3, blk + 128 + 8 * (b+6), 4); std::memcpy(&mm3, blk + 132 + 8 * (b+6), 4);
        const uint8_t * qs = blk;
        const uint8_t q0 = qs[t], q1 = qs[t+32], q2 = qs[t+64], q3 = qs[t+96];
        const float * xs = x + bl * 256 + b * 32 + t;
        acc += (ds0 * small_u_to_f((q0 >> nibshift) & 0xF) - mm0) * xs[0];
        acc += (ds1 * small_u_to_f((q1 >> nibshift) & 0xF) - mm1) * xs[64];
        acc += (ds2 * small_u_to_f((q2 >> nibshift) & 0xF) - mm2) * xs[128];
        acc += (ds3 * small_u_to_f((q3 >> nibshift) & 0xF) - mm3) * xs[192];
    }
    return acc;
}

// Permuted-input Q4_K dot (M5_PERM_X=1). Each of the 8 sub-blocks is split across 8 lanes;
// lane (sb*8+c) owns the 4 consecutive weights of sub-block sb at positions 4c..4c+3. All four
// share one scale/min pair (decoded branchlessly) and arrive in one 32-bit weight load; the
// permuted x vector makes each of the four x loads a 64-lane contiguous transaction.
static inline float q4k_wave64_lane_dot_perm(const uint8_t * col, int64_t nblk,
                                             const float * xp, int lane) {
    const int sb = lane >> 3, c = lane & 7, j = sb >> 1, shift = (sb & 1) * 4;
    float acc = 0.0f;
    for (int bl = 0; bl < (int) nblk; ++bl) {
        const uint8_t * blk = col + bl * 192;
        const uint64_t * x64 = reinterpret_cast<const uint64_t *>(xp + bl * 256 + lane * 4);
        const uint64_t xa = x64[0], xb = x64[1];
        const float x0 = u32_as_f32((uint32_t) xa), x1 = u32_as_f32((uint32_t) (xa >> 32));
        const float x2 = u32_as_f32((uint32_t) xb), x3 = u32_as_f32((uint32_t) (xb >> 32));
        float ds, mm;
        std::memcpy(&ds, blk + 128 + 8 * sb, 4);
        std::memcpy(&mm, blk + 132 + 8 * sb, 4);
        uint32_t ww = *reinterpret_cast<const uint32_t *>(blk + j * 32 + c * 4);
        ww >>= shift;
        const float t0 = small_u_to_f(ww & 0xF) * x0;
        const float t1 = small_u_to_f((ww >> 8) & 0xF) * x1;
        const float t2 = small_u_to_f((ww >> 16) & 0xF) * x2;
        const float t3 = small_u_to_f((ww >> 24) & 0xF) * x3;
        acc += ds * ((t0 + t1) + (t2 + t3)) - mm * ((x0 + x1) + (x2 + x3));
    }
    return acc;
}

// Paired permuted Q4_K dot: gate and up columns share the same permuted input block.
// Loading x0..x3 and computing sx once per block halves the x-side traffic/ALU in GU while
// keeping each output's accumulation order bitwise identical to q4k_wave64_lane_dot_perm.
// Typed-pointer version for 192B layout: meta as uint64_t*, weight words as uint32_t*.
static inline float q4k_wave64_lane_dot_perm_pair192(const uint64_t * m0, const uint32_t * w0,
                                                     const uint64_t * m1, const uint32_t * w1,
                                                     int64_t nblk, const uint64_t * xp64,
                                                     int lane, float & out1) {
    const int sb = lane >> 3, c = lane & 7, j = sb >> 1, shift = (sb & 1) * 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    const uint64_t * mp0 = m0 + 16 + sb, * mp1 = m1 + 16 + sb;
    const uint32_t * wp0 = w0 + j * 8 + c, * wp1 = w1 + j * 8 + c;
    const uint64_t * xq = xp64 + lane * 2;
    for (int bl = 0; bl < (int) nblk; ++bl) {
        const uint64_t xa = xq[0], xb = xq[1];
        const float x0 = u32_as_f32((uint32_t) xa), x1 = u32_as_f32((uint32_t) (xa >> 32));
        const float x2 = u32_as_f32((uint32_t) xb), x3 = u32_as_f32((uint32_t) (xb >> 32));
        const float sx = (x0 + x1) + (x2 + x3);
        const uint64_t meta0 = *mp0, meta1 = *mp1;
        const float ds0 = u32_as_f32((uint32_t) meta0), mm0 = u32_as_f32((uint32_t) (meta0 >> 32));
        const float ds1 = u32_as_f32((uint32_t) meta1), mm1 = u32_as_f32((uint32_t) (meta1 >> 32));
        uint32_t ww0 = *wp0, ww1 = *wp1;
        ww0 >>= shift; ww1 >>= shift;
        const float a0 = small_u_to_f(ww0 & 0xF) * x0;
        const float a1 = small_u_to_f((ww0 >> 8) & 0xF) * x1;
        const float a2 = small_u_to_f((ww0 >> 16) & 0xF) * x2;
        const float a3 = small_u_to_f((ww0 >> 24) & 0xF) * x3;
        acc0 += ds0 * ((a0 + a1) + (a2 + a3)) - mm0 * sx;
        const float b0 = small_u_to_f(ww1 & 0xF) * x0;
        const float b1 = small_u_to_f((ww1 >> 8) & 0xF) * x1;
        const float b2 = small_u_to_f((ww1 >> 16) & 0xF) * x2;
        const float b3 = small_u_to_f((ww1 >> 24) & 0xF) * x3;
        acc1 += ds1 * ((b0 + b1) + (b2 + b3)) - mm1 * sx;
        mp0 += 24; mp1 += 24; wp0 += 48; wp1 += 48; xq += 128;
    }
    out1 = acc1;
    return acc0;
}

static inline float q4k_wave64_lane_dot_perm_pair(const uint8_t * col0, const uint8_t * col1,
                                                  int64_t nblk, const uint64_t * xp64, int lane,
                                                  float & out1) {
    const int sb = lane >> 3, c = lane & 7, j = sb >> 1, shift = (sb & 1) * 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    const uint64_t * xq = xp64 + lane * 2;
    for (int bl = 0; bl < (int) nblk; ++bl) {
        const uint64_t xa = xq[0], xb = xq[1];
        const float x0 = u32_as_f32((uint32_t) xa), x1 = u32_as_f32((uint32_t) (xa >> 32));
        const float x2 = u32_as_f32((uint32_t) xb), x3 = u32_as_f32((uint32_t) (xb >> 32));
        const float sx = (x0 + x1) + (x2 + x3);
#define M5_Q4_192COL(CP, ACC) do { \
        const uint8_t * blk = (CP) + bl * 192; \
        uint64_t meta; std::memcpy(&meta, blk + 128 + 8 * sb, 8); \
        const float ds = u32_as_f32((uint32_t) meta), mm = u32_as_f32((uint32_t) (meta >> 32)); \
        uint32_t ww = *reinterpret_cast<const uint32_t *>(blk + j * 32 + c * 4); \
        ww >>= shift; \
        const float t0 = small_u_to_f(ww & 0xF) * x0; \
        const float t1 = small_u_to_f((ww >> 8) & 0xF) * x1; \
        const float t2 = small_u_to_f((ww >> 16) & 0xF) * x2; \
        const float t3 = small_u_to_f((ww >> 24) & 0xF) * x3; \
        (ACC) += ds * ((t0 + t1) + (t2 + t3)) - mm * sx; \
    } while (0)
        M5_Q4_192COL(col0, acc0);
        M5_Q4_192COL(col1, acc1);
#undef M5_Q4_192COL
        xq += 128;
    }
    out1 = acc1;
    return acc0;
}

template <bool PERM>
static inline float q4k_wave64_lane_dot_pair(const uint8_t * c0, const uint8_t * c1,
                                             int64_t nblk, const float * h, const uint64_t * hp64,
                                             int lane, float & out1) {
    if constexpr (PERM)
        return q4k_wave64_lane_dot_perm_pair(c0, c1, nblk, hp64, lane, out1);
    const float a = q4k_wave64_lane_dot(c0, nblk, h, lane);
    out1 = q4k_wave64_lane_dot(c1, nblk, h, lane);
    return a;
}

static inline float q6k_wave64_lane_dot(const uint8_t * col, int64_t nblk,
                                        const float * x, int lane) {
    const int half = lane >> 5;
    const int t = lane & 31;
    float acc = 0.0f;
    for (int64_t bl = 0; bl < nblk; ++bl) {
        const uint8_t * blk = col + (size_t) bl * 210;
        uint16_t d16;
        std::memcpy(&d16, blk + 208, 2);
        const float d = f16_to_f32_hdr(d16);
        const uint8_t * ql = blk + (size_t) half * 64;
        const uint8_t * qh = blk + 128 + (size_t) half * 32;
        const int is = t >> 4;
        const uint32_t sw = q6k_load_scales_u32(blk, half, is);
        const int low0 = ql[t] & 0xF, high0 = qh[t] & 3;
        const int low1 = ql[t + 32] & 0xF, high1 = (qh[t] >> 2) & 3;
        const int low2 = (ql[t] >> 4) & 0xF, high2 = (qh[t] >> 4) & 3;
        const int low3 = (ql[t + 32] >> 4) & 0xF, high3 = (qh[t] >> 6) & 3;
        const int q0 = (low0 | (high0 << 4)) - 32;
        const int q1 = (low1 | (high1 << 4)) - 32;
        const int q2 = (low2 | (high2 << 4)) - 32;
        const int q3 = (low3 | (high3 << 4)) - 32;
        const float * xs = x + (size_t) bl * 256 + (size_t) half * 128;
        const float ds0 = d * (float) (int8_t) (sw & 0xFFu);
        const float ds1 = d * (float) (int8_t) ((sw >> 8) & 0xFFu);
        const float ds2 = d * (float) (int8_t) ((sw >> 16) & 0xFFu);
        const float ds3 = d * (float) (int8_t) ((sw >> 24) & 0xFFu);
        acc += (ds0 * (float) q0) * xs[t];
        acc += (ds1 * (float) q1) * xs[t + 32];
        acc += (ds2 * (float) q2) * xs[t + 64];
        acc += (ds3 * (float) q3) * xs[t + 96];
    }
    return acc;
}

// Paired Q6_K dot: two adjacent columns share the input vector loads per block while
// keeping each output's accumulation order identical to q6k_wave64_lane_dot.
static inline float q6k_wave64_lane_dot_pair(const uint8_t * col0, const uint8_t * col1,
                                             int64_t nblk, const uint64_t * xp64, int lane,
                                             float & out1) {
    const int half = lane >> 5;
    const int t = lane & 31;
    const int is = t >> 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    const uint64_t * xq = xp64 + lane * 2;
    for (int bl = 0; bl < (int) nblk; ++bl) {
        const uint64_t xa = xq[0], xb = xq[1];
        const float x0 = u32_as_f32((uint32_t) xa), x1 = u32_as_f32((uint32_t) (xa >> 32));
        const float x2 = u32_as_f32((uint32_t) xb), x3 = u32_as_f32((uint32_t) (xb >> 32));
#define M5_Q6_276_COL(CP, ACC) do { \
        const uint8_t * blk = (CP) + bl * 276; \
        uint32_t qw; std::memcpy(&qw, blk + lane * 4, 4); \
        uint16_t d16; std::memcpy(&d16, blk + 272, 2); \
        const float d = f16_to_f32_hdr(d16); \
        uint32_t sw; std::memcpy(&sw, blk + 256 + (half * 2 + is) * 4, 4); \
        const float ds0 = d * (float) (int8_t) (sw & 0xFFu); \
        const float ds1 = d * (float) (int8_t) ((sw >> 8) & 0xFFu); \
        const float ds2 = d * (float) (int8_t) ((sw >> 16) & 0xFFu); \
        const float ds3 = d * (float) (int8_t) ((sw >> 24) & 0xFFu); \
        (ACC) += (ds0 * (float) (int8_t) (qw & 0xFFu)) * x0; \
        (ACC) += (ds1 * (float) (int8_t) ((qw >> 8) & 0xFFu)) * x1; \
        (ACC) += (ds2 * (float) (int8_t) ((qw >> 16) & 0xFFu)) * x2; \
        (ACC) += (ds3 * (float) (int8_t) ((qw >> 24) & 0xFFu)) * x3; \
    } while (0)
        M5_Q6_276_COL(col0, acc0);
        M5_Q6_276_COL(col1, acc1);
#undef M5_Q6_276_COL
        xq += 128;
    }
    out1 = acc1;
    return acc0;
}

// Four-column Q6_K dot with 276-byte repacked blocks.
static inline float q6k_wave64_lane_dot_quad(const uint8_t * c0, const uint8_t * c1,
                                             const uint8_t * c2, const uint8_t * c3,
                                             int64_t nblk, const uint64_t * xp64, int lane,
                                             float & o1, float & o2, float & o3) {
    const int half = lane >> 5, t = lane & 31, is = t >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint64_t * xq = xp64 + lane * 2;
    for (int bl = 0; bl < (int) nblk; ++bl) {
        const uint64_t xa = xq[0], xb = xq[1];
        const float x0 = u32_as_f32((uint32_t) xa), x1 = u32_as_f32((uint32_t) (xa >> 32));
        const float x2 = u32_as_f32((uint32_t) xb), x3 = u32_as_f32((uint32_t) (xb >> 32));
#define M5_Q6_276Q_COL(CP, ACC) do { \
        const uint8_t * blk = (CP) + bl * 276; \
        uint32_t qw; std::memcpy(&qw, blk + lane * 4, 4); \
        uint16_t d16; std::memcpy(&d16, blk + 272, 2); \
        const float d = f16_to_f32_hdr(d16); \
        uint32_t sw; std::memcpy(&sw, blk + 256 + (half * 2 + is) * 4, 4); \
        const float ds0 = d * (float) (int8_t) (sw & 0xFFu); \
        const float ds1 = d * (float) (int8_t) ((sw >> 8) & 0xFFu); \
        const float ds2 = d * (float) (int8_t) ((sw >> 16) & 0xFFu); \
        const float ds3 = d * (float) (int8_t) ((sw >> 24) & 0xFFu); \
        (ACC) += (ds0 * (float) (int8_t) (qw & 0xFFu)) * x0; \
        (ACC) += (ds1 * (float) (int8_t) ((qw >> 8) & 0xFFu)) * x1; \
        (ACC) += (ds2 * (float) (int8_t) ((qw >> 16) & 0xFFu)) * x2; \
        (ACC) += (ds3 * (float) (int8_t) ((qw >> 24) & 0xFFu)) * x3; \
    } while (0)
        M5_Q6_276Q_COL(c0, a0); M5_Q6_276Q_COL(c1, a1);
        M5_Q6_276Q_COL(c2, a2); M5_Q6_276Q_COL(c3, a3);
#undef M5_Q6_276Q_COL
        xq += 128;
    }
    o1 = a1; o2 = a2; o3 = a3;
    return a0;
}

static void q6k_wave64_gemv(const uint8_t * w, int64_t a, int64_t b, const float * x,
                            float * y, float * residual, const float * combine_downs,
                            const float * combine_wts, int combine_top_k, int64_t combine_n,
                            std::string & err, const float * x_q6 = nullptr) {
    const int64_t nblk = a / 256;
    const uint64_t * xq64 = reinterpret_cast<const uint64_t *>(x_q6 ? x_q6 : x);
    if (!combine_downs && (b & 3) == 0) {
        const int64_t nout = b / 4;
        try {
            M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                                sycl::range<1>((size_t) g_wave_group)),
                              [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t) it.get_global_id(0);
                const int64_t out = gid >> 6;
                if (out >= nout) return;
                const int64_t j0 = 4 * out;
                const int lane = (int) (gid & 63);
                const uint8_t * c0 = w + (size_t) (j0 + 0) * (size_t) nblk * 276;
                const uint8_t * c1 = w + (size_t) (j0 + 1) * (size_t) nblk * 276;
                const uint8_t * c2 = w + (size_t) (j0 + 2) * (size_t) nblk * 276;
                const uint8_t * c3 = w + (size_t) (j0 + 3) * (size_t) nblk * 276;
                float p1, p2, p3;
                const float p0 = q6k_wave64_lane_dot_quad(c0, c1, c2, c3, nblk,
                                                           xq64, lane, p1, p2, p3);
                const auto sg = it.get_sub_group();
                const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                const float s2 = sycl::reduce_over_group(sg, p2, sycl::plus<float>());
                const float s3 = sycl::reduce_over_group(sg, p3, sycl::plus<float>());
                if (lane == 0) {
                    if (residual) {
                        residual[j0 + 0] += s0; residual[j0 + 1] += s1;
                        residual[j0 + 2] += s2; residual[j0 + 3] += s3;
                    } else {
                        y[j0 + 0] = s0; y[j0 + 1] = s1; y[j0 + 2] = s2; y[j0 + 3] = s3;
                    }
                }
            }));
        } catch (sycl::exception const & e) {
            err = std::string("q6k_wave64_gemv_quad: ") + e.what();
        }
        return;
    }
    if (!combine_downs && (b & 1) == 0) {
        const int64_t nout = b / 2;
        try {
            M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                                sycl::range<1>((size_t) g_wave_group)),
                              [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t) it.get_global_id(0);
                const int64_t out = gid >> 6;
                if (out >= nout) return;
                const int64_t j0 = 2 * out, j1 = j0 + 1;
                const int lane = (int) (gid & 63);
                const uint8_t * c0 = w + (size_t) j0 * (size_t) nblk * 276;
                const uint8_t * c1 = w + (size_t) j1 * (size_t) nblk * 276;
                float p1;
                const float p0 = q6k_wave64_lane_dot_pair(c0, c1, nblk, xq64, lane, p1);
                const auto sg = it.get_sub_group();
                const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                if (lane == 0) {
                    if (residual) { residual[j0] += s0; residual[j1] += s1; }
                    else { y[j0] = s0; y[j1] = s1; }
                }
            }));
        } catch (sycl::exception const & e) {
            err = std::string("q6k_wave64_gemv_pair: ") + e.what();
        }
        return;
    }
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(b)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t j = gid >> 6;
            if (j >= b) return;
            const int lane = (int) (gid & 63);
            const uint8_t * col = w + (size_t) j * (size_t) nblk * 276;
            const float part = q6k_wave64_lane_dot(col, nblk, x, lane);
            const auto sg = it.get_sub_group();
            const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (lane == 0) {
                if (combine_downs) {
                    float acc = 0.0f;
                    for (int i = 0; i < combine_top_k; ++i)
                        acc += combine_wts[i] * combine_downs[(size_t) i * (size_t) combine_n + (size_t) j];
                    acc += sum;
                    residual[j] += acc;
                } else if (residual) residual[j] += sum;
                else y[j] = sum;
            }
        }));
    } catch (sycl::exception const & e) {
        err = std::string("q6k_wave64_gemv: ") + e.what();
    }
}

// Grouped gate/up and down variants of the experimental wave64 path. These use subgroup
// reductions and alter FP reduction order, so they remain opt-in.
template <bool FUSE_SILU>
static void q4k_wave64_gu_grouped(const uint8_t * base_g, const uint8_t * base_u,
                                  const int64_t * sel, int64_t ge_bytes, int64_t a, int64_t b,
                                  const float * h, float * ga, float * au, int64_t top_k,
                                  std::string & err) {
    const int64_t nblk = a / 256;
    const int64_t nout = top_k * b;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t out = gid >> 6;
            if (out >= nout) return;
            const int lane = (int) (gid & 63);
            const int64_t slot = out / b, j = out % b;
            const int64_t e = sel[slot];
            const size_t coloff = (size_t) e * (size_t) ge_bytes
                                + (size_t) j * (size_t) nblk * 192;
            const float ag = q4k_wave64_lane_dot(base_g + coloff, nblk, h, lane);
            const float auv = q4k_wave64_lane_dot(base_u + coloff, nblk, h, lane);
            const auto sg = it.get_sub_group();
            const float sumg = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
            const float sumu = sycl::reduce_over_group(sg, auv, sycl::plus<float>());
            if (lane == 0) {
                ga[out] = sumg;
                if constexpr (FUSE_SILU) au[out] = m5_swiglu_exact(sumg, sumu);
                else au[out] = sumu;
            }
        }));
    } catch (sycl::exception const & e) {
        err = std::string("q4k_wave64_gu_grouped: ") + e.what();
    }
}

// Routed + shared gate/up in one launch: routed outputs occupy [0, top_k*b), then the
// shared expert occupies [top_k*b, (top_k+1)*b). Same per-output lane math as above.
template <bool FUSE_SILU, bool PERM>
static void q4k_wave64_gu_moe_fused(const uint8_t * base_g, const uint8_t * base_u,
                                    const uint8_t * sh_g, const uint8_t * sh_u,
                                    const int64_t * sel, int64_t ge_bytes, int64_t a, int64_t b,
                                    const float * h, float * ga, float * au, int64_t top_k,
                                    std::string & err, const float * h_perm = nullptr,
                                    float * au_perm = nullptr) {
    const int64_t nblk = a / 256;
    const int64_t routed_n = top_k * b;
    const int64_t nout = routed_n + b;
    const uint64_t * hp64 = reinterpret_cast<const uint64_t *>(h_perm ? h_perm : h);
    const uint64_t * bg64 = reinterpret_cast<const uint64_t *>(base_g);
    const uint32_t * bg32 = reinterpret_cast<const uint32_t *>(base_g);
    const uint64_t * bu64 = reinterpret_cast<const uint64_t *>(base_u);
    const uint32_t * bu32 = reinterpret_cast<const uint32_t *>(base_u);
    const uint64_t * sg64 = reinterpret_cast<const uint64_t *>(sh_g);
    const uint32_t * sg32 = reinterpret_cast<const uint32_t *>(sh_g);
    const uint64_t * su64 = reinterpret_cast<const uint64_t *>(sh_u);
    const uint32_t * su32 = reinterpret_cast<const uint32_t *>(sh_u);
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t out = gid >> 6;
            if (out >= nout) return;
            const int lane = (int) (gid & 63);
            float ag, auv;
            if (out < routed_n) {
                const int64_t slot = out / b, j = out % b;
                const int64_t e = sel[slot];
                const size_t coloff = (size_t) e * (size_t) ge_bytes
                                    + (size_t) j * (size_t) nblk * 192;
                if constexpr (PERM) {
                    const size_t mo = coloff >> 3, wo = coloff >> 2;
                    ag = q4k_wave64_lane_dot_perm_pair192(bg64 + mo, bg32 + wo, bu64 + mo, bu32 + wo,
                                                          nblk, hp64, lane, auv);
                } else {
                    ag = q4k_wave64_lane_dot(base_g + coloff, nblk, h, lane);
                    auv = q4k_wave64_lane_dot(base_u + coloff, nblk, h, lane);
                }
            } else {
                const int64_t j = out - routed_n;
                const size_t coloff = (size_t) j * (size_t) nblk * 192;
                if constexpr (PERM) {
                    const size_t mo = coloff >> 3, wo = coloff >> 2;
                    ag = q4k_wave64_lane_dot_perm_pair192(sg64 + mo, sg32 + wo, su64 + mo, su32 + wo,
                                                          nblk, hp64, lane, auv);
                } else {
                    ag = q4k_wave64_lane_dot(sh_g + coloff, nblk, h, lane);
                    auv = q4k_wave64_lane_dot(sh_u + coloff, nblk, h, lane);
                }
            }
            const auto sg = it.get_sub_group();
            const float sumg = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
            const float sumu = sycl::reduce_over_group(sg, auv, sycl::plus<float>());
            if (lane == 0) {
                ga[out] = sumg;
                float aval;
                if constexpr (FUSE_SILU) aval = m5_swiglu_exact(sumg, sumu);
                else aval = sumu;
                au[out] = aval;
                if (au_perm && au_perm != au) au_perm[m5_q6_perm_idx(out)] = aval;
            }
        }));
    } catch (sycl::exception const & e) {
        err = std::string("q4k_wave64_gu_moe_fused: ") + e.what();
    }
}

static void q4k_wave64_down_grouped(const uint8_t * base_d, const int64_t * sel,
                                    int64_t d_bytes, int64_t a, int64_t b, const float * act,
                                    float * downs, int64_t top_k,
                                    std::string & err) {
    const int64_t nblk = a / 256;
    const int64_t nout = top_k * b;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t out = gid >> 6;
            if (out >= nout) return;
            const int lane = (int) (gid & 63);
            const int64_t slot = out / b, j = out % b;
            const int64_t e = sel[slot];
            const uint8_t * col = base_d + (size_t) e * (size_t) d_bytes
                                + (size_t) j * (size_t) nblk * 192;
            const float * xs = act + (size_t) slot * (size_t) a;
            const float part = q4k_wave64_lane_dot(col, nblk, xs, lane);
            const auto sg = it.get_sub_group();
            const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (lane == 0) downs[out] = sum;
        }));
    } catch (sycl::exception const & e) {
        err = std::string("q4k_wave64_down_grouped: ") + e.what();
    }
}

static void q6k_wave64_down_grouped(const uint8_t * base_d, const int64_t * sel,
                                    int64_t d_bytes, int64_t a, int64_t b, const float * act,
                                    float * downs, int64_t top_k,
                                    std::string & err) {
    const int64_t nblk = a / 256;
    const int64_t nout = top_k * b;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t out = gid >> 6;
            if (out >= nout) return;
            const int lane = (int) (gid & 63);
            const int64_t slot = out / b, j = out % b;
            const int64_t e = sel[slot];
            const uint8_t * col = base_d + (size_t) e * (size_t) d_bytes
                                + (size_t) j * (size_t) nblk * 276;
            const float * xs = act + (size_t) slot * (size_t) a;
            const float part = q6k_wave64_lane_dot(col, nblk, xs, lane);
            const auto sg = it.get_sub_group();
            const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (lane == 0) downs[out] = sum;
        }));
    } catch (sycl::exception const & e) {
        err = std::string("q6k_wave64_down_grouped: ") + e.what();
    }
}

// GEMV: y[j] = column_j . x for an (a,b) weight tensor, dim0-contiguous. qt: 0=F32, 1=Q4_K,
// 2=Q6_K. One work-item per output column (naive, correctness-first): dequantise the column's
// blocks weight-by-weight with the validated helpers and accumulate in the oracle's exact order
// (block by block, weight 0..255), so Q4_K is bitwise-identical to the reference. Speed comes
// later (block dequant into scratch, then a wave64-cooperative walk).
static void sycl_gemv(const uint8_t * w, int qt, int64_t a, int64_t b,
                      const float * x, float * y, std::string & err,
                      float * residual = nullptr, const float * combine_downs = nullptr,
                      const float * combine_wts = nullptr, int combine_top_k = 0,
                      int64_t combine_n = 0, const float * post_rms_w = nullptr,
                      float * post_rms_y = nullptr, float * post_rms_y_perm = nullptr,
                      float eps = 0.0f, int * rms_counter = nullptr,
                      const float * x_perm = nullptr) {
    const int64_t t_prof = prof_now();

    const int64_t nblk = a / 256;
    try {
        if (qt == 0 && g_wave64_router && a >= 1024) {
            M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(b)),
                                                sycl::range<1>((size_t) g_wave_group)),
                              [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t) it.get_global_id(0);
                const int64_t j = gid >> 6;
                if (j >= b) return;
                const int lane = (int) (gid & 63);
                const float * col = (const float *) w + (size_t) j * (size_t) a;
                float part = 0.0f;
                for (int64_t i = lane; i < a; i += 64) part += col[i] * x[i];
                const auto sg = it.get_sub_group();
                const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0) y[j] = sum;
            }));
            prof_acc("gemv_f32", t_prof);
            return;
        }
        const int64_t wave_min_a = g_wave64_small ? 256 : 1024;
        if (a >= wave_min_a && ((qt == 1 && g_wave64_q4) || (qt == 2 && g_wave64_q6))) {
            if (qt == 1) q4k_wave64_gemv(w, a, b, x, y, residual, combine_downs,
                                          combine_wts, combine_top_k, combine_n, err,
                                          post_rms_w, post_rms_y, post_rms_y_perm, eps,
                                          rms_counter, x_perm);
            else q6k_wave64_gemv(w, a, b, x, y, residual, combine_downs,
                                 combine_wts, combine_top_k, combine_n, err, x_perm);
            prof_acc(qt == 1 ? "gemv_q4k" : "gemv_q6k", t_prof);
            return;
        }
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) b), [=](sycl::id<1> id) {
            const int64_t j = id[0];
            float acc = 0.0f;
            if (qt == 0) {                        // F32
                const float * col = (const float *) w + (size_t) j * (size_t) a;
                for (int64_t i = 0; i < a; ++i) acc += col[i] * x[i];
            } else if (qt == 1) {                 // Q4_K (hoisted block dequant - bitwise identical)
                const uint8_t * col = w + (size_t) j * (size_t) nblk * 192;
                for (int64_t bl = 0; bl < nblk; ++bl)
                    q4k_block_dot(col + (size_t) bl * 192, x + (size_t) bl * 256, acc);
            } else {                              // Q6_K (hoisted 4-pass block dequant, bitwise)
                const uint8_t * col = w + (size_t) j * (size_t) nblk * 276;
                for (int64_t bl = 0; bl < nblk; ++bl)
                    q6k_block_dot(col + (size_t) bl * 210, x + (size_t) bl * 256, acc);
            }
            if (combine_downs) {
                float csum = 0.0f;
                for (int i = 0; i < combine_top_k; ++i)
                    csum += combine_wts[i] * combine_downs[(size_t) i * (size_t) combine_n + (size_t) j];
                csum += acc;
                residual[j] += csum;
            } else if (residual) residual[j] += acc;
            else y[j] = acc;
        }));
    } catch (sycl::exception const & e) { err = std::string("gemv: ") + e.what(); }
    prof_acc(qt == 0 ? "gemv_f32" : (qt == 1 ? "gemv_q4k" : "gemv_q6k"), t_prof);

}

}  // namespace m5

namespace m5 {   // (reopened) fp16 KV-cache write + RoPE

// fp32 -> fp16 (round-to-nearest-even) in pure integer arithmetic: bit-identical on any backend.
// The KV cache stores fp16 exactly as the oracle's round trip does. Exact port of the P4 helper.
static uint16_t f32_to_f16(float f) {
    uint32_t bits; std::memcpy(&bits, &f, sizeof bits);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int e = (int)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = bits & 0x7FFFFFu;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint16_t h = (uint16_t)(sign | (m >> shift));
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) h++;
        return h;
    }
    uint16_t h = (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return h;
}

static inline float f16_roundtrip(float f) {
    return f16_to_f32(f32_to_f16(f));
}

// Store the current token's K/V into the fp16-rounded cache slots (the oracle's round trip).
static void sycl_kv_write(const float * kc, const float * vc, float * kd, float * vd,
                          int64_t n, std::string & err) {
    const int64_t t_prof = prof_now();
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            kd[id[0]] = f16_roundtrip(kc[id[0]]);
            vd[id[0]] = f16_roundtrip(vc[id[0]]);
        }));
    } catch (sycl::exception const & e) { err = std::string("kv_write: ") + e.what(); }
    prof_acc("kv_write", t_prof);
}

// RoPE, GGML_ROPE_TYPE_NORMAL (interleaved pairs), in place, reading the HOST-BUILT cos/sin
// tables (built once at load with glibc - bitwise-identical to the oracle's rope_head trig;
// the backend's device pow/cos/sin run ~1-ULP off and were a divergence source). One
// work-item per (head, pair j): rotates pair (2j, 2j+1) with the table's c/s. The rotation's
// multiplies/subtracts are IEEE-exact on the device (math_probe5) and match the oracle's
// expression order; the angle sequence itself lives in the table (pos * ts^j, j repeated
// multiplies of ts = powf(base, -2/n_dims), exactly as rope_head computes it).
static void sycl_rope(float * qk, int64_t n_heads, int64_t n_dims, int pos,
                      const float * cos_tab, const float * sin_tab, std::string & err) {    const int64_t t_prof = prof_now();

    const int64_t npairs = n_dims / 2;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<2>((size_t) n_heads, (size_t) npairs),
                          [=](sycl::id<2> id) {
            const int64_t h = id[0], j = id[1];
            float * p = qk + (size_t) h * (size_t) n_dims;
            const float c = cos_tab[(size_t) pos * (size_t) npairs + (size_t) j];
            const float s = sin_tab[(size_t) pos * (size_t) npairs + (size_t) j];
            const float x0 = p[2 * j], x1 = p[2 * j + 1];
            p[2 * j]     = x0 * c - x1 * s;
            p[2 * j + 1] = x0 * s + x1 * c;
        }));
    } catch (sycl::exception const & e) { err = std::string("rope: ") + e.what(); }
    prof_acc("rope", t_prof);

}

// Fused Q/K/V/gate projection: all four outputs share the same normalized input h.
// 64-lane subgroups handle output columns; Q4_K columns are processed in pairs per subgroup
// so the shared permuted input block x0..x3 + sx is loaded once for two output columns.
// K is always paired (also when ROPE_IN computes a RoPE pair); V is paired for Q4_K and
// single-column for Q6_K; Q and gate are paired.
template <bool PERM, bool ROPE_IN>
static void sycl_qkvg_fused_t(const uint8_t * wq, const uint8_t * wk, const uint8_t * wv,
                              int v_qt, const uint8_t * wg, int64_t a, int64_t qd, int64_t kvd,
                              const float * h, float * dq, float * dk, float * dv, float * dg,
                              std::string & err, const float * h_perm,
                              float * k_cache, float * v_cache, int pos,
                              const float * cos_tab, const float * sin_tab, int64_t head_dim,
                              const float * h_q6, const uint64_t * hp64, const uint64_t * hq64) {
    const int64_t t_prof = prof_now();
    const int64_t nblk = a / 256;
    const int64_t q_units = qd / 2;                 // Q4_K paired columns
    const int64_t k_units = ROPE_IN ? (kvd / 2) : (kvd / 2);
    const int64_t v_units = kvd / 2;
    const int64_t g_units = qd / 2;
    const int64_t kend = q_units + k_units;
    const int64_t vend = kend + v_units;
    const int64_t total = vend + g_units;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(total)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t out = gid >> 6;
            if (out >= total) return;
            const int lane = (int) (gid & 63);
            const auto sg = it.get_sub_group();
            if (out < q_units) {
                const int64_t j0 = 2 * out;
                const uint8_t * c0 = wq + (size_t) j0 * (size_t) nblk * 192;
                const uint8_t * c1 = wq + (size_t) (j0 + 1) * (size_t) nblk * 192;
                float p1;
                const float p0 = q4k_wave64_lane_dot_pair<PERM>(c0, c1, nblk, h, hp64, lane, p1);
                const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                if (lane == 0) { dq[j0] = s0; dq[j0 + 1] = s1; }
            } else if (out < kend) {
                if constexpr (!ROPE_IN) {
                    const int64_t j0 = 2 * (out - q_units);
                    const uint8_t * c0 = wk + (size_t) j0 * (size_t) nblk * 192;
                    const uint8_t * c1 = wk + (size_t) (j0 + 1) * (size_t) nblk * 192;
                    float p1;
                    const float p0 = q4k_wave64_lane_dot_pair<PERM>(c0, c1, nblk, h, hp64, lane, p1);
                    const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                    const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                    if (lane == 0) { dk[j0] = s0; dk[j0 + 1] = s1; }
                } else {
                    const int64_t j0 = 2 * (out - q_units);
                    const uint8_t * c0 = wk + (size_t) j0 * (size_t) nblk * 192;
                    const uint8_t * c1 = wk + (size_t) (j0 + 1) * (size_t) nblk * 192;
                    float p1;
                    const float p0 = q4k_wave64_lane_dot_pair<PERM>(c0, c1, nblk, h, hp64, lane, p1);
                    const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                    const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                    if (lane == 0) {
                        const int64_t npairs = head_dim / 2;
                        const int64_t pair = (j0 % head_dim) / 2;
                        const float c = cos_tab[(size_t) pos * (size_t) npairs + (size_t) pair];
                        const float sn = sin_tab[(size_t) pos * (size_t) npairs + (size_t) pair];
                        k_cache[j0]     = f16_roundtrip(s0 * c - s1 * sn);
                        k_cache[j0 + 1] = f16_roundtrip(s0 * sn + s1 * c);
                    }
                }
            } else if (out < vend) {
                const int64_t j0 = 2 * (out - kend);
                float p1;
                float p0;
                if (v_qt == 1) {
                    const uint8_t * c0 = wv + (size_t) j0 * (size_t) nblk * 192;
                    const uint8_t * c1 = wv + (size_t) (j0 + 1) * (size_t) nblk * 192;
                    p0 = q4k_wave64_lane_dot_pair<PERM>(c0, c1, nblk, h, hp64, lane, p1);
                } else {
                    const uint8_t * c0 = wv + (size_t) j0 * (size_t) nblk * 276;
                    const uint8_t * c1 = wv + (size_t) (j0 + 1) * (size_t) nblk * 276;
                    p0 = q6k_wave64_lane_dot_pair(c0, c1, nblk, hq64, lane, p1);
                }
                const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                if (lane == 0) {
                    if constexpr (ROPE_IN) {
                        v_cache[j0] = f16_roundtrip(s0);
                        v_cache[j0 + 1] = f16_roundtrip(s1);
                    } else { dv[j0] = s0; dv[j0 + 1] = s1; }
                }
            } else {
                const int64_t j0 = 2 * (out - vend);
                const uint8_t * c0 = wg + (size_t) j0 * (size_t) nblk * 192;
                const uint8_t * c1 = wg + (size_t) (j0 + 1) * (size_t) nblk * 192;
                float p1;
                const float p0 = q4k_wave64_lane_dot_pair<PERM>(c0, c1, nblk, h, hp64, lane, p1);
                const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                if (lane == 0) { dg[j0] = s0; dg[j0 + 1] = s1; }
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("qkvg_proj: ") + e.what(); }
    prof_acc("qkvg_proj", t_prof);
}

static void sycl_qkvg_fused(const uint8_t * wq, const uint8_t * wk, const uint8_t * wv,
                            int v_qt, const uint8_t * wg, int64_t a, int64_t qd, int64_t kvd,
                            const float * h, float * dq, float * dk, float * dv, float * dg,
                            std::string & err, const float * h_perm = nullptr,
                            float * k_cache = nullptr, float * v_cache = nullptr,
                            int pos = 0, const float * cos_tab = nullptr,
                            const float * sin_tab = nullptr, int64_t head_dim = 0,
                            const float * h_q6 = nullptr) {
    const bool perm = h_perm != nullptr;
    const bool rope = k_cache != nullptr;
    const uint64_t * hp64 = reinterpret_cast<const uint64_t *>(h_perm ? h_perm : h);
    const uint64_t * hq64 = reinterpret_cast<const uint64_t *>(h_q6 ? h_q6 : h);
    if (perm) {
        if (rope)
            sycl_qkvg_fused_t<true, true>(wq, wk, wv, v_qt, wg, a, qd, kvd, h, dq, dk, dv, dg,
                                          err, h_perm, k_cache, v_cache, pos, cos_tab, sin_tab,
                                          head_dim, h_q6, hp64, hq64);
        else
            sycl_qkvg_fused_t<true, false>(wq, wk, wv, v_qt, wg, a, qd, kvd, h, dq, dk, dv, dg,
                                           err, h_perm, nullptr, nullptr, 0, nullptr, nullptr, 0, h_q6, hp64, hq64);
    } else {
        if (rope)
            sycl_qkvg_fused_t<false, true>(wq, wk, wv, v_qt, wg, a, qd, kvd, h, dq, dk, dv, dg,
                                           err, nullptr, k_cache, v_cache, pos, cos_tab, sin_tab,
                                           head_dim, h_q6, hp64, hq64);
        else
            sycl_qkvg_fused_t<false, false>(wq, wk, wv, v_qt, wg, a, qd, kvd, h, dq, dk, dv, dg,
                                            err, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, h_q6, hp64, hq64);
    }
}

// Fused Q/K RoPE + fp16 K/V cache write: Q rotates in place, K rotates and is immediately
// rounded to fp16 in the cache, V is rounded to fp16 in the same launch.
static void sycl_rope_kv_fused(float * q, const float * kcur, const float * vcur,
                               int64_t n_head, int64_t n_head_kv, int64_t head_dim, int pos,
                               const float * cos_tab, const float * sin_tab,
                               float * k_cache, float * v_cache, std::string & err) {
    const int64_t t_prof = prof_now();
    const int64_t npairs = head_dim / 2;
    const int64_t qk_items = (n_head + n_head_kv) * npairs;
    const int64_t kvd = n_head_kv * head_dim;
    const int64_t total = qk_items + kvd;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) total), [=](sycl::id<1> id) {
            const int64_t idx = id[0];
            if (idx < qk_items) {
                const int64_t hh = idx / npairs, j = idx % npairs;
                const float c = cos_tab[(size_t) pos * (size_t) npairs + (size_t) j];
                const float s = sin_tab[(size_t) pos * (size_t) npairs + (size_t) j];
                if (hh < n_head) {
                    float * p = q + (size_t) hh * (size_t) head_dim;
                    const float x0 = p[2 * j], x1 = p[2 * j + 1];
                    p[2 * j]     = x0 * c - x1 * s;
                    p[2 * j + 1] = x0 * s + x1 * c;
                } else {
                    const int64_t kh = hh - n_head;
                    const float * p = kcur + (size_t) kh * (size_t) head_dim;
                    const float x0 = p[2 * j], x1 = p[2 * j + 1];
                    const size_t off = (size_t) kh * (size_t) head_dim + (size_t) (2 * j);
                    k_cache[off]     = f16_roundtrip(x0 * c - x1 * s);
                    k_cache[off + 1] = f16_roundtrip(x0 * s + x1 * c);
                }
            } else {
                const int64_t vi = idx - qk_items;
                v_cache[vi] = f16_roundtrip(vcur[vi]);
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("rope_kv: ") + e.what(); }
    prof_acc("rope_kv", t_prof);
}

// Fully fused projection + RoPE + fp16 KV cache write. Q/K work units compute a column
// pair (2j, 2j+1), rotate it with the host table, and write Q to d_q or K directly to the
// fp16 cache; V work units write the fp16 cache directly; gate work units write d_g.
static void sycl_qkvg_rope_fused(const uint8_t * wq, const uint8_t * wk, const uint8_t * wv,
                                 int v_qt, const uint8_t * wg, int64_t a, int64_t qd,
                                 int64_t kvd, int64_t head_dim, const float * h, float * dq,
                                 float * dg, float * k_cache, float * v_cache, int pos,
                                 const float * cos_tab, const float * sin_tab,
                                 std::string & err, const float * h_perm = nullptr) {
    const int64_t t_prof = prof_now();
    const int64_t nblk = a / 256;
    const int64_t npairs = head_dim / 2;
    const int64_t q_pairs = qd / 2;
    const int64_t k_pairs = kvd / 2;
    const int64_t total = q_pairs + k_pairs + kvd + qd;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(total)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t unit = gid >> 6;
            if (unit >= total) return;
            const int lane = (int) (gid & 63);
            const auto sg = it.get_sub_group();
            if (unit < q_pairs) {
                const int64_t j0 = 2 * unit;
                const float a0 = h_perm
                    ? q4k_wave64_lane_dot_perm(wq + (size_t) j0 * (size_t) nblk * 192, nblk, h_perm, lane)
                    : q4k_wave64_lane_dot(wq + (size_t) j0 * (size_t) nblk * 192, nblk, h, lane);
                const float s0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                const float a1 = h_perm
                    ? q4k_wave64_lane_dot_perm(wq + (size_t) (j0 + 1) * (size_t) nblk * 192, nblk, h_perm, lane)
                    : q4k_wave64_lane_dot(wq + (size_t) (j0 + 1) * (size_t) nblk * 192, nblk, h, lane);
                const float s1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                if (lane == 0) {
                    const int64_t pair = (j0 % head_dim) / 2;
                    const float c = cos_tab[(size_t) pos * (size_t) npairs + (size_t) pair];
                    const float s = sin_tab[(size_t) pos * (size_t) npairs + (size_t) pair];
                    dq[j0]     = s0 * c - s1 * s;
                    dq[j0 + 1] = s0 * s + s1 * c;
                }
            } else if (unit < q_pairs + k_pairs) {
                const int64_t j0 = 2 * (unit - q_pairs);
                const float a0 = h_perm
                    ? q4k_wave64_lane_dot_perm(wk + (size_t) j0 * (size_t) nblk * 192, nblk, h_perm, lane)
                    : q4k_wave64_lane_dot(wk + (size_t) j0 * (size_t) nblk * 192, nblk, h, lane);
                const float s0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                const float a1 = h_perm
                    ? q4k_wave64_lane_dot_perm(wk + (size_t) (j0 + 1) * (size_t) nblk * 192, nblk, h_perm, lane)
                    : q4k_wave64_lane_dot(wk + (size_t) (j0 + 1) * (size_t) nblk * 192, nblk, h, lane);
                const float s1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                if (lane == 0) {
                    const int64_t pair = (j0 % head_dim) / 2;
                    const float c = cos_tab[(size_t) pos * (size_t) npairs + (size_t) pair];
                    const float s = sin_tab[(size_t) pos * (size_t) npairs + (size_t) pair];
                    k_cache[j0]     = f16_roundtrip(s0 * c - s1 * s);
                    k_cache[j0 + 1] = f16_roundtrip(s0 * s + s1 * c);
                }
            } else if (unit < q_pairs + k_pairs + kvd) {
                const int64_t j = unit - q_pairs - k_pairs;
                const float part = (v_qt == 1)
                    ? (h_perm ? q4k_wave64_lane_dot_perm(wv + (size_t) j * (size_t) nblk * 192,
                                                         nblk, h_perm, lane)
                              : q4k_wave64_lane_dot(wv + (size_t) j * (size_t) nblk * 192,
                                                    nblk, h, lane))
                    : q6k_wave64_lane_dot(wv + (size_t) j * (size_t) nblk * 276,
                                          nblk, h, lane);
                const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0) v_cache[j] = f16_roundtrip(sum);
            } else {
                const int64_t j = unit - q_pairs - k_pairs - kvd;
                const float part = h_perm
                    ? q4k_wave64_lane_dot_perm(wg + (size_t) j * (size_t) nblk * 192, nblk, h_perm, lane)
                    : q4k_wave64_lane_dot(wg + (size_t) j * (size_t) nblk * 192, nblk, h, lane);
                const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0) dg[j] = sum;
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("qkvg_proj_rope: ") + e.what(); }
    prof_acc("qkvg_proj", t_prof);
}

}  // namespace m5

// (The router selection moved to the host - router_bitexact below: its sigmoid division is not
// bitwise on the device, and a 1-ULP flip in a near-tie expert selection diverges the whole
// layer. glibc on the host is what the oracle uses.)

namespace m5 {   // (reopened) MoE expert compute (naive: one work-item per output row, serial
                 // dequant+dot in the oracle's order; the P4 warp-cooperative versions become
                 // wave64-cooperative later, once tokens are validated against the oracle)

// ffn[j] = sum_i wts[i]*downs[i][j] + shared[j]: routed experts in selection order, then the
// unweighted shared expert - exactly the oracle's combination.
static void sycl_combine(const float * downs, const float * wts, const float * shared,
                         int top_k, int64_t n, float * ffn, std::string & err,
                         float * residual = nullptr) {
    const int64_t t_prof = prof_now();
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const int64_t j = id[0];
            float acc = 0.0f;
            for (int i = 0; i < top_k; ++i) acc += wts[i] * downs[(size_t) i * (size_t) n + j];
            acc += shared[j];
            if (residual) residual[j] += acc;
            else ffn[j] = acc;
        }));
    } catch (sycl::exception const & e) { err = std::string("combine: ") + e.what(); }
    prof_acc("combine", t_prof);
}

// Expert gate/up DOT products for ONE expert (shared expert, dense lead layer):
// ga[j] = gate_col_j . h, au[j] = up_col_j . h - NO activation: the SwiGLU (silu*up) moved
// to the host (its division is not bitwise on the device). Q4_K columns, serial dequant+dot
// in the oracle's order - bitwise-identical to the oracle's separate gate/up gemvs.
template <bool FUSE_SILU, bool PERM>
static void sycl_gu_dot_t(const uint8_t * gate_w, const uint8_t * up_w, int64_t a, int64_t b,
                          const float * h, float * ga, float * au, std::string & err,
                          const float * h_perm = nullptr) {
    const int64_t t_prof = prof_now();

    const int64_t nblk = a / 256;
    const uint64_t * hp64 = reinterpret_cast<const uint64_t *>(h_perm ? h_perm : h);
    try {
        if (g_wave64_gu_single && a >= 1024) {
            M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(b)),
                                                sycl::range<1>((size_t) g_wave_group)),
                              [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t) it.get_global_id(0);
                const int64_t j = gid >> 6;
                if (j >= b) return;
                const int lane = (int) (gid & 63);
                const size_t coloff = (size_t) j * (size_t) nblk * 192;
                float ag, av;
                if constexpr (PERM) {
                    ag = q4k_wave64_lane_dot_perm_pair(gate_w + coloff, up_w + coloff, nblk,
                                                       hp64, lane, av);
                } else {
                    ag = q4k_wave64_lane_dot(gate_w + coloff, nblk, h, lane);
                    av = q4k_wave64_lane_dot(up_w + coloff, nblk, h, lane);
                }
                const auto sg = it.get_sub_group();
                const float sumg = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
                const float sumu = sycl::reduce_over_group(sg, av, sycl::plus<float>());
                if (lane == 0) {
                    ga[j] = sumg;
                    if constexpr (FUSE_SILU) au[j] = m5_swiglu_exact(sumg, sumu);
                    else au[j] = sumu;
                }
            }));
            prof_acc("gu_dot", t_prof);
            return;
        }
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) b), [=](sycl::id<1> id) {
            const int64_t j = id[0];
            const uint8_t * gcol = gate_w + (size_t) j * (size_t) nblk * 192;
            const uint8_t * ucol = up_w   + (size_t) j * (size_t) nblk * 192;
            float accg = 0.0f, accu = 0.0f;
            for (int64_t bl = 0; bl < nblk; ++bl) {
                const float * xs = h + (size_t) bl * 256;
                q4k_block_dot(gcol + (size_t) bl * 192, xs, accg);   // hoisted, bitwise identical
                q4k_block_dot(ucol + (size_t) bl * 192, xs, accu);
            }
            ga[j] = accg;
            if constexpr (FUSE_SILU) au[j] = m5_swiglu_exact(accg, accu);
            else au[j] = accu;
        }));
    } catch (sycl::exception const & e) { err = std::string("gu_dot: ") + e.what(); }
    prof_acc("gu_dot", t_prof);

}

static void sycl_gu_dot(const uint8_t * gate_w, const uint8_t * up_w, int64_t a, int64_t b,
                        const float * h, float * ga, float * au, std::string & err,
                        const float * h_perm = nullptr) {
    const bool fuse = g_device_silu && !g_sep_silu;
    if (h_perm) {
        if (fuse) sycl_gu_dot_t<true, true>(gate_w, up_w, a, b, h, ga, au, err, h_perm);
        else sycl_gu_dot_t<false, true>(gate_w, up_w, a, b, h, ga, au, err, h_perm);
    } else {
        if (fuse) sycl_gu_dot_t<true, false>(gate_w, up_w, a, b, h, ga, au, err, nullptr);
        else sycl_gu_dot_t<false, false>(gate_w, up_w, a, b, h, ga, au, err, nullptr);
    }
}
// Parallel device SwiGLU: one work-item per output instead of only lane 0 of each GU
// output wave (64x fewer wave-level exact exp/div executions).
static void sycl_silu_device(const float * ga, float * au, float * au_perm, int64_t n,
                             std::string & err) {
    const int64_t t_prof = prof_now();
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0];
            const float val = m5_swiglu_exact(ga[i], au[i]);
            au[i] = val;
            if (au_perm && au_perm != au) au_perm[m5_q6_perm_idx(i)] = val;
        }));
    } catch (sycl::exception const & e) { err = std::string("silu_device: ") + e.what(); }
    prof_acc("silu_device", t_prof);
}

}  // namespace m5

namespace m5 {   // (reopened) causal GQA attention for one decode position - three naive kernels
                 // in the oracle's exact orders: serial float dot per (head, position), serial
                 // softmax per head (double sum, multiply-by-inverse), serial weighted V sum per
                 // (head, dim) with the output gate fused at the write (where the oracle applies
                 // it). The P4 kernel's tree reductions differ from the oracle's serial order;
                 // these do not, so attention is bitwise-except-expf.

// scores[h, t] = q_h . k_t over the fp16 cache (t = 0..pos), one work-item per (h, t).
static void sycl_attn_scores(const float * q, const float * kv_k, int pos, int64_t n_head,
                             int64_t n_head_kv, int64_t head_dim, float * scores,
                             int64_t score_stride, std::string & err) {    const int64_t t_prof = prof_now();

    const int64_t kvd = n_head_kv * head_dim;
    const int64_t qkv_per = n_head / n_head_kv;   // query heads sharing one KV head
    try {
        if (g_wave64_attn_scores && head_dim >= 64) {
            const int64_t nt = (int64_t) pos + 1;
            const int64_t nout = n_head * nt;
            M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                                sycl::range<1>((size_t) g_wave_group)),
                              [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t) it.get_global_id(0);
                const int64_t out = gid >> 6;
                if (out >= nout) return;
                const int lane = (int) (gid & 63);
                const int64_t h = out / nt, t = out % nt;
                const int64_t kh = h / qkv_per;
                const float * qh = q + (size_t) h * (size_t) head_dim;
                const float * kt = kv_k + (size_t) t * (size_t) kvd
                                 + (size_t) kh * (size_t) head_dim;
                float part = 0.0f;
                for (int64_t i = lane; i < head_dim; i += 64)
                    part += qh[i] * kt[i];
                const auto sg = it.get_sub_group();
                const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0)
                    scores[(size_t) h * (size_t) score_stride + (size_t) t] = dot;
            }));
            prof_acc("attn_scores", t_prof);
            return;
        }
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<2>((size_t) n_head, (size_t) (pos + 1)),
                          [=](sycl::id<2> id) {
            const int64_t h = id[0], t = id[1];
            const int64_t kh = h / qkv_per;
            const float * qh = q + (size_t) h * (size_t) head_dim;
            const float * kt = kv_k + (size_t) t * (size_t) kvd + (size_t) kh * (size_t) head_dim;
            float dot = 0.0f;
            for (int64_t i = 0; i < head_dim; ++i) dot += qh[i] * kt[i];
            scores[(size_t) h * (size_t) score_stride + (size_t) t] = dot;
        }));
    } catch (sycl::exception const & e) { err = std::string("attn_scores: ") + e.what(); }
    prof_acc("attn_scores", t_prof);

}

// (The softmax moved to the host - host_softmax_scaled below: the device's expf and division
// are not bitwise, glibc's are, and the oracle uses glibc. See the host helpers section.)

// Weighted V sum for one (head, dim) - the oracle zeroes the output then accumulates p_t *
// v_t[d] over t in order. PRE-GATE: the attention gate (attn_out *= sigmoid(gate)) moved to
// the host (its division is not bitwise on the device), so this writes the raw weighted sum
// exactly where the oracle applies the gate before o_proj. One work-item per (h, d).
static void sycl_attn_out(const float * kv_v, const float * scores, int pos,
                          int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                          int64_t score_stride, float * attn_out, std::string & err,
                          const float * gate = nullptr) {    const int64_t t_prof = prof_now();

    const int64_t kvd = n_head_kv * head_dim;
    const int64_t qkv_per = n_head / n_head_kv;
    try {
        if (g_wave64_attn_out) {
            const int64_t nout = n_head * head_dim;
            M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                                sycl::range<1>((size_t) g_wave_group)),
                              [=](sycl::nd_item<1> it) {
                const int64_t gid = (int64_t) it.get_global_id(0);
                const int64_t out = gid >> 6;
                if (out >= nout) return;
                const int lane = (int) (gid & 63);
                const int64_t h = out / head_dim, d = out % head_dim;
                const int64_t kh = h / qkv_per;
                float part = 0.0f;
                for (int t = lane; t <= pos; t += 64) {
                    const float p = scores[(size_t) h * (size_t) score_stride + (size_t) t];
                    const float * vt =
                        kv_v + (size_t) t * (size_t) kvd + (size_t) kh * (size_t) head_dim;
                    part += p * vt[d];
                }
                const auto sg = it.get_sub_group();
                const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0) {
                    const size_t idx = (size_t) h * (size_t) head_dim + (size_t) d;
                    attn_out[idx] = gate ? sum * m5_sigmoid_exact(gate[idx]) : sum;
                }
            }));
            prof_acc("attn_out", t_prof);
            return;
        }
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<2>((size_t) n_head, (size_t) head_dim),
                          [=](sycl::id<2> id) {
            const int64_t h = id[0], d = id[1];
            const int64_t kh = h / qkv_per;
            float acc = 0.0f;
            for (int t = 0; t <= pos; ++t) {
                const float p = scores[(size_t) h * (size_t) score_stride + (size_t) t];
                const float * vt =
                    kv_v + (size_t) t * (size_t) kvd + (size_t) kh * (size_t) head_dim;
                acc += p * vt[d];
            }
            const size_t idx = (size_t) h * (size_t) head_dim + (size_t) d;
            attn_out[idx] = gate ? acc * m5_sigmoid_exact(gate[idx]) : acc;
        }));
    } catch (sycl::exception const & e) { err = std::string("attn_out: ") + e.what(); }
    prof_acc("attn_out", t_prof);

}

// One launch per layer for causal attention: one 64-lane workgroup per query head.
// Scores keep the oracle's serial head_dim dot order, softmax keeps the oracle's exact
// order/expf/divide, weighted-V keeps the oracle's serial t order per (head,dim), and the
// output gate uses the exact device sigmoid. Workgroup barriers fence the global scores slice.
template <bool APPLY_GATE, int LSZ = 64>
static void sycl_attn_fused(float * q, const float * kv_k, const float * kv_v,
                            int pos, int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                            float * scores, int64_t score_stride, const float * gate,
                            float scale, float * attn_out, std::string & err,
                            float * attn_perm = nullptr,
                            const float * cos_tab = nullptr, const float * sin_tab = nullptr,
                            float * redbuf = nullptr) {
    const int64_t t_prof = prof_now();
    const int64_t kvd = n_head_kv * head_dim;
    const int64_t qkv_per = n_head / n_head_kv;
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) n_head * LSZ),
                                            sycl::range<1>(LSZ)),
                          [=](sycl::nd_item<1> it) {
            const int64_t h = (int64_t) it.get_group(0);
            const int lane = (int) it.get_local_id(0);
            const int64_t kh = h / qkv_per;
            const float * qh = q + (size_t) h * (size_t) head_dim;
            if (cos_tab) {
                const int64_t npairs = head_dim / 2;
                for (int64_t j = lane; j < npairs; j += LSZ) {
                    const float c = cos_tab[(size_t) pos * (size_t) npairs + (size_t) j];
                    const float sn = sin_tab[(size_t) pos * (size_t) npairs + (size_t) j];
                    const int64_t idx0 = (int64_t) h * head_dim + 2 * j;
                    const float x0 = q[idx0], x1 = q[idx0 + 1];
                    q[idx0]     = x0 * c - x1 * sn;
                    q[idx0 + 1] = x0 * sn + x1 * c;
                }
                sycl::group_barrier(it.get_group());
            }
            for (int t = lane; t <= pos; t += LSZ) {
                const float * kt = kv_k + (size_t) t * (size_t) kvd
                                 + (size_t) kh * (size_t) head_dim;
                float dot = 0.0f;
                for (int64_t i = 0; i < head_dim; ++i)
                    dot += qh[i] * kt[i];
                scores[(size_t) h * (size_t) score_stride + (size_t) t] = dot;
            }
            sycl::group_barrier(it.get_group());
            float * sc = scores + (size_t) h * (size_t) score_stride;
            float lm = -INFINITY;
            for (int t = lane; t <= pos; t += LSZ) {
                const float v = sc[t] * scale;
                sc[t] = v;
                if (v > lm) lm = v;
            }
            const auto sg_sm = it.get_sub_group();
            if constexpr (LSZ == 64) {
                const float m = sycl::reduce_over_group(sg_sm, lm, sycl::maximum<float>());
                for (int t = lane; t <= pos; t += LSZ) sc[t] = m5_expf(sc[t] - m);
                sycl::group_barrier(it.get_group());
                float inv = 0.0f;
                if (lane == 0) {
                    double s = 0.0;
                    for (int t = 0; t <= pos; ++t) s += (double) sc[t];
                    inv = m5_exact_div(1.0f, (float) s);
                }
                inv = sycl::select_from_group(sg_sm, inv, 0);
                for (int t = lane; t <= pos; t += LSZ) sc[t] *= inv;
                sycl::group_barrier(it.get_group());
            } else {
                const float sgmax = sycl::reduce_over_group(sg_sm, lm, sycl::maximum<float>());
                if ((lane & 63) == 0) redbuf[h * 4 + (lane >> 6)] = sgmax;
                sycl::group_barrier(it.get_group());
                if (lane == 0) {
                    float m = redbuf[h * 4];
                    const float m1 = redbuf[h * 4 + 1];
                    if (m1 > m) m = m1;
                    redbuf[h * 4 + 2] = m;
                }
                sycl::group_barrier(it.get_group());
                const float m = redbuf[h * 4 + 2];
                for (int t = lane; t <= pos; t += LSZ) sc[t] = m5_expf(sc[t] - m);
                sycl::group_barrier(it.get_group());
                if (lane == 0) {
                    double s = 0.0;
                    for (int t = 0; t <= pos; ++t) s += (double) sc[t];
                    redbuf[h * 4 + 3] = m5_exact_div(1.0f, (float) s);
                }
                sycl::group_barrier(it.get_group());
                const float inv = redbuf[h * 4 + 3];
                for (int t = lane; t <= pos; t += LSZ) sc[t] *= inv;
                sycl::group_barrier(it.get_group());
            }
            for (int64_t d = lane; d < head_dim; d += LSZ) {
                float acc = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    const float p = sc[t];
                    const float * vt = kv_v + (size_t) t * (size_t) kvd
                                     + (size_t) kh * (size_t) head_dim;
                    acc += p * vt[d];
                }
                const size_t idx = (size_t) h * (size_t) head_dim + (size_t) d;
                float val = acc;
                if constexpr (APPLY_GATE) val = acc * m5_sigmoid_exact(gate[idx]);
                attn_out[idx] = val;
                if (attn_perm && attn_perm != attn_out) attn_perm[m5_perm_idx((int64_t) idx)] = val;
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("attn_fused: ") + e.what(); }
    prof_acc("attn_fused", t_prof);
}

// Parallel device attention output gate: one work-item per element (full lanes), also updating
// the permuted copy consumed by o_proj.
static void sycl_gate_device(const float * raw, const float * gate, float * out, float * out_perm,
                             int64_t n, std::string & err) {
    const int64_t t_prof = prof_now();
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0];
            const float val = raw[i] * m5_sigmoid_exact(gate[i]);
            out[i] = val;
            if (out_perm && out_perm != out) out_perm[m5_perm_idx(i)] = val;
        }));
    } catch (sycl::exception const & e) { err = std::string("gate_device: ") + e.what(); }
    prof_acc("gate_device", t_prof);
}

// One-workgroup router: each work-item computes one expert's logit in the oracle's serial
// column order; after a group barrier lane 0 runs exact sigmoid/top-k/weight math on-device
// and writes d_sel/d_wts directly (no host round trip).
static void sycl_router_fused(const uint8_t * w, const float * h, int64_t a, int64_t n_expert,
                              const float * bias, int64_t top_k, bool use_norm, float wscale,
                              float * logits, float * scratch, int64_t * d_sel, float * d_wts,
                              std::string & err) {
    const int64_t t_prof = prof_now();
    const size_t lsz = (size_t) (((n_expert + 63) / 64) * 64);
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(lsz), sycl::range<1>(lsz)),
                          [=](sycl::nd_item<1> it) {
            const int64_t e = (int64_t) it.get_local_id(0);
            if (e < n_expert) {
                const float * col = (const float *) w + (size_t) e * (size_t) a;
                float acc = 0.0f;
                for (int64_t i = 0; i < a; ++i) acc += col[i] * h[i];
                logits[e] = acc;
            }
            sycl::group_barrier(it.get_group());
            if (e == 0) {
                for (int64_t j = 0; j < n_expert; ++j) {
                    const float p = m5_sigmoid_exact(logits[j]);
                    logits[j] = p;
                    scratch[j] = p + bias[j];
                }
                for (int64_t i = 0; i < top_k; ++i) {
                    int64_t best = -1;
                    float bv = -INFINITY;
                    for (int64_t j = 0; j < n_expert; ++j)
                        if (scratch[j] > bv) { bv = scratch[j]; best = j; }
                    d_sel[i] = best;
                    scratch[best] = -INFINITY;
                }
                double ssum = 0.0;
                for (int64_t i = 0; i < top_k; ++i) {
                    const float wt = logits[d_sel[i]];
                    d_wts[i] = wt;
                    ssum += (double) wt;
                }
                float sm = (float) ssum;
                if (use_norm) {
                    if (sm < 6.103515625e-5f) sm = 6.103515625e-5f;
                    for (int64_t i = 0; i < top_k; ++i)
                        d_wts[i] = m5_exact_div(d_wts[i], sm);
                }
                if (wscale != 0.0f && wscale != 1.0f)
                    for (int64_t i = 0; i < top_k; ++i) d_wts[i] *= wscale;
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("router_fused: ") + e.what(); }
    prof_acc("router_fused", t_prof);
}

// Device-only router selection: consumes the device logits computed by the router GEMV,
// runs the oracle's exact sigmoid/top-k/weight normalization in one work-item, and writes
// d_sel/d_wts on device. Keeps the whole decode step free of per-layer host round trips.
static void sycl_router_select(const float * bias, int64_t n_expert, int64_t top_k,
                               bool use_norm, float wscale, float * logits, float * scratch,
                               int64_t * d_sel, float * d_wts, std::string & err) {
    const int64_t t_prof = prof_now();
    const size_t lsz = (size_t) (((n_expert + 63) / 64) * 64);
    try {
        M5_PAR_WAIT(g_q->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(lsz), sycl::range<1>(lsz)),
            [=](sycl::nd_item<1> it) {
            const int64_t e = (int64_t) it.get_local_id(0);
            if (e < n_expert) {
                const float p = m5_sigmoid_exact(logits[e]);
                logits[e] = p;
                scratch[e] = p + bias[e];
            }
            sycl::group_barrier(it.get_group());
            if (e == 0) {
                for (int64_t i = 0; i < top_k; ++i) {
                    int64_t best = -1;
                    float bv = -INFINITY;
                    for (int64_t j = 0; j < n_expert; ++j)
                        if (scratch[j] > bv) { bv = scratch[j]; best = j; }
                    d_sel[i] = best;
                    scratch[best] = -INFINITY;
                }
                double ssum = 0.0;
                for (int64_t i = 0; i < top_k; ++i) {
                    const float wt = logits[d_sel[i]];
                    d_wts[i] = wt;
                    ssum += (double) wt;
                }
                float sm = (float) ssum;
                if (use_norm) {
                    if (sm < 6.103515625e-5f) sm = 6.103515625e-5f;
                    for (int64_t i = 0; i < top_k; ++i)
                        d_wts[i] = m5_exact_div(d_wts[i], sm);
                }
                if (wscale != 0.0f && wscale != 1.0f)
                    for (int64_t i = 0; i < top_k; ++i) d_wts[i] *= wscale;
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("router_select: ") + e.what(); }
    prof_acc("router_fused", t_prof);
}

// Grid-fused router: one wave64 subgroup per expert computes the logit; the last subgroup
// to arrive (acq_rel atomic counter) runs the exact device selection with its 64 lanes.
static void sycl_router_grid_fused(const uint8_t * w, const float * h, int64_t a,
                                   int64_t n_expert, const float * bias, int64_t top_k,
                                   bool use_norm, float wscale, float * logits, float * scratch,
                                   int64_t * d_sel, float * d_wts, int * counter,
                                   std::string & err) {
    const int64_t t_prof = prof_now();
    try {
        M5_PAR_WAIT(g_q->parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_expert * 64), sycl::range<1>(64)),
            [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t j = gid >> 6;
            const int lane = (int) (gid & 63);
            const auto sg = it.get_sub_group();
            const float * col = (const float *) w + (size_t) j * (size_t) a;
            float part = 0.0f;
            int64_t i = lane;
            for (; i + 448 < a; i += 512) {
                const float c0 = col[i], c1 = col[i + 64], c2 = col[i + 128], c3 = col[i + 192];
                const float c4 = col[i + 256], c5 = col[i + 320], c6 = col[i + 384], c7 = col[i + 448];
                const float h0 = h[i], h1 = h[i + 64], h2 = h[i + 128], h3 = h[i + 192];
                const float h4 = h[i + 256], h5 = h[i + 320], h6 = h[i + 384], h7 = h[i + 448];
                part += c0 * h0; part += c1 * h1; part += c2 * h2; part += c3 * h3;
                part += c4 * h4; part += c5 * h5; part += c6 * h6; part += c7 * h7;
            }
            for (; i < a; i += 64) part += col[i] * h[i];
            const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            int is_last = 0;
            if (lane == 0) {
                logits[j] = sum;
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> cnt(*counter);
                const int old = cnt.fetch_add(1);
                if (old == (int) (n_expert - 1)) {
                    cnt.store(0);
                    is_last = 1;
                }
            }
            is_last = sycl::select_from_group(sg, is_last, 0);
            if (is_last) {
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                for (int64_t e = lane; e < n_expert; e += 64) {
                    const float p = m5_sigmoid_exact(logits[e]);
                    logits[e] = p;
                    scratch[e] = p + bias[e];
                }
                sycl::group_barrier(it.get_group());
                if (n_expert <= 192) {
                    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY;
                    int i0 = -1, i1 = -1, i2 = -1;
                    int64_t e = lane;
                    if (e < n_expert) { v0 = scratch[e]; i0 = (int) e; }
                    e += 64;
                    if (e < n_expert) { v1 = scratch[e]; i1 = (int) e; }
                    e += 64;
                    if (e < n_expert) { v2 = scratch[e]; i2 = (int) e; }
                    for (int64_t t = 0; t < top_k; ++t) {
                        float bv = v0;
                        int bi = i0;
                        if (v1 > bv) { bv = v1; bi = i1; }
                        if (v2 > bv) { bv = v2; bi = i2; }
                        const float gmax =
                            sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                        const int cand = (bv == gmax) ? bi : 0x7fffffff;
                        const int gidx =
                            sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                        if (lane == 0) d_sel[t] = gidx;
                        if (i0 == gidx) v0 = -INFINITY;
                        if (i1 == gidx) v1 = -INFINITY;
                        if (i2 == gidx) v2 = -INFINITY;
                    }
                    if (lane == 0) {
                        double ssum = 0.0;
                        for (int64_t i = 0; i < top_k; ++i) {
                            const float wt = logits[d_sel[i]];
                            d_wts[i] = wt;
                            ssum += (double) wt;
                        }
                        float sm = (float) ssum;
                        if (use_norm) {
                            if (sm < 6.103515625e-5f) sm = 6.103515625e-5f;
                            for (int64_t i = 0; i < top_k; ++i)
                                d_wts[i] = m5_exact_div(d_wts[i], sm);
                        }
                        if (wscale != 0.0f && wscale != 1.0f)
                            for (int64_t i = 0; i < top_k; ++i) d_wts[i] *= wscale;
                    }
                } else if (lane == 0) {
                    for (int64_t i = 0; i < top_k; ++i) {
                        int64_t best = -1;
                        float bv = -INFINITY;
                        for (int64_t e = 0; e < n_expert; ++e)
                            if (scratch[e] > bv) { bv = scratch[e]; best = e; }
                        d_sel[i] = best;
                        scratch[best] = -INFINITY;
                    }
                    double ssum = 0.0;
                    for (int64_t i = 0; i < top_k; ++i) {
                        const float wt = logits[d_sel[i]];
                        d_wts[i] = wt;
                        ssum += (double) wt;
                    }
                    float sm = (float) ssum;
                    if (use_norm) {
                        if (sm < 6.103515625e-5f) sm = 6.103515625e-5f;
                        for (int64_t i = 0; i < top_k; ++i)
                            d_wts[i] = m5_exact_div(d_wts[i], sm);
                    }
                    if (wscale != 0.0f && wscale != 1.0f)
                        for (int64_t i = 0; i < top_k; ++i) d_wts[i] *= wscale;
                }
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("router_grid_fused: ") + e.what(); }
    prof_acc("router_fused", t_prof);
}

}  // namespace m5

namespace m5 {   // (reopened) GROUPED routed-expert kernels: the first axis is the selection
                 // slot and the slot's expert id is read from the device-resident router
                 // selection inside the kernel, so a whole layer's routed FFN is two launches
                 // with no host round trips (the RX 580 is all-resident: no staged path).
                 // Naive: one work-item per (slot, output row), serial dequant+dot in the
                 // oracle's order - bitwise-identical to the oracle's per-expert gemvs.

// GROUPED routed gate/up DOT products: the first axis is the selection slot and the slot's
// expert id is read from the device-resident router selection inside the kernel, so a whole
// layer's routed gate/up is one launch with no host round trips. ga[slot*b + j] =
// gate_expert[e]_col_j . h, au[...] = up_expert[e]_col_j . h - NO activation (SwiGLU runs on
// the host, bitwise). Q4_K columns, e = sel[slot]; ge_bytes is one expert's gate (== up)
// tensor bytes; gate/up are uniform. Naive: one work-item per (slot, row), serial dequant+dot
// in the oracle's order - bitwise-identical to the oracle's per-expert gemvs.
static void sycl_gu_dot_grouped(const uint8_t * base_g, const uint8_t * base_u,
                                const int64_t * sel, int64_t ge_bytes, int64_t a, int64_t b,
                                const float * h, float * ga, float * au, int64_t top_k,
                                std::string & err) {    const int64_t t_prof = prof_now();

    const int64_t nblk = a / 256;
    const bool fuse_silu = g_device_silu && !g_sep_silu;
    try {
        if (g_wave64_gu) {
            if (g_device_silu && !g_sep_silu)
                q4k_wave64_gu_grouped<true>(base_g, base_u, sel, ge_bytes, a, b, h, ga, au,
                                            top_k, err);
            else
                q4k_wave64_gu_grouped<false>(base_g, base_u, sel, ge_bytes, a, b, h, ga, au,
                                             top_k, err);
            prof_acc("gu_dot_grouped", t_prof);
            return;
        }
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<2>((size_t) top_k, (size_t) b), [=](sycl::id<2> id) {
            const int64_t slot = id[0], j = id[1];
            const int64_t e = sel[slot];
            const size_t coloff = (size_t) e * (size_t) ge_bytes
                                + (size_t) j * (size_t) nblk * 192u;
            const uint8_t * gcol = base_g + coloff;
            const uint8_t * ucol = base_u + coloff;
            float accg = 0.0f, accu = 0.0f;
            for (int64_t bl = 0; bl < nblk; ++bl) {
                const float * xs = h + (size_t) bl * 256;
                q4k_block_dot(gcol + (size_t) bl * 192, xs, accg);   // hoisted, bitwise identical
                q4k_block_dot(ucol + (size_t) bl * 192, xs, accu);
            }
            ga[(size_t) slot * (size_t) b + (size_t) j] = accg;
            au[(size_t) slot * (size_t) b + (size_t) j] =
                fuse_silu ? m5_swiglu_exact(accg, accu) : accu;
        }));
    } catch (sycl::exception const & e) { err = std::string("gu_dot_grouped: ") + e.what(); }
    prof_acc("gu_dot_grouped", t_prof);

}

static void sycl_gu_dot_moe_fused(const uint8_t * base_g, const uint8_t * base_u,
                                  const uint8_t * sh_g, const uint8_t * sh_u,
                                  const int64_t * sel, int64_t ge_bytes, int64_t a, int64_t b,
                                  const float * h, float * ga, float * au, int64_t top_k,
                                  std::string & err, const float * h_perm = nullptr,
                                  float * au_perm = nullptr) {
    const int64_t t_prof = prof_now();
    const bool fuse = g_device_silu && !g_sep_silu;
    if (h_perm) {
        if (fuse)
            q4k_wave64_gu_moe_fused<true, true>(base_g, base_u, sh_g, sh_u, sel, ge_bytes, a, b,
                                                h, ga, au, top_k, err, h_perm, au_perm);
        else
            q4k_wave64_gu_moe_fused<false, true>(base_g, base_u, sh_g, sh_u, sel, ge_bytes, a, b,
                                                 h, ga, au, top_k, err, h_perm, au_perm);
    } else {
        if (fuse)
            q4k_wave64_gu_moe_fused<true, false>(base_g, base_u, sh_g, sh_u, sel, ge_bytes, a, b,
                                                 h, ga, au, top_k, err, nullptr, au_perm);
        else
            q4k_wave64_gu_moe_fused<false, false>(base_g, base_u, sh_g, sh_u, sel, ge_bytes, a, b,
                                                  h, ga, au, top_k, err, nullptr, au_perm);
    }
    prof_acc("gu_dot_grouped", t_prof);
}

// downs[slot*b + j] = down_expert[e]_col_j . act_slot, qt: 1 = Q4_K, 2 = Q6_K; d_bytes is one
// expert's down tensor bytes. e = sel[slot].
static void sycl_down_grouped(const uint8_t * base_d, const int64_t * sel, int64_t d_bytes,
                              int qt, int64_t a, int64_t b, const float * act, float * downs,
                              int64_t top_k, std::string & err) {    const int64_t t_prof = prof_now();

    const int64_t nblk = a / 256;
    const int64_t bsz = (qt == 1) ? 192 : 276;
    try {
        if (g_wave64_down && (qt == 1 || qt == 2)) {
            if (qt == 1)
                q4k_wave64_down_grouped(base_d, sel, d_bytes, a, b, act, downs, top_k, err);
            else
                q6k_wave64_down_grouped(base_d, sel, d_bytes, a, b, act, downs, top_k, err);
            prof_acc("down_grouped", t_prof);
            return;
        }
        M5_PAR_WAIT(g_q->parallel_for(sycl::range<2>((size_t) top_k, (size_t) b), [=](sycl::id<2> id) {
            const int64_t slot = id[0], j = id[1];
            const int64_t e = sel[slot];
            const uint8_t * wcol = base_d + (size_t) e * (size_t) d_bytes
                                 + (size_t) j * (size_t) nblk * (size_t) bsz;
            const float * xs = act + (size_t) slot * (size_t) a;
            float acc = 0.0f;
            if (qt == 1) {                          // Q4_K: hoisted block dequant, bitwise identical
                for (int64_t bl = 0; bl < nblk; ++bl)
                    q4k_block_dot(wcol + (size_t) bl * 192, xs + (size_t) bl * 256, acc);
            } else {                                // Q6_K (hoisted 4-pass block dequant)
                for (int64_t bl = 0; bl < nblk; ++bl)
                    q6k_block_dot(wcol + (size_t) bl * (size_t) bsz, xs + (size_t) bl * 256, acc);
            }
            downs[(size_t) slot * (size_t) b + (size_t) j] = acc;
        }));
    } catch (sycl::exception const & e) { err = std::string("down_grouped: ") + e.what(); }
    prof_acc("down_grouped", t_prof);

}

// Fused all-expert down + combine: each 64-lane subgroup handles one output column j and
// walks the top_k routed experts in selection order, then the shared expert, accumulating
// the oracle's combine expression in lane 0 and adding the residual directly.
template <bool PERM_ACT>
static void sycl_down_moe_fused_t(const uint8_t * base_d, int64_t d_bytes, int down_qt,
                                  const int64_t * sel, const float * act, int64_t a, int64_t top_k,
                                  const uint8_t * sh_d, int sh_qt, const float * sh_act,
                                  const float * wts, int64_t b, float * residual,
                                  std::string & err, const float * post_rms_w,
                                  float * post_rms_y, float * post_rms_y_perm, float eps,
                                  int * rms_counter, const float * act_perm) {
    const int64_t t_prof = prof_now();
    const int64_t nblk = a / 256;
    const int64_t rbsz = (down_qt == 1) ? 192 : 276;
    const int64_t sbsz = (sh_qt == 1) ? 192 : 276;
    const bool r_q4 = (down_qt == 1), s_q4 = (sh_qt == 1);
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(b)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t j = gid >> 6;
            if (j >= b) return;
            const int lane = (int) (gid & 63);
            const auto sg = it.get_sub_group();
            float acc = 0.0f;
            for (int64_t slot = 0; slot < top_k; ++slot) {
                const int64_t e = sel[slot];
                const uint8_t * col = base_d + (size_t) e * (size_t) d_bytes
                                    + (size_t) j * (size_t) nblk * (size_t) rbsz;
                const float * xs = act + (size_t) slot * (size_t) a;
                const float * xsp = act_perm ? act_perm + (size_t) slot * (size_t) a : nullptr;
                float part;
                if (r_q4) {
                    if constexpr (PERM_ACT) part = q4k_wave64_lane_dot_perm(col, nblk, xsp, lane);
                    else part = q4k_wave64_lane_dot(col, nblk, xs, lane);
                } else {
                    part = q6k_wave64_lane_dot(col, nblk, xs, lane);
                }
                const float sum = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0) acc += wts[slot] * sum;
            }
            const uint8_t * shcol = sh_d + (size_t) j * (size_t) nblk * (size_t) sbsz;
            const float * sh_perm = act_perm ? act_perm + (size_t) top_k * (size_t) a : nullptr;
            float shpart;
            if (s_q4) {
                if constexpr (PERM_ACT) shpart = q4k_wave64_lane_dot_perm(shcol, nblk, sh_perm, lane);
                else shpart = q4k_wave64_lane_dot(shcol, nblk, sh_act, lane);
            } else {
                shpart = q6k_wave64_lane_dot(shcol, nblk, sh_act, lane);
            }
            const float shsum = sycl::reduce_over_group(sg, shpart, sycl::plus<float>());
            if (lane == 0) {
                acc += shsum;
                residual[j] += acc;
            }
            if (post_rms_w)
                m5_post_rms_arrive(residual, post_rms_w, eps, post_rms_y, post_rms_y_perm,
                                   b, lane, sg, rms_counter);
        }));
    } catch (sycl::exception const & e) { err = std::string("down_moe_fused: ") + e.what(); }
    prof_acc("down_grouped", t_prof);
}

// Paired Q4_K all-expert down + combine: each 64-lane subgroup handles two adjacent output
// columns (j0, j0+1) and shares every slot's permuted activation block between them.
// Per-column accumulation order is identical to sycl_down_moe_fused_t<true>.
static void sycl_down_moe_fused_perm_pair(const uint8_t * base_d, int64_t d_bytes,
                                          int64_t down_qt, const int64_t * sel,
                                          const float * act, const float * act_perm,
                                          int64_t a, int64_t top_k, const uint8_t * sh_d,
                                          int64_t sh_qt, const float * sh_act,
                                          const float * sh_act_perm, const float * wts,
                                          int64_t b, float * residual, std::string & err,
                                          const float * post_rms_w, float * post_rms_y,
                                          float * post_rms_y_perm, float eps,
                                          int * rms_counter) {
    const int64_t t_prof = prof_now();
    const int64_t nblk = a / 256;
    const int64_t nout = b / 2;
    const int64_t rbsz = (down_qt == 1) ? 192 : 276;
    const int64_t sbsz = (sh_qt == 1) ? 192 : 276;
    const bool r_q4 = (down_qt == 1), s_q4 = (sh_qt == 1);
    const uint64_t * act64 = reinterpret_cast<const uint64_t *>(act);
    const uint64_t * actp64 = reinterpret_cast<const uint64_t *>(act_perm ? act_perm : act);
    const uint64_t * shact64 = reinterpret_cast<const uint64_t *>(sh_act);
    const uint64_t * shactp64 = reinterpret_cast<const uint64_t *>(sh_act_perm ? sh_act_perm : sh_act);
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t out = gid >> 6;
            if (out >= nout) return;
            const int64_t j0 = 2 * out, j1 = j0 + 1;
            const int lane = (int) (gid & 63);
            const auto sg = it.get_sub_group();
            float la0 = 0.0f, la1 = 0.0f;
            for (int64_t slot = 0; slot < top_k; ++slot) {
                const int64_t e = sel[slot];
                const size_t rowoff = (size_t) e * (size_t) d_bytes;
                const uint8_t * c0 = base_d + rowoff + (size_t) j0 * (size_t) nblk * (size_t) rbsz;
                const uint8_t * c1 = base_d + rowoff + (size_t) j1 * (size_t) nblk * (size_t) rbsz;
                const size_t u64off = (size_t) slot * (size_t) (a >> 1);
                const uint64_t * xs64 = act64 + u64off;
                const uint64_t * xsp64 = actp64 + u64off;
                float p1;
                const float p0 = r_q4
                    ? q4k_wave64_lane_dot_perm_pair(c0, c1, nblk, xs64, lane, p1)
                    : q6k_wave64_lane_dot_pair(c0, c1, nblk, xsp64, lane, p1);
                const float wt = wts[slot];
                la0 += wt * p0;
                la1 += wt * p1;
            }
            const float acc0 = sycl::reduce_over_group(sg, la0, sycl::plus<float>());
            const float acc1 = sycl::reduce_over_group(sg, la1, sycl::plus<float>());
            const uint8_t * sc0 = sh_d + (size_t) j0 * (size_t) nblk * (size_t) sbsz;
            const uint8_t * sc1 = sh_d + (size_t) j1 * (size_t) nblk * (size_t) sbsz;
            float p1;
            const float p0 = s_q4
                ? q4k_wave64_lane_dot_perm_pair(sc0, sc1, nblk, shact64, lane, p1)
                : q6k_wave64_lane_dot_pair(sc0, sc1, nblk, shactp64, lane, p1);
            const float sh0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
            const float sh1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
            if (lane == 0) {
                residual[j0] += acc0 + sh0;
                residual[j1] += acc1 + sh1;
            }
            if (post_rms_w) {
                m5_post_rms_arrive(residual, post_rms_w, eps, post_rms_y, post_rms_y_perm,
                                   b, lane, sg, rms_counter);
                m5_post_rms_arrive(residual, post_rms_w, eps, post_rms_y, post_rms_y_perm,
                                   b, lane, sg, rms_counter);
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("down_moe_fused_pair: ") + e.what(); }
    prof_acc("down_grouped", t_prof);
}

// Q6_K all-expert down + combine with four adjacent columns per subgroup (4 accs only,
// sharing every slot's activation loads across the four columns).
static void sycl_down_moe_fused_q6_quad(const uint8_t * base_d, int64_t d_bytes,
                                        const int64_t * sel, const float * act, int64_t a,
                                        int64_t top_k, const uint8_t * sh_d, const float * sh_act,
                                        const float * wts, int64_t b, float * residual,
                                        std::string & err) {
    const int64_t t_prof = prof_now();
    const int64_t nblk = a / 256;
    const int64_t nout = b / 4;
    const uint64_t * act64 = reinterpret_cast<const uint64_t *>(act);
    const uint64_t * sh64 = reinterpret_cast<const uint64_t *>(sh_act);
    try {
        M5_PAR_WAIT(g_q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wave_global_size(nout)),
                                            sycl::range<1>((size_t) g_wave_group)),
                          [=](sycl::nd_item<1> it) {
            const int64_t gid = (int64_t) it.get_global_id(0);
            const int64_t out = gid >> 6;
            if (out >= nout) return;
            const int64_t j0 = 4 * out;
            const int lane = (int) (gid & 63);
            const auto sg = it.get_sub_group();
            float la0 = 0.0f, la1 = 0.0f, la2 = 0.0f, la3 = 0.0f;
            for (int64_t slot = 0; slot < top_k; ++slot) {
                const size_t rowoff = (size_t) sel[slot] * (size_t) d_bytes;
                const uint8_t * c0 = base_d + rowoff + (size_t) (j0 + 0) * (size_t) nblk * 276;
                const uint8_t * c1 = base_d + rowoff + (size_t) (j0 + 1) * (size_t) nblk * 276;
                const uint8_t * c2 = base_d + rowoff + (size_t) (j0 + 2) * (size_t) nblk * 276;
                const uint8_t * c3 = base_d + rowoff + (size_t) (j0 + 3) * (size_t) nblk * 276;
                const uint64_t * xs64 = act64 + (size_t) slot * (size_t) (a >> 1);
                float p1, p2, p3;
                const float p0 = q6k_wave64_lane_dot_quad(c0, c1, c2, c3, nblk, xs64, lane,
                                                           p1, p2, p3);
                const float wt = wts[slot];
                la0 += wt * p0; la1 += wt * p1; la2 += wt * p2; la3 += wt * p3;
            }
            const float acc0 = sycl::reduce_over_group(sg, la0, sycl::plus<float>());
            const float acc1 = sycl::reduce_over_group(sg, la1, sycl::plus<float>());
            const float acc2 = sycl::reduce_over_group(sg, la2, sycl::plus<float>());
            const float acc3 = sycl::reduce_over_group(sg, la3, sycl::plus<float>());
            const uint8_t * sc0 = sh_d + (size_t) (j0 + 0) * (size_t) nblk * 276;
            const uint8_t * sc1 = sh_d + (size_t) (j0 + 1) * (size_t) nblk * 276;
            const uint8_t * sc2 = sh_d + (size_t) (j0 + 2) * (size_t) nblk * 276;
            const uint8_t * sc3 = sh_d + (size_t) (j0 + 3) * (size_t) nblk * 276;
            float p1, p2, p3;
            const float p0 = q6k_wave64_lane_dot_quad(sc0, sc1, sc2, sc3, nblk, sh64, lane,
                                                       p1, p2, p3);
            const float sh0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
            const float sh1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
            const float sh2 = sycl::reduce_over_group(sg, p2, sycl::plus<float>());
            const float sh3 = sycl::reduce_over_group(sg, p3, sycl::plus<float>());
            if (lane == 0) {
                residual[j0 + 0] += acc0 + sh0;
                residual[j0 + 1] += acc1 + sh1;
                residual[j0 + 2] += acc2 + sh2;
                residual[j0 + 3] += acc3 + sh3;
            }
        }));
    } catch (sycl::exception const & e) { err = std::string("down_moe_fused_q6quad: ") + e.what(); }
    prof_acc("down_grouped", t_prof);
}

static void sycl_down_moe_fused(const uint8_t * base_d, int64_t d_bytes, int down_qt,
                                const int64_t * sel, const float * act, int64_t a, int64_t top_k,
                                const uint8_t * sh_d, int sh_qt, const float * sh_act,
                                const float * wts, int64_t b, float * residual,
                                std::string & err, const float * post_rms_w = nullptr,
                                float * post_rms_y = nullptr, float * post_rms_y_perm = nullptr,
                                float eps = 0.0f, int * rms_counter = nullptr,
                                const float * act_perm = nullptr) {
    if (down_qt == 2 && sh_qt == 2 && !post_rms_w && (b & 3) == 0) {
        const float * aq = act_perm ? act_perm : act;
        const float * shq = act_perm ? act_perm + (size_t) top_k * (size_t) a : sh_act;
        sycl_down_moe_fused_q6_quad(base_d, d_bytes, sel, aq, a, top_k, sh_d, shq,
                                    wts, b, residual, err);
        return;
    }
    if ((down_qt == 1 || down_qt == 2) && (sh_qt == 1 || sh_qt == 2) && (b & 1) == 0) {
        sycl_down_moe_fused_perm_pair(base_d, d_bytes, down_qt, sel, act, act_perm, a, top_k,
                                      sh_d, sh_qt, sh_act,
                                      act_perm ? act_perm + (size_t) top_k * (size_t) a : nullptr,
                                      wts, b, residual, err, post_rms_w, post_rms_y,
                                      post_rms_y_perm, eps, rms_counter);
        return;
    }
    if (act_perm)
        sycl_down_moe_fused_t<true>(base_d, d_bytes, down_qt, sel, act, a, top_k, sh_d, sh_qt,
                                    sh_act, wts, b, residual, err, post_rms_w, post_rms_y,
                                    post_rms_y_perm, eps, rms_counter, act_perm);
    else
        sycl_down_moe_fused_t<false>(base_d, d_bytes, down_qt, sel, act, a, top_k, sh_d, sh_qt,
                                     sh_act, wts, b, residual, err, post_rms_w, post_rms_y,
                                     post_rms_y_perm, eps, rms_counter, nullptr);
}

}  // namespace m5

namespace m5 {   // (reopened) host bitwise helpers - the other half of the bitwise path.
                 // math_probe established: device float/double add/mul/convert are IEEE-exact
                 // (kept on device), but device expf/cos/sin run ~1 ULP off glibc on 10-16% of
                 // inputs and device division/sqrt are synthetic ~1-2 ULP approximations. Over
                 // 40+ tokens x 28 layers those ULPs flip a near-tie expert selection and a
                 // 4e-4 logit tie (P2 token 36), so every transcendental and division runs
                 // HERE, on glibc - the same library the CPU oracle uses - with the oracle's
                 // exact code copied verbatim. Each handshake is one in-order memcpy + host
                 // loop per layer; the device only ever ships bitwise-exact intermediates.

// The oracle's softmax_scaled verbatim (m5_compute.cpp): v = r*scale, m = max(v),
// e = expf(v-m), S = sum(e) in double, p = e * (1/S).
static void host_softmax_scaled(const float * r, float * p, int64_t n, float scale) {
    float m = -INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        const float v = r[i] * scale;
        p[i] = v;
        if (v > m) m = v;
    }
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float e = std::expf(p[i] - m);
        p[i] = e;
        s += (double) e;
    }
    const float inv = 1.0f / (float) s;
    for (int64_t i = 0; i < n; ++i) p[i] *= inv;
}

// Bitwise softmax step: the device scores kernel wrote raw scores into d_scores; ship them
// down, softmax each head's slice in place (the oracle's separate scores/probs arrays are
// equivalent in place), ship back. The device output kernel reads the probabilities from there.
static bool softmax_bitexact(GpuRunner & r, int pos, float scale, std::string & err) {
    err.clear();
    const Geometry & g = r.model.geo;
    // Scores occupy a compact [head][0..pos] rectangle for this step. Only those
    // entries are produced/consumed, so avoid copying the unused context tail each token.
    const int64_t stride = (int64_t) pos + 1;
    const size_t bytes = (size_t) g.n_head * (size_t) stride * sizeof(float);
    int64_t t_prof = prof_now();
    try {
        g_q->memcpy(r.h_scores, r.d_scores, bytes).wait_and_throw();
    } catch (sycl::exception const & e) { err = std::string("softmax d2h: ") + e.what(); return false; }
    prof_acc("handshake_d2h", t_prof);
    t_prof = prof_now();
    for (int64_t h = 0; h < g.n_head; ++h)
        host_softmax_scaled(r.h_scores + (size_t) h * (size_t) stride,
                            r.h_scores + (size_t) h * (size_t) stride, pos + 1, scale);
    prof_acc("handshake_host", t_prof);
    t_prof = prof_now();
    try {
        g_q->memcpy(r.d_scores, r.h_scores, bytes).wait_and_throw();
    } catch (sycl::exception const & e) { err = std::string("softmax h2d: ") + e.what(); return false; }
    prof_acc("handshake_h2d", t_prof);
    return true;

}

// Bitwise attention gate: the oracle multiplies the finished attention output by
// sigmoid(gate) elementwise (attn_out[i] *= sigmoid_f(g[i])) before o_proj. The device wrote
// the pre-gate weighted sums; ship them and the gate projections down, apply the gate here
// (glibc expf + correctly-rounded division), ship back.
static bool gate_bitexact(GpuRunner & r, std::string & err) {
    err.clear();
    const int64_t qd = r.model.geo.n_head * r.model.geo.head_dim;
    const size_t bytes = (size_t) qd * sizeof(float);
    int64_t t_prof = prof_now();
    try {
        g_q->memcpy(r.h_attn, r.d_attn, bytes);
        sycl::event gate_copy = g_q->memcpy(r.h_gate, r.d_g, bytes);
        gate_copy.wait_and_throw();   // in-order queue: both D2H copies are now complete
    } catch (sycl::exception const & e) { err = std::string("gate d2h: ") + e.what(); return false; }
    prof_acc("handshake_d2h", t_prof);
    t_prof = prof_now();
    for (int64_t i = 0; i < qd; ++i) {
        const float gv = r.h_gate[(size_t) i];
        r.h_attn[(size_t) i] *= 1.0f / (1.0f + std::expf(-gv));   // sigmoid_f, oracle's form
    }
    prof_acc("handshake_host", t_prof);
    t_prof = prof_now();
    try {
        g_q->memcpy(r.d_attn, r.h_attn, bytes).wait_and_throw();
    } catch (sycl::exception const & e) { err = std::string("gate h2d: ") + e.what(); return false; }
    prof_acc("handshake_h2d", t_prof);
    return true;

}

// Bitwise rmsnorm: the device does the serial double sum (bitwise) and the pure-multiply
// apply (bitwise); the host does the one scalar sqrt+division with glibc, as the oracle does.
static bool rmsnorm_bitexact(GpuRunner & r, const float * x, const float * w, float * y,
                             int64_t n, float eps, std::string & err,
                             float * y_perm = nullptr, float * y_q6 = nullptr) {
    err.clear();
    if (g_device_rms) {
        sycl_rmsnorm_fused(x, w, eps, y, n, r.d_rms_part, err, y_perm, y_q6);
        return err.empty();
    }
    sycl_rmsnorm_sum(x, r.d_rms_mean, n, err);
    if (!err.empty()) return false;
    int64_t t_prof = prof_now();
    try {
        g_q->memcpy(r.h_rms_mean, r.d_rms_mean, sizeof(float)).wait_and_throw();
    } catch (sycl::exception const & e) { err = std::string("rmsnorm mean d2h: ") + e.what(); return false; }
    prof_acc("handshake_d2h", t_prof);
    t_prof = prof_now();
    const float mean = r.h_rms_mean[0];
    const float scale = 1.0f / std::sqrtf(mean + eps);   // oracle rmsnorm, verbatim
    prof_acc("handshake_host", t_prof);
    sycl_rmsnorm_apply(x, w, scale, y, n, err);
    return err.empty();

}

// Bitwise router selection: the device computed the router logits with the F32 gemv (bitwise
// - the same column-serial order as the oracle's gemv); ship them down and run the oracle's
// routing verbatim (m5_host_moe_ffn): unbiased sigmoid probs, +bias for selection only,
// top-k by selection value, weights gathered from the unbiased probs, 2^-14-clamped
// normalization, the file's scale. The bias is read from the mmap'd GGUF (host-visible -
// the same bytes that were uploaded). Selection + weights ship back for the grouped experts.
static bool router_bitexact(GpuRunner & r, int64_t l, std::string & err) {
    err.clear();
    const Geometry & g = r.model.geo;
    int64_t t_prof = prof_now();
    try {
        g_q->memcpy(r.h_router, r.d_router, (size_t) g.n_expert * sizeof(float)).wait_and_throw();
    } catch (sycl::exception const & e) { err = std::string("router d2h: ") + e.what(); return false; }
    prof_acc("handshake_d2h", t_prof);
    t_prof = prof_now();
    const float * bias = (const float *) r.model.exp_probs_b[(size_t) l]->data;
    for (int64_t e = 0; e < g.n_expert; ++e) {
        const float p = 1.0f / (1.0f + std::expf(-r.h_router[(size_t) e]));  // sigmoid_f
        r.h_probs[(size_t) e] = p;
        r.h_router[(size_t) e] = p + bias[e];    // selection value (oracle overwrites scores)
    }
    for (int64_t i = 0; i < g.top_k; ++i) {
        int64_t best = -1;
        float bv = -INFINITY;
        for (int64_t e = 0; e < g.n_expert; ++e)
            if (r.h_router[(size_t) e] > bv) { bv = r.h_router[(size_t) e]; best = e; }
        if (best < 0) { err = "router produced no finite score (NaN?)"; return false; }
        r.h_sel[(size_t) i] = best;
        r.h_router[(size_t) best] = -INFINITY;
    }
    double ssum = 0.0;
    for (int64_t i = 0; i < g.top_k; ++i) {
        r.h_wts[(size_t) i] = r.h_probs[(size_t) r.h_sel[(size_t) i]];
        ssum += (double) r.h_wts[(size_t) i];
    }
    float sm = (float) ssum;
    if (g.exp_weights_norm) {
        if (sm < 6.103515625e-5f) sm = 6.103515625e-5f;   // the reference's 2^-14 clamp
        for (int64_t i = 0; i < g.top_k; ++i) r.h_wts[(size_t) i] /= sm;
    }
    if (g.exp_weights_scale != 0.0f && g.exp_weights_scale != 1.0f)
        for (int64_t i = 0; i < g.top_k; ++i) r.h_wts[(size_t) i] *= g.exp_weights_scale;
    prof_acc("handshake_host", t_prof);
    t_prof = prof_now();
    try {
        g_q->memcpy(r.d_sel, r.h_sel, (size_t) g.top_k * sizeof(int64_t));
        sycl::event wts_copy =
            g_q->memcpy(r.d_wts, r.h_wts, (size_t) g.top_k * sizeof(float));
        wts_copy.wait_and_throw();    // in-order queue: both H2D copies are now complete
    } catch (sycl::exception const & e) { err = std::string("router h2d: ") + e.what(); return false; }
    prof_acc("handshake_h2d", t_prof);
    return true;

}

// Bitwise SwiGLU: the expert gate/up dot kernels wrote ga/au (bitwise); ship them down and
// apply the oracle's activation verbatim - au[i] = silu_f(ga[i]) * au[i] with
// silu_f(x) = x/(1+expf(-x)) on glibc - then ship au back for the down projection.
// count = activation slots (top_k*n_ff_exp grouped, or the expert width for shared/dense).
static bool silu_bitexact(GpuRunner & r, int64_t count, std::string & err) {
    err.clear();
    const size_t bytes = (size_t) count * sizeof(float);
    int64_t t_prof = prof_now();
    try {
        g_q->memcpy(r.h_ga, r.d_ga, bytes);
        sycl::event up_copy = g_q->memcpy(r.h_au, r.d_au, bytes);
        up_copy.wait_and_throw();     // in-order queue: both D2H copies are now complete
    } catch (sycl::exception const & e) { err = std::string("silu d2h: ") + e.what(); return false; }
    prof_acc("handshake_d2h", t_prof);
    t_prof = prof_now();
    for (int64_t i = 0; i < count; ++i) {
        const float ga = r.h_ga[(size_t) i];
        r.h_au[(size_t) i] = (ga / (1.0f + std::expf(-ga))) * r.h_au[(size_t) i];
    }
    prof_acc("handshake_host", t_prof);
    t_prof = prof_now();
    try {
        g_q->memcpy(r.d_au, r.h_au, bytes).wait_and_throw();
    } catch (sycl::exception const & e) { err = std::string("silu h2d: ") + e.what(); return false; }
    prof_acc("handshake_h2d", t_prof);
    return true;

}

}  // namespace m5

namespace m5 {   // device argmax over logits (lowest index wins ties, matching host greedy scan)
static void sycl_argmax(const float * logits, int64_t n, int32_t * out, std::string & err) {
    const int64_t t_prof = prof_now();
    try {
        g_q->submit([&](sycl::handler & hnd) {
            sycl::local_accessor<float, 1> lv(sycl::range<1>(4), hnd);
            sycl::local_accessor<int, 1> li(sycl::range<1>(4), hnd);
            hnd.parallel_for(sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
                             [=](sycl::nd_item<1> it) {
                const int tid = (int) it.get_local_id(0);
                const auto sg = it.get_sub_group();
                float bv = -INFINITY;
                int32_t bi = 0x7fffffff;
                for (int64_t i = tid; i < n; i += 256) {
                    const float v = logits[i];
                    if (v > bv) { bv = v; bi = (int32_t) i; }
                }
                const float gmax = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                const int32_t cand = (bv == gmax && bi != 0x7fffffff) ? bi : 0x7fffffff;
                const int32_t gidx = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                const int sgi = tid >> 6;
                if ((tid & 63) == 0) { lv[sgi] = gmax; li[sgi] = gidx; }
                sycl::group_barrier(it.get_group());
                if (tid == 0) {
                    int32_t best_i = li[0];
                    float best_v = lv[0];
                    for (int k = 1; k < 4; ++k) {
                        if (lv[k] > best_v || (lv[k] == best_v && li[k] < best_i)) {
                            best_v = lv[k]; best_i = li[k];
                        }
                    }
                    out[0] = (best_i == 0x7fffffff) ? 0 : best_i;
                }
            });
        }).wait_and_throw();
    } catch (sycl::exception const & e) { err = std::string("argmax: ") + e.what(); }
    prof_acc("logits_d2h", t_prof);
}

}  // namespace m5

namespace m5 {   // (reopened) host orchestration - one decode step, the exact port of
                 // m5_cuda_step minus everything the 8 GiB P4 needed for spill (no staging,
                 // no host-MoE path, no budget search): the RX 580 runs every layer resident.
                 // Every launcher reports failure through err; the macro bails on the first.

// One step for a single token; on success the next-token logits are in r.h_logits.
bool m5_sycl_step(GpuRunner & r, int32_t token, std::string & err) {
#define M5_STEP_TRY(call) do { err.clear(); call; if (!err.empty()) return false; } while (0)
    const int64_t step_t0 = prof_now();
    const Geometry & g = r.model.geo;
    DevModel & dm = r.dev_model;
    if (r.n_past >= r.n_ctx) { err = "context full at " + std::to_string(r.n_past); return false; }
    if (token < 0 || token >= g.n_vocab) { err = "token id out of range"; return false; }
    const int64_t N = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
    const int64_t qd = NH * HD, kvd = NKV * HD;
    const int pos = (int) r.n_past;
    const float kq_scale = 1.0f / std::sqrtf((float) HD);   // host-computed, as the oracle does
    const int64_t ff_exp = g.n_ff_exp;
    // gate/up expert tensors are uniformly shaped; per-expert bytes from the first MoE layer
    // (layer 0 is the dense lead and carries none) - same source as the P4 runner
    const size_t ge_orig = r.model.ffn_gate_exps[(size_t) g.n_dense_lead]->bytes / (size_t) g.n_expert;
    const size_t ge_bytes = (ge_orig / 144u) * 192u;
    const bool fuse_post = g_fused_rms_post && g_wave64_q4 && g_fused_down_all &&
                           g_fused_gu_shared && g.n_layers > g.n_dense_lead;
    const bool perm_qkvg = (g_perm_mask & 1) != 0;
    const bool perm_gu = (g_perm_mask & 2) != 0;
    const bool perm_oproj = (g_perm_mask & 4) != 0;
    const bool perm_down = (g_perm_mask & 8) != 0 && g_device_silu &&
                           g_fused_gu_shared && g_fused_down_all;
    const bool rope_in_attn = g_rope_in_attn && g_fused_proj && !g_fused_proj_rope &&
                              g_fused_attn;
    const bool sep_silu = g_sep_silu && g_device_silu;
    const bool sep_gate = g_sep_gate && g_device_gate && g_fused_attn;

    M5_STEP_TRY(sycl_embed((const uint8_t *) dm.token_embd, N, token, r.d_x, err));

    for (int64_t l = 0; l < g.n_layers; ++l) {
        const LayerDev & L = dm.layers[(size_t) l];
        // ---- attention: pre-norm, projections, rope, fp16 KV write, causal attention, gate, o_proj
        // (bitwise path: rmsnorm/softmax/gate handshakes run their transcendental halves on the
        // host; rope reads the host-built trig tables)
        if (!fuse_post || l < g.n_dense_lead + 1)
            M5_STEP_TRY(rmsnorm_bitexact(r, r.d_x, (const float *) L.attn_norm, r.d_h, N, g.rms_eps, err,
                                         perm_qkvg ? r.d_h_perm : nullptr, r.d_h_q6));
        const size_t kvoff = ((size_t) l * (size_t) r.n_ctx + (size_t) pos) * (size_t) kvd;
        if (g_fused_proj_rope) {
            M5_STEP_TRY(sycl_qkvg_rope_fused(
                L.attn_q, L.attn_k, L.attn_v, L.attn_v_qt, L.attn_gate, N, qd, kvd, HD,
                r.d_h, r.d_q, r.d_g, r.d_kv_k + kvoff, r.d_kv_v + kvoff, pos,
                r.d_rope_cos, r.d_rope_sin, err, perm_qkvg ? r.d_h_perm : nullptr));
        } else {
            if (g_fused_proj) {
                if (rope_in_attn) {
                    M5_STEP_TRY(sycl_qkvg_fused(
                        L.attn_q, L.attn_k, L.attn_v, L.attn_v_qt, L.attn_gate, N, qd, kvd,
                        r.d_h, r.d_q, r.d_kcur, r.d_vcur, r.d_g, err,
                        perm_qkvg ? r.d_h_perm : nullptr,
                        r.d_kv_k + kvoff, r.d_kv_v + kvoff, pos,
                        r.d_rope_cos, r.d_rope_sin, HD, r.d_h_q6));
                } else {
                    M5_STEP_TRY(sycl_qkvg_fused(L.attn_q, L.attn_k, L.attn_v, L.attn_v_qt,
                                                L.attn_gate, N, qd, kvd, r.d_h, r.d_q, r.d_kcur,
                                                r.d_vcur, r.d_g, err, perm_qkvg ? r.d_h_perm : nullptr,
                                                nullptr, nullptr, 0, nullptr, nullptr, 0, r.d_h_q6));
                }
            } else {
                M5_STEP_TRY(sycl_gemv(L.attn_q, 1, N, qd, r.d_h, r.d_q, err));
                M5_STEP_TRY(sycl_gemv(L.attn_k, 1, N, kvd, r.d_h, r.d_kcur, err));
                M5_STEP_TRY(sycl_gemv(L.attn_v, L.attn_v_qt, N, kvd, r.d_h, r.d_vcur, err));
                M5_STEP_TRY(sycl_gemv(L.attn_gate, 1, N, qd, r.d_h, r.d_g, err));
            }
            if (!rope_in_attn) {
                if (g_fused_ropekv) {
                    M5_STEP_TRY(sycl_rope_kv_fused(r.d_q, r.d_kcur, r.d_vcur, NH, NKV, HD, pos,
                                                   r.d_rope_cos, r.d_rope_sin, r.d_kv_k + kvoff,
                                                   r.d_kv_v + kvoff, err));
                } else {
                    M5_STEP_TRY(sycl_rope(r.d_q, NH, HD, pos, r.d_rope_cos, r.d_rope_sin, err));
                    M5_STEP_TRY(sycl_rope(r.d_kcur, NKV, HD, pos, r.d_rope_cos, r.d_rope_sin, err));
                    M5_STEP_TRY(sycl_kv_write(r.d_kcur, r.d_vcur, r.d_kv_k + kvoff, r.d_kv_v + kvoff,
                                              kvd, err));
                }
            }
        }
        const size_t kvlayer = (size_t) l * (size_t) r.n_ctx * (size_t) kvd;
        if (g_fused_attn) {
            if (sep_gate) {
                if (g_attn128)
                    M5_STEP_TRY((sycl_attn_fused<false, 128>(
                        r.d_q, r.d_kv_k + kvlayer, r.d_kv_v + kvlayer,
                        pos, NH, NKV, HD, r.d_scores, (int64_t) pos + 1,
                        r.d_g, kq_scale, r.d_attn, err,
                        perm_oproj ? r.d_attn_perm : nullptr,
                        rope_in_attn ? r.d_rope_cos : nullptr,
                        rope_in_attn ? r.d_rope_sin : nullptr, r.d_downs)));
                else
                    M5_STEP_TRY((sycl_attn_fused<false, 64>(
                        r.d_q, r.d_kv_k + kvlayer, r.d_kv_v + kvlayer,
                        pos, NH, NKV, HD, r.d_scores, (int64_t) pos + 1,
                        r.d_g, kq_scale, r.d_attn, err,
                        perm_oproj ? r.d_attn_perm : nullptr,
                        rope_in_attn ? r.d_rope_cos : nullptr,
                        rope_in_attn ? r.d_rope_sin : nullptr, nullptr)));
                M5_STEP_TRY(sycl_gate_device(r.d_attn, r.d_g, r.d_attn,
                                             perm_oproj ? r.d_attn_perm : nullptr, qd, err));
            } else {
                if (g_attn128)
                    M5_STEP_TRY((sycl_attn_fused<true, 128>(
                        r.d_q, r.d_kv_k + kvlayer, r.d_kv_v + kvlayer,
                        pos, NH, NKV, HD, r.d_scores, (int64_t) pos + 1,
                        r.d_g, kq_scale, r.d_attn, err,
                        perm_oproj ? r.d_attn_perm : nullptr,
                        rope_in_attn ? r.d_rope_cos : nullptr,
                        rope_in_attn ? r.d_rope_sin : nullptr, r.d_downs)));
                else
                    M5_STEP_TRY((sycl_attn_fused<true, 64>(
                        r.d_q, r.d_kv_k + kvlayer, r.d_kv_v + kvlayer,
                        pos, NH, NKV, HD, r.d_scores, (int64_t) pos + 1,
                        r.d_g, kq_scale, r.d_attn, err,
                        perm_oproj ? r.d_attn_perm : nullptr,
                        rope_in_attn ? r.d_rope_cos : nullptr,
                        rope_in_attn ? r.d_rope_sin : nullptr, nullptr)));
            }
        } else {
            M5_STEP_TRY(sycl_attn_scores(r.d_q, r.d_kv_k + kvlayer, pos, NH, NKV, HD,
                                         r.d_scores, (int64_t) pos + 1, err));
            M5_STEP_TRY(softmax_bitexact(r, pos, kq_scale, err));
            M5_STEP_TRY(sycl_attn_out(r.d_kv_v + kvlayer, r.d_scores, pos, NH, NKV, HD,
                                      (int64_t) pos + 1, r.d_attn, err,
                                      g_device_gate ? r.d_g : nullptr));
            if (!g_device_gate) M5_STEP_TRY(gate_bitexact(r, err));
        }
         M5_STEP_TRY(sycl_gemv(L.attn_output, 1, qd, N, r.d_attn, r.d_o, err, r.d_x,
                               nullptr, nullptr, 0, 0,
                               fuse_post ? (const float *) L.ffn_norm : nullptr,
                               r.d_h2, (fuse_post && perm_gu) ? r.d_h2_perm : nullptr,
                               g.rms_eps, r.d_router_counter,
                               perm_oproj ? r.d_attn_perm : nullptr));
        // ---- FFN: pre-norm, dense lead layer or routed MoE + shared expert
        // (bitwise path: expert gate/up run as pure dots on the device, the SwiGLU activation
        // and the router run on the host)
        if (!fuse_post)
            M5_STEP_TRY(rmsnorm_bitexact(r, r.d_x, (const float *) L.ffn_norm, r.d_h2, N, g.rms_eps, err,
                                         perm_gu ? r.d_h2_perm : nullptr));
        if (l < g.n_dense_lead) {
            const int64_t ff = r.model.ffn_gate[(size_t) l]->shape[1];
            M5_STEP_TRY(sycl_gu_dot(L.ffn_gate, L.ffn_up, N, ff, r.d_h2, r.d_ga, r.d_au, err,
                                    perm_gu ? r.d_h2_perm : nullptr));
            if (sep_silu) M5_STEP_TRY(sycl_silu_device(r.d_ga, r.d_au, r.d_au_q6, ff, err));
            else if (!g_device_silu) M5_STEP_TRY(silu_bitexact(r, ff, err));
             M5_STEP_TRY(sycl_gemv(L.ffn_down, L.dense_down_qt, ff, N,
                                   r.d_au, r.d_ffn, err, r.d_x,
                                   nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr,
                                   0.0f, nullptr, r.d_au_q6));
        } else {
            // MoE layer: the router gemv runs on the device (F32, bitwise), selection +
            // weights on the host (a 1-ULP sigmoid flip would change WHICH experts run); the
            // grouped gate/up dots and the grouped down projection run on the device with the
            // host-computed SwiGLU in between; then the shared expert and the oracle's combine.
            if (g_router_grid_fused) {
                M5_STEP_TRY(sycl_router_grid_fused(
                    L.ffn_gate_inp, r.d_h2, N, g.n_expert, (const float *) L.exp_probs_b,
                    g.top_k, g.exp_weights_norm != 0, g.exp_weights_scale, r.d_router,
                    r.d_downs, r.d_sel, r.d_wts, r.d_router_counter, err));
            } else if (g_device_router_select) {
                M5_STEP_TRY(sycl_gemv(L.ffn_gate_inp, 0, N, g.n_expert, r.d_h2, r.d_router, err));
                M5_STEP_TRY(sycl_router_select((const float *) L.exp_probs_b, g.n_expert,
                                               g.top_k, g.exp_weights_norm != 0,
                                               g.exp_weights_scale, r.d_router, r.d_downs,
                                               r.d_sel, r.d_wts, err));
            } else if (g_fused_router) {
                M5_STEP_TRY(sycl_router_fused(L.ffn_gate_inp, r.d_h2, N, g.n_expert,
                                              (const float *) L.exp_probs_b, g.top_k,
                                              g.exp_weights_norm != 0, g.exp_weights_scale,
                                              r.d_router, r.d_downs, r.d_sel, r.d_wts, err));
            } else {
                M5_STEP_TRY(sycl_gemv(L.ffn_gate_inp, 0, N, g.n_expert, r.d_h2, r.d_router, err));
                M5_STEP_TRY(router_bitexact(r, l, err));
            }
            if (g_fused_gu_shared) {
                M5_STEP_TRY(sycl_gu_dot_moe_fused(
                    L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_shexp, L.ffn_up_shexp,
                    r.d_sel, (int64_t) ge_bytes, N, ff_exp, r.d_h2, r.d_ga, r.d_au,
                    g.top_k, err, perm_gu ? r.d_h2_perm : nullptr,
                    (!sep_silu) ? r.d_au_q6 : nullptr));
                if (sep_silu) M5_STEP_TRY(sycl_silu_device(
                    r.d_ga, r.d_au, r.d_au_q6,
                    (g.top_k + 1) * ff_exp, err));
                else if (!g_device_silu) M5_STEP_TRY(silu_bitexact(r, (g.top_k + 1) * ff_exp, err));
            } else {
                M5_STEP_TRY(sycl_gu_dot_grouped(L.ffn_gate_exps, L.ffn_up_exps, r.d_sel,
                                                (int64_t) ge_bytes, N, ff_exp, r.d_h2,
                                                r.d_ga, r.d_au, g.top_k, err));
                if (sep_silu) M5_STEP_TRY(sycl_silu_device(r.d_ga, r.d_au, nullptr,
                                                           g.top_k * ff_exp, err));
                else if (!g_device_silu) M5_STEP_TRY(silu_bitexact(r, g.top_k * ff_exp, err));
            }
            const float * shared_act = g_fused_gu_shared
                ? r.d_au + (size_t) g.top_k * (size_t) ff_exp : r.d_au;
            if (g_fused_down_all && g_fused_gu_shared) {
                M5_STEP_TRY(sycl_down_moe_fused(
                    L.ffn_down_exps, (int64_t) L.down_exps_expert_bytes, L.down_exps_qt,
                    r.d_sel, r.d_au, ff_exp, g.top_k, L.ffn_down_shexp, L.down_shexp_qt,
                    shared_act, r.d_wts, N, r.d_x, err,
                    fuse_post ? (const float *) ((l + 1 < g.n_layers)
                        ? dm.layers[(size_t) l + 1].attn_norm : dm.output_norm) : nullptr,
                    r.d_h, (fuse_post && perm_qkvg) ? r.d_h_perm : nullptr,
                    g.rms_eps, r.d_router_counter,
                    r.d_au_q6));
            } else {
                M5_STEP_TRY(sycl_down_grouped(L.ffn_down_exps, r.d_sel,
                                              (int64_t) L.down_exps_expert_bytes, L.down_exps_qt,
                                              ff_exp, N, r.d_au, r.d_downs, g.top_k, err));
                if (!g_fused_gu_shared) {
                    M5_STEP_TRY(sycl_gu_dot(L.ffn_gate_shexp, L.ffn_up_shexp, N, ff_exp,
                                            r.d_h2, r.d_ga, r.d_au, err));
                    if (sep_silu) M5_STEP_TRY(sycl_silu_device(r.d_ga, r.d_au, nullptr, ff_exp, err));
                    else if (!g_device_silu) M5_STEP_TRY(silu_bitexact(r, ff_exp, err));
                }
                if (g_fused_combine) {
                    M5_STEP_TRY(sycl_gemv(L.ffn_down_shexp, L.down_shexp_qt, ff_exp, N,
                                          shared_act, r.d_shared_down, err, r.d_x,
                                          r.d_downs, r.d_wts, (int) g.top_k, N));
                } else {
                    M5_STEP_TRY(sycl_gemv(L.ffn_down_shexp, L.down_shexp_qt, ff_exp, N,
                                          shared_act, r.d_shared_down, err));
                    M5_STEP_TRY(sycl_combine(r.d_downs, r.d_wts, r.d_shared_down, (int) g.top_k, N,
                                             r.d_ffn, err, r.d_x));
                }
            }
        }
    }

    // ---- head: final norm, output projection (Q6_K), logits back to the host for the argmax
    if (!fuse_post)
        M5_STEP_TRY(rmsnorm_bitexact(r, r.d_x, (const float *) dm.output_norm, r.d_h, N, g.rms_eps, err,
                                     nullptr, r.d_h_q6));
    M5_STEP_TRY(sycl_gemv(dm.output, 2, N, g.n_vocab, r.d_h, r.d_logits, err,
                           nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr,
                           0.0f, nullptr, r.d_h_q6));
    M5_STEP_TRY(sycl_argmax(r.d_logits, g.n_vocab, r.d_argmax, err));
    const int64_t logits_t0 = prof_now();
    if (g_host_logits) {
        try {
            g_q->memcpy(r.h_logits, r.d_logits, (size_t) g.n_vocab * sizeof(float)).wait_and_throw();
        } catch (sycl::exception const & e) {
            err = std::string("logits copy: ") + e.what();
            return false;
        }
    } else {
        try {
            g_q->memcpy(r.h_argmax, r.d_argmax, sizeof(int32_t)).wait_and_throw();
        } catch (sycl::exception const & e) {
            err = std::string("argmax copy: ") + e.what();
            return false;
        }
    }
    prof_acc("logits_d2h", logits_t0);
    ++r.n_past;
    if (g_prof) {
        g_prof_step_ms += (double) (prof_now() - step_t0) / 1e6;
        ++g_prof_steps;
    }
    return true;
}
#undef M5_STEP_TRY

}  // namespace m5

namespace m5 {   // (reopened) teardown + the declared greedy helper

// Release every usm allocation (weights tracked in dev_ptr, then the activation/KV buffers),
// the host logits copy and the queue. The Model's mmap frees itself with the GpuRunner.
void m5_sycl_free(GpuRunner & r) {
    if (g_prof) {   // per-launcher wall-time breakdown (kernel + submission on the in-order queue)
        fprintf(stderr, "== M5_PROF per-launcher totals (this process) ==\n");
        double tot = 0;
        for (int i = 0; g_prof_names[i]; ++i) {
            if (g_prof_calls[i] || g_prof_ms[i] > 0) {
                fprintf(stderr, "  %-16s %10.1f ms  (%lld calls, %8.3f ms/call)",
                        g_prof_names[i], g_prof_ms[i], (long long) g_prof_calls[i],
                        g_prof_calls[i] ? g_prof_ms[i] / (double) g_prof_calls[i] : 0.0);
                if (g_gpu_prof)
                    fprintf(stderr, "  [GPU %8.1f ms, %7.4f ms/call]", g_gpu_prof_ms[i],
                            g_prof_calls[i] ? g_gpu_prof_ms[i] / (double) g_prof_calls[i] : 0.0);
                fprintf(stderr, "\n");
                tot += g_prof_ms[i];
            }
        }
        fprintf(stderr, "  %-16s %10.1f ms  (%lld steps, %8.3f ms/step)\n",
                "step_wall", g_prof_step_ms, (long long) g_prof_steps,
                g_prof_steps ? g_prof_step_ms / (double) g_prof_steps : 0.0);
        fprintf(stderr, "  %-16s %10.1f ms  (unattributed step wall %10.1f ms)\n",
                "PROFILED", tot, g_prof_step_ms - tot);
    }
    if (g_q) {
        for (const void * p : r.dev_ptr)
            if (p) sycl::free(const_cast<void *>(p), *g_q);
        r.dev_ptr.clear();
        auto fb = [&](void * p) { if (p) sycl::free(p, *g_q); };
        fb(r.d_kv_k); fb(r.d_kv_v); fb(r.d_x); fb(r.d_h); fb(r.d_h2); fb(r.d_q); fb(r.d_g);
        fb(r.d_attn); fb(r.d_o); fb(r.d_kcur); fb(r.d_vcur); fb(r.d_ga); fb(r.d_au);
        fb(r.d_h_q6); fb(r.d_au_q6);
        fb(r.d_shared_down); fb(r.d_ffn); fb(r.d_router);
        fb(r.d_sel); fb(r.d_wts); fb(r.d_rms_mean); fb(r.d_rms_part);
        fb(r.d_rope_cos); fb(r.d_rope_sin);
        fb(r.d_scores); fb(r.d_logits); fb(r.d_argmax); fb(r.d_downs); fb(r.d_router_counter);
        delete g_q;
        g_q = nullptr;
    }
    auto hb = [&](void * p) { if (p) std::free(p); };
    hb(r.h_logits); hb(r.h_rms_mean); hb(r.h_router); hb(r.h_probs); hb(r.h_sel); hb(r.h_wts);
    hb(r.h_ga); hb(r.h_au); hb(r.h_scores); hb(r.h_attn); hb(r.h_gate);
    r.h_logits = r.h_rms_mean = r.h_router = r.h_probs = nullptr;
    r.h_sel = nullptr;
    hb(r.h_argmax);
    r.h_wts = r.h_ga = r.h_au = r.h_scores = r.h_attn = r.h_gate = nullptr;
    r.h_logits = nullptr; r.h_argmax = nullptr;
    r = GpuRunner();
}

// Greedy loop over a token-id prompt: prefill then n_gen generated ids appended to out.
bool m5_sycl_generate(GpuRunner & r, const std::vector<int32_t> & prompt, int n_gen,
                      std::vector<int32_t> & out, std::string & err) {
    for (int32_t t : prompt)
        if (!m5_sycl_step(r, t, err)) return false;
    for (int gen = 0; gen < n_gen; ++gen) {
        const int32_t best = r.h_argmax[0];
        out.push_back(best);
        if (gen + 1 < n_gen) {
            if (r.n_past >= r.n_ctx) break;
            if (!m5_sycl_step(r, best, err)) return false;
        }
    }
    return true;
}

}  // namespace m5
