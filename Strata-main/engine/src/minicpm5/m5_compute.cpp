// m5_compute.cpp - MiniCPM5 CPU core: quantized decode GEMV, the numeric ops (rms norm,
// rope, attention, router, SwiGLU experts) and the layer pipeline. See m5_cpu.hpp.
//
// Numerics follow the ggml CPU reference paths so the token stream can be compared with
// llama.cpp's CPU backend: fp32 compute everywhere except the KV cache (stored fp16, the
// golden default), rms norm accumulates its sum of squares in double (float products),
// rope angles come from repeated float multiplication by powf(base, -2/n_dims) with
// cosf/sinf, and the router follows the DeepSeek-V3 pattern (unbiased sigmoid probs for
// the weights, +bias for the top-k selection only, weights normalized with a 2^-14 clamp
// and scaled by the file's expert_weights_scale).
#include "m5_cpu.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <limits>

namespace m5 {

// ---------------------------------------------------------------- fp16 codec

static float f16ToF32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {
            // subnormal: value = m * 2^-24; normalize into the fp32 exponent field
            const int k = 31 - __builtin_clz(m);   // floor(log2(m)), 0..9
            const uint32_t frac = (m << (10 - k)) & 0x3FFu;
            bits = sign | ((uint32_t)(k + 103) << 23) | (frac << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// fp32 -> fp16, round to nearest even (ggml's float16_rtne)
static uint16_t f32ToF16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof bits);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t e = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = bits & 0x7FFFFFu;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);       // inf/nan
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;                  // underflow to zero
        m |= 0x800000u;                                      // subnormal: implicit 1
        const int shift = 14 - e;
        uint16_t h = (uint16_t)(sign | (m >> shift));
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) h++;    // round to nearest even
        return h;
    }
    uint16_t h = (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;  // round to nearest even
    return h;
}

// ------------------------------------------------------------- quant GEMV
//
// Every 2-D weight of this model is stored dim0-contiguous: for a tensor of shape (a, b)
// the element (i, j) lives at i + j*a, so output j is the dot of the a contiguous weights
// in column j with the activation. Quantized columns are dequantized on the fly, block by
// block (Q4_K/Q6_K: 256 weights per block), and accumulated in fp32 in block order.

// Q4_K: d(fp16) dmin(fp16) scales[12] qs[128]; 8 sub-blocks of 32 with 6-bit scale/min
static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Q4_K: d(fp16) dmin(fp16) scales[12] qs[128]; 8 sub-blocks of 32 with 6-bit scale/min.
// dequant_block_* mirror ggml's dequantize_row_q4_K / _q6_K references exactly; the GEMV
// dequantizes a block into scratch and dots it, so there is one transcription to verify.
void dequant_block_q4k(const uint8_t * blk, float * y) {
    uint16_t d16, dm16;
    std::memcpy(&d16, blk, 2);
    std::memcpy(&dm16, blk + 2, 2);
    const float d = f16ToF32(d16);
    const float minv = f16ToF32(dm16);
    const uint8_t * scales = blk + 4;
    const uint8_t * q = blk + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, mn;
        get_scale_min_k4(is + 0, scales, &sc, &mn);
        const float d1 = d * sc, m1 = minv * mn;
        get_scale_min_k4(is + 1, scales, &sc, &mn);
        const float d2 = d * sc, m2 = minv * mn;
        for (int l = 0; l < 32; ++l) y[l]      = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
        y += 64;   // chunk j covers weights [64j, 64j+64) - the reference's *y++ advance
    }
}

// Q6_K: ql[128] qh[64] scales[16] (int8) d(fp16); 16 sub-blocks of 16
void dequant_block_q6k(const uint8_t * blk, float * y) {
    uint16_t d16;
    std::memcpy(&d16, blk + 208, 2);
    const float d = f16ToF32(d16);
    const uint8_t * ql = blk;
    const uint8_t * qh = blk + 128;
    const int8_t * sc = (const int8_t *)(blk + 192);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l]      = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64;
        qh += 32;
        sc += 8;
        y += 128;
    }
}

// dot one Q4_K column (a weights, a/256 blocks) with x[0..a)
static float gemv_col_q4k(const uint8_t * col, int64_t a, const float * x) {
    float acc = 0.0f;
    float y[256];
    const int64_t nblk = a / 256;
    for (int64_t bl = 0; bl < nblk; ++bl) {
        dequant_block_q4k(col + (size_t) bl * 144, y);
        const float * xs = x + bl * 256;
        for (int i = 0; i < 256; ++i) acc += y[i] * xs[i];
    }
    return acc;
}

static float gemv_col_q6k(const uint8_t * col, int64_t a, const float * x) {
    float acc = 0.0f;
    float y[256];
    const int64_t nblk = a / 256;
    for (int64_t bl = 0; bl < nblk; ++bl) {
        dequant_block_q6k(col + (size_t) bl * 210, y);
        const float * xs = x + bl * 256;
        for (int i = 0; i < 256; ++i) acc += y[i] * xs[i];
    }
    return acc;
}

// y[j] = column_j . x for a (a, b) tensor of the given type
static void gemv(const Tensor & t, int64_t expert, const float * x, float * y) {
    const int64_t a = t.shape[0];
    const int64_t b = t.ndim >= 2 ? t.shape[1] : 1;
    const size_t bsz = t.type == QT::Q4_K ? 144u : (t.type == QT::Q6_K ? 210u : 4u);
    const int64_t per = t.type == QT::F32 ? 1 : 256;
    // a 3-D expert tensor (a, b, n_expert) stores each expert's (a, b) matrix contiguously
    const size_t per_expert_blocks = (size_t)(a / per) * (size_t)(t.ndim >= 3 ? t.shape[1] : 1);
    const uint8_t * base = (const uint8_t *) t.data + (size_t) expert * per_expert_blocks * bsz;
    if (t.type == QT::F32) {
        for (int64_t j = 0; j < b; ++j) {
            const float * col = (const float *) base + (size_t) j * a;
            float acc = 0.0f;
            for (int64_t i = 0; i < a; ++i) acc += col[i] * x[i];
            y[j] = acc;
        }
        return;
    }
    for (int64_t j = 0; j < b; ++j) {
        const uint8_t * col = base + (size_t) j * (size_t)(a / per) * bsz;
        y[j] = t.type == QT::Q4_K ? gemv_col_q4k(col, a, x) : gemv_col_q6k(col, a, x);
    }
}

// ---------------------------------------------------------------- numeric ops

// rms norm exactly as ggml's CPU f32 path: sum of squares accumulated in double from
// float products, mean cast to float, scale = 1/sqrtf(mean + eps), y = (x*scale)*w.
static void rmsnorm(const float * x, const float * w, float * y, int64_t n, float eps) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        sum += (double)(v * v);
    }
    const float mean = (float)(sum / (double) n);
    const float scale = 1.0f / std::sqrtf(mean + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

static float sigmoid_f(float x) { return 1.0f / (1.0f + std::expf(-x)); }
static float silu_f(float x) { return x / (1.0f + std::expf(-x)); }

// RoPE for one head slice, GGML_ROPE_TYPE_NORMAL (interleaved pairs). The angle of pair
// j is (float)pos multiplied j times by powf(base, -2/n_dims) in float, and the rotation
// uses cosf/sinf of that angle - the same sequence ggml's rope cache init performs.
static void rope_head(float * qk, int64_t n_dims, int64_t pos, float base) {
    const float theta_scale = std::powf(base, -2.0f / (float) n_dims);
    float theta = (float) pos;
    for (int64_t j = 0; j * 2 < n_dims; ++j) {
        const float c = std::cosf(theta);
        const float s = std::sinf(theta);
        const float x0 = qk[j * 2];
        const float x1 = qk[j * 2 + 1];
        qk[j * 2]     = x0 * c - x1 * s;
        qk[j * 2 + 1] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

// softmax with the attention scale folded in (the soft_max op's scale parameter):
// v = r*scale, m = max(v), e = expf(v-m), S = sum(e) in double, p = e/S.
static void softmax_scaled(const float * r, float * p, int64_t n, float scale) {
    float m = -std::numeric_limits<float>::infinity();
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

// embedding row gather: token_embd is (n_embd, n_vocab) dim0-contiguous, so token t's row
// is the n_embd contiguous weights at t*n_embd (8 Q4_K blocks for this model)
static void embed_row(const Tensor & t, int64_t token, float * x) {
    const int64_t n = t.shape[0];
    if (t.type == QT::F32) {
        const float * src = (const float *) t.data + (size_t) token * n;
        for (int64_t i = 0; i < n; ++i) x[i] = src[i];
        return;
    }
    // the row of token t is the n contiguous weights at t*n; dequantize it block by block
    const uint8_t * row = (const uint8_t *) t.data
        + (size_t) token * (size_t)(n / 256) * (t.type == QT::Q4_K ? 144u : 210u);
    const int64_t nblk = n / 256;
    for (int64_t bl = 0; bl < nblk; ++bl) {
        const uint8_t * blk = row + (size_t) bl * (t.type == QT::Q4_K ? 144u : 210u);
        if (t.type == QT::Q4_K) dequant_block_q4k(blk, x + bl * 256);
        else dequant_block_q6k(blk, x + bl * 256);
    }
}

// ---------------------------------------------------------------- workspace
//
// All per-step scratch in one struct; m5_step is single-threaded (the oracle runs one
// token at a time and determinism matters more than speed here).

struct Work {
    std::vector<float> x, h, h2, q, g, attn_out, o, kcur, vcur;
    std::vector<float> ga, au;      // SwiGLU scratch (max expert/dense width)
    std::vector<float> eout, facc, sout;
    std::vector<float> scores, probs;
    std::vector<int64_t> sel;
    std::vector<float> wts;
    MoEScratch moe;
    void alloc(const Geometry & geo, int64_t n_ctx) {
        const int64_t N = geo.n_embd, HD = geo.head_dim;
        const int64_t maxff = std::max<int64_t>(geo.n_ff_exp, 8192);  // dense lead layer is wider
        x.resize(N); h.resize(N); h2.resize(N); o.resize(N);
        q.resize(geo.n_head * HD); g.resize(geo.n_head * HD); attn_out.resize(geo.n_head * HD);
        kcur.resize(geo.n_head_kv * HD); vcur.resize(geo.n_head_kv * HD);
        ga.resize(maxff); au.resize(maxff);
        eout.resize(N); facc.resize(N); sout.resize(N);
        const int64_t sp = std::max<int64_t>(n_ctx, geo.n_expert);  // router needs n_expert slots
        scores.resize(sp); probs.resize(sp);
        sel.resize(geo.top_k); wts.resize(geo.top_k);
        moe.alloc(geo);
    }
};

// causal attention for one decode position: q is [n_head*head_dim] (roped), the current
// token's k/v are appended to the cache (fp16 round trip) before scoring. Writes
// [n_head*head_dim] fused attention output (pre-gate, pre-o_proj).
static void attention_decode(const Model & m, const Geometry & geo, KVCache & kv, int64_t layer,
                             const float * q, const float * kcur, const float * vcur,
                             Work & w, const float * scale) {
    const int64_t HD = geo.head_dim, NH = geo.n_head, NKV = geo.n_head_kv;
    const int64_t kvd = NKV * HD;
    const int64_t pos = kv.n_past;  // the position the current token is being written to
    // append K/V (fp16 storage like the golden reference)
    uint16_t * kd = &kv.k[(size_t)(layer * kv.n_ctx + pos) * kvd];
    uint16_t * vd = &kv.v[(size_t)(layer * kv.n_ctx + pos) * kvd];
    for (int64_t i = 0; i < kvd; ++i) {
        kd[i] = f32ToF16(kcur[i]);
        vd[i] = f32ToF16(vcur[i]);
    }
    const int64_t qkv_per = NH / NKV;  // query heads sharing one KV head
    for (int64_t h = 0; h < NH; ++h) {
        const int64_t kh = h / qkv_per;
        const float * qh = q + h * HD;
        // scores over the cache rows 0..pos
        for (int64_t t = 0; t <= pos; ++t) {
            const uint16_t * kt = &kv.k[(size_t)(layer * kv.n_ctx + t) * kvd + kh * HD];
            float dot = 0.0f;
            for (int64_t i = 0; i < HD; ++i) dot += qh[i] * f16ToF32(kt[i]);
            w.scores[(size_t) t] = dot;
        }
        softmax_scaled(w.scores.data(), w.probs.data(), pos + 1, *scale);
        float * oh = &w.attn_out[h * HD];  // attention output lands here, pre-gate
        for (int64_t i = 0; i < HD; ++i) oh[i] = 0.0f;
        for (int64_t t = 0; t <= pos; ++t) {
            const float p = w.probs[(size_t) t];
            const uint16_t * vt = &kv.v[(size_t)(layer * kv.n_ctx + t) * kvd + kh * HD];
            for (int64_t i = 0; i < HD; ++i) oh[i] += p * f16ToF32(vt[i]);
        }
    }
}

// one SwiGLU expert: ga = silu(gate(h)); au = up(h); au *= ga; out = down(au). The
// packed-expert, shared-expert and dense-lead paths all share this shape; `expert`
// selects the 3-D slice (0 for 2-D tensors) and each tensor carries its own quant type.
static void expert_ffn(const Tensor * gate_t, const Tensor * up_t, const Tensor * down_t,
                       int64_t expert, const float * h, float * ga, float * au, float * out) {
    gemv(*gate_t, expert, h, ga);
    gemv(*up_t, expert, h, au);
    const int64_t ff = gate_t->shape[1];
    for (int64_t i = 0; i < ff; ++i) au[i] = silu_f(ga[i]) * au[i];
    gemv(*down_t, expert, au, out);
}

// ---------------------------------------------------------------- the layer pipeline

// One MoE layer's FFN entirely on CPU — the single source of truth for the routing math
// (unbiased sigmoid probs, +bias for selection only, 2^-14-clamped normalization, file's
// expert_weights_scale, routed experts in selection order, then the unweighted shared
// expert). Used by the oracle's layer pipeline and by the GPU runners' host layers.
void m5_host_moe_ffn(const Model & m, int64_t layer, const float * h2, float * ffn_out,
                     MoEScratch & s, bool & ok, std::string & err) {
    ok = false;
    const Geometry & geo = m.geo;
    const int64_t N = geo.n_embd;
    const Tensor * router = m.ffn_gate_inp[(size_t) layer];
    const Tensor * bias = m.exp_probs_b[(size_t) layer];
    if (!router || !bias) { err = "layer " + std::to_string(layer) + " has no router"; return; }
    gemv(*router, 0, h2, s.scores.data());
    for (int64_t e = 0; e < geo.n_expert; ++e) {
        s.probs[(size_t) e] = sigmoid_f(s.scores[(size_t) e]);
        s.scores[(size_t) e] = s.probs[(size_t) e] + ((const float *) bias->data)[e];
    }
    for (int64_t i = 0; i < geo.top_k; ++i) {
        int64_t best = -1;
        float bv = -std::numeric_limits<float>::infinity();
        for (int64_t e = 0; e < geo.n_expert; ++e)
            if (s.scores[(size_t) e] > bv) { bv = s.scores[(size_t) e]; best = e; }
        if (best < 0) { err = "router produced no finite score (NaN?)"; return; }
        s.sel[(size_t) i] = best;
        s.scores[(size_t) best] = -std::numeric_limits<float>::infinity();
    }
    double ssum = 0.0;
    for (int64_t i = 0; i < geo.top_k; ++i) {
        s.wts[(size_t) i] = s.probs[(size_t) s.sel[(size_t) i]];
        ssum += (double) s.wts[(size_t) i];
    }
    float sm = (float) ssum;
    if (geo.exp_weights_norm) {
        if (sm < 6.103515625e-5f) sm = 6.103515625e-5f;   // the reference's 2^-14 clamp
        for (int64_t i = 0; i < geo.top_k; ++i) s.wts[(size_t) i] /= sm;
    }
    if (geo.exp_weights_scale != 0.0f && geo.exp_weights_scale != 1.0f)
        for (int64_t i = 0; i < geo.top_k; ++i) s.wts[(size_t) i] *= geo.exp_weights_scale;
    for (int64_t j = 0; j < N; ++j) ffn_out[(size_t) j] = 0.0f;
    for (int64_t i = 0; i < geo.top_k; ++i) {
        const int64_t e = s.sel[(size_t) i];
        expert_ffn(m.ffn_gate_exps[(size_t) layer], m.ffn_up_exps[(size_t) layer],
                   m.ffn_down_exps[(size_t) layer], e, h2, s.ga.data(), s.au.data(), s.sout.data());
        const float wi = s.wts[(size_t) i];
        for (int64_t j = 0; j < N; ++j) ffn_out[(size_t) j] += wi * s.sout[(size_t) j];
    }
    if (geo.n_expert_shared > 0) {
        expert_ffn(m.ffn_gate_shexp[(size_t) layer], m.ffn_up_shexp[(size_t) layer],
                   m.ffn_down_shexp[(size_t) layer], 0, h2, s.ga.data(), s.au.data(), s.sout.data());
        for (int64_t j = 0; j < N; ++j) ffn_out[(size_t) j] += s.sout[(size_t) j];
    }
    ok = true;
}

bool m5_step(const Model & m, KVCache & kv, int32_t token, float * logits, std::string & err) {
    const Geometry & geo = m.geo;
    if (kv.n_past >= kv.n_ctx) { err = "context full at " + std::to_string(kv.n_past); return false; }
    if (token < 0 || token >= geo.n_vocab) { err = "token id out of range"; return false; }
    Work w;
    w.alloc(geo, kv.n_ctx);
    const int64_t N = geo.n_embd, HD = geo.head_dim, NH = geo.n_head, NKV = geo.n_head_kv;
    const int64_t qd = NH * HD, kvd = NKV * HD;

    embed_row(*m.token_embd, token, w.x.data());
    const float kq_scale = 1.0f / std::sqrtf((float) HD);

    const bool dbg2 = getenv("M5_DBG2") != nullptr;
    auto dump = [&](const char * what, const float * p, int64_t n) {
        if (!dbg2) return;
        double cs = 0.0;
        for (int64_t i = 0; i < n; ++i) cs += std::fabs((double) p[i]);
        fprintf(stderr, "CPU L0 %s [0..3]=%f %f %f %f csum=%.6e\n", what, p[0], p[1], p[2], p[3], cs);
    };
    for (int64_t l = 0; l < geo.n_layers; ++l) {
        // ---- attention block: pre-norm, projections, rope, causal attention, gate, o_proj
        rmsnorm(w.x.data(), (const float *) m.attn_norm[(size_t) l]->data, w.h.data(), N, geo.rms_eps);
        if (l == 0) dump("h(after attn_norm)", w.h.data(), N);
        gemv(*m.attn_q[(size_t) l], 0, w.h.data(), w.q.data());
        gemv(*m.attn_k[(size_t) l], 0, w.h.data(), w.kcur.data());
        gemv(*m.attn_v[(size_t) l], 0, w.h.data(), w.vcur.data());
        gemv(*m.attn_gate[(size_t) l], 0, w.h.data(), w.g.data());
        if (l == 0) { dump("q", w.q.data(), qd); dump("kcur", w.kcur.data(), kvd); dump("vcur", w.vcur.data(), kvd); dump("g(gate)", w.g.data(), qd); }
        for (int64_t hh = 0; hh < NH; ++hh) rope_head(&w.q[(size_t) hh * HD], HD, kv.n_past, geo.rope_base);
        for (int64_t kh = 0; kh < NKV; ++kh) rope_head(&w.kcur[(size_t) kh * HD], HD, kv.n_past, geo.rope_base);
        if (l == 0) dump("q(after rope)", w.q.data(), qd);
        attention_decode(m, geo, kv, l, w.q.data(), w.kcur.data(), w.vcur.data(), w, &kq_scale);
        // attention gating: attn_out * sigmoid(gate) before o_proj (minicpm5-moe.cpp)
        for (int64_t i = 0; i < qd; ++i) w.attn_out[(size_t) i] *= sigmoid_f(w.g[(size_t) i]);
        if (l == 0) dump("attn(gated)", w.attn_out.data(), qd);
        gemv(*m.attn_output[(size_t) l], 0, w.attn_out.data(), w.o.data());
        if (l == 0) dump("o", w.o.data(), N);
        for (int64_t j = 0; j < N; ++j) w.x[(size_t) j] += w.o[(size_t) j];
        if (l == 0) dump("x(after attn residual)", w.x.data(), N);

        // ---- FFN block: pre-norm, dense lead layer or routed MoE + shared expert
        rmsnorm(w.x.data(), (const float *) m.ffn_norm[(size_t) l]->data, w.h2.data(), N, geo.rms_eps);
        if (l == 0) dump("h2(after ffn_norm)", w.h2.data(), N);
        if (l < geo.n_dense_lead) {
            expert_ffn(m.ffn_gate[(size_t) l], m.ffn_up[(size_t) l], m.ffn_down[(size_t) l],
                       0, w.h2.data(), w.ga.data(), w.au.data(), w.eout.data());
            if (l == 0) { dump("act(dense gu)", w.au.data(), m.ffn_gate[(size_t) l]->shape[1]); dump("ffn(dense down)", w.eout.data(), N); }
        } else {
            bool ok = false;
            std::string merr;
            m5_host_moe_ffn(m, l, w.h2.data(), w.eout.data(), w.moe, ok, merr);
            if (!ok) { err = "layer " + std::to_string(l) + ": " + merr; return false; }
        }
        for (int64_t j = 0; j < N; ++j) w.x[(size_t) j] += w.eout[(size_t) j];
        if (dbg2) {
            double cs = 0.0;
            for (int64_t i = 0; i < N; ++i) cs += std::fabs((double) w.x[(size_t) i]);
            fprintf(stderr, "CPU XSUM layer %lld csum=%.6e\n", (long long) l, cs);
        }
    }

    rmsnorm(w.x.data(), (const float *) m.output_norm->data, w.h.data(), N, geo.rms_eps);
    gemv(*m.output, 0, w.h.data(), logits);
    ++kv.n_past;
    return true;
}

bool kv_init(KVCache & kv, int64_t n_layers, int64_t kv_dim, int64_t n_ctx, std::string & err) {
    (void) err;
    kv.n_layers = n_layers;
    kv.kv_dim = kv_dim;
    kv.n_ctx = n_ctx;
    kv.n_past = 0;
    kv.k.assign((size_t) n_layers * (size_t) n_ctx * (size_t) kv_dim, 0);
    kv.v.assign((size_t) n_layers * (size_t) n_ctx * (size_t) kv_dim, 0);
    return true;
}

void kv_reset(KVCache & kv) { kv.n_past = 0; }

bool m5_generate(const Model & m, const std::vector<int32_t> & prompt, int n_gen,
                 int64_t n_ctx, std::vector<int32_t> & out, std::string & err) {
    KVCache kv;
    if (!kv_init(kv, m.geo.n_layers, m.geo.n_head_kv * m.geo.head_dim, n_ctx, err)) return false;
    std::vector<float> logits((size_t) m.geo.n_vocab);
    for (size_t i = 0; i < prompt.size(); ++i)
        if (!m5_step(m, kv, prompt[(size_t) i], logits.data(), err)) return false;
    for (int g = 0; g < n_gen; ++g) {
        if (getenv("M5_DBG3")) {
            int idx[5] = {0, 0, 0, 0, 0};
            float val[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int64_t i = 0; i < m.geo.n_vocab; ++i) {
                const float v = logits[(size_t) i];
                if (v <= val[4]) continue;
                int sl = 4;
                while (sl > 0 && val[sl - 1] < v) { val[sl] = val[sl - 1]; idx[sl] = idx[sl - 1]; --sl; }
                val[sl] = v; idx[sl] = (int) i;
            }
            fprintf(stderr, "CPU top5:");
            for (int sl = 0; sl < 5; ++sl) fprintf(stderr, " %d:%.6f", idx[sl], (double) val[sl]);
            fprintf(stderr, "\n");
        }
        int32_t best = 0;
        float bv = logits[0];
        for (int64_t i = 1; i < m.geo.n_vocab; ++i)
            if (logits[i] > bv) { bv = logits[i]; best = (int32_t) i; }
        out.push_back(best);
        if (g + 1 < n_gen) {
            if (kv.n_past >= kv.n_ctx) break;   // context full: stop generating
            if (!m5_step(m, kv, best, logits.data(), err)) return false;
        }
    }
    return true;
}

}  // namespace m5
