// m5_cuda.cu - Tesla P4 (sm_61) runner for MiniCPM5-15B-A2.5B.
//
// Design: every tensor that fits in VRAM is uploaded once at load and computed by the
// kernels below; the trailing MoE layers' routed experts spill to the CPU, where the
// portable oracle code (m5_host_moe_ffn) runs on mmap'd GGUF bytes. The math mirrors the
// CPU oracle op for op (same formulas, same orders where it is free); accumulation
// partitioning differs (block reductions), so agreement with the oracle is statistical
// (rank checks), not bitwise - the dequantizers themselves are bitwise-identical by
// construction (same block layouts and nibble arithmetic as m5_compute.cpp).
#include "m5_cuda.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <cmath>

#define M5_CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "cuda error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    return false; } } while (0)

namespace m5 {

// ------------------------------------------------------------- device helpers

__device__ __forceinline__ float m5_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = sign;
        else {
            const int k = 31 - __builtin_clz(m);
            const uint32_t frac = (m << (10 - k)) & 0x3FFu;
            bits = sign | ((uint32_t)(k + 103) << 23) | (frac << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

__device__ __forceinline__ uint16_t m5_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int e = (int)((bits >> 23) & 0xFFu) - 127 + 15;   // mask: bits>>23 carries the sign
    uint32_t m = bits & 0x7FFFFFu;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint16_t h = (uint16_t)(sign | (m >> shift));
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) h++;
        return h;
    }
    uint16_t h = (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return h;
}

__device__ __forceinline__ void m5_get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Q4_K block (144 B: d, dmin, scales[12], qs[128]): weight w (0..255).
// Chunk j = w/64 covers weights [64j, 64j+64): low nibbles of qs[32j..] first, then high.
__device__ __forceinline__ float m5_q4k_weight(const uint8_t * blk, int w) {
    uint16_t d16, dm16;
    memcpy(&d16, blk, 2);
    memcpy(&dm16, blk + 2, 2);
    const float d = m5_f16_to_f32(d16);
    const float minv = m5_f16_to_f32(dm16);
    const uint8_t * scales = blk + 4;
    const uint8_t * qs = blk + 16;
    const int j = w >> 6;
    const int off = w & 63;
    uint8_t sc, mn;
    if (off < 32) {
        m5_get_scale_min_k4(2 * j, scales, &sc, &mn);
        const float d1 = d * sc, m1 = minv * mn;
        return d1 * (float)(qs[32 * j + off] & 0xF) - m1;
    }
    m5_get_scale_min_k4(2 * j + 1, scales, &sc, &mn);
    const float d2 = d * sc, m2 = minv * mn;
    return d2 * (float)(qs[32 * j + (off - 32)] >> 4) - m2;
}

// Q6_K block (210 B: ql[128], qh[64], scales[16] int8, d fp16): weight w (0..255).
__device__ __forceinline__ float m5_q6k_weight(const uint8_t * blk, int w) {
    uint16_t d16;
    memcpy(&d16, blk + 208, 2);
    const float d = m5_f16_to_f32(d16);
    const uint8_t * ql = blk + (w >> 7) * 64;
    const uint8_t * qh = blk + 128 + (w >> 7) * 32;
    const int8_t * sc = (const int8_t *)(blk + 192) + (w >> 7) * 8;
    const int o = w & 127;
    const int which = o >> 5;      // 0: low ql[l], 1: low ql[l+32], 2: high ql[l], 3: high ql[l+32]
    const int l = o & 31;
    const int is = l >> 4;
    int sidx;
    uint32_t low, high;
    if (which == 0)      { sidx = is + 0; low = ql[l] & 0xFu;        high = (qh[l] >> 0) & 3u; }
    else if (which == 1) { sidx = is + 2; low = ql[l + 32] & 0xFu;  high = (qh[l] >> 2) & 3u; }
    else if (which == 2) { sidx = is + 4; low = (ql[l] >> 4) & 0xFu; high = (qh[l] >> 4) & 3u; }
    else                 { sidx = is + 6; low = (ql[l + 32] >> 4) & 0xFu; high = (qh[l] >> 6) & 3u; }
    const int q = (int)(int8_t)((low | (high << 4)) - 32);
    return d * (float)sc[sidx] * (float)q;
}

// ------------------------------------------------------------- kernels

// RMS norm, one block; n must be a multiple of 256... actually any n, strided.
// Matches the oracle: double-accumulated sum of float products, float mean, 1/sqrtf(mean+eps),
// y = (x*scale)*w.
__global__ void k_rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    extern __shared__ double sdata[];
    const int t = threadIdx.x;
    double sum = 0.0;
    for (int i = t; i < n; i += blockDim.x) {
        const float v = x[i];
        sum += (double)(v * v);
    }
    sdata[t] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) sdata[t] += sdata[t + s];
        __syncthreads();
    }
    __shared__ float sscale;
    if (t == 0) {
        const float mean = (float)(sdata[0] / (double)n);
        sscale = 1.0f / sqrtf(mean + eps);
    }
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x) y[i] = x[i] * sscale * w[i];
}

// ---------------------------------------------------------------- grouped expert math
//
// The routed-expert kernels run grouped: one launch covers all top_k selected experts of
// a layer (grid.z = selection slot), which both fills the machine (a single expert's 512
// rows are only 64 blocks - far too few warps to hide memory latency on a 20-SM part)
// and removes the per-layer host round trips: the slot's expert id is read from the
// device-resident selection and turned into a weight pointer inside the kernel. Spilled
// layers' experts live in mapped host memory (the kernel reads them over PCIe, the same
// pattern the RX580 port uses for its host mirror), resident layers' from the arena.
//
// The Q4_K inner walk hoists every per-block parameter decode (d, dmin and the eight
// 6-bit scale/min pairs) out of the per-chunk path: one decode serves the block's four
// 64-weight chunks instead of four decodes each.

// One matrix, Q4_K: acc0 += column . x with the column's block parameters decoded once
// per 256-weight block. Lane l owns weight l (low nibble) and l+32 (high nibble) of
// every 64-weight chunk, so all weight reads are coalesced 32-byte warp transactions.
__device__ __forceinline__ void m5_q4k_row_dot(const uint8_t * wcol, int nchunks, int lane,
                                               const float * x, float & acc) {
    const int nblocks = nchunks >> 2;
    for (int blk = 0; blk < nblocks; ++blk) {
        const uint8_t * B = wcol + (size_t) blk * 144;
        uint16_t d16, dm16;
        memcpy(&d16, B, 2);
        memcpy(&dm16, B + 2, 2);
        const float d = m5_f16_to_f32(d16), minv = m5_f16_to_f32(dm16);
        float sca[8], mna[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint8_t sc, mn;
            m5_get_scale_min_k4(s, B + 4, &sc, &mn);
            sca[s] = d * (float) sc;
            mna[s] = minv * (float) mn;
        }
        const uint8_t * qs = B + 16;
#pragma unroll
        for (int intra = 0; intra < 4; ++intra) {
            const uint8_t q = qs[32 * intra + lane];
            const float * xs = x + (size_t)((blk << 2) + intra) * 64;
            const float d1 = sca[2 * intra], m1 = mna[2 * intra];
            const float d2 = sca[2 * intra + 1], m2 = mna[2 * intra + 1];
            acc += (d1 * (float)(q & 0xF) - m1) * xs[lane];
            acc += (d2 * (float)(q >> 4) - m2) * xs[lane + 32];
        }
    }
}

// Two matrices (gate + up), Q4_K: both columns' block parameters decoded once per block.
__device__ __forceinline__ void m5_q4k_row_dot_gu(const uint8_t * gcol, const uint8_t * ucol,
                                                   int nchunks, int lane, const float * h,
                                                   float & accg, float & accu) {
    const int nblocks = nchunks >> 2;
    for (int blk = 0; blk < nblocks; ++blk) {
        const uint8_t * G = gcol + (size_t) blk * 144;
        const uint8_t * U = ucol + (size_t) blk * 144;
        uint16_t d16, dm16;
        memcpy(&d16, G, 2);
        memcpy(&dm16, G + 2, 2);
        const float dg = m5_f16_to_f32(d16), ming = m5_f16_to_f32(dm16);
        memcpy(&d16, U, 2);
        memcpy(&dm16, U + 2, 2);
        const float du = m5_f16_to_f32(d16), minu = m5_f16_to_f32(dm16);
        float sg[8], mg[8], su[8], mu[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint8_t sc, mn;
            m5_get_scale_min_k4(s, G + 4, &sc, &mn);
            sg[s] = dg * (float) sc; mg[s] = ming * (float) mn;
            m5_get_scale_min_k4(s, U + 4, &sc, &mn);
            su[s] = du * (float) sc; mu[s] = minu * (float) mn;
        }
        const uint8_t * qg = G + 16;
        const uint8_t * qu = U + 16;
#pragma unroll
        for (int intra = 0; intra < 4; ++intra) {
            const float * xs = h + (size_t)((blk << 2) + intra) * 64;
            const uint8_t vg = qg[32 * intra + lane];
            const uint8_t vu = qu[32 * intra + lane];
            const float d1g = sg[2 * intra], m1g = mg[2 * intra];
            const float d2g = sg[2 * intra + 1], m2g = mg[2 * intra + 1];
            const float d1u = su[2 * intra], m1u = mu[2 * intra];
            const float d2u = su[2 * intra + 1], m2u = mu[2 * intra + 1];
            accg += (d1g * (float)(vg & 0xF) - m1g) * xs[lane];
            accu += (d1u * (float)(vu & 0xF) - m1u) * xs[lane];
            accg += (d2g * (float)(vg >> 4) - m2g) * xs[lane + 32];
            accu += (d2u * (float)(vu >> 4) - m2u) * xs[lane + 32];
        }
    }
}

// One matrix, Q6_K: the block scale is decoded once per 256-weight block; the pattern
// (which 128-half, low or high nibbles) is warp-uniform per chunk.
__device__ __forceinline__ void m5_q6k_row_dot(const uint8_t * wcol, int nchunks, int lane,
                                               const float * x, float & acc) {
    const int nblocks = nchunks >> 2;
    for (int blk = 0; blk < nblocks; ++blk) {
        const uint8_t * B = wcol + (size_t) blk * 210;
        uint16_t d16;
        memcpy(&d16, B + 208, 2);
        const float d = m5_f16_to_f32(d16);
        const uint8_t * ql = B;
        const uint8_t * qh = B + 128;
        const int8_t * sc = (const int8_t *)(B + 192);
#pragma unroll
        for (int p64 = 0; p64 < 4; ++p64) {
            const int hb = p64 >> 1;
            const int qp = p64 & 1;
            const uint8_t * qlp = ql + 64 * hb;
            const uint8_t * qhp = qh + 32 * hb;
            const int8_t * scp = sc + 8 * hb + 4 * qp;
            // the two scale bytes this lane can use (is = lane/16 is 0 or 1); the
            // (lane < 16) ternary below picks between them - indexing them by
            // (lane>>4)+k instead would read the WRONG sub-block's scale for lanes 16-31
            const int s0a = (int) scp[0];
            const int s0b = (int) scp[1];
            const int s1a = (int) scp[2];
            const int s1b = (int) scp[3];
            const uint8_t bl = qlp[lane];
            const uint8_t bl2 = qlp[lane + 32];
            const uint8_t qhb = qhp[lane];
            const int low0 = qp ? (bl >> 4) : (bl & 0xF);
            const int low1 = qp ? (bl2 >> 4) : (bl2 & 0xF);
            const int hi0 = (qhb >> (4 * qp)) & 3;
            const int hi1 = (qhb >> (2 + 4 * qp)) & 3;
            const int q0 = (int)(int8_t)((low0 | (hi0 << 4)) - 32);
            const int q1 = (int)(int8_t)((low1 | (hi1 << 4)) - 32);
            const float * xs = x + (size_t)((blk << 2) + p64) * 64;
            acc += (d * (float)((lane < 16) ? s0a : s0b) * (float) q0) * xs[lane];
            acc += (d * (float)((lane < 16) ? s1a : s1b) * (float) q1) * xs[lane + 32];
        }
    }
}
// GEMV: y[j] = column_j . x for a (a, b) tensor, dim0-contiguous, warp-per-row with the
// hoisted block-parameter decode of the m5_*_row_dot cores. T: 0 = F32 (block-per-row;
// only the tiny router uses it), 1 = Q4_K, 2 = Q6_K.
template <int T>
__global__ void k_gemv(const uint8_t * w, int a, int b, const float * x, float * y) {
    if (T == 0) {
        const int j = blockIdx.x;
        const int t = threadIdx.x;
        float acc = 0.0f;
        const float * col = (const float *) w + (size_t) j * a;
        for (int i = t; i < a; i += 256) acc += col[i] * x[i];
        __shared__ float red[256];
        red[t] = acc;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (t < s) red[t] += red[t + s];
            __syncthreads();
        }
        if (t == 0) y[j] = red[0];
        return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = (blockIdx.x * (blockDim.x >> 5)) + warp;
    const bool active = (j < b);
    const int nchunks = a >> 6;
    // every warp of the block reads the same activation vector: stage it through shared
    // memory once instead of re-fetching it per warp (the weight streams would
    // otherwise evict it from L1 and hammer L2)
    extern __shared__ float shx[];
    for (int i = threadIdx.x; i < a; i += 256) shx[i] = x[i];
    __syncthreads();
    float acc = 0.0f;
    if (active) {
        const uint8_t * col = w + (size_t) j * (size_t)(a >> 8) * ((T == 1) ? 144u : 210u);
        if (T == 1) m5_q4k_row_dot(col, nchunks, lane, shx, acc);
        else m5_q6k_row_dot(col, nchunks, lane, shx, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0 && active) y[j] = acc;
}

// RoPE for one head slice, GGML_ROPE_TYPE_NORMAL (interleaved pairs), in place.
// grid = n_heads, block = n_dims/2; thread j reproduces the oracle's sequential angle:
// theta = pos multiplied by powf(base, -2/n_dims) exactly j times.
__global__ void k_rope(float * qk, int n_dims, int pos, float base) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    float * p = qk + (size_t)h * n_dims;
    const float ts = powf(base, -2.0f / (float)n_dims);
    float theta = (float)pos;
    for (int k = 0; k < j; ++k) theta *= ts;
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = p[2 * j];
    const float x1 = p[2 * j + 1];
    p[2 * j] = x0 * c - x1 * s;
    p[2 * j + 1] = x0 * s + x1 * c;
}

// Store the current token's K/V into the fp16 cache slots (the golden/oracle round trip).
__global__ void k_kv_write(const float * kc, const float * vc, uint16_t * kd, uint16_t * vd, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        kd[i] = m5_f32_to_f16(kc[i]);
        vd[i] = m5_f32_to_f16(vc[i]);
    }
}

// Causal GQA attention for one decode position, one block per query head, one thread per
// head dimension; the attention gate (attn_out * sigmoid(gate)) is fused into the output
// write, exactly where the reference applies it (before o_proj).
__global__ void k_attn(const float * q, const uint16_t * kv_k, const uint16_t * kv_v,
                       int pos, int n_head, int n_head_kv, int head_dim, float scale,
                       const float * g, float * attn_out, int ctx_cap) {
    extern __shared__ float sh[];
    float * scores = sh;              // [ctx_cap]
    float * red = sh + ctx_cap;       // [128] reduction scratch
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int kh = h / (n_head / n_head_kv);
    const float * qh = q + (size_t)h * head_dim;
    const int kvrow = n_head_kv * head_dim;

    // scores[t] = q_h . k_t (fp16 cache reads), t = 0..pos
    for (int t = 0; t <= pos; ++t) {
        const uint16_t * kt = kv_k + (size_t)t * kvrow + (size_t)kh * head_dim;
        red[d] = qh[d] * m5_f16_to_f32(kt[d]);
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) red[d] += red[d + s];
            __syncthreads();
        }
        if (d == 0) scores[t] = red[0];
        __syncthreads();
    }
    // softmax with the scale folded in (max, exp, double-free sum in float, normalize)
    float lmax = -INFINITY;
    for (int t = d; t <= pos; t += 128) {
        const float v = scores[t] * scale;
        if (v > lmax) lmax = v;
    }
    red[d] = lmax;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s) red[d] = fmaxf(red[d], red[d + s]);
        __syncthreads();
    }
    const float mx = red[0];
    float lsum = 0.0f;
    for (int t = d; t <= pos; t += 128) {
        const float e = expf(scores[t] * scale - mx);
        scores[t] = e;
        lsum += e;
    }
    red[d] = lsum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s) red[d] += red[d + s];
        __syncthreads();
    }
    const float sum = red[0];
    for (int t = d; t <= pos; t += 128) scores[t] /= sum;
    __syncthreads();
    // weighted V sum for this thread's dimension, then the gate
    float acc = 0.0f;
    for (int t = 0; t <= pos; ++t) {
        const uint16_t * vt = kv_v + (size_t)t * kvrow + (size_t)kh * head_dim;
        acc += scores[t] * m5_f16_to_f32(vt[d]);
    }
    attn_out[(size_t)h * head_dim + d] = acc * (1.0f / (1.0f + expf(-g[(size_t)h * head_dim + d])));
}

// Router selection, one block: unbiased sigmoid probs + bias for selection only, top-k by
// selection value, weights gathered from the unbiased probs, 2^-14-clamped normalization
// and the file's scale - the oracle's order, on thread 0 (top_k*n_expert is tiny).
__global__ void k_router_select(const float * logits, const float * bias, int n_expert, int top_k,
                                int do_norm, float wscale, int64_t * sel_out, float * wts_out) {
    extern __shared__ float sh[];
    const int e = threadIdx.x;
    if (e < n_expert) {
        const float pr = 1.0f / (1.0f + expf(-logits[e]));
        sh[e] = pr;
        sh[n_expert + e] = pr + bias[e];
    }
    __syncthreads();
    if (e != 0) return;
    float * wts = sh + 2 * n_expert;
    double ssum = 0.0;
    for (int i = 0; i < top_k; ++i) {
        int best = -1;
        float bv = -INFINITY;
        for (int ee = 0; ee < n_expert; ++ee)
            if (sh[n_expert + ee] > bv) { bv = sh[n_expert + ee]; best = ee; }
        if (best < 0) { sel_out[i] = -1; return; }
        sel_out[i] = best;
        sh[n_expert + best] = -INFINITY;
        const float w = sh[best];
        wts[i] = w;
        ssum += (double) w;
    }
    float sm = (float) ssum;
    if (do_norm) {
        if (sm < 6.103515625e-5f) sm = 6.103515625e-5f;
        for (int i = 0; i < top_k; ++i) wts[i] /= sm;
    }
    if (wscale != 0.0f && wscale != 1.0f)
        for (int i = 0; i < top_k; ++i) wts[i] *= wscale;
    for (int i = 0; i < top_k; ++i) wts_out[i] = wts[i];
}

// Fused expert gate/up + SwiGLU for ONE expert (shared experts and the dense lead
// layer): act[j] = silu(gate_col_j . h) * (up_col_j . h), warp-per-row, hoisted
// block-parameter decode.
__global__ void k_expert_gu_act(const uint8_t * gate_w, const uint8_t * up_w, int a, int b,
                                const float * h, float * act) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = (blockIdx.x * (blockDim.x >> 5)) + warp;
    const bool active = (j < b);
    const int nchunks = a >> 6;
    extern __shared__ float shx[];
    for (int i = threadIdx.x; i < a; i += 256) shx[i] = h[i];
    __syncthreads();
    float accg = 0.0f, accu = 0.0f;
    if (active) {
        const uint8_t * gcol = gate_w + (size_t) j * (size_t)(a >> 8) * 144u;
        const uint8_t * ucol = up_w + (size_t) j * (size_t)(a >> 8) * 144u;
        m5_q4k_row_dot_gu(gcol, ucol, nchunks, lane, shx, accg, accu);
    }
    for (int off = 16; off > 0; off >>= 1) {
        accg += __shfl_down_sync(0xffffffffu, accg, off);
        accu += __shfl_down_sync(0xffffffffu, accu, off);
    }
    if (lane == 0 && active) {
        const float gate = accg;
        const float up = accu;
        act[j] = (gate / (1.0f + expf(-gate))) * up;
    }
}

// GROUPED routed-expert kernels: grid.z = selection slot; the slot's expert id is read
// from the device-resident router selection and turned into a weight pointer inside the
// kernel, so a whole layer's routed FFN is two launches with no host round trips.
// Resident layers' bases are arena pointers; spilled layers' are mapped host memory.
__global__ void k_gu_act_grouped(const uint8_t * base_g, const uint8_t * base_u,
                                 const int64_t * sel, int staged, int64_t ge_bytes, int a, int b,
                                 const float * h, float * act) {
    const int slot = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = (blockIdx.x * (blockDim.x >> 5)) + warp;
    const bool active = (j < b);
    const int nchunks = a >> 6;
    extern __shared__ float shx[];
    for (int i = threadIdx.x; i < a; i += 256) shx[i] = h[i];
    __syncthreads();
    float accg = 0.0f, accu = 0.0f;
    if (active) {
        // staged=1: base points at the VRAM staging slots, indexed by selection slot
        const int64_t e = staged ? (int64_t) slot : __ldg(sel + slot);
        const size_t coloff = (size_t) e * ge_bytes + (size_t) j * (size_t)(a >> 8) * 144u;
        m5_q4k_row_dot_gu(base_g + coloff, base_u + coloff, nchunks, lane, shx, accg, accu);
    }
    for (int off = 16; off > 0; off >>= 1) {
        accg += __shfl_down_sync(0xffffffffu, accg, off);
        accu += __shfl_down_sync(0xffffffffu, accu, off);
    }
    if (lane == 0 && active) {
        const float gate = accg;
        const float up = accu;
        act[(size_t) slot * b + j] = (gate / (1.0f + expf(-gate))) * up;
    }
}

// GROUPED expert down projection: T = 1 (Q4_K) or 2 (Q6_K); downs[slot*b + j].
template <int T>
__global__ void k_down_grouped(const uint8_t * base_d, const int64_t * sel, int staged,
                               int64_t d_bytes, int a, int b, const float * act, float * downs) {
    const int slot = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = (blockIdx.x * (blockDim.x >> 5)) + warp;
    const bool active = (j < b);
    const int nchunks = a >> 6;
    extern __shared__ float shx[];
    const float * xs_src = act + (size_t) slot * (size_t) a;
    for (int i = threadIdx.x; i < a; i += 256) shx[i] = xs_src[i];
    __syncthreads();
    float acc = 0.0f;
    if (active) {
        const int64_t e = staged ? (int64_t) slot : __ldg(sel + slot);
        const uint8_t * wcol = base_d + (size_t) e * d_bytes
                             + (size_t) j * (size_t)(a >> 8) * ((T == 1) ? 144u : 210u);
        if (T == 1) m5_q4k_row_dot(wcol, nchunks, lane, shx, acc);
        else m5_q6k_row_dot(wcol, nchunks, lane, shx, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0 && active) downs[(size_t) slot * b + j] = acc;
}

// ffn[j] = sum_i wts[i] * downs[i][j] + shared[j] - routed in selection order, then the
// unweighted shared expert, exactly like the oracle.
__global__ void k_combine(const float * downs, const float * wts, const float * shared,
                          int top_k, int n, float * ffn) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float acc = 0.0f;
    for (int i = 0; i < top_k; ++i) acc += wts[i] * downs[(size_t) i * n + j];
    acc += shared[j];
    ffn[j] = acc;
}

// Token embedding row gather + Q4_K dequant (one block; n_embd is a multiple of 256).
__global__ void k_embed(const uint8_t * embd, int n, int token, float * x) {
    const int t = threadIdx.x;
    const int nblk = n / 256;
    const uint8_t * row = embd + (size_t) token * nblk * 144;
    for (int bl = 0; bl < nblk; ++bl)
        x[(size_t) bl * 256 + t] = m5_q4k_weight(row + (size_t) bl * 144, t);
}

__global__ void k_add(float * x, const float * add, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += add[i];
}

// ------------------------------------------------------------- host orchestration

namespace {

// Per-layer device pointers (null when the layer's routed experts live on the CPU).
int qt_of(const Tensor * t) { return (t && t->type == QT::Q6_K) ? 2 : 1; }

}  // namespace

bool m5_cuda_load(const std::string & model_path, int64_t n_ctx, int64_t vram_budget_mib,
                  GpuRunner & r, std::string & err) {
    r = GpuRunner();
    if (!m5_load(model_path, r.model, err)) return false;
    const Geometry & g = r.model.geo;
    // The kernels hardcode the quant layouts this recipe uses; refuse anything else loudly.
    {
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

    // ---- how many trailing MoE layers spill to the CPU?
    size_t nonexpert = 0;
    for (const Tensor & t : r.model.tensors) {
        const bool is_expert = t.ndim == 3;
        if (!is_expert) nonexpert += t.bytes;
    }
    const size_t kv_bytes = (size_t) g.n_layers * n_ctx * (g.n_head_kv * g.head_dim) * 2 * 2;
    size_t budget = (size_t) vram_budget_mib * 1024 * 1024;
    if (vram_budget_mib <= 0) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        budget = free_b > (256u << 20) ? free_b - (192u << 20) : total_b / 2;
    }
    // per-layer expert bytes
    std::vector<size_t> expert_bytes((size_t) g.n_layers, 0);
    for (int64_t l = g.n_dense_lead; l < g.n_layers; ++l) {
        const Tensor * ge = r.model.ffn_gate_exps[(size_t) l];
        const Tensor * de = r.model.ffn_down_exps[(size_t) l];
        if (!ge || !de) continue;
        expert_bytes[(size_t) l] = ge->bytes + r.model.ffn_up_exps[(size_t) l]->bytes + de->bytes;
    }
    size_t avail = budget > nonexpert + kv_bytes + (8u << 20) ? budget - nonexpert - kv_bytes - (8u << 20) : 0;
    int64_t resident = 0;
    for (int64_t l = g.n_dense_lead; l < g.n_layers; ++l) {
        if (expert_bytes[(size_t) l] <= avail) { avail -= expert_bytes[(size_t) l]; ++resident; }
        else break;  // trailing layers spill (contiguous tail)
    }
    r.n_host_moe = (int64_t)(g.n_layers - g.n_dense_lead) - resident;
    r.layer_is_host.assign((size_t) g.n_layers, 0);
    for (int64_t l = g.n_dense_lead + resident; l < g.n_layers; ++l) r.layer_is_host[(size_t) l] = 1;
    fprintf(stderr, "m5_cuda: %lld MoE layers, %lld resident / %lld on CPU (expert budget %zu MiB of %zu MiB)\n",
            (long long)(g.n_layers - g.n_dense_lead), (long long) resident, (long long) r.n_host_moe,
            (size_t)(budget >> 20), (size_t)(budget >> 20));

    // ---- upload the resident tensors into one arena. The plan (tensor -> destination
    // pointer) is built once, so sizing and uploading walk the identical order; host-layer
    // expert tensors get a null device pointer and are computed by the CPU path instead.
    DevModel dm;
    dm.layers.assign((size_t) g.n_layers, LayerDev());
    std::vector<std::pair<const Tensor *, const void **>> plan;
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
            const bool host = r.layer_is_host[(size_t) l] != 0;
            plan.push_back({r.model.ffn_gate_inp[(size_t) l], (const void **) &L.ffn_gate_inp});
            plan.push_back({r.model.exp_probs_b[(size_t) l], (const void **) &L.exp_probs_b});
            plan.push_back({host ? nullptr : r.model.ffn_gate_exps[(size_t) l], (const void **) &L.ffn_gate_exps});
            plan.push_back({host ? nullptr : r.model.ffn_up_exps[(size_t) l], (const void **) &L.ffn_up_exps});
            plan.push_back({host ? nullptr : r.model.ffn_down_exps[(size_t) l], (const void **) &L.ffn_down_exps});
            L.down_exps_qt = qt_of(r.model.ffn_down_exps[(size_t) l]);
            L.down_exps_expert_bytes = r.model.ffn_down_exps[(size_t) l]->bytes / (size_t) g.n_expert;
            plan.push_back({r.model.ffn_gate_shexp[(size_t) l], (const void **) &L.ffn_gate_shexp});
            plan.push_back({r.model.ffn_up_shexp[(size_t) l], (const void **) &L.ffn_up_shexp});
            plan.push_back({r.model.ffn_down_shexp[(size_t) l], (const void **) &L.ffn_down_shexp});
            L.down_shexp_qt = qt_of(r.model.ffn_down_shexp[(size_t) l]);
            L.down_shexp_bytes = r.model.ffn_down_shexp[(size_t) l]->bytes;
        }
    }
    size_t total = 0;
    for (const auto & pr : plan)
        if (pr.first) total += (pr.first->bytes + 255) / 256 * 256;
    void * arena = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&arena, total + 4096));
    dm.arena = arena;
    dm.arena_used = total;
    r.dev_bytes = total;
    size_t used = 0;
    for (const auto & pr : plan) {
        const Tensor * t = pr.first;
        const void ** dst = pr.second;
        if (!t) { *dst = nullptr; continue; }
        const size_t off = (used + 255) / 256 * 256;
        void * p = (char *) arena + off;
        M5_CUDA_CHECK(cudaMemcpy(p, t->data, t->bytes, cudaMemcpyHostToDevice));
        used = off + t->bytes;
        *dst = p;
    }
    // ---- VRAM staging + pinned ring for the spilled layers' routed experts: the
    // selected experts are bulk-DMA'd into staging once per layer per token (in-kernel
    // PCIe reads of mapped host memory proved far less efficient than bulk copies)
    if (r.n_host_moe > 0) {
        const size_t ge_b = r.model.ffn_gate_exps[(size_t) g.n_dense_lead]->bytes / (size_t) g.n_expert;
        size_t max_down = 0;
        for (int64_t ll = g.n_dense_lead; ll < g.n_layers; ++ll)
            if (r.layer_is_host[(size_t) ll])
                max_down = std::max(max_down, r.model.ffn_down_exps[(size_t) ll]->bytes / (size_t) g.n_expert);
        M5_CUDA_CHECK(cudaMalloc((void **) &r.d_stage_g, (size_t) g.top_k * ge_b));
        M5_CUDA_CHECK(cudaMalloc((void **) &r.d_stage_u, (size_t) g.top_k * ge_b));
        M5_CUDA_CHECK(cudaMalloc((void **) &r.d_stage_d, (size_t) g.top_k * max_down));
        M5_CUDA_CHECK(cudaHostAlloc((void **) &r.h_ring_g, (size_t) g.top_k * ge_b, cudaHostAllocDefault));
        M5_CUDA_CHECK(cudaHostAlloc((void **) &r.h_ring_u, (size_t) g.top_k * ge_b, cudaHostAllocDefault));
        M5_CUDA_CHECK(cudaHostAlloc((void **) &r.h_ring_d, (size_t) g.top_k * max_down, cudaHostAllocDefault));
        fprintf(stderr, "m5_cuda: %.1f MiB VRAM expert staging for %lld spilled layers\n",
                (double) ((size_t) g.top_k * (2 * ge_b + max_down)) / (1024.0 * 1024.0),
                (long long) r.n_host_moe);
    }

    r.dev_model = dm;

    // ---- KV cache (fp16) and activation buffers
    const int64_t kvd = g.n_head_kv * g.head_dim;
    M5_CUDA_CHECK(cudaMalloc((void **) &r.d_kv_k, (size_t) g.n_layers * n_ctx * kvd * 2));
    M5_CUDA_CHECK(cudaMalloc((void **) &r.d_kv_v, (size_t) g.n_layers * n_ctx * kvd * 2));
    const int64_t N = g.n_embd, HD = g.head_dim, NH = g.n_head;
    const int64_t qd = NH * HD;
    auto allocf = [&](float ** p, int64_t floats) {
        const cudaError_t e_ = cudaMalloc((void **) p, (size_t) floats * 4);
        if (e_ != cudaSuccess) {
            fprintf(stderr, "cudaMalloc(%lld floats) failed: %s\n", (long long) floats, cudaGetErrorString(e_));
            exit(2);
        }
    };
    allocf(&r.d_x, N); allocf(&r.d_h, N); allocf(&r.d_h2, N);
    allocf(&r.d_q, qd); allocf(&r.d_g, qd); allocf(&r.d_attn, qd);
    allocf(&r.d_o, N); allocf(&r.d_kcur, kvd); allocf(&r.d_vcur, kvd);
    const int64_t maxff = std::max<int64_t>(g.n_ff_exp, 8192);
    allocf(&r.d_act, maxff);
    allocf(&r.d_shared_act, g.n_ff_exp);
    allocf(&r.d_shared_down, N);
    allocf(&r.d_downs, g.top_k * N);
    allocf(&r.d_ffn, N);
    allocf(&r.d_router, g.n_expert);
    allocf(&r.d_probs, g.n_expert);
    allocf(&r.d_wts, g.top_k);
    allocf(&r.d_logits, g.n_vocab);
    M5_CUDA_CHECK(cudaMalloc((void **) &r.d_sel, (size_t) g.top_k * sizeof(int64_t)));
    r.h_logits = (float *) malloc((size_t) g.n_vocab * 4);
    r.h_h2.resize((size_t) N);
    r.h_ffn.resize((size_t) N);
    r.moe.alloc(g);
    return true;
}

// ------------------------------------------------------------- step pipeline

static void gemv_dispatch(const void * w, int qt, int a, int b, const void * x, void * y) {
    if (qt == 0) k_gemv<0><<<(unsigned) b, 256>>>((const uint8_t *) w, a, b, (const float *) x, (float *) y);
    else if (qt == 1) k_gemv<1><<<(unsigned)((b + 7) / 8), 256, (unsigned) a * 4>>>((const uint8_t *) w, a, b, (const float *) x, (float *) y);
    else k_gemv<2><<<(unsigned)((b + 7) / 8), 256, (unsigned) a * 4>>>((const uint8_t *) w, a, b, (const float *) x, (float *) y);
}

bool m5_cuda_step(GpuRunner & r, int32_t token, std::string & err) {
    const Geometry & g = r.model.geo;
    DevModel & dm = r.dev_model;
    if (r.n_past >= r.n_ctx) { err = "context full at " + std::to_string(r.n_past); return false; }
    if (token < 0 || token >= g.n_vocab) { err = "token id out of range"; return false; }
    const int64_t N = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
    const int64_t qd = NH * HD, kvd = NKV * HD;
    const int pos = (int) r.n_past;
    const float base = g.rope_base;
    const float kq_scale = 1.0f / std::sqrtf((float) HD);
    const int64_t ff_exp = g.n_ff_exp;
    // gate/up expert tensors are uniformly shaped; take the per-expert byte count from the
    // first MoE layer (layer 0 is the dense lead and carries none)
    const size_t ge_bytes = r.model.ffn_gate_exps[(size_t) g.n_dense_lead]->bytes / (size_t) g.n_expert;

    k_embed<<<1, 256>>>((const uint8_t *) dm.token_embd, (int) N, token, (float *) r.d_x);
    if (getenv("M5_DBG")) {
        float xv[4] = {0, 0, 0, 0};
        cudaMemcpy(xv, r.d_x, 16, cudaMemcpyDeviceToHost);
        fprintf(stderr, "DBG embed x[0..3]=%f %f %f %f\n", xv[0], xv[1], xv[2], xv[3]);
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        const LayerDev & L = dm.layers[(size_t) l];
        const bool dbg = getenv("M5_DBG2") != nullptr && l == 0;
        auto dump = [&](const char * what, const void * p, int64_t n) {
            if (!dbg) return;
            std::vector<float> v((size_t) n);
            cudaMemcpy(v.data(), p, (size_t) n * 4, cudaMemcpyDeviceToHost);
            double cs = 0.0;
            for (int64_t i = 0; i < n; ++i) cs += std::fabs((double) v[(size_t) i]);
            fprintf(stderr, "DBG2 L0 %s [0..3]=%f %f %f %f csum=%.6e\n", what, v[0], v[1], v[2], v[3], cs);
        };
        // ---- attention
        k_rmsnorm<<<1, 256, 256 * sizeof(double)>>>(r.d_x, (const float *) L.attn_norm, r.d_h, (int) N, g.rms_eps);
        dump("h(after attn_norm)", r.d_h, N);
        gemv_dispatch(L.attn_q, 1, (int) N, (int) qd, r.d_h, r.d_q);
        dump("q", r.d_q, qd);
        gemv_dispatch(L.attn_k, 1, (int) N, (int) kvd, r.d_h, r.d_kcur);
        dump("kcur", r.d_kcur, kvd);
        gemv_dispatch(L.attn_v, L.attn_v_qt, (int) N, (int) kvd, r.d_h, r.d_vcur);
        dump("vcur", r.d_vcur, kvd);
        gemv_dispatch(L.attn_gate, 1, (int) N, (int) qd, r.d_h, r.d_g);
        dump("g(gate)", r.d_g, qd);
        k_rope<<<(unsigned) NH, (unsigned)(HD / 2)>>>(r.d_q, (int) HD, pos, base);
        k_rope<<<(unsigned) NKV, (unsigned)(HD / 2)>>>(r.d_kcur, (int) HD, pos, base);
        dump("q(after rope)", r.d_q, qd);
        const size_t kvoff = ((size_t) l * (size_t) r.n_ctx + (size_t) pos) * (size_t) kvd;
        k_kv_write<<<(unsigned)((kvd + 255) / 256), 256>>>(r.d_kcur, r.d_vcur,
                          (uint16_t *) r.d_kv_k + kvoff, (uint16_t *) r.d_kv_v + kvoff, (int) kvd);
        // the kernel indexes t = 0..pos from the LAYER base (t is a position, not an offset
        // from the current slot)
        const size_t kvlayer = (size_t) l * (size_t) r.n_ctx * (size_t) kvd;
        k_attn<<<(unsigned) NH, (unsigned) HD, (unsigned)((r.n_ctx + 128) * sizeof(float))>>>(
            r.d_q, (const uint16_t *) r.d_kv_k + kvlayer, (const uint16_t *) r.d_kv_v + kvlayer,
            pos, (int) NH, (int) NKV, (int) HD, kq_scale,
            r.d_g, r.d_attn, (int) r.n_ctx);
        dump("attn(gated)", r.d_attn, qd);
        gemv_dispatch(L.attn_output, 1, (int) qd, (int) N, r.d_attn, r.d_o);
        dump("o", r.d_o, N);
        k_add<<<(unsigned)((N + 255) / 256), 256>>>(r.d_x, r.d_o, (int) N);
        dump("x(after attn residual)", r.d_x, N);
        // ---- FFN
        k_rmsnorm<<<1, 256, 256 * sizeof(double)>>>(r.d_x, (const float *) L.ffn_norm, r.d_h2, (int) N, g.rms_eps);
        dump("h2(after ffn_norm)", r.d_h2, N);
        if (l < g.n_dense_lead) {
            const int64_t ff = r.model.ffn_gate[(size_t) l]->shape[1];
            k_expert_gu_act<<<(unsigned)((ff + 7) / 8), 256, (unsigned) N * 4>>>(L.ffn_gate, L.ffn_up, (int) N, (int) ff,
                                                    r.d_h2, r.d_act);
            dump("act(dense gu)", r.d_act, r.model.ffn_gate[(size_t) l]->shape[1]);
            gemv_dispatch(L.ffn_down, L.dense_down_qt, (int) ff, (int) N, r.d_act, r.d_ffn);
            dump("ffn(dense down)", r.d_ffn, N);
            k_add<<<(unsigned)((N + 255) / 256), 256>>>(r.d_x, r.d_ffn, (int) N);
        } else {
            // MoE layer. The router and selection always run on GPU. Resident layers read
            // their experts straight from the arena; spilled layers STREAM each selected
            // expert's gate/up/down from the mmap'd GGUF into a device staging buffer
            // first (layered loading - the GPU always does the math, the host only feeds
            // it). M5_MOE_CPU=1 keeps the old scalar-CPU path for A/B debugging.
            const bool spilled = r.layer_is_host[(size_t) l] != 0;
            const bool cpu_path = spilled && getenv("M5_MOE_CPU") != nullptr;
            if (cpu_path) {
                M5_CUDA_CHECK(cudaMemcpy(r.h_h2.data(), r.d_h2, (size_t) N * 4, cudaMemcpyDeviceToHost));
                bool ok = false;
                std::string merr;
                m5_host_moe_ffn(r.model, l, r.h_h2.data(), r.h_ffn.data(), r.moe, ok, merr);
                if (!ok) { err = "host moe layer " + std::to_string(l) + ": " + merr; return false; }
                M5_CUDA_CHECK(cudaMemcpy(r.d_ffn, r.h_ffn.data(), (size_t) N * 4, cudaMemcpyHostToDevice));
                k_add<<<(unsigned)((N + 255) / 256), 256>>>(r.d_x, r.d_ffn, (int) N);
            } else {
                // Routed experts, grouped: the router and selection run on GPU and stay
                // there - two grouped launches per layer (grid.z = selection slot) do the
                // FFN with the expert ids read from device memory. Spilled layers' expert
                // bytes live in mapped host memory the kernels read over PCIe.
                gemv_dispatch(L.ffn_gate_inp, 0, (int) N, (int) g.n_expert, r.d_h2, r.d_router);
                k_router_select<<<1, 256, (unsigned)((2 * g.n_expert + g.top_k) * sizeof(float))>>>(
                    r.d_router, (const float *) L.exp_probs_b, (int) g.n_expert, (int) g.top_k,
                    g.exp_weights_norm ? 1 : 0, g.exp_weights_scale, (int64_t *) r.d_sel, (float *) r.d_wts);
                if (getenv("M5_DBG")) {
                    std::vector<int64_t> ds((size_t) g.top_k);
                    cudaMemcpy(ds.data(), r.d_sel, (size_t) g.top_k * sizeof(int64_t), cudaMemcpyDeviceToHost);
                    fprintf(stderr, "DBG layer %lld sel:", (long long) l);
                    for (int64_t i = 0; i < g.top_k; ++i) fprintf(stderr, " %lld", (long long) ds[(size_t) i]);
                    fprintf(stderr, "\n");
                }
                const bool spill = r.layer_is_host[(size_t) l] != 0;
                const uint8_t * bg = L.ffn_gate_exps;
                const uint8_t * bu = L.ffn_up_exps;
                const uint8_t * bd = L.ffn_down_exps;
                int staged = 0;
                if (spill) {
                    // gather the selected experts into the pinned ring, then three bulk
                    // H2D copies into VRAM staging (slot i <- expert sel[i])
                    std::vector<int64_t> ds((size_t) g.top_k);
                    M5_CUDA_CHECK(cudaMemcpy(ds.data(), r.d_sel, (size_t) g.top_k * sizeof(int64_t),
                                             cudaMemcpyDeviceToHost));
#pragma omp parallel for
                    for (int64_t i = 0; i < g.top_k; ++i) {
                        const int64_t e = ds[(size_t) i];
                        uint8_t * rg = r.h_ring_g + (size_t) i * ge_bytes;
                        uint8_t * ru = r.h_ring_u + (size_t) i * ge_bytes;
                        uint8_t * rd = r.h_ring_d + (size_t) i * L.down_exps_expert_bytes;
                        memcpy(rg, (const uint8_t *) r.model.ffn_gate_exps[(size_t) l]->data + (size_t) e * ge_bytes, ge_bytes);
                        memcpy(ru, (const uint8_t *) r.model.ffn_up_exps[(size_t) l]->data + (size_t) e * ge_bytes, ge_bytes);
                        memcpy(rd, (const uint8_t *) r.model.ffn_down_exps[(size_t) l]->data + (size_t) e * L.down_exps_expert_bytes, L.down_exps_expert_bytes);
                    }
                    M5_CUDA_CHECK(cudaMemcpy(r.d_stage_g, r.h_ring_g, (size_t) g.top_k * ge_bytes, cudaMemcpyHostToDevice));
                    M5_CUDA_CHECK(cudaMemcpy(r.d_stage_u, r.h_ring_u, (size_t) g.top_k * ge_bytes, cudaMemcpyHostToDevice));
                    M5_CUDA_CHECK(cudaMemcpy(r.d_stage_d, r.h_ring_d, (size_t) g.top_k * L.down_exps_expert_bytes, cudaMemcpyHostToDevice));
                    bg = r.d_stage_g; bu = r.d_stage_u; bd = r.d_stage_d;
                    staged = 1;
                }
                const dim3 ggrid((unsigned)((ff_exp + 7) / 8), 1, (unsigned) g.top_k);
                k_gu_act_grouped<<<ggrid, 256, (unsigned) N * 4>>>(bg, bu,
                                                 (const int64_t *) r.d_sel, staged, (int64_t) ge_bytes,
                                                 (int) N, (int) ff_exp, r.d_h2, r.d_act);
                const dim3 dgrid((unsigned)((N + 7) / 8), 1, (unsigned) g.top_k);
                if (L.down_exps_qt == 1)
                    k_down_grouped<1><<<dgrid, 256, (unsigned) ff_exp * 4>>>(bd, (const int64_t *) r.d_sel, staged,
                                                      (int64_t) L.down_exps_expert_bytes,
                                                      (int) ff_exp, (int) N, r.d_act, r.d_downs);
                else
                    k_down_grouped<2><<<dgrid, 256, (unsigned) ff_exp * 4>>>(bd, (const int64_t *) r.d_sel, staged,
                                                      (int64_t) L.down_exps_expert_bytes,
                                                      (int) ff_exp, (int) N, r.d_act, r.d_downs);
                // Shared expert (one expert: the plain per-expert kernel), then combine
                k_expert_gu_act<<<(unsigned)((ff_exp + 7) / 8), 256, (unsigned) N * 4>>>(L.ffn_gate_shexp, L.ffn_up_shexp,
                                                    (int) N, (int) ff_exp, r.d_h2, r.d_shared_act);
                gemv_dispatch(L.ffn_down_shexp, L.down_shexp_qt, (int) ff_exp, (int) N,
                              r.d_shared_act, r.d_shared_down);
                k_combine<<<(unsigned)((N + 255) / 256), 256>>>(r.d_downs, r.d_wts, r.d_shared_down,
                                                                (int) g.top_k, (int) N, r.d_ffn);
                k_add<<<(unsigned)((N + 255) / 256), 256>>>(r.d_x, r.d_ffn, (int) N);
            }
        }
        if (getenv("M5_DBG")) {
            float xv[4] = {0, 0, 0, 0};
            cudaMemcpy(xv, r.d_x, 16, cudaMemcpyDeviceToHost);
            fprintf(stderr, "DBG layer %lld done x[0..3]=%f %f %f %f\n", (long long) l, xv[0], xv[1], xv[2], xv[3]);
        }
        if (getenv("M5_DBG2")) {
            std::vector<float> xs((size_t) N);
            cudaMemcpy(xs.data(), r.d_x, (size_t) N * 4, cudaMemcpyDeviceToHost);
            double cs = 0.0;
            for (int64_t i = 0; i < N; ++i) cs += std::fabs((double) xs[(size_t) i]);
            fprintf(stderr, "GPU XSUM layer %lld csum=%.6e\n", (long long) l, cs);
        }
    }

    // ---- head: final norm, output projection, logits back to the host for the argmax
    k_rmsnorm<<<1, 256, 256 * sizeof(double)>>>(r.d_x, (const float *) dm.output_norm, r.d_h, (int) N, g.rms_eps);
    gemv_dispatch(dm.output, 2, (int) N, (int) g.n_vocab, r.d_h, r.d_logits);
    M5_CUDA_CHECK(cudaMemcpy(r.h_logits, r.d_logits, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("cuda: ") + cudaGetErrorString(e); return false; }
    ++r.n_past;
    return true;
}

bool m5_cuda_generate(GpuRunner & r, const std::vector<int32_t> & prompt, int n_gen,
                      std::vector<int32_t> & out, std::string & err) {
    for (size_t i = 0; i < prompt.size(); ++i)
        if (!m5_cuda_step(r, (int32_t) prompt[i], err)) return false;
    for (int gen = 0; gen < n_gen; ++gen) {
        int32_t best = 0;
        float bv = r.h_logits[0];
        for (int64_t i = 1; i < r.model.geo.n_vocab; ++i)
            if (r.h_logits[(size_t) i] > bv) { bv = r.h_logits[(size_t) i]; best = (int32_t) i; }
        out.push_back(best);
        if (gen + 1 < n_gen) {
            if (r.n_past >= r.n_ctx) break;
            if (!m5_cuda_step(r, best, err)) return false;
        }
    }
    return true;
}

void m5_cuda_free(GpuRunner & r) {
    auto fr = [](void * p) { if (p) cudaFree(p); };
    fr(r.dev_model.arena);
    fr(r.d_kv_k); fr(r.d_kv_v);
    fr(r.d_x); fr(r.d_h); fr(r.d_h2); fr(r.d_q); fr(r.d_g); fr(r.d_attn);
    fr(r.d_o); fr(r.d_kcur); fr(r.d_vcur); fr(r.d_act); fr(r.d_shared_act);
    fr(r.d_shared_down); fr(r.d_downs); fr(r.d_ffn); fr(r.d_router); fr(r.d_probs);
    fr(r.d_sel); fr(r.d_wts); fr(r.d_logits);
    fr(r.d_stage_g); fr(r.d_stage_u); fr(r.d_stage_d);
    if (r.h_ring_g) cudaFreeHost(r.h_ring_g);
    if (r.h_ring_u) cudaFreeHost(r.h_ring_u);
    if (r.h_ring_d) cudaFreeHost(r.h_ring_d);
    free(r.h_logits);
    r.h_logits = nullptr;
    r.dev_model = DevModel();
    r.model = Model();
}

}  // namespace m5
