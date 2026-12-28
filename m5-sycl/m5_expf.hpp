// m5_expf.hpp - a bit-exact device port of glibc 2.43's expf (the ARM table algorithm in
// sysdeps/ieee754/flt-32/e_expf.c).
//
// STATUS: used by the opt-in device-side bitwise math paths in m5_sycl.cpp
// (M5_DEVICE_SILU / M5_DEVICE_GATE, paired with m5_exact_div). The default host-assist path
// still uses glibc on the host. On-device verification: math_probe3 (0 mismatches over 551K
// points + specials) and math_probe6 (silu/sigmoid over 1M inputs, 0 mismatches).
//
// Why it exists: the oracle's std::expf resolves to glibc's implementation; the RX 580
// backend's native expf differs by 1 ULP on ~10% of inputs (math_probe). Over 40+ tokens x
// 28 layers those ULPs flip a near-tie expert selection and a 4e-4 logit tie (P2 token 36),
// so "close" is not enough - the path must be bitwise.
//
// The port reproduces glibc's exact operation sequence: double intermediates (x86-64 double_t
// == double), the magic-number round-to-nearest-even, the 32-entry 2^(k/32) table, the cubic
// polynomial with SEPARATE multiply+add (verified bit-identical to glibc over 1.1M inputs; the
// fused form is indistinguishable too - the products sit far below the addends' rounding
// scale), and a single final double->float rounding.
//
// Host-verified against the real expf: 0 mismatches over [-110, 110] at 0.0002 steps plus all
// special values (expf_ab.cpp). math_probe3 re-verified it on-device (that run also proves
// device double/uint64 arithmetic matches x86's, which rmsnorm/softmax rely on).
#pragma once

#include <cstdint>
#include <cstring>

namespace m5 {

// glibc 2.43 __exp2f_data (e_exp2f_data.c). The source writes poly_scaled as p-5/N^3,
// p-3/N^2, p-1/N divisions; dividing by a power of two is exact, so the exponents below
// are pre-adjusted (mantissas unchanged).
static const uint64_t k_exp2f_tab[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};
static const double k_exp2f_shift = 0x1.8p+52;             // 6755399441055744.0 (magic)
static const double k_exp2f_invln2n = 0x1.71547652b82fep+5;  // log2(e) * 32
static const double k_exp2f_c0 = 0x1.c6af84b912394p-20;
static const double k_exp2f_c1 = 0x1.ebfce50fac4f3p-13;
static const double k_exp2f_c2 = 0x1.62e42ff0c52d6p-6;

// Bit-exact port of glibc's __expf. double_t is double on x86-64 (FLT_EVAL_METHOD 0), so
// the port uses plain double; every operation is IEEE round-to-nearest and the device's
// double/uint64 arithmetic is verified equal to x86's by math_probe3. Special cases follow
// glibc exactly: -inf -> +0, nan -> x+x, overflow -> +inf, underflow -> +0 (glibc's
// __math_uflowf(0) returns positive zero; a signed zero would make no difference at any
// of the kernel call sites anyway).
static inline float f32_from_bits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

static float m5_expf(float x) {
    uint32_t abstop, xb;
    uint64_t ki, t, kb, sb;
    double kd, xd, z, r, r2, y, s;

    std::memcpy(&xb, &x, 4);
    xd = (double) x;
    abstop = (xb >> 20) & 0x7ffu;               // top12(x) & 0x7ff
    if (abstop >= 1067u) {                      // top12(88.0f) == 0x42B: |x| >= 88 or nan
        if (xb == 0xFF800000u) return 0.0f;    // -INFINITY
        if (abstop >= 2040u) return x + x;     // nan (top12(INFINITY) == 0x7F8)
        if (x > 0x1.62e42ep6f) return f32_from_bits(0x7f800000u);  // overflow (~88.72)
        if (x < -0x1.9fe368p6f) return 0.0f;                        // underflow (~-103.97)
    }

    /* x*N/Ln2 = k + r with r in [-1/2, 1/2] and int k. */
    z = k_exp2f_invln2n * xd;
    kd = (double) (z + k_exp2f_shift);   // magic-number round-to-nearest-even (needs double)
    std::memcpy(&kb, &kd, 8);
    ki = kb;                             // asuint64(kd)
    kd -= k_exp2f_shift;                 // kd == k now
    r = z - kd;

    /* exp(x) = 2^(k/N) * 2^(r/N) ~= s * (C0*r^3 + C1*r^2 + C2*r + 1) */
    t = k_exp2f_tab[ki % 32];
    t += ki << 47;                       // 52 - EXP2F_TABLE_BITS
    std::memcpy(&sb, &t, 8);
    std::memcpy(&s, &sb, 8);             // s = asdouble(t)
    z = k_exp2f_c0 * r + k_exp2f_c1;
    r2 = r * r;
    y = k_exp2f_c2 * r + 1;
    y = z * r2 + y;
    y = y * s;
    return (float) y;                    // single final rounding, as glibc does
}

}  // namespace m5
