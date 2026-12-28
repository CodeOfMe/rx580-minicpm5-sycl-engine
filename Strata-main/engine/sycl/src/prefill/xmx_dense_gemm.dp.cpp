// The dense prompt GEMM on the XMX units. See include/strata/prefill/xmx_dense_gemm.hpp.
//
// A SLM-tiled joint_matrix kernel in the shape of xmx_moe.dp.cpp's grouped FP16 GEMM, with what a dense product needs on top:
// BF16 as well as FP16 inputs, any N and T (zero-filled edge tiles, bounded stores), K a multiple of 8 (16-byte loads; the
// tail of a K step is zero-filled), alpha / beta in the epilogue. Shapes it does not take (K % 8 != 0, unaligned pointers or
// leading dimensions) go to a plain tiled FMA kernel: slow, exact the same product, never wrong.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include "strata/kprof.hpp"
#include "strata/sycl_vec_load.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/prefill/xmx_dense_gemm.hpp"
#define GGML_COMMON_DECL_SYCL
#define GGML_COMMON_IMPL_SYCL
#include "../../../third_party/strata-ggml/ggml/src/ggml-common.h"

namespace strata::prefill::xmxd {
namespace {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;
typedef float strata_v2f __attribute__((ext_vector_type(2)));

#if defined(STRATA_NO_DG2_XMX)
#define STRATA_HAVE_XMX_SG16 0
#define STRATA_HAVE_XMX_SG8 0
#elif defined(STRATA_XMX_SG16)
#define STRATA_HAVE_XMX_SG16 1
#define STRATA_HAVE_XMX_SG8 0
#elif defined(STRATA_XMX_SG8_ONLY)
#define STRATA_HAVE_XMX_SG16 0
#define STRATA_HAVE_XMX_SG8 1
#else
#define STRATA_HAVE_XMX_SG16 1
#define STRATA_HAVE_XMX_SG8 1
#endif

template <int SG_, int SGM_, int SGN_, int MT_, int NT_, int KS_>
struct Cfg {
    static constexpr int SGM = SGM_, SGN = SGN_, MT = MT_, NT = NT_, KS = KS_;
    static constexpr int SG = SG_;
    static constexpr int BM = SGM * MT * 8, BN = SGN * NT * SG_, NSG = SGM * SGN, WG = NSG * SG;
};

using Small16 = Cfg<16, 2, 4, 4, 2, 32>;   // 64 x 128 tile (Xe2 SG16)
using Big16   = Cfg<16, 4, 2, 4, 4, 32>;   // 128 x 128 tile (Xe2 SG16)
using Small8  = Cfg<8,  2, 8, 4, 2, 32>;   // 64 x 128 tile (Alchemist SG8)
using Big8    = Cfg<8,  4, 4, 4, 4, 32>;   // 128 x 128 tile (Alchemist SG8)

template <class T, class C, class Name>
void launch_xmx(sycl::queue& q, const T* W, int lda, const T* X, int ldx, float* Y, int ldy, int N, int Tn, int K, float alpha,
                float beta) {
#if STRATA_HAVE_XMX_SG16 || STRATA_HAVE_XMX_SG8
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS, WG = C::WG, SG = C::SG, TN = SG;
    constexpr int LDA = KS + 8, LDB = KS + 8;
    const int mt = (Tn + BM - 1) / BM, nb = (N + BN - 1) / BN;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> sa(BM * LDA, h), sb(BN * LDB, h);
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for<Name>(sycl::nd_range<2>({(size_t) mt, (size_t) nb * WG}, {1, (size_t) WG}), props,
                             [=](sycl::nd_item<2> it) {
            auto sg = it.get_sub_group();
            const int m0 = (int) it.get_group(0) * BM;
            const int n0 = (int) it.get_group(1) * BN;
            const int rows = sycl::min(BM, Tn - m0);
            const int cols = sycl::min(BN, N - n0);
            const T* Xe = X + (size_t) m0 * ldx;
            const T* We = W + (size_t) n0 * lda;
            const int lid = (int) it.get_local_id(1), sgid = lid / SG;
            const int sgm = sgid / C::SGN, sgn = sgid % C::SGN;
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, TN> acc[C::MT][C::NT];
            for (int i = 0; i < C::MT; ++i)
                for (int j = 0; j < C::NT; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);
            T* pa = sa.template get_multi_ptr<sycl::access::decorated::no>().get();
            T* pb = sb.template get_multi_ptr<sycl::access::decorated::no>().get();
            for (int k0 = 0; k0 < K; k0 += KS) {
                constexpr int VA = BM * KS / 8, VB = BN * KS / 8;
                for (int v = lid; v < VA; v += WG) {
                    const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                    sycl::vec<uint16_t, 8> x(0);
                    if (r < rows && k0 + c < K) x = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(Xe + (size_t) r * ldx + k0 + c);
                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(pa + r * LDA + c) = x;
                }
                for (int v = lid; v < VB; v += WG) {
                    const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                    sycl::vec<uint16_t, 8> x(0);
                    if (r < cols && k0 + c < K) x = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(We + (size_t) r * lda + k0 + c);
                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(pb + r * LDB + c) = x;
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int kk = 0; kk < KS; kk += 16) {
                    jm::joint_matrix<sycl::sub_group, T, jm::use::a, 8, 16, jm::layout::row_major> a[C::MT];
                    jm::joint_matrix<sycl::sub_group, T, jm::use::b, 16, TN, jm::layout::col_major> b[C::NT];
                    for (int i = 0; i < C::MT; ++i)
                        jm::joint_matrix_load(sg, a[i], sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                                            (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                    for (int j = 0; j < C::NT; ++j)
                        jm::joint_matrix_load(sg, b[j], sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                                            (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                    for (int i = 0; i < C::MT; ++i)
                        for (int j = 0; j < C::NT; ++j) jm::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            // epilogue: each sub-group moves its 8 x TN accumulator tiles through its own SLM slice (the A tile's space,
            // free after the last barrier), then writes alpha * acc + beta * Y with the row and column bounds
            float* st = reinterpret_cast<float*>(pa) + sgid * 8 * TN;
            const int ln = (int) sg.get_local_linear_id();
            for (int i = 0; i < C::MT; ++i) {
                const int r = sgm * C::MT * 8 + i * 8;
                if (r >= rows) continue;
                for (int j = 0; j < C::NT; ++j) {
                    const int c = sgn * C::NT * TN + j * TN;
                    if (c >= cols) continue;
                    jm::joint_matrix_store(sg, acc[i][j],
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                        TN, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    const int lim = sycl::min(8, rows - r);
                    if (c + ln < cols) {
                        for (int rr = 0; rr < lim; ++rr) {
                            float* y = Y + (size_t) (m0 + r + rr) * ldy + n0 + c + ln;
                            const float v = alpha * st[rr * TN + ln];
                            *y = beta == 0.0f ? v : v + beta * *y;
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    });
#else
    (void) q; (void) W; (void) lda; (void) X; (void) ldx; (void) Y; (void) ldy; (void) N; (void) Tn; (void) K; (void) alpha; (void) beta;
    std::fprintf(stderr, "xmx dense gemm: the XMX kernel is not built for this device (STRATA_NO_DG2_XMX)\n");
    std::exit(1);
#endif
}


#if STRATA_HAVE_XMX_SG16
// BM=128, BN=64, BK=32, 256 threads (16 sub-groups of 16): the weights go to SLM already in the VNNI-2 packed order the DPAS B operand wants
// (a 32-bit word = two consecutive K values of one output column), so joint_matrix_load takes it with layout ext_intel_packed and no
// repacking; the activation rows go to SLM as they are.  Each sub-group owns 16 rows x 32 columns (2 x 2 accumulator tiles of 8 x 16).
// 20 KiB of SLM: 6 work-groups per Xe2 core.  Same layout idea as the owner's Inkling BM=128 GEMM (ink_sy_intelarc_xmx.h); written for
// this engine's operands (activation and weights both BF16 or FP16, FP32 accumulate, alpha / beta epilogue).  K must be a multiple of 32.
constexpr int kSbLd = 136;   // elements per packed row (64 columns x 2 + 8 pad: no bank conflicts on the packed stores)
#ifndef STRATA_PK_KS
#define STRATA_PK_KS 32      // K per step (32 or 64)
#endif
#ifndef STRATA_PK_GRF256
#define STRATA_PK_GRF256 0   // large-GRF mode halves the resident threads; the 4 accumulator tiles do not need it
#endif
template <class T, class Name>
void launch_pk(sycl::queue& q, const T* W, int lda, const T* X, int ldx, float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int KS = STRATA_PK_KS, KP = KS / 2, NK16 = KS / 16;
    const int nbm = (Tn + 127) / 128, nbn = (N + 63) / 64;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> sA(128 * KS, h);
        sycl::local_accessor<T, 1> sB(KP * kSbLd, h);
        sycl::local_accessor<float, 1> sC(16 * 128, h);
        auto kern = [=](sycl::nd_item<1> it) {
            auto sg = it.get_sub_group();
            const int gid = (int) it.get_group(0);
            const int bn = gid % nbn, bm = gid / nbn;
            const int tid = (int) it.get_local_id(0);
            const int sgi = tid >> 4, lane = tid & 15;
            const int m_base = bm * 128, n_base = bn * 64;
            const int sg_m = sgi >> 1, sg_n = sgi & 1;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            uint16_t* sA_u16 = reinterpret_cast<uint16_t*>(sA_mp.get());
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t* sB_u32 = reinterpret_cast<uint32_t*>(sB_mp.get());
            float* sC_f = sC.template get_multi_ptr<sycl::access::decorated::no>().get();
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c00, c10, c01, c11;
            jm::joint_matrix<sycl::sub_group, T, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
            jm::joint_matrix<sycl::sub_group, T, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
            jm::joint_matrix_fill(sg, c00, 0.0f);
            jm::joint_matrix_fill(sg, c10, 0.0f);
            jm::joint_matrix_fill(sg, c01, 0.0f);
            jm::joint_matrix_fill(sg, c11, 0.0f);
            const int ra = tid >> 1, ka = (tid & 1) * (KS / 2);    // this thread's KS/2 activation values of the K step
            const int gm = m_base + ra;
            for (int k0 = 0; k0 < K; k0 += KS) {
                sycl::vec<uint16_t, 8> xv[KS / 16];
#pragma unroll
                for (int v = 0; v < KS / 16; ++v) xv[v] = sycl::vec<uint16_t, 8>(0);
                if (gm < Tn) {
                    const uint16_t* xp = reinterpret_cast<const uint16_t*>(X) + (size_t) gm * ldx + k0 + ka;
#pragma unroll
                    for (int v = 0; v < KS / 16; ++v) xv[v] = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(xp + 8 * v);
                }
#pragma unroll
                for (int v = 0; v < KS / 16; ++v) *reinterpret_cast<sycl::vec<uint16_t, 8>*>(&sA_u16[ra * KS + ka + 8 * v]) = xv[v];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int n = p * 16 + sgi;
                    const int gn = n_base + n;
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(W) + (size_t) gn * lda + k0);
#pragma unroll
                    for (int kb = 0; kb < KS / 32; ++kb)
                        sB_u32[(lane + 16 * kb) * (kSbLd / 2) + n] = (gn < N) ? wp[lane + 16 * kb] : 0u;
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int ks = 0; ks < NK16; ++ks) {
                    auto pB = sB_mp + ks * 8 * kSbLd + sg_n * 64;
                    jm::joint_matrix_load(sg, b0, pB, kSbLd);
                    jm::joint_matrix_load(sg, b1, pB + 32, kSbLd);
                    jm::joint_matrix_load(sg, a0, sA_mp + (sg_m * 8) * KS + ks * 16, KS);
                    jm::joint_matrix_load(sg, a1, sA_mp + (64 + sg_m * 8) * KS + ks * 16, KS);
                    jm::joint_matrix_mad(sg, c00, a0, b0, c00);
                    jm::joint_matrix_mad(sg, c10, a0, b1, c10);
                    jm::joint_matrix_mad(sg, c01, a1, b0, c01);
                    jm::joint_matrix_mad(sg, c11, a1, b1, c11);
                }
                sycl::group_barrier(it.get_group());
            }
            float* pS = sC_f + sgi * 128;
            const int col0 = n_base + sg_n * 32 + lane, col1 = col0 + 16;
            auto epi = [&](auto& acc, int m_off, int col) {
                jm::joint_matrix_store(sg, acc, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(pS), 16,
                                       jm::layout::row_major);
                sycl::group_barrier(sg);
                float hv[8];
                for (int r = 0; r < 8; ++r) hv[r] = pS[r * 16 + lane];
                sycl::group_barrier(sg);
                if (col < N) {
                    for (int r = 0; r < 8; ++r) {
                        const int g = m_base + m_off + sg_m * 8 + r;
                        if (g < Tn) {
                            float* y = Y + (size_t) g * ldy + col;
                            const float v = alpha * hv[r];
                            *y = beta == 0.0f ? v : v + beta * *y;
                        }
                    }
                }
            };
            epi(c00, 0, col0);
            epi(c10, 0, col1);
            epi(c01, 64, col0);
            epi(c11, 64, col1);
        };
#if STRATA_PK_GRF256
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for<Name>(sycl::nd_range<1>((size_t) nbm * nbn * 256, 256), props, kern);
#else
        h.parallel_for<Name>(sycl::nd_range<1>((size_t) nbm * nbn * 256, 256), kern);
#endif
    });
}
class k_pk_f16; class k_pk_bf16;
#endif


#if STRATA_HAVE_XMX_SG16
// ESIMD, no SLM, no barriers: one hardware thread computes a (ES_MT*8) x (ES_NT*16) tile of Y. The activation block (rows x 16 K) and the
// weight blocks come straight from global memory with 2D block loads; the weights are loaded as 32-bit words TRANSPOSED, which is exactly
// the VNNI-2 packed B operand (a dword = two consecutive K of one column), so there is no repacking at all. Out-of-range rows and columns
// read as zero and out-of-range stores are dropped by the block unit. K % 16 == 0, 64-byte aligned bases, pitches multiple of 16 bytes.
#ifndef STRATA_ES_MT
#define STRATA_ES_MT 2
#endif
#ifndef STRATA_ES_NT
#define STRATA_ES_NT 2
#endif
#ifndef STRATA_ES_GRF
#define STRATA_ES_GRF 256
#endif
#ifndef STRATA_ES_PF
#define STRATA_ES_PF 2        // K steps ahead for the prefetches (0 = none)
#endif
namespace es = sycl::ext::intel::esimd;
template <bool BF16, class Name>
void launch_esimd(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx, float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int MT = STRATA_ES_MT, NT = STRATA_ES_NT;
    constexpr int TM = MT * 8, TN = NT * 16;
    constexpr auto PA = BF16 ? es::xmx::dpas_argument_type::bf16 : es::xmx::dpas_argument_type::fp16;
    const int ntm = (Tn + TM - 1) / TM, ntn = (N + TN - 1) / TN;
    const int gmb = (ntm + 3) / 4, gnb = (ntn + 3) / 4;   // blocks of 4 x 4 tiles
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W);
    const unsigned a_w = (unsigned) K * 2 - 1, a_h = (unsigned) Tn - 1, a_p = (unsigned) ldx * 2 - 1;
    const unsigned b_w = (unsigned) K * 2 - 1, b_h = (unsigned) N - 1, b_p = (unsigned) lda * 2 - 1;
    const unsigned y_w = (unsigned) N * 4 - 1, y_h = (unsigned) Tn - 1, y_p = (unsigned) ldy * 4 - 1;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<STRATA_ES_GRF>};
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<Name>(sycl::nd_range<1>((size_t) gmb * gnb * 16, 1), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace sycl::ext::intel::esimd;
            const int gid = (int) it.get_group(0);
            // 4 x 4 blocks of tiles per run of 16 consecutive threads: a row block of A and a column block of B stay in the cache together
            const int grp = 4;
            const int per = grp * grp;
            const int g = gid / per, r = gid % per;
            const int gm = gmb;
            const int mt = ((g % gm) * grp + r / grp), nt = ((g / gm) * grp + r % grp);
            if (mt >= ntm || nt >= ntn) return;
            const int m0 = mt * TM, n0 = nt * TN;
            simd<float, 128> acc[MT][NT];
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;
            for (int k = 0; k < K; k += 16) {
                const int kd = k / 2;
                simd<uint32_t, TM * 8> a = load_2d<uint32_t, 8, TM, 1, false, false>(Au, a_w, a_h, a_p, kd, m0);
                simd<int, 128> b[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    simd<uint32_t, 128> bw = load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, kd, n0 + 16 * j);
                    b[j] = bw.template bit_cast_view<int>();
                }
#if STRATA_ES_PF > 0
                if (k + 16 * STRATA_ES_PF < K) {
                    sycl::ext::oneapi::experimental::properties pfp{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
                    const int kp = (k + 16 * STRATA_ES_PF) / 2;
                    prefetch_2d<uint32_t, 8, TM, 1>(Au, a_w, a_h, a_p, kp, m0, pfp);
#pragma unroll
                    for (int j = 0; j < NT; ++j) prefetch_2d<uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_p, kp, n0 + 16 * j, pfp);
                }
#endif
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    simd<uint32_t, 64> au = a.template select<64, 1>(64 * i);
                    simd<int, 64> ai = au.template bit_cast_view<int>();
#pragma unroll
                    for (int j = 0; j < NT; ++j)
                        acc[i][j] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[i][j], b[j], ai);
                }
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    simd<float, 128> v = acc[i][j] * alpha;
                    if (beta != 0.0f) {
                        simd<float, 128> o = load_2d<float, 16, 8, 1, false, false>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i);
                        v += o * beta;
                    }
                    store_2d<float, 16, 8>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i, v);
                }
        });
    });
}
class k_es_f16; class k_es_bf16;
#endif

// the plain kernel (RX 580 fallback): one output per thread, SLM-tiled FMA.
// Keeps the original 16-wide output tile / 256-thread (16x16) or 32-row /
// 512-thread geometry so the GPU has the same wave count as before, while
// staging both operands coalesced into padded float SMEM in steps of BK=32.
// Each output still accumulates k = 0..K-1 in strictly ascending order with
// one fma per element, so the result is bitwise the same as the old kernel.
template <class T>
float to_f32(T v);
template <> inline float to_f32<half>(half v) { return (float) v; }
template <> inline float to_f32<bf16>(bf16 v) { return (float) v; }
inline uint64_t load_u64_a8(const void* p) {
    const volatile uint64_t* q = reinterpret_cast<const volatile uint64_t*>(__builtin_assume_aligned(p, 8));
    return *q;
}
class k_p_f16_t4; class k_p_f16_t8; class k_p_f16_t16; class k_p_f16_t32;
class k_p_bf16_t4; class k_p_bf16_t8; class k_p_bf16_t16; class k_p_bf16_t32;

template <class T, int THREAD_T, int BK, class Name>
void launch_plain_tiled(sycl::queue& q, const T* W, int64_t lda, const T* X, int64_t ldx, float* Y, int64_t ldy,
                        int64_t N, int64_t Tn, int64_t K, float alpha, float beta) {
    constexpr int THREAD_N = 16;
    constexpr int TILE_T = THREAD_T;
    constexpr int TILE_N = THREAD_N;
    constexpr int THREADS = THREAD_T * THREAD_N;
    constexpr int LD2 = BK / 2 + 1;        // float2 elements per row (odd stride: conflict-free 64-bit LDS)
    constexpr int LDF = 2 * LD2;           // floats per row
    const size_t nt = (size_t) ((Tn + TILE_T - 1) / TILE_T);
    const size_t nn = (size_t) ((N + TILE_N - 1) / TILE_N);
    const bool vec_ok = (K % BK == 0) && (lda % 4 == 0) && (ldx % 4 == 0) &&
                        (((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(X)) & 7u) == 0);
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> sA(sycl::range<1>((size_t) TILE_T * LD2), h);
        sycl::local_accessor<uint64_t, 1> sB(sycl::range<1>((size_t) TILE_N * LD2), h);
        h.parallel_for<Name>(
            sycl::nd_range<2>({nn * THREAD_N, nt * THREAD_T}, {THREAD_N, THREAD_T}),
            [=](sycl::nd_item<2> it) {
                const int tx = (int) it.get_local_id(0);
                const int ty = (int) it.get_local_id(1);
                const int tid = (int) it.get_local_linear_id();
                const int64_t n0 = (int64_t) it.get_group(0) * TILE_N;
                const int64_t t0 = (int64_t) it.get_group(1) * TILE_T;
                uint64_t* pa64 = sA.template get_multi_ptr<sycl::access::decorated::no>().get();
                uint64_t* pb64 = sB.template get_multi_ptr<sycl::access::decorated::no>().get();
                volatile strata_v2f* pa2 = reinterpret_cast<volatile strata_v2f*>(pa64);
                volatile strata_v2f* pb2 = reinterpret_cast<volatile strata_v2f*>(pb64);
                float* pa = reinterpret_cast<float*>(pa64);
                float* pb = reinterpret_cast<float*>(pb64);
                float acc = 0.0f;
                const auto widen4 = [](uint64_t raw, float (&o)[4]) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint16_t u = (uint16_t) (raw >> (16 * q));
                        if constexpr (std::is_same_v<T, half>) o[q] = (float) sycl::bit_cast<half>(u);
                        else o[q] = sycl::bit_cast<float>((uint32_t) u << 16);
                    }
                };
                for (int64_t k0 = 0; k0 < K; k0 += BK) {
                    if (vec_ok) {
                        const int row = tid / (BK / 4), col = 4 * (tid % (BK / 4));
                        const int64_t t = t0 + row, k = k0 + col;
                        if (t < Tn) {
                            float v[4];
                            widen4(load_u64_a8(X + t * ldx + k), v);
                            strata_v2f va, vb;
                            va[0] = v[0]; va[1] = v[1];
                            vb[0] = v[2]; vb[1] = v[3];
                            pa2[row * LD2 + (col >> 1)] = va;
                            pa2[row * LD2 + (col >> 1) + 1] = vb;
                        }
                        constexpr int W_CHUNKS = TILE_N * (BK / 4);
                        for (int c = tid; c < W_CHUNKS; c += THREADS) {
                            const int wr = c / (BK / 4), wc = 4 * (c % (BK / 4));
                            const int64_t n = n0 + wr, wk = k0 + wc;
                            float wv[4];
                            if (n < N) widen4(load_u64_a8(W + n * lda + wk), wv);
                            else { wv[0] = wv[1] = wv[2] = wv[3] = 0.0f; }
                            strata_v2f wa, wb;
                            wa[0] = wv[0]; wa[1] = wv[1];
                            wb[0] = wv[2]; wb[1] = wv[3];
                            pb2[wr * LD2 + (wc >> 1)] = wa;
                            pb2[wr * LD2 + (wc >> 1) + 1] = wb;
                        }
                    } else {
                        for (int i = tid; i < TILE_T * BK; i += THREADS) {
                            const int row = i / BK, col = i - row * BK;
                            const int64_t t = t0 + row, k = k0 + col;
                            pa[row * LDF + col] = (t < Tn && k < K) ? to_f32<T>(X[t * ldx + k]) : 0.0f;
                        }
                        for (int i = tid; i < TILE_N * BK; i += THREADS) {
                            const int row = i / BK, col = i - row * BK;
                            const int64_t n = n0 + row, k = k0 + col;
                            pb[row * LDF + col] = (n < N && k < K) ? to_f32<T>(W[n * lda + k]) : 0.0f;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (t0 + ty < Tn) {
                        const int kend = (int) sycl::min<int64_t>(BK, K - k0);
                        if (kend == BK) {
#pragma unroll 4
                            for (int kk2 = 0; kk2 < BK / 2; ++kk2) {
                                const strata_v2f a = pa2[ty * LD2 + kk2];
                                const strata_v2f b = pb2[tx * LD2 + kk2];
                                acc = sycl::fma((float) a[0], (float) b[0], acc);
                                acc = sycl::fma((float) a[1], (float) b[1], acc);
                            }
                        } else {
                            for (int kk = 0; kk < kend; ++kk)
                                acc = sycl::fma(pa[ty * LDF + kk], pb[tx * LDF + kk], acc);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const int64_t t = t0 + ty;
                const int64_t n = n0 + tx;
                if (t < Tn && n < N) {
                    float* y = Y + t * ldy + n;
                    const float v = alpha * acc;
                    *y = beta == 0.0f ? v : v + beta * *y;
                }
            });
    });
}

template <class T, class Name>
void launch_plain(sycl::queue& q, const T* W, int64_t lda, const T* X, int64_t ldx, float* Y, int64_t ldy, int64_t N, int64_t Tn,
                  int64_t K, float alpha, float beta) {
    constexpr bool is_f16 = std::is_same_v<T, half>;
    static const int force_tt = [] { const char* v = std::getenv("STRATA_PLAIN_TILE_T"); return v ? std::atoi(v) : 0; }();
    const int tt = force_tt ? force_tt : (Tn <= 16 ? 16 : 32);
    if (tt == 4) {
        if constexpr (is_f16) launch_plain_tiled<T, 4, 64, k_p_f16_t4>(q, W, lda, X, ldx, Y, ldy, N, Tn, K, alpha, beta);
        else launch_plain_tiled<T, 4, 64, k_p_bf16_t4>(q, W, lda, X, ldx, Y, ldy, N, Tn, K, alpha, beta);
    } else if (tt == 8) {
        if constexpr (is_f16) launch_plain_tiled<T, 8, 64, k_p_f16_t8>(q, W, lda, X, ldx, Y, ldy, N, Tn, K, alpha, beta);
        else launch_plain_tiled<T, 8, 64, k_p_bf16_t8>(q, W, lda, X, ldx, Y, ldy, N, Tn, K, alpha, beta);
    } else if (tt == 16) {
        if constexpr (is_f16) launch_plain_tiled<T, 16, 64, k_p_f16_t16>(q, W, lda, X, ldx, Y, ldy, N, Tn, K, alpha, beta);
        else launch_plain_tiled<T, 16, 64, k_p_bf16_t16>(q, W, lda, X, ldx, Y, ldy, N, Tn, K, alpha, beta);
    } else {
        if constexpr (is_f16) launch_plain_tiled<T, 32, 64, k_p_f16_t32>(q, W, lda, X, ldx, Y, ldy, N, Tn, K, alpha, beta);
        else launch_plain_tiled<T, 32, 64, k_p_bf16_t32>(q, W, lda, X, ldx, Y, ldy, N, Tn, K, alpha, beta);
    }
}

__attribute__((always_inline)) inline float rnd_half(float x) { return (float) sycl::half(x); }
// ---------------- fused dense prompt GEMM from native Q8_0 / Q6_K blocks (RX 580) ----------
struct DqQ80x8 { uint8_t raw[8 * 34]; };
struct DqQ6K { uint8_t raw[210]; };
__attribute__((always_inline)) inline float dq_rnd_half(float x) { return (float) sycl::half(x); }
__attribute__((always_inline)) inline int dq_u16(const uint8_t* p) {
    return (int) p[0] | ((int) p[1] << 8);
}
// decode 8 consecutive values at kk (multiple of 8) inside a 256-value block
template <int TY>
__attribute__((always_inline)) inline void dq_decode8(const void* blk, int kk, strata_v2f& p0, strata_v2f& p1,
                                                      strata_v2f& p2, strata_v2f& p3) {
    float v[8];
    if constexpr (TY == 8) {
        const uint8_t* base = (const uint8_t*) blk;
        const int bi = kk >> 5, pos = kk & 31;
        const uint8_t* b = base + 34 * bi;
        const uint16_t db = (uint16_t) (dq_u16(b));
        const float d = (float) sycl::bit_cast<sycl::half>(db);
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2) + pos;
        // 2-byte aligned (block stride 34 is even): four 16-bit loads cover 8 values
        const uint16_t* w = reinterpret_cast<const uint16_t*>(qs);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t t = w[j];
            v[2 * j + 0] = d * (float) (int8_t) (t & 0xffu);
            v[2 * j + 1] = d * (float) (int8_t) (t >> 8);
        }
    } else {
        const uint8_t* b = (const uint8_t*) blk;
        const int g8 = kk >> 5, l = kk & 31;
        const int n = g8 >> 2, qu = g8 & 3;
        const uint8_t* ql = b + 64 * n + ((qu & 1) ? 32 : 0) + l;
        const uint8_t* qh = b + 128 + 32 * n + l;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n + (l >> 4) + 2 * qu;
        const float d = (float) sycl::bit_cast<sycl::half>((uint16_t) dq_u16(b + 208));
        const float dl = d * (float) *sc;
        const int sh = (qu == 0) ? 0 : (qu == 1) ? 2 : (qu == 2) ? 4 : 6;
        const bool hi = (qu >= 2);
        const uint16_t* qlw = reinterpret_cast<const uint16_t*>(ql);
        const uint16_t* qhw = reinterpret_cast<const uint16_t*>(qh);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t a = qlw[j], h = qhw[j];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int lo = (int) ((hi ? (a >> (4 + 8 * u)) : (a >> (8 * u))) & 0xF);
                const int hh = (int) (((h >> (8 * u)) >> sh) & 3);
                v[2 * j + u] = dl * (float) ((lo | (hh << 4)) - 32);
            }
        }
    }
    p0[0] = dq_rnd_half(v[0]); p0[1] = dq_rnd_half(v[1]);
    p1[0] = dq_rnd_half(v[2]); p1[1] = dq_rnd_half(v[3]);
    p2[0] = dq_rnd_half(v[4]); p2[1] = dq_rnd_half(v[5]);
    p3[0] = dq_rnd_half(v[6]); p3[1] = dq_rnd_half(v[7]);
}

template <int TY, int THREAD_T, int THREAD_N>
void launch_plain_quant_dense(sycl::queue& q, const uint16_t* X, const uint8_t* Wb, float* Y,
                              int64_t N, int64_t Tn, int64_t K, int64_t ldy, float alpha) {
    constexpr int TILE_N = THREAD_N * 4, TILE_T = THREAD_T, BK = 64;
    constexpr int THREADS = THREAD_N * THREAD_T;
    constexpr int LD2 = BK / 2 + 1;
    using Block = std::conditional_t<TY == 8, DqQ80x8, DqQ6K>;
    const int64_t blocks_per_row = K >> 8;
    const int64_t row_bytes = blocks_per_row * (int64_t) sizeof(Block);
    const size_t nn = (size_t) ((N + TILE_N - 1) / TILE_N);
    const size_t nt = (size_t) ((Tn + TILE_T - 1) / TILE_T);
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> sA(sycl::range<1>((size_t) TILE_T * LD2), h);
        sycl::local_accessor<uint64_t, 1> sB(sycl::range<1>((size_t) TILE_N * LD2), h);
        h.parallel_for<dpct_kernel_name<class k_pq_dense, dpct_kernel_scalar<TY>,
                                           dpct_kernel_scalar<THREAD_T>, dpct_kernel_scalar<THREAD_N>>>(
            sycl::nd_range<2>({nn * THREAD_N, nt * THREAD_T}, {THREAD_N, THREAD_T}),
            [=](sycl::nd_item<2> it) {
                const int tx = (int) it.get_local_id(0), ty = (int) it.get_local_id(1);
                const int tid = ty * THREAD_N + tx;
                const int64_t n0 = (int64_t) it.get_group(0) * TILE_N;
                const int64_t t0 = (int64_t) it.get_group(1) * TILE_T;
                uint64_t* pa64 = sA.template get_multi_ptr<sycl::access::decorated::no>().get();
                uint64_t* pb64 = sB.template get_multi_ptr<sycl::access::decorated::no>().get();
                volatile strata_v2f* pa2 = reinterpret_cast<volatile strata_v2f*>(pa64);
                volatile strata_v2f* pb2 = reinterpret_cast<volatile strata_v2f*>(pb64);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const auto widen4 = [](uint64_t raw, float (&o)[4]) {
#pragma unroll
                    for (int qq = 0; qq < 4; ++qq) {
                        const uint16_t u = (uint16_t) (raw >> (16 * qq));
                        o[qq] = (float) sycl::bit_cast<half>(u);
                    }
                };
                for (int64_t k0 = 0; k0 < K; k0 += BK) {
                    // X chunks: TILE_T * (BK/4)
                    constexpr int A_CHUNKS = TILE_T * (BK / 4);
                    for (int c = tid; c < A_CHUNKS; c += THREADS) {
                        const int row = c / (BK / 4), col = 4 * (c % (BK / 4));
                        const int64_t t = t0 + row, k = k0 + col;
                        if (t < Tn) {
                            float v[4];
                            widen4(load_u64_a8(X + t * K + k), v);
                            strata_v2f va, vb;
                            va[0] = v[0]; va[1] = v[1];
                            vb[0] = v[2]; vb[1] = v[3];
                            pa2[row * LD2 + (col >> 1)] = va;
                            pa2[row * LD2 + (col >> 1) + 1] = vb;
                        }
                    }
                    // weights: TILE_N * (BK/8) = 512 chunks, 8 values per chunk
                    constexpr int W_CHUNKS = TILE_N * (BK / 8);
                    for (int c = tid; c < W_CHUNKS; c += THREADS) {
                        const int wr = c >> 3, chunk = c & 7;
                        const int64_t n = n0 + wr;
                        strata_v2f p0, p1, p2, p3;
                        if (n < N) {
                            const uint8_t* blk = Wb + (size_t) n * (size_t) row_bytes + (size_t) (k0 >> 8) * sizeof(Block);
                            const int kk = (int) (k0 & 255) + chunk * 8;
                            dq_decode8<TY>(blk, kk, p0, p1, p2, p3);
                        } else {
                            p0[0] = p0[1] = p1[0] = p1[1] = p2[0] = p2[1] = p3[0] = p3[1] = 0.0f;
                        }
                        const int sidx = wr * LD2 + chunk * 4;
                        pb2[sidx + 0] = p0; pb2[sidx + 1] = p1; pb2[sidx + 2] = p2; pb2[sidx + 3] = p3;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (t0 + ty < Tn) {
#pragma unroll 4
                        for (int kk2 = 0; kk2 < BK / 2; ++kk2) {
                            const strata_v2f a = pa2[ty * LD2 + kk2];
                            const float a0 = a[0], a1 = a[1];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const strata_v2f b = pb2[(tx + j * THREAD_N) * LD2 + kk2];
                                acc[j] = sycl::fma(a0, b[0], acc[j]);
                                acc[j] = sycl::fma(a1, b[1], acc[j]);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const int64_t t = t0 + ty;
                if (t < Tn) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t n = n0 + tx + j * THREAD_N;
                        if (n < N) Y[t * ldy + n] = alpha * acc[j];
                    }
                }
            });
    });
}


__attribute__((always_inline)) inline unsigned q_sign_mask4(unsigned nib) {
    const unsigned bits = (nib & 0x0Fu) * 0x00204081u & 0x01010101u;
    return (bits << 8) - bits;
}
__attribute__((always_inline)) inline unsigned q_sign_apply4(unsigned grid, unsigned sm) {
    return (grid ^ sm) + (sm & 0x01010101u);
}

template <int TY>
__attribute__((always_inline)) inline void decode8_quant(const void* blk, int kk,
    strata_v2f& p0, strata_v2f& p1, strata_v2f& p2, strata_v2f& p3) {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if constexpr (TY == 18) {
        const block_iq3_xxs* x = (const block_iq3_xxs*) blk;
        const int ib = kk >> 5, il = (kk >> 3) & 3;
        const uint8_t* q3 = x->qs + 8 * ib;
        const uint16_t* gas = (const uint16_t*) (x->qs + QK_K / 4) + 2 * ib;
        const uint32_t g1 = iq3xxs_grid[q3[2 * il + 0]];
        const uint32_t g2 = iq3xxs_grid[q3[2 * il + 1]];
        const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
        const float d = (float) x->d * (0.5f + (aux32 >> 28)) * 0.5f;
        const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
        const unsigned sm0 = q_sign_mask4(signs & 0x0Fu);
        const unsigned sm1 = q_sign_mask4(signs >> 4);
        const unsigned gs0 = q_sign_apply4(g1, sm0), gs1 = q_sign_apply4(g2, sm1);
        v0 = d * (float) (int8_t) ((gs0 >>  0) & 0xffu);
        v1 = d * (float) (int8_t) ((gs0 >>  8) & 0xffu);
        v2 = d * (float) (int8_t) ((gs0 >> 16) & 0xffu);
        v3 = d * (float) (int8_t) ((gs0 >> 24) & 0xffu);
        v4 = d * (float) (int8_t) ((gs1 >>  0) & 0xffu);
        v5 = d * (float) (int8_t) ((gs1 >>  8) & 0xffu);
        v6 = d * (float) (int8_t) ((gs1 >> 16) & 0xffu);
        v7 = d * (float) (int8_t) ((gs1 >> 24) & 0xffu);
    } else if constexpr (TY == 21) {
        const block_iq3_s* x = (const block_iq3_s*) blk;
        const int ib = kk >> 5, il = (kk >> 3) & 3;
        const uint8_t* qs = x->qs + 8 * ib;
        const uint32_t g1 = iq3s_grid[qs[2 * il + 0] | ((x->qh[ib] << (8 - 2 * il)) & 256)];
        const uint32_t g2 = iq3s_grid[qs[2 * il + 1] | ((x->qh[ib] << (7 - 2 * il)) & 256)];
        const float d = (float) x->d * (1 + 2 * ((x->scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
        const uint8_t signs = x->signs[4 * ib + il];
        const unsigned sm0 = q_sign_mask4(signs & 0x0Fu);
        const unsigned sm1 = q_sign_mask4(signs >> 4);
        const unsigned gs0 = q_sign_apply4(g1, sm0), gs1 = q_sign_apply4(g2, sm1);
        v0 = d * (float) (int8_t) ((gs0 >>  0) & 0xffu);
        v1 = d * (float) (int8_t) ((gs0 >>  8) & 0xffu);
        v2 = d * (float) (int8_t) ((gs0 >> 16) & 0xffu);
        v3 = d * (float) (int8_t) ((gs0 >> 24) & 0xffu);
        v4 = d * (float) (int8_t) ((gs1 >>  0) & 0xffu);
        v5 = d * (float) (int8_t) ((gs1 >>  8) & 0xffu);
        v6 = d * (float) (int8_t) ((gs1 >> 16) & 0xffu);
        v7 = d * (float) (int8_t) ((gs1 >> 24) & 0xffu);
    } else if constexpr (TY == 23) {
        const block_iq4_xs* x = (const block_iq4_xs*) blk;
        const int ib = (kk >> 5) & 7, pos = kk & 31;
        const bool hi = pos >= 16;
        const int il = (pos & 15) >> 2;
        const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
        const float d = (float) x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) |
                                         (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
        v0 = d * (float) kvalues_iq4nl[hi ? (q4[0] >> 4) : (q4[0] & 15)];
        v1 = d * (float) kvalues_iq4nl[hi ? (q4[1] >> 4) : (q4[1] & 15)];
        v2 = d * (float) kvalues_iq4nl[hi ? (q4[2] >> 4) : (q4[2] & 15)];
        v3 = d * (float) kvalues_iq4nl[hi ? (q4[3] >> 4) : (q4[3] & 15)];
        v4 = d * (float) kvalues_iq4nl[hi ? (q4[4] >> 4) : (q4[4] & 15)];
        v5 = d * (float) kvalues_iq4nl[hi ? (q4[5] >> 4) : (q4[5] & 15)];
        v6 = d * (float) kvalues_iq4nl[hi ? (q4[6] >> 4) : (q4[6] & 15)];
        v7 = d * (float) kvalues_iq4nl[hi ? (q4[7] >> 4) : (q4[7] & 15)];
    } else {
        const block_q4_K* x = (const block_q4_K*) blk;
        const int il = kk >> 6, pos = kk & 63;
        const bool hi = pos >= 32;
        const int ir = (pos & 31) >> 2;
        const int is = 2 * il + (hi ? 1 : 0);
        const float dall = x->dm[0], dmin = x->dm[1];
        uint8_t sc, m;
        if (is < 4) { sc = (uint8_t) (x->scales[is] & 63); m = (uint8_t) (x->scales[is + 4] & 63); }
        else {
            sc = (uint8_t) ((x->scales[is + 4] & 0xF) | ((x->scales[is - 4] >> 6) << 4));
            m = (uint8_t) ((x->scales[is + 4] >> 4) | ((x->scales[is] >> 6) << 4));
        }
        const float d = dall * sc, mn = dmin * m;
        const uint8_t* q = x->qs + 32 * il + 4 * ir;
        v0 = d * (float) (hi ? (q[0] >> 4) : (q[0] & 15)) - mn;
        v1 = d * (float) (hi ? (q[1] >> 4) : (q[1] & 15)) - mn;
        v2 = d * (float) (hi ? (q[2] >> 4) : (q[2] & 15)) - mn;
        v3 = d * (float) (hi ? (q[3] >> 4) : (q[3] & 15)) - mn;
        v4 = d * (float) (hi ? (q[4] >> 4) : (q[4] & 15)) - mn;
        v5 = d * (float) (hi ? (q[5] >> 4) : (q[5] & 15)) - mn;
        v6 = d * (float) (hi ? (q[6] >> 4) : (q[6] & 15)) - mn;
        v7 = d * (float) (hi ? (q[7] >> 4) : (q[7] & 15)) - mn;
    }
    p0[0] = rnd_half(v0); p0[1] = rnd_half(v1);
    p1[0] = rnd_half(v2); p1[1] = rnd_half(v3);
    p2[0] = rnd_half(v4); p2[1] = rnd_half(v5);
    p3[0] = rnd_half(v6); p3[1] = rnd_half(v7);
}

template <int TY, bool IS_GU>
__attribute__((always_inline)) inline void quant_grouped_body(
    const half* __restrict__ X, const uint8_t* __restrict__ A0, const uint8_t* __restrict__ A1,
    const uint8_t* __restrict__ A2, const uint8_t* __restrict__ A3,
    const uint8_t* __restrict__ B0, const uint8_t* __restrict__ B1,
    const uint8_t* __restrict__ B2, const uint8_t* __restrict__ B3,
    int c0, int c1, int c2, int c3, int n, float* __restrict__ Y, int N, int K,
    uint64_t* pa64, uint64_t* pb64, sycl::nd_item<3> it) {
    using Block = std::conditional_t<TY == 12, block_q4_K,
                  std::conditional_t<TY == 18, block_iq3_xxs,
                  std::conditional_t<TY == 21, block_iq3_s, block_iq4_xs>>>;
    constexpr int THREAD_N = 16, THREAD_T = 16, BK = 64, LD2 = BK / 2 + 1;
    const int tx = (int) it.get_local_id(0), ty = (int) it.get_local_id(1);
    const int tid = ty * THREAD_N + tx;
    const int e = (int) it.get_group(2);
    const int64_t n0 = (int64_t) it.get_group(0) * THREAD_N;
    const int t0 = (int) it.get_group(1) * THREAD_T;
    const int te0 = e == 0 ? 0 : e == 1 ? c0 : e == 2 ? c0 + c1 : c0 + c1 + c2;
    const int Tne = e == 0 ? c0 : e == 1 ? c1 : e == 2 ? c2 : c3;
    const uint8_t* A = e == 0 ? A0 : e == 1 ? A1 : e == 2 ? A2 : A3;
    const uint8_t* B = e == 0 ? B0 : e == 1 ? B1 : e == 2 ? B2 : B3;
    volatile strata_v2f* pa2 = reinterpret_cast<volatile strata_v2f*>(pa64);
    volatile strata_v2f* pb2 = reinterpret_cast<volatile strata_v2f*>(pb64);
    constexpr int W_TASKS = THREAD_N * (BK / 8);
    const int chunk = tid & 7;
    const int row = tid >> 3;
    const int blocks_per_row = K >> 8;
    const size_t row_bytes = (size_t) blocks_per_row * sizeof(Block);
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (tid < W_TASKS) {
            const int64_t nnrow = n0 + row;
            strata_v2f p0, p1, p2, p3;
            if (nnrow < N) {
                int raw_row;
                const uint8_t* base;
                if constexpr (IS_GU) {
                    const int parity = (int) (nnrow & 1);
                    raw_row = (int) (nnrow >> 1);
                    base = parity ? B : A;
                } else {
                    raw_row = (int) nnrow;
                    base = A;
                }
                const int kb = k0 >> 8;
                const int kk = (k0 & 255) + chunk * 8;
                const Block* blk = reinterpret_cast<const Block*>(base + (size_t) raw_row * row_bytes) + kb;
                decode8_quant<TY>(blk, kk, p0, p1, p2, p3);
            } else {
                p0[0] = p0[1] = 0.0f; p1[0] = p1[1] = 0.0f;
                p2[0] = p2[1] = 0.0f; p3[0] = p3[1] = 0.0f;
            }
            const int sidx = row * LD2 + chunk * 4;
            pb2[sidx + 0] = p0; pb2[sidx + 1] = p1; pb2[sidx + 2] = p2; pb2[sidx + 3] = p3;
        } else {
            const int xtid = tid - W_TASKS;
            const int xrow = xtid >> 3, xchunk = xtid & 7;
            const int tl = t0 + xrow;
            // invalid token rows are never read: their compute threads skip the inner loop
            if (tl >= Tne) continue;
            strata_v2f p0, p1, p2, p3;
            {
                const half* xp = X + (int64_t) (te0 + tl) * K + k0 + xchunk * 8;
                const uint64_t r0 = load_u64_a8(xp), r1 = load_u64_a8(xp + 4);
                p0[0] = (float) sycl::bit_cast<half>((uint16_t) (r0 >>  0));
                p0[1] = (float) sycl::bit_cast<half>((uint16_t) (r0 >> 16));
                p1[0] = (float) sycl::bit_cast<half>((uint16_t) (r0 >> 32));
                p1[1] = (float) sycl::bit_cast<half>((uint16_t) (r0 >> 48));
                p2[0] = (float) sycl::bit_cast<half>((uint16_t) (r1 >>  0));
                p2[1] = (float) sycl::bit_cast<half>((uint16_t) (r1 >> 16));
                p3[0] = (float) sycl::bit_cast<half>((uint16_t) (r1 >> 32));
                p3[1] = (float) sycl::bit_cast<half>((uint16_t) (r1 >> 48));
            }
            const int sidx = xrow * LD2 + xchunk * 4;
            pa2[sidx + 0] = p0; pa2[sidx + 1] = p1; pa2[sidx + 2] = p2; pa2[sidx + 3] = p3;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (t0 + ty < Tne) {
#pragma unroll 4
            for (int kk2 = 0; kk2 < BK / 2; ++kk2) {
                const strata_v2f a = pa2[ty * LD2 + kk2];
                const strata_v2f b = pb2[tx * LD2 + kk2];
                acc = sycl::fma((float) a[0], (float) b[0], acc);
                acc = sycl::fma((float) a[1], (float) b[1], acc);
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
    }
    const int tl = t0 + ty;
    const int64_t nnrow = n0 + tx;
    if (tl < Tne && nnrow < N) Y[(int64_t) (te0 + tl) * N + nnrow] = acc;
}

template <int TY, bool IS_GU>
bool launch_quant_grouped(sycl::queue& q, const uint16_t* X,
                           const uint8_t* A0, const uint8_t* A1, const uint8_t* A2, const uint8_t* A3,
                           const uint8_t* B0, const uint8_t* B1, const uint8_t* B2, const uint8_t* B3,
                           int c0, int c1, int c2, int c3, int n, float* Y, int N, int K) {
    if (n <= 0 || n > 4 || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    if (IS_GU && (N & 1)) return false;
    if (((reinterpret_cast<uintptr_t>(X)) & 7u) != 0) return false;
    constexpr int THREAD_N = 16, THREAD_T = 16, BK = 64, LD2 = BK / 2 + 1;
    const int maxc = c0 > c1 ? (c0 > c2 ? (c0 > c3 ? c0 : c3) : (c2 > c3 ? c2 : c3))
                             : (c1 > c2 ? (c1 > c3 ? c1 : c3) : (c2 > c3 ? c2 : c3));
    if (maxc <= 0) return false;
    const int64_t nn = (N + THREAD_N - 1) / THREAD_N;
    const int64_t nt = (maxc + THREAD_T - 1) / THREAD_T;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> sA(sycl::range<1>((size_t) THREAD_T * LD2), h);
        sycl::local_accessor<uint64_t, 1> sB(sycl::range<1>((size_t) THREAD_N * LD2), h);
        h.parallel_for<dpct_kernel_name<class k_p_quant_grouped, dpct_kernel_scalar<TY>, dpct_kernel_scalar<IS_GU ? 1 : 0>>>(
            sycl::nd_range<3>({(size_t) nn * THREAD_N, (size_t) nt * THREAD_T, (size_t) n}, {THREAD_N, THREAD_T, 1}),
            [=](sycl::nd_item<3> it) {
                uint64_t* pa64 = sA.template get_multi_ptr<sycl::access::decorated::no>().get();
                uint64_t* pb64 = sB.template get_multi_ptr<sycl::access::decorated::no>().get();
                quant_grouped_body<TY, IS_GU>(reinterpret_cast<const half*>(X), A0, A1, A2, A3, B0, B1, B2, B3,
                    c0, c1, c2, c3, n, Y, N, K, pa64, pb64, it);
            });
    });
    return true;
}

class k_p_f16_grouped;
bool launch_plain_grouped_f16(sycl::queue& q, const half* X, const half* W0, const half* W1, const half* W2,
                              const half* W3, int c0, int c1, int c2, int c3, int n, float* Y, int N, int K) {
    if (n <= 0 || n > 4 || N <= 0 || K <= 0 || (K % 64) != 0) return false;
    if ((((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W0) | reinterpret_cast<uintptr_t>(W1) |
            reinterpret_cast<uintptr_t>(W2) | reinterpret_cast<uintptr_t>(W3)) & 7u) != 0)) return false;
    int maxc = c0;
    if (n > 1 && c1 > maxc) maxc = c1;
    if (n > 2 && c2 > maxc) maxc = c2;
    if (n > 3 && c3 > maxc) maxc = c3;
    if (maxc <= 0) return false;
    constexpr int THREAD_N = 16, THREAD_T = 16, BK = 64, THREADS = THREAD_N * THREAD_T;
    constexpr int TILE_N = THREAD_N, TILE_T = THREAD_T;
    constexpr int LD2 = BK / 2 + 1;
    constexpr int W_CHUNKS = TILE_N * (BK / 4);
    const int64_t nn = (N + TILE_N - 1) / TILE_N;
    const int64_t nt = (maxc + TILE_T - 1) / TILE_T;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> sA(sycl::range<1>((size_t) TILE_T * LD2), h);
        sycl::local_accessor<uint64_t, 1> sB(sycl::range<1>((size_t) TILE_N * LD2), h);
        h.parallel_for<dpct_kernel_name<class k_p_f16_grouped>>(
            sycl::nd_range<3>({(size_t) nn * THREAD_N, (size_t) nt * TILE_T, (size_t) n}, {THREAD_N, TILE_T, 1}),
            [=](sycl::nd_item<3> it) {
                const int tx = (int) it.get_local_id(0);
                const int ty = (int) it.get_local_id(1);
                const int tid = ty * THREAD_N + tx;
                const int e = (int) it.get_group(2);
                const int64_t n0 = (int64_t) it.get_group(0) * TILE_N;
                const int t0 = (int) it.get_group(1) * TILE_T;
                const half* We = e == 0 ? W0 : e == 1 ? W1 : e == 2 ? W2 : W3;
                const int te0 = e == 0 ? 0 : e == 1 ? c0 : e == 2 ? c0 + c1 : c0 + c1 + c2;
                const int Tne = e == 0 ? c0 : e == 1 ? c1 : e == 2 ? c2 : c3;
                uint64_t* pa64 = sA.template get_multi_ptr<sycl::access::decorated::no>().get();
                uint64_t* pb64 = sB.template get_multi_ptr<sycl::access::decorated::no>().get();
                volatile strata_v2f* pa2 = reinterpret_cast<volatile strata_v2f*>(pa64);
                volatile strata_v2f* pb2 = reinterpret_cast<volatile strata_v2f*>(pb64);
                float* pa = reinterpret_cast<float*>(pa64);
                float* pb = reinterpret_cast<float*>(pb64);
                float acc = 0.0f;
                const auto widen4 = [](uint64_t raw, float (&o)[4]) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint16_t u = (uint16_t) (raw >> (16 * q));
                        o[q] = (float) sycl::bit_cast<half>(u);
                    }
                };
                for (int k0 = 0; k0 < K; k0 += BK) {
                    const int row = tid / (BK / 4), col = 4 * (tid % (BK / 4));
                    const int tl = t0 + row, k = k0 + col;
                    float v[4];
                    if (tl < Tne) widen4(load_u64_a8(X + (int64_t) (te0 + tl) * K + k), v);
                    else { v[0] = v[1] = v[2] = v[3] = 0.0f; }
                    strata_v2f va, vb;
                    va[0] = v[0]; va[1] = v[1];
                    vb[0] = v[2]; vb[1] = v[3];
                    pa2[row * LD2 + (col >> 1)] = va;
                    pa2[row * LD2 + (col >> 1) + 1] = vb;
                    for (int c = tid; c < W_CHUNKS; c += THREADS) {
                        const int wr = c / (BK / 4), wc = 4 * (c % (BK / 4));
                        const int64_t nnrow = n0 + wr, wk = k0 + wc;
                        float wv[4];
                        if (nnrow < N) widen4(load_u64_a8(We + nnrow * K + wk), wv);
                        else { wv[0] = wv[1] = wv[2] = wv[3] = 0.0f; }
                        strata_v2f wa, wb;
                        wa[0] = wv[0]; wa[1] = wv[1];
                        wb[0] = wv[2]; wb[1] = wv[3];
                        pb2[wr * LD2 + (wc >> 1)] = wa;
                        pb2[wr * LD2 + (wc >> 1) + 1] = wb;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
#pragma unroll 4
                    for (int kk2 = 0; kk2 < BK / 2; ++kk2) {
                        const strata_v2f a = pa2[ty * LD2 + kk2];
                        const strata_v2f b = pb2[tx * LD2 + kk2];
                        acc = sycl::fma((float) a[0], (float) b[0], acc);
                        acc = sycl::fma((float) a[1], (float) b[1], acc);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const int tl = t0 + ty;
                const int64_t nnrow = n0 + tx;
                if (tl < Tne && nnrow < N) Y[(int64_t) (te0 + tl) * N + nnrow] = acc;
            });
    });
    return true;
}

class k_x_f16_s16; class k_x_f16_b16; class k_x_bf16_s16; class k_x_bf16_b16;
class k_x_f16_s8;  class k_x_f16_b8;  class k_x_bf16_s8;  class k_x_bf16_b8;
class k_p_f16; class k_p_bf16;

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
}  // namespace

bool gemm_tn_grouped_f16(sycl::queue& q, const uint16_t* X, const uint16_t* const W[4], const int32_t c[4],
                         int n, float* Y, int64_t N, int64_t K) {
    if (N <= 0 || K <= 0 || n <= 0 || n > 4) return false;
    return launch_plain_grouped_f16(q, reinterpret_cast<const half*>(X),
        reinterpret_cast<const half*>(W[0]), reinterpret_cast<const half*>(W[1]),
        reinterpret_cast<const half*>(W[2]), reinterpret_cast<const half*>(W[3]),
        c[0], n > 1 ? c[1] : 0, n > 2 ? c[2] : 0, n > 3 ? c[3] : 0, n, Y, (int) N, (int) K);
}

bool quant_grouped_supported(int type, int64_t N, int64_t K) {
    if (N <= 0 || K <= 0 || (K & 255) != 0) return false;
    return type == 12 || type == 18 || type == 21 || type == 23;
}

bool gemm_tn_quant_grouped_gu(sycl::queue& q, int type, const uint16_t* X, const uint8_t* const gate[4],
                              const uint8_t* const up[4], const int32_t c[4], int n, float* Y, int64_t N, int64_t K) {
    const uint8_t* z = nullptr;
    const uint8_t *g0 = gate[0], *g1 = n > 1 ? gate[1] : z, *g2 = n > 2 ? gate[2] : z, *g3 = n > 3 ? gate[3] : z;
    const uint8_t *u0 = up[0], *u1 = n > 1 ? up[1] : z, *u2 = n > 2 ? up[2] : z, *u3 = n > 3 ? up[3] : z;
    const int c0 = c[0], c1 = n > 1 ? c[1] : 0, c2 = n > 2 ? c[2] : 0, c3 = n > 3 ? c[3] : 0;
    switch (type) {
        case 18: return launch_quant_grouped<18, true>(q, X, g0, g1, g2, g3, u0, u1, u2, u3, c0, c1, c2, c3, n, Y, (int) N, (int) K);
        case 21: return launch_quant_grouped<21, true>(q, X, g0, g1, g2, g3, u0, u1, u2, u3, c0, c1, c2, c3, n, Y, (int) N, (int) K);
        case 23: return launch_quant_grouped<23, true>(q, X, g0, g1, g2, g3, u0, u1, u2, u3, c0, c1, c2, c3, n, Y, (int) N, (int) K);
        case 12: return launch_quant_grouped<12, true>(q, X, g0, g1, g2, g3, u0, u1, u2, u3, c0, c1, c2, c3, n, Y, (int) N, (int) K);
        default: return false;
    }
}

bool gemm_tn_quant_grouped_down(sycl::queue& q, int type, const uint16_t* X, const uint8_t* const down[4],
                                const int32_t c[4], int n, float* Y, int64_t N, int64_t K) {
    const uint8_t* z = nullptr;
    const uint8_t *d0 = down[0], *d1 = n > 1 ? down[1] : z, *d2 = n > 2 ? down[2] : z, *d3 = n > 3 ? down[3] : z;
    const int c0 = c[0], c1 = n > 1 ? c[1] : 0, c2 = n > 2 ? c[2] : 0, c3 = n > 3 ? c[3] : 0;
    switch (type) {
        case 12: return launch_quant_grouped<12, false>(q, X, d0, d1, d2, d3, z, z, z, z, c0, c1, c2, c3, n, Y, (int) N, (int) K);
        case 18: return launch_quant_grouped<18, false>(q, X, d0, d1, d2, d3, z, z, z, z, c0, c1, c2, c3, n, Y, (int) N, (int) K);
        case 21: return launch_quant_grouped<21, false>(q, X, d0, d1, d2, d3, z, z, z, z, c0, c1, c2, c3, n, Y, (int) N, (int) K);
        case 23: return launch_quant_grouped<23, false>(q, X, d0, d1, d2, d3, z, z, z, z, c0, c1, c2, c3, n, Y, (int) N, (int) K);
        default: return false;
    }
}

bool gemm_tn_quant_dense_f16(sycl::queue& q, int type, const uint16_t* X, const void* W_blocks, float* Y,
                             int64_t T, int64_t N, int64_t K, int64_t ldy, float alpha) {
    if (T <= 0 || T > 32 || N < 512 || K <= 0 || (K & 255) != 0 || ldy != N) return false;
    if (((reinterpret_cast<uintptr_t>(X) & 7u) != 0)) return false;
    const uint8_t* Wb = static_cast<const uint8_t*>(W_blocks);
    const bool small_n = (N <= 512);
    if (type == 8) {
        if (T <= 16) {
            if (small_n) launch_plain_quant_dense<8, 16, 4>(q, X, Wb, Y, N, T, K, ldy, alpha);
            else launch_plain_quant_dense<8, 16, 16>(q, X, Wb, Y, N, T, K, ldy, alpha);
        } else {
            if (small_n) launch_plain_quant_dense<8, 32, 4>(q, X, Wb, Y, N, T, K, ldy, alpha);
            else launch_plain_quant_dense<8, 32, 16>(q, X, Wb, Y, N, T, K, ldy, alpha);
        }
        return true;
    }
    if (type == 14) {
        if (T <= 16) {
            if (small_n) launch_plain_quant_dense<14, 16, 4>(q, X, Wb, Y, N, T, K, ldy, alpha);
            else launch_plain_quant_dense<14, 16, 16>(q, X, Wb, Y, N, T, K, ldy, alpha);
        } else {
            if (small_n) launch_plain_quant_dense<14, 32, 4>(q, X, Wb, Y, N, T, K, ldy, alpha);
            else launch_plain_quant_dense<14, 32, 16>(q, X, Wb, Y, N, T, K, ldy, alpha);
        }
        return true;
    }
    return false;
}

void i8_group_meta64(void* dst,
                     const void* p0, const void* p1, const void* p2, const void* p3, const void* p4, const void* p5, const void* p6, const void* p7,
                     const void* p8, const void* p9, const void* p10, const void* p11, const void* p12, const void* p13, const void* p14, const void* p15,
                     const void* p16, const void* p17, const void* p18, const void* p19, const void* p20, const void* p21, const void* p22, const void* p23,
                     const void* p24, const void* p25, const void* p26, const void* p27, const void* p28, const void* p29, const void* p30, const void* p31,
                     const void* p32, const void* p33, const void* p34, const void* p35, const void* p36, const void* p37, const void* p38, const void* p39,
                     const void* p40, const void* p41, const void* p42, const void* p43, const void* p44, const void* p45, const void* p46, const void* p47,
                     const void* p48, const void* p49, const void* p50, const void* p51, const void* p52, const void* p53, const void* p54, const void* p55,
                     const void* p56, const void* p57, const void* p58, const void* p59, const void* p60, const void* p61, const void* p62, const void* p63,
                     int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7,
                     int c8, int c9, int c10, int c11, int c12, int c13, int c14, int c15,
                     int c16, int c17, int c18, int c19, int c20, int c21, int c22, int c23,
                     int c24, int c25, int c26, int c27, int c28, int c29, int c30, int c31,
                     int c32, int c33, int c34, int c35, int c36, int c37, int c38, int c39,
                     int c40, int c41, int c42, int c43, int c44, int c45, int c46, int c47,
                     int c48, int c49, int c50, int c51, int c52, int c53, int c54, int c55,
                     int c56, int c57, int c58, int c59, int c60, int c61, int c62, int c63,
                     int n, void* stream) {
    sycl::queue& q = *strata::q_of(stream);
    q.parallel_for<class k_i8_group_meta64>(sycl::range<1>(1), [=](sycl::id<1>) {
        uint64_t* d = (uint64_t*) dst;
        d[0] = (uint64_t) (uintptr_t) p0;
        d[1] = (uint64_t) (uintptr_t) p1;
        d[2] = (uint64_t) (uintptr_t) p2;
        d[3] = (uint64_t) (uintptr_t) p3;
        d[4] = (uint64_t) (uintptr_t) p4;
        d[5] = (uint64_t) (uintptr_t) p5;
        d[6] = (uint64_t) (uintptr_t) p6;
        d[7] = (uint64_t) (uintptr_t) p7;
        d[8] = (uint64_t) (uintptr_t) p8;
        d[9] = (uint64_t) (uintptr_t) p9;
        d[10] = (uint64_t) (uintptr_t) p10;
        d[11] = (uint64_t) (uintptr_t) p11;
        d[12] = (uint64_t) (uintptr_t) p12;
        d[13] = (uint64_t) (uintptr_t) p13;
        d[14] = (uint64_t) (uintptr_t) p14;
        d[15] = (uint64_t) (uintptr_t) p15;
        d[16] = (uint64_t) (uintptr_t) p16;
        d[17] = (uint64_t) (uintptr_t) p17;
        d[18] = (uint64_t) (uintptr_t) p18;
        d[19] = (uint64_t) (uintptr_t) p19;
        d[20] = (uint64_t) (uintptr_t) p20;
        d[21] = (uint64_t) (uintptr_t) p21;
        d[22] = (uint64_t) (uintptr_t) p22;
        d[23] = (uint64_t) (uintptr_t) p23;
        d[24] = (uint64_t) (uintptr_t) p24;
        d[25] = (uint64_t) (uintptr_t) p25;
        d[26] = (uint64_t) (uintptr_t) p26;
        d[27] = (uint64_t) (uintptr_t) p27;
        d[28] = (uint64_t) (uintptr_t) p28;
        d[29] = (uint64_t) (uintptr_t) p29;
        d[30] = (uint64_t) (uintptr_t) p30;
        d[31] = (uint64_t) (uintptr_t) p31;
        d[32] = (uint64_t) (uintptr_t) p32;
        d[33] = (uint64_t) (uintptr_t) p33;
        d[34] = (uint64_t) (uintptr_t) p34;
        d[35] = (uint64_t) (uintptr_t) p35;
        d[36] = (uint64_t) (uintptr_t) p36;
        d[37] = (uint64_t) (uintptr_t) p37;
        d[38] = (uint64_t) (uintptr_t) p38;
        d[39] = (uint64_t) (uintptr_t) p39;
        d[40] = (uint64_t) (uintptr_t) p40;
        d[41] = (uint64_t) (uintptr_t) p41;
        d[42] = (uint64_t) (uintptr_t) p42;
        d[43] = (uint64_t) (uintptr_t) p43;
        d[44] = (uint64_t) (uintptr_t) p44;
        d[45] = (uint64_t) (uintptr_t) p45;
        d[46] = (uint64_t) (uintptr_t) p46;
        d[47] = (uint64_t) (uintptr_t) p47;
        d[48] = (uint64_t) (uintptr_t) p48;
        d[49] = (uint64_t) (uintptr_t) p49;
        d[50] = (uint64_t) (uintptr_t) p50;
        d[51] = (uint64_t) (uintptr_t) p51;
        d[52] = (uint64_t) (uintptr_t) p52;
        d[53] = (uint64_t) (uintptr_t) p53;
        d[54] = (uint64_t) (uintptr_t) p54;
        d[55] = (uint64_t) (uintptr_t) p55;
        d[56] = (uint64_t) (uintptr_t) p56;
        d[57] = (uint64_t) (uintptr_t) p57;
        d[58] = (uint64_t) (uintptr_t) p58;
        d[59] = (uint64_t) (uintptr_t) p59;
        d[60] = (uint64_t) (uintptr_t) p60;
        d[61] = (uint64_t) (uintptr_t) p61;
        d[62] = (uint64_t) (uintptr_t) p62;
        d[63] = (uint64_t) (uintptr_t) p63;
        int32_t* st = (int32_t*) ((uint8_t*) dst + 512);
        int32_t s = 0;
        st[0] = 0;
        s += c0; st[1] = s;
        s += c1; st[2] = s;
        s += c2; st[3] = s;
        s += c3; st[4] = s;
        s += c4; st[5] = s;
        s += c5; st[6] = s;
        s += c6; st[7] = s;
        s += c7; st[8] = s;
        s += c8; st[9] = s;
        s += c9; st[10] = s;
        s += c10; st[11] = s;
        s += c11; st[12] = s;
        s += c12; st[13] = s;
        s += c13; st[14] = s;
        s += c14; st[15] = s;
        s += c15; st[16] = s;
        s += c16; st[17] = s;
        s += c17; st[18] = s;
        s += c18; st[19] = s;
        s += c19; st[20] = s;
        s += c20; st[21] = s;
        s += c21; st[22] = s;
        s += c22; st[23] = s;
        s += c23; st[24] = s;
        s += c24; st[25] = s;
        s += c25; st[26] = s;
        s += c26; st[27] = s;
        s += c27; st[28] = s;
        s += c28; st[29] = s;
        s += c29; st[30] = s;
        s += c30; st[31] = s;
        s += c31; st[32] = s;
        s += c32; st[33] = s;
        s += c33; st[34] = s;
        s += c34; st[35] = s;
        s += c35; st[36] = s;
        s += c36; st[37] = s;
        s += c37; st[38] = s;
        s += c38; st[39] = s;
        s += c39; st[40] = s;
        s += c40; st[41] = s;
        s += c41; st[42] = s;
        s += c42; st[43] = s;
        s += c43; st[44] = s;
        s += c44; st[45] = s;
        s += c45; st[46] = s;
        s += c46; st[47] = s;
        s += c47; st[48] = s;
        s += c48; st[49] = s;
        s += c49; st[50] = s;
        s += c50; st[51] = s;
        s += c51; st[52] = s;
        s += c52; st[53] = s;
        s += c53; st[54] = s;
        s += c54; st[55] = s;
        s += c55; st[56] = s;
        s += c56; st[57] = s;
        s += c57; st[58] = s;
        s += c58; st[59] = s;
        s += c59; st[60] = s;
        s += c60; st[61] = s;
        s += c61; st[62] = s;
        s += c62; st[63] = s;
        s += c63; st[64] = s;
        *(int32_t*) ((uint8_t*) dst + 772) = n;
    });
}

void i8_group_meta32(void* dst,
                     const void* p0, const void* p1, const void* p2, const void* p3, const void* p4, const void* p5, const void* p6, const void* p7,
                     const void* p8, const void* p9, const void* p10, const void* p11, const void* p12, const void* p13, const void* p14, const void* p15,
                     const void* p16, const void* p17, const void* p18, const void* p19, const void* p20, const void* p21, const void* p22, const void* p23,
                     const void* p24, const void* p25, const void* p26, const void* p27, const void* p28, const void* p29, const void* p30, const void* p31,
                     int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7,
                     int c8, int c9, int c10, int c11, int c12, int c13, int c14, int c15,
                     int c16, int c17, int c18, int c19, int c20, int c21, int c22, int c23,
                     int c24, int c25, int c26, int c27, int c28, int c29, int c30, int c31,
                     int n, void* stream) {
    sycl::queue& q = *strata::q_of(stream);
    q.parallel_for<class k_i8_group_meta32>(sycl::range<1>(1), [=](sycl::id<1>) {
        uint64_t* d = (uint64_t*) dst;
        d[0] = (uint64_t) (uintptr_t) p0;
        d[1] = (uint64_t) (uintptr_t) p1;
        d[2] = (uint64_t) (uintptr_t) p2;
        d[3] = (uint64_t) (uintptr_t) p3;
        d[4] = (uint64_t) (uintptr_t) p4;
        d[5] = (uint64_t) (uintptr_t) p5;
        d[6] = (uint64_t) (uintptr_t) p6;
        d[7] = (uint64_t) (uintptr_t) p7;
        d[8] = (uint64_t) (uintptr_t) p8;
        d[9] = (uint64_t) (uintptr_t) p9;
        d[10] = (uint64_t) (uintptr_t) p10;
        d[11] = (uint64_t) (uintptr_t) p11;
        d[12] = (uint64_t) (uintptr_t) p12;
        d[13] = (uint64_t) (uintptr_t) p13;
        d[14] = (uint64_t) (uintptr_t) p14;
        d[15] = (uint64_t) (uintptr_t) p15;
        d[16] = (uint64_t) (uintptr_t) p16;
        d[17] = (uint64_t) (uintptr_t) p17;
        d[18] = (uint64_t) (uintptr_t) p18;
        d[19] = (uint64_t) (uintptr_t) p19;
        d[20] = (uint64_t) (uintptr_t) p20;
        d[21] = (uint64_t) (uintptr_t) p21;
        d[22] = (uint64_t) (uintptr_t) p22;
        d[23] = (uint64_t) (uintptr_t) p23;
        d[24] = (uint64_t) (uintptr_t) p24;
        d[25] = (uint64_t) (uintptr_t) p25;
        d[26] = (uint64_t) (uintptr_t) p26;
        d[27] = (uint64_t) (uintptr_t) p27;
        d[28] = (uint64_t) (uintptr_t) p28;
        d[29] = (uint64_t) (uintptr_t) p29;
        d[30] = (uint64_t) (uintptr_t) p30;
        d[31] = (uint64_t) (uintptr_t) p31;
        int32_t* st = (int32_t*) ((uint8_t*) dst + 256);
        int32_t s = 0;
        st[0] = 0;
        s += c0; st[1] = s;
        s += c1; st[2] = s;
        s += c2; st[3] = s;
        s += c3; st[4] = s;
        s += c4; st[5] = s;
        s += c5; st[6] = s;
        s += c6; st[7] = s;
        s += c7; st[8] = s;
        s += c8; st[9] = s;
        s += c9; st[10] = s;
        s += c10; st[11] = s;
        s += c11; st[12] = s;
        s += c12; st[13] = s;
        s += c13; st[14] = s;
        s += c14; st[15] = s;
        s += c15; st[16] = s;
        s += c16; st[17] = s;
        s += c17; st[18] = s;
        s += c18; st[19] = s;
        s += c19; st[20] = s;
        s += c20; st[21] = s;
        s += c21; st[22] = s;
        s += c22; st[23] = s;
        s += c23; st[24] = s;
        s += c24; st[25] = s;
        s += c25; st[26] = s;
        s += c26; st[27] = s;
        s += c27; st[28] = s;
        s += c28; st[29] = s;
        s += c29; st[30] = s;
        s += c30; st[31] = s;
        s += c31; st[32] = s;
        *(int32_t*) ((uint8_t*) dst + 388) = n;
    });
}

void i8_group_meta16(void* dst, const void* p0, const void* p1, const void* p2, const void* p3,
                     const void* p4, const void* p5, const void* p6, const void* p7,
                     const void* p8, const void* p9, const void* p10, const void* p11,
                     const void* p12, const void* p13, const void* p14, const void* p15,
                     int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7,
                     int c8, int c9, int c10, int c11, int c12, int c13, int c14, int c15,
                     int n, void* stream) {
    sycl::queue& q = *strata::q_of(stream);
    q.parallel_for<class k_i8_group_meta16>(sycl::range<1>(1), [=](sycl::id<1>) {
        uint64_t* d = (uint64_t*) dst;
        d[0] = (uint64_t) (uintptr_t) p0; d[1] = (uint64_t) (uintptr_t) p1;
        d[2] = (uint64_t) (uintptr_t) p2; d[3] = (uint64_t) (uintptr_t) p3;
        d[4] = (uint64_t) (uintptr_t) p4; d[5] = (uint64_t) (uintptr_t) p5;
        d[6] = (uint64_t) (uintptr_t) p6; d[7] = (uint64_t) (uintptr_t) p7;
        d[8] = (uint64_t) (uintptr_t) p8; d[9] = (uint64_t) (uintptr_t) p9;
        d[10] = (uint64_t) (uintptr_t) p10; d[11] = (uint64_t) (uintptr_t) p11;
        d[12] = (uint64_t) (uintptr_t) p12; d[13] = (uint64_t) (uintptr_t) p13;
        d[14] = (uint64_t) (uintptr_t) p14; d[15] = (uint64_t) (uintptr_t) p15;
        int32_t* st = (int32_t*) ((uint8_t*) dst + 128);
        int32_t s = 0;
        st[0] = 0; s += c0; st[1] = s; s += c1; st[2] = s; s += c2; st[3] = s;
        s += c3; st[4] = s; s += c4; st[5] = s; s += c5; st[6] = s; s += c6; st[7] = s;
        s += c7; st[8] = s; s += c8; st[9] = s; s += c9; st[10] = s; s += c10; st[11] = s;
        s += c11; st[12] = s; s += c12; st[13] = s; s += c13; st[14] = s; s += c14; st[15] = s;
        s += c15; st[16] = s;
        *(int32_t*) ((uint8_t*) dst + 196) = n;
    });
}

void i8_group_meta(void* dst, const void* p0, const void* p1, const void* p2, const void* p3,
                   const void* p4, const void* p5, const void* p6, const void* p7,
                   int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7,
                   int n, void* stream) {
    sycl::queue& q = *strata::q_of(stream);
    const int32_t s1 = c0, s2 = s1 + c1, s3 = s2 + c2, s4 = s3 + c3;
    const int32_t s5 = s4 + c4, s6 = s5 + c5, s7 = s6 + c6, s8 = s7 + c7;
    q.parallel_for<class k_i8_group_meta>(sycl::range<1>(1), [=](sycl::id<1>) {
        uint64_t* d = (uint64_t*) dst;
        d[0] = (uint64_t) (uintptr_t) p0; d[1] = (uint64_t) (uintptr_t) p1;
        d[2] = (uint64_t) (uintptr_t) p2; d[3] = (uint64_t) (uintptr_t) p3;
        d[4] = (uint64_t) (uintptr_t) p4; d[5] = (uint64_t) (uintptr_t) p5;
        d[6] = (uint64_t) (uintptr_t) p6; d[7] = (uint64_t) (uintptr_t) p7;
        int32_t* st = (int32_t*) ((uint8_t*) dst + 64);
        st[0] = 0; st[1] = s1; st[2] = s2; st[3] = s3; st[4] = s4;
        st[5] = s5; st[6] = s6; st[7] = s7; st[8] = s8;
        *(int32_t*) ((uint8_t*) dst + 100) = n;
    });
}

bool gemm_tn(sycl::queue& q, Elem e, const uint16_t* W, int64_t lda, const uint16_t* X, int64_t ldx, float* Y, int64_t ldy,
             int64_t N, int64_t T, int64_t K, float alpha, float beta) {
    if (N <= 0 || T <= 0 || K <= 0) return true;
    static const bool force_plain = [] { const char* v = std::getenv("STRATA_DENSE_GEMM_PLAIN"); return v && v[0] == '1'; }();
    const auto gen = strata::intel_gpu_gen(q.get_device());
    const bool is_bmg = (gen == strata::IntelGpuGen::Battlemage);
    const bool is_alch = (gen == strata::IntelGpuGen::Alchemist);
#if STRATA_HAVE_XMX_SG16 && STRATA_HAVE_XMX_SG8
    const bool arch_has_xmx = is_bmg || is_alch;
#elif STRATA_HAVE_XMX_SG16
    const bool arch_has_xmx = is_bmg;
#elif STRATA_HAVE_XMX_SG8
    const bool arch_has_xmx = is_alch;
#else
    const bool arch_has_xmx = false;
#endif
    const bool xmx_ok = arch_has_xmx && !force_plain && K % 8 == 0 && lda % 8 == 0 && ldx % 8 == 0 && aligned16(W) && aligned16(X) &&
                        N < (1 << 30) && T < (1 << 30) && K < (1 << 30) && lda < (1 << 30) && ldx < (1 << 30) && ldy < (1 << 30);
#if STRATA_HAVE_XMX_SG16
    if (xmx_ok && is_bmg) {
        // the ESIMD kernel (about 70 TFLOP/s against 31 for the SLM one in the standalone bench); STRATA_DENSE_GEMM_ESIMD=0 turns it off
        static const bool es_on = [] { const char* v = std::getenv("STRATA_DENSE_GEMM_ESIMD"); return !(v && v[0] == '0'); }();
        if (es_on && T >= 32 && K % 16 == 0 && ldy % 4 == 0 && (reinterpret_cast<uintptr_t>(W) & 63u) == 0 &&
            (reinterpret_cast<uintptr_t>(X) & 63u) == 0 && (reinterpret_cast<uintptr_t>(Y) & 63u) == 0 && N >= 16) {
            if (e == Elem::f16) launch_esimd<false, k_es_f16>(q, W, (int) lda, X, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_esimd<true, k_es_bf16>(q, W, (int) lda, X, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            return true;
        }
        static const bool pk_off = [] { const char* v = std::getenv("STRATA_DENSE_GEMM_PK"); return v && v[0] == '0'; }();
        if (!pk_off && T >= 128 && K % STRATA_PK_KS == 0 && lda % 2 == 0) {
            if (e == Elem::f16)
                launch_pk<half, k_pk_f16>(q, reinterpret_cast<const half*>(W), (int) lda, reinterpret_cast<const half*>(X), (int) ldx, Y, (int) ldy, (int) N,
                                          (int) T, (int) K, alpha, beta);
            else
                launch_pk<bf16, k_pk_bf16>(q, reinterpret_cast<const bf16*>(W), (int) lda, reinterpret_cast<const bf16*>(X), (int) ldx, Y, (int) ldy, (int) N,
                                           (int) T, (int) K, alpha, beta);
            return true;
        }
        const bool few = T <= 64;
        if (e == Elem::f16) {
            auto w = reinterpret_cast<const half*>(W);
            auto x = reinterpret_cast<const half*>(X);
            if (few) launch_xmx<half, Small16, k_x_f16_s16>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<half, Big16, k_x_f16_b16>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        } else {
            auto w = reinterpret_cast<const bf16*>(W);
            auto x = reinterpret_cast<const bf16*>(X);
            if (few) launch_xmx<bf16, Small16, k_x_bf16_s16>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<bf16, Big16, k_x_bf16_b16>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        }
        return true;
    }
#endif
#if STRATA_HAVE_XMX_SG8
    if (xmx_ok && is_alch) {
        const bool few = T <= 64;
        if (e == Elem::f16) {
            auto w = reinterpret_cast<const half*>(W);
            auto x = reinterpret_cast<const half*>(X);
            if (few) launch_xmx<half, Small8, k_x_f16_s8>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<half, Big8, k_x_f16_b8>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        } else {
            auto w = reinterpret_cast<const bf16*>(W);
            auto x = reinterpret_cast<const bf16*>(X);
            if (few) launch_xmx<bf16, Small8, k_x_bf16_s8>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<bf16, Big8, k_x_bf16_b8>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        }
        return true;
    }
#endif
    if (e == Elem::f16)
        launch_plain<half, k_p_f16>(q, reinterpret_cast<const half*>(W), lda, reinterpret_cast<const half*>(X), ldx, Y, ldy, N, T, K, alpha, beta);
    else
        launch_plain<bf16, k_p_bf16>(q, reinterpret_cast<const bf16*>(W), lda, reinterpret_cast<const bf16*>(X), ldx, Y, ldy, N, T, K, alpha, beta);
    return true;
}

}  // namespace strata::prefill::xmxd
