// include/strata/prefill/xmx_dense_gemm.hpp - the SYCL engine's own dense prompt GEMM on the XMX units (joint_matrix), the
// replacement for the oneMKL call (dpct::blas::gemm) where oneMKL is not there (Windows, STRATA_SYCL_NO_ONEMKL) and an opt-in
// alternative where it is.
//
//   Y[t][n] = alpha * sum_k X[t][k] * W[n][k]  +  beta * Y[t][n]        t < T, n < N, k < K
//
// the same product the engine's column-major call computes (Y^T = W^T . X, W stored K x N with leading dimension lda, X stored
// K x T with leading dimension ldx, Y stored N x ldy). Inputs are BF16 or FP16 bit patterns, accumulation is FP32 on the
// matrix units (every BF16 / FP16 product is exact in FP32, so only the summation order differs from oneMKL's).
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

namespace strata::prefill::xmxd {

enum class Elem { f16, bf16 };

/// true: the product was enqueued on `q`. false: the shape is not one the kernels take (nothing was enqueued).
bool gemm_tn(sycl::queue& q, Elem e, const uint16_t* W, int64_t lda, const uint16_t* X, int64_t ldx, float* Y, int64_t ldy,
             int64_t N, int64_t T, int64_t K, float alpha, float beta);

/// One launch over n <= 4 FP16 expert products sharing the same output width N and inner dimension K:
/// expert i uses W[i] (n rows x K), rows [c[0]+...+c[i-1], +c[i]) of X (row stride K) and writes the same rows
/// of Y (row stride N), alpha=1 beta=0.  Returns false (nothing enqueued) for unsupported shapes/alignment.
bool gemm_tn_grouped_f16(sycl::queue& q, const uint16_t* X, const uint16_t* const W[4], const int32_t c[4],
                         int n, float* Y, int64_t N, int64_t K);

/// Fused quantized expert products: decode the ggml blocks in registers to FP16-rounded weights and multiply,
/// exactly the values of the dequantize-to-F16 GEMM without materializing the FP16 matrices.
bool quant_grouped_supported(int type, int64_t N, int64_t K);
bool gemm_tn_quant_grouped_gu(sycl::queue& q, int type, const uint16_t* X, const uint8_t* const gate[4],
                              const uint8_t* const up[4], const int32_t c[4], int n, float* Y, int64_t N, int64_t K);
bool gemm_tn_quant_grouped_down(sycl::queue& q, int type, const uint16_t* X, const uint8_t* const down[4],
                                const int32_t c[4], int n, float* Y, int64_t N, int64_t K);

/// Writes a native_expert_grouped call record into `dst` (128-byte device buffer): grp_ptr[8] at +0,
/// grp_start[9] at +64, n_groups at +100.  One block kernel, no host->device copy.
void i8_group_meta(void* dst, const void* p0, const void* p1, const void* p2, const void* p3,
                   const void* p4, const void* p5, const void* p6, const void* p7,
                   int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7,
                   int n, void* stream);
/// 16-expert record: grp_ptr[16] at +0, grp_start[17] at +128, n_groups at +196 (256-byte device buffer).
void i8_group_meta16(void* dst, const void* p0, const void* p1, const void* p2, const void* p3,
                     const void* p4, const void* p5, const void* p6, const void* p7,
                     const void* p8, const void* p9, const void* p10, const void* p11,
                     const void* p12, const void* p13, const void* p14, const void* p15,
                     int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7,
                     int c8, int c9, int c10, int c11, int c12, int c13, int c14, int c15,
                     int n, void* stream);
/// 32-expert record: grp_ptr[32] at +0, grp_start[33] at +256, n_groups at +388 (512-byte device buffer).
void i8_group_meta32(void* dst,
                     const void* p0, const void* p1, const void* p2, const void* p3, const void* p4, const void* p5, const void* p6, const void* p7,
                     const void* p8, const void* p9, const void* p10, const void* p11, const void* p12, const void* p13, const void* p14, const void* p15,
                     const void* p16, const void* p17, const void* p18, const void* p19, const void* p20, const void* p21, const void* p22, const void* p23,
                     const void* p24, const void* p25, const void* p26, const void* p27, const void* p28, const void* p29, const void* p30, const void* p31,
                     int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7,
                     int c8, int c9, int c10, int c11, int c12, int c13, int c14, int c15,
                     int c16, int c17, int c18, int c19, int c20, int c21, int c22, int c23,
                     int c24, int c25, int c26, int c27, int c28, int c29, int c30, int c31,
                     int n, void* stream);
/// 64-expert record: grp_ptr[64] at +0, grp_start[65] at +512, n_groups at +772 (1024-byte device buffer).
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
                     int n, void* stream);

/// Fused dense prompt GEMM for native Q8_0 / Q6_K blocks: decode the quantized weight blocks directly into
/// the shared tile (rounding to FP16 exactly like dequant_f16), no dequant scratch.  FP16 activations X
/// (row stride K, T <= 32), output Y (row stride ldy = N), alpha, beta=0.  Returns false if unsupported.
bool gemm_tn_quant_dense_f16(sycl::queue& q, int type, const uint16_t* X, const void* W_blocks, float* Y,
                             int64_t T, int64_t N, int64_t K, int64_t ldy, float alpha);

}  // namespace strata::prefill::xmxd
