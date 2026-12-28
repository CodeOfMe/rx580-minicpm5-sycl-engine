// include/strata/sycl_math.hpp - the SYCL port's device math that dpct emulates but the hardware has.
#pragma once
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>

#if defined(__SYCL_DEVICE_ONLY__)
// clspv recognises the packed 4x8-bit OpenCL integer-dot builtins and emits SPIR-V OpSDot. On the RX 580
// (no hardware dp4a) ACO lowers OpSDot to 4x v_mul_i32_i24_sdwa + 3x v_add, replacing the much longer
// byte-extract / shift / multiply expansion of the portable emulation. Declaring the builtin here keeps the
// call intact in the SYCL device IR (host compilation uses the portable fallback below).
extern "C" {
SYCL_EXTERNAL int dot_4x8packed_ss_int(unsigned int, unsigned int);
}
#endif

namespace strata {
namespace detail {
__dpct_inline__ int32_t dp4a_sdot(int32_t a, int32_t b, int32_t c) {
#if defined(__SYCL_DEVICE_ONLY__)
    const uint32_t d = (uint32_t) dot_4x8packed_ss_int((uint32_t) a, (uint32_t) b);
    return (int32_t) (d + (uint32_t) c);
#else
    return dpct::dp4a(a, b, c);
#endif
}
}  // namespace detail

// CUDA's __dp4a(int, int, int): four signed byte products summed into c. One place to change it: the byte
// unpack + multiply-add form is what IGC pattern-matches into the DP4A instruction (sycl::ext::oneapi::dot_acc is
// the same emulation and its header defines non-inline functions, which breaks the link across TUs).
template <typename A, typename B, typename C>
inline int32_t dp4a(A a, B b, C c) {
    return detail::dp4a_sdot((int32_t) a, (int32_t) b, (int32_t) c);
}
}  // namespace strata

namespace strata {
// The accumulator of the sampler's top_p / temperature tail (exp, sum, cumulative scan over the <= 64 kept logits).  FP64 is
// emulated on an Arc Alchemist (an A750: the tail of one row costs ~450 us against 20 us in float, which made sampled
// decode ~40% slower than greedy) and is not hardware on any Arc.  Float is the default; -DSTRATA_SYCL_SAMPLER_FP64=1
// keeps the reference's double.
#if defined(STRATA_SYCL_SAMPLER_FP64) && STRATA_SYCL_SAMPLER_FP64
using samp_acc_t = double;
#else
using samp_acc_t = float;
#endif
}  // namespace strata
