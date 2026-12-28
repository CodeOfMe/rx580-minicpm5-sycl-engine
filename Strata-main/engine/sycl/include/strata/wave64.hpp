#pragma once
// RX 580 (POLARIS10) port — wave64 partition masks.
//
// The hardware sub-group size on RX 580 is 64 lanes; these kernels were written for a
// 32-lane sub-group (every sycl::reqd_sub_group_size(32) was removed for this port).
// A raw sycl::shift_group_left from lane 16 by 16 reads lane 32 — the *other* logical
// warp inside the same hardware wave — so a 32-wide tree reduction silently mixes the
// two partitions. These wrappers restore the 32-partition semantics the kernels expect:
// when the source lane falls outside the caller's own 32-lane partition, the value
// stays the caller's own (the same rule the dpct masked wrappers apply).
//
// permute_group_by_xor is NOT affected: a mask below 32 only flips low bits, so the
// source lane always stays inside the same 32-lane partition on a 64-lane wave.

#include <sycl/sycl.hpp>

#if defined(__dpct_inline__)
#define STRATA_W64_INLINE __dpct_inline__
#else
#define STRATA_W64_INLINE inline
#endif

namespace strata {
namespace wave64 {

template <typename T>
STRATA_W64_INLINE T shift_left_32(sycl::sub_group sg, T v, unsigned delta) {
    const unsigned src = (sg.get_local_linear_id() & 31u) + delta;  // source lane inside the partition
    T r = sycl::shift_group_left(sg, v, delta);                     // uniform read of lane id+delta
    if (src >= 32u) r = v;                                          // partition boundary (or past the wave): keep own value
    return r;
}

template <typename T>
STRATA_W64_INLINE T shift_right_32(sycl::sub_group sg, T v, unsigned delta) {
    T r = sycl::shift_group_right(sg, v, delta);                    // uniform read of lane id-delta
    if ((sg.get_local_linear_id() & 31u) < delta) r = v;            // the source would fall outside the partition: keep own value
    return r;
}

} // namespace wave64
} // namespace strata