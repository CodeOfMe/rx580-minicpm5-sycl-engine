// include/strata/sycl_vec_load.hpp - aligned vector loads that survive the SYCL -> clspv -> ACO pipeline.
//
// The SYCL front-end (and clspv) split a sycl::vec pointer load into one scalar load per component as soon as
// only components are used, so the IR contains four 32-bit loads at stride 16 bytes per lane.  A volatile load
// of a Clang ext_vector_type keeps the whole 4-element (or 2-element) load intact: clspv emits one
// OpLoad <4 x i32> Aligned 16 and the RX 580 backend emits a single flat_load_dwordx4 (or dwordx2) instruction.
// The caller guarantees the pointer's alignment; out-of-bounds/page safety is the same as the scalar load it
// replaces.
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

#if defined(__clang__)
typedef int strata_v4i __attribute__((ext_vector_type(4)));
typedef unsigned int strata_v4u __attribute__((ext_vector_type(4)));
typedef float strata_v4f __attribute__((ext_vector_type(4)));
typedef int strata_v2i __attribute__((ext_vector_type(2)));
typedef unsigned int strata_v2u __attribute__((ext_vector_type(2)));
#endif

namespace strata {
namespace detail {

__attribute__((always_inline)) inline strata_v4i load_v4i_raw16(const void* p) {
#if defined(__clang__)
    const volatile strata_v4i* q = reinterpret_cast<const volatile strata_v4i*>(__builtin_assume_aligned(p, 16));
    return *q;
#else
    strata_v4i v;
    const int* s = reinterpret_cast<const int*>(p);
    v[0] = s[0]; v[1] = s[1]; v[2] = s[2]; v[3] = s[3];
    return v;
#endif
}

__attribute__((always_inline)) inline strata_v4u load_v4u_raw16(const void* p) {
#if defined(__clang__)
    const volatile strata_v4u* q = reinterpret_cast<const volatile strata_v4u*>(__builtin_assume_aligned(p, 16));
    return *q;
#else
    strata_v4u v;
    const unsigned* s = reinterpret_cast<const unsigned*>(p);
    v[0] = s[0]; v[1] = s[1]; v[2] = s[2]; v[3] = s[3];
    return v;
#endif
}

// 4-byte aligned 32-bit load. The address round-trip through uintptr_t keeps clspv from seeing the load as
// a bitcast through the (often 2-byte-aligned) struct pointer that produced the address: its pointer-bitcast
// pass otherwise splits every such i32 load into two i16 loads with separate 64-bit address arithmetic.
__attribute__((always_inline)) inline int load_i32_aligned4(const void* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3);
    const int* q = reinterpret_cast<const int*>(a);
    return *q;
}

__attribute__((always_inline)) inline sycl::int4 load_int4_aligned16(const void* p) {
    const strata_v4i v = load_v4i_raw16(p);
    return sycl::int4((int) v[0], (int) v[1], (int) v[2], (int) v[3]);
}

__attribute__((always_inline)) inline sycl::uint4 load_uint4_aligned16(const void* p) {
    const strata_v4u v = load_v4u_raw16(p);
    return sycl::uint4((uint32_t) v[0], (uint32_t) v[1], (uint32_t) v[2], (uint32_t) v[3]);
}

__attribute__((always_inline)) inline sycl::float4 load_float4_aligned16(const void* p) {
#if defined(__clang__)
    const volatile strata_v4f* q = reinterpret_cast<const volatile strata_v4f*>(__builtin_assume_aligned(p, 16));
    const strata_v4f v = *q;
    return sycl::float4(v[0], v[1], v[2], v[3]);
#else
    const float* s = reinterpret_cast<const float*>(p);
    return sycl::float4(s[0], s[1], s[2], s[3]);
#endif
}

__attribute__((always_inline)) inline strata_v2u load_v2u_raw8(const void* p) {
#if defined(__clang__)
    const volatile strata_v2u* q = reinterpret_cast<const volatile strata_v2u*>(__builtin_assume_aligned(p, 8));
    return *q;
#else
    strata_v2u v;
    const unsigned* s = reinterpret_cast<const unsigned*>(p);
    v[0] = s[0]; v[1] = s[1];
    return v;
#endif
}

__attribute__((always_inline)) inline sycl::uint2 load_uint2_aligned8(const void* p) {
    const strata_v2u v = load_v2u_raw8(p);
    return sycl::uint2((uint32_t) v[0], (uint32_t) v[1]);
}

// 16 bytes from an 8-byte-aligned address as four 32-bit words: two dwordx2 vector loads instead of four dword loads.
__attribute__((always_inline)) inline void load_u32x4_a8(const void* p, uint32_t& w0, uint32_t& w1, uint32_t& w2,
                                                         uint32_t& w3) {
    const strata_v2u lo = load_v2u_raw8(p);
    const strata_v2u hi = load_v2u_raw8(reinterpret_cast<const uint8_t*>(p) + 8);
    w0 = (uint32_t) lo[0]; w1 = (uint32_t) lo[1];
    w2 = (uint32_t) hi[0]; w3 = (uint32_t) hi[1];
}

// 16 bytes from a 2-byte-aligned address, via two 16-byte aligned vector loads (page-safe: an aligned 16-byte
// chunk never straddles a page, and the second chunk is only read when the address is unaligned).
__attribute__((always_inline)) inline sycl::int4 load_int4_a2(const void* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uintptr_t base = a & ~uintptr_t(15);
    const int k = int(a >> 2) & 3;
    const bool half = (a & 2) != 0;
    const strata_v4i lo = load_v4i_raw16(reinterpret_cast<const void*>(base));
    const strata_v4i hi = (a & 15) ? load_v4i_raw16(reinterpret_cast<const void*>(base + 16)) : lo;
    const uint32_t d[8] = {(uint32_t) lo[0], (uint32_t) lo[1], (uint32_t) lo[2], (uint32_t) lo[3],
                           (uint32_t) hi[0], (uint32_t) hi[1], (uint32_t) hi[2], (uint32_t) hi[3]};
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 5; ++i)
        w[i] = k == 0 ? d[i] : k == 1 ? d[i + 1] : k == 2 ? d[i + 2] : d[(i + 3) & 7];
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = half ? ((w[i] >> 16) | (w[i + 1] << 16)) : w[i];
    return sycl::int4((int) o[0], (int) o[1], (int) o[2], (int) o[3]);
}

}  // namespace detail
}  // namespace strata
