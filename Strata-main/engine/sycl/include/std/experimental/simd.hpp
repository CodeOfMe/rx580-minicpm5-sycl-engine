// RX580 port stub — std::experimental::simd (the SIMD TS header).
//
// dpclang-6 does not ship it, but the Intel ESIMD headers include it and name a few of
// its types in alias templates and SFINAE constraints that are never instantiated on a
// non-Intel device (the ESIMD simd class itself is detail::simd_obj_impl, independent of
// this). Declaration-level stubs are enough to let those headers parse.
#pragma once

#include <cstddef>
#include <cstdint>

namespace std {
namespace experimental {

// Storage-kind tag used by the abi template below (only named, never instantiated here).
enum class _StorageKind { _VecExt, _MemExt, _PtrExt };

// The abi tag: __simd_abi<StorageKind, N>. Named inside alias templates only.
template <_StorageKind Kind, int N>
struct __simd_abi;

namespace simd_abi {
// max_fixed_size<T> guards a conversion constructor that no non-Intel path instantiates;
// a generous constant keeps any SFINAE check that does run satisfied.
template <class T>
inline constexpr int max_fixed_size = 64;
} // namespace simd_abi

// The simd / simd_mask objects: named inside alias templates only.
template <class T, class Abi>
struct simd;

template <class T, class Abi>
struct simd_mask;

} // namespace experimental
} // namespace std
