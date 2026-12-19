#pragma once
/// @file query.simd.hpp
/// @brief Architecture-neutral selector for the single-query SIMD backend.
/// @date 2026-12-19
/// @copyright Copyright (c) 2026
///
/// Included by query.hpp when KD3_USE_SIMD_QUERY is defined. Registers the
/// available SIMD backend (x86 AVX2/AVX-512, AArch64 NEON) and defines
/// KD3_SIMD_QUERY_AVAILABLE when a backend was selected. Other targets keep the
/// scalar KdTreeView path untouched.

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) \
    && defined(__has_include)
#  if __has_include("query.avx.hpp")
#    include "query.avx.hpp"
#    define KD3_SIMD_QUERY_AVAILABLE 1
#  endif
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__has_include)
#  if __has_include("query.neon.hpp")
#    include "query.neon.hpp"
#    define KD3_SIMD_QUERY_AVAILABLE 1
#  endif
#endif
