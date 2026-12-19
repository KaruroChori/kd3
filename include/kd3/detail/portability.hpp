#pragma once
/// @file detail/portability.hpp
/// @brief Freestanding / device compatibility layer for query.hpp.
///
/// `query.hpp` is deliberately free of kd3's builder (no allocations, no
/// OpenMP, no containers), which makes it the only header a device-side
/// translation unit needs. What it *does* use from the standard library is a
/// handful of small utilities:
///
///   - std::span / std::expected / std::unexpected  (no freestanding equivalent
///     in libstdc++, and <array> is unusable on the SPIR-V target because of a
///     variable-length-array construct in <bits/stl_construct.h>)
///   - std::min / std::max / std::push_heap / std::sort

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

// Host/device annotation for the CUDA device path. It expands to nothing on
// every other compiler, so hosted builds and mangled names are unchanged.
#if defined(__CUDACC__)
#  define KD3_HD __host__ __device__
#else
#  define KD3_HD
#endif


#if defined(__has_include)
#  if __has_include(<version>)
#    include <version>
#  endif
#endif

// -ffreestanding sets __STDC_HOSTED__ to 0. Allow an explicit override for
// hosted targets that still want the device view (e.g. host-side testing of
// the device code path).
#if defined(KD3_DEVICE)
// respect an explicit 0/1 from the user
#elif defined(__STDC_HOSTED__) && __STDC_HOSTED__ == 0
#  define KD3_DEVICE 1
#else
#  define KD3_DEVICE 0
#endif

#if !KD3_DEVICE
#  include <algorithm>
#  include <array>
#  include <expected>
#  include <span>
#endif

#if KD3_DEVICE && !defined(KD3_DEVICE_ADDRESS_SPACE)
#  define KD3_DEVICE_ADDRESS_SPACE 1
#endif

namespace kd3 {
namespace detail {

// ---------------------------------------------------------------------------
// Shared by both builds.
// ---------------------------------------------------------------------------

/// @brief Sort for short ranges (insertion sort).
///
/// Deliberately not a general-purpose sort: it is O(n^2) but branch-light and
/// allocation-free, which is what the k-NN heap (a handful of elements) wants.
/// Shared by host and device so both sides behave identically.
template <class It>
constexpr void sort_small(It first, It last) {
    if (first == last) return;  // an empty range must not form first + 1
    for (It i = first + 1; i != last; ++i) {
        auto key = *i;
        It j = i;
        while (j != first && key < *(j - 1)) {
            *j = *(j - 1);
            --j;
        }
        *j = key;
    }
}

// ---------------------------------------------------------------------------
// Hosted build: identical to the standard library.
// ---------------------------------------------------------------------------
#if !KD3_DEVICE

template <class T>
using span = std::span<T>;

template <class T, std::size_t N>
using array = std::array<T, N>;

template <class T, class E>
using expected = std::expected<T, E>;

using std::unexpected;

using std::nth_element;
using std::sort;

template <class It>
inline void sift_up(It first, It last) { std::push_heap(first, last); }

template <class T>
constexpr T min(T a, T b) noexcept { return a < b ? a : b; }

template <class T>
constexpr T max(T a, T b) noexcept { return a < b ? b : a; }

// ---------------------------------------------------------------------------
// Freestanding / device build.
// ---------------------------------------------------------------------------
#else

/// @brief Pointer to `T` held in the configured device address space.
///
/// Address space 0 is spelled as a plain pointer on purpose: it keeps the
/// device code path unit-testable on the host, and avoids the surprising type
/// identity rules of an explicit `address_space(0)`.
#if KD3_DEVICE_ADDRESS_SPACE == 0
template <class T>
using device_ptr = T*;
template <class T>
using device_ref = T&;
#else
template <class T>
using device_ptr = T __attribute__((address_space(KD3_DEVICE_ADDRESS_SPACE))) *;
template <class T>
using device_ref = T&;
#endif

/// @brief Non-owning view over device memory (std::span replacement).
template <class T>
struct span {
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using pointer = device_ptr<T>;
    using iterator = pointer;
    using size_type = std::size_t;

    constexpr span() noexcept = default;
    constexpr span(pointer p, size_type n) noexcept : ptr_(p), len_(n) {}

    constexpr pointer data() const noexcept { return ptr_; }
    constexpr size_type size() const noexcept { return len_; }
    constexpr bool empty() const noexcept { return len_ == 0; }

    constexpr device_ref<T> operator[](size_type i) const noexcept { return ptr_[i]; }
    constexpr device_ref<T> front() const noexcept { return ptr_[0]; }
    constexpr device_ref<T> back() const noexcept { return ptr_[len_ - 1]; }

    constexpr iterator begin() const noexcept { return ptr_; }
    constexpr iterator end() const noexcept { return ptr_ + len_; }

    constexpr span subspan(size_type off, size_type n) const noexcept {
        return span{ptr_ + off, n};
    }

private:
    pointer ptr_ = nullptr;
    size_type len_ = 0;
};

/// @brief Fixed-size array (std::array replacement).
template <class T, std::size_t N>
struct array {
    T v[N];

    constexpr T& operator[](std::size_t i) noexcept { return v[i]; }
    constexpr const T& operator[](std::size_t i) const noexcept { return v[i]; }
    constexpr std::size_t size() const noexcept { return N; }
    constexpr T* data() noexcept { return v; }
    constexpr const T* data() const noexcept { return v; }
    constexpr T* begin() noexcept { return v; }
    constexpr T* end() noexcept { return v + N; }
    constexpr const T* begin() const noexcept { return v; }
    constexpr const T* end() const noexcept { return v + N; }
};

/// @brief Tag type carrying an error value (std::unexpected replacement).
template <class E>
struct unexpected {
    E e;
};

template <class E>
unexpected(E) -> unexpected<E>;

/// @brief Minimal std::expected replacement.
///
/// Stores both alternatives; the whole point is to keep the query API source
/// compatible, not to be as compact as the real thing.
template <class T, class E>
struct expected {
    T value_{};
    E error_{};
    bool ok_ = true;

    constexpr expected() noexcept = default;
    constexpr expected(T v) noexcept : value_(v), ok_(true) {}
    constexpr expected(unexpected<E> u) noexcept : error_(u.e), ok_(false) {}

    constexpr bool has_value() const noexcept { return ok_; }
    constexpr explicit operator bool() const noexcept { return ok_; }

    constexpr T& value() noexcept { return value_; }
    constexpr const T& value() const noexcept { return value_; }
    constexpr E error() const noexcept { return error_; }

    constexpr T& operator*() noexcept { return value_; }
    constexpr const T& operator*() const noexcept { return value_; }
    constexpr T* operator->() noexcept { return &value_; }
    constexpr const T* operator->() const noexcept { return &value_; }
};

template <class It>
constexpr void sift_up(It first, It last) {
    using diff_t = decltype(last - first);
    diff_t hole = (last - first) - 1;
    if (hole <= 0) return;
    auto value = *(first + hole);
    while (hole > 0) {
        diff_t parent = (hole - 1) / 2;
        if (!(*(first + parent) < value)) break;
        *(first + hole) = *(first + parent);
        hole = parent;
    }
    *(first + hole) = value;
}

/// @brief Max-heap sift-down over device-resident iterators.
template <class It>
constexpr void sift_down(It first, std::ptrdiff_t len, std::ptrdiff_t hole) {
    auto value = *(first + hole);
    while (true) {
        std::ptrdiff_t child = 2 * hole + 1;
        if (child >= len) break;
        if (child + 1 < len && *(first + child) < *(first + child + 1)) ++child;
        if (!(value < *(first + child))) break;
        *(first + hole) = *(first + child);
        hole = child;
    }
    *(first + hole) = value;
}

/// @brief In-place heapsort (std::sort replacement, O(n log n) worst case).
///
/// A shim must not silently be quadratic: `sort` is used on the k-NN heap, but
/// nothing stops a caller from passing a large range.
template <class It>
constexpr void sort(It first, It last) {
    std::ptrdiff_t len = last - first;
    if (len < 2) return;
    for (std::ptrdiff_t i = len / 2; i-- > 0;) sift_down(first, len, i);
    for (std::ptrdiff_t i = len - 1; i > 0; --i) {
        auto tmp = *first;
        *first = *(first + i);
        *(first + i) = tmp;
        sift_down(first, i, 0);
    }
}

/// @brief Quickselect (std::nth_element replacement).
///
/// Median-of-three pivot with a Lomuto partition, in-place, average O(n). Only
/// the arrangement guarantees of the standard algorithm are honoured: every
/// element before `nth` compares less-or-equal to it, every element after
/// compares greater-or-equal. Each step strictly shrinks the range, so it
/// always terminates.
template <class It>
constexpr void swap_values(It a, It b) {
    auto tmp = *a;
    *a = *b;
    *b = tmp;
}

template <class It>
constexpr It partition_last(It first, It last) {
    auto pivot = *(last - 1);
    It i = first;
    for (It j = first; j != last - 1; ++j) {
        if (*j < pivot) {
            swap_values(i, j);
            ++i;
        }
    }
    swap_values(i, last - 1);
    return i;
}

template <class It>
constexpr void nth_element(It first, It nth, It last) {
    while (last - first > 1) {
        It mid = first + (last - first) / 2;
        if (*(last - 1) < *mid) swap_values(mid, last - 1);
        if (*first < *mid) swap_values(first, mid);
        if (*(last - 1) < *mid) swap_values(mid, last - 1);

        It p = partition_last(first, last);
        if (nth < p) last = p;
        else if (nth > p) first = p + 1;
        else return;
    }
}

template <class T>
constexpr T min(T a, T b) noexcept { return a < b ? a : b; }

template <class T>
constexpr T max(T a, T b) noexcept { return a < b ? b : a; }

#endif  // KD3_DEVICE

}  // namespace detail
}  // namespace kd3
