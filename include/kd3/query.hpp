#pragma once 
/// @file query.hpp
/// @author karurochari
/// @brief Offloadable & embedded-friendly side of the kd3 library, without memory allocations.
/// @date 2026-05-04
/// 
/// @copyright Copyright (c) 2026

#include <limits>
#include <cstddef>
#include <cstdint>
#include <bit>
#include <concepts>
#include <type_traits>
#include "version.h"
#include "detail/portability.hpp"

#if defined(__has_include)
#  if __has_include(<version>)
#    include <version>
#  endif
#  if defined(__cpp_lib_simd) && __has_include(<simd>)
#    include <simd>
#    define KD3_HAS_STD_SIMD 1
#  elif defined(__cpp_lib_experimental_simd) && __has_include(<experimental/simd>)
#    include <experimental/simd>
#    define KD3_HAS_STD_EXPERIMENTAL_SIMD 1
#  elif defined(KD3_USE_EXPERIMENTAL_SIMD) && __has_include(<experimental/simd>)
#    include <experimental/simd>
#    define KD3_HAS_STD_EXPERIMENTAL_SIMD 1
#  endif
#endif

#if defined(__CUDACC__)
  #define KD3_INLINE __host__ __device__ inline
#elif defined(_MSC_VER)
  #define KD3_INLINE inline __forceinline
#elif defined(__GNUC__) || defined(__clang__)
  #define KD3_INLINE inline __attribute__((always_inline))
#else
  #define KD3_INLINE inline
#endif

namespace kd3 {


using detail::sort;
using detail::nth_element;
using default_scalar_t = float;

namespace detail {

/// @brief ISA-derived SIMD width used when std::simd is unavailable.
constexpr std::size_t fallback_simd_parallelism() noexcept {
#if defined(__AVX512F__)
    return 16;
#elif defined(__AVX2__) || defined(__AVX__)
    return 8;
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    return 4;
#elif defined(__SSE4_2__) || defined(__SSE2__)
    return 4;
#else
    return 1;
#endif
}

#if defined(KD3_HAS_STD_SIMD)
/// @brief Width of std::native_simd<T>, or 0 when the type is unavailable.
template <class T, class = void>
struct std_native_simd_width : std::integral_constant<std::size_t, 0> {};
template <class T>
struct std_native_simd_width<T, std::void_t<decltype(std::native_simd<T>::size())>>
    : std::integral_constant<std::size_t, std::native_simd<T>::size()> {};
#endif

#if defined(KD3_HAS_STD_EXPERIMENTAL_SIMD)
/// @brief Width of std::experimental::native_simd<T>, or 0 when unavailable.
template <class T, class = void>
struct exp_native_simd_width : std::integral_constant<std::size_t, 0> {};
template <class T>
struct exp_native_simd_width<T,
    std::void_t<decltype(std::experimental::native_simd<T>::size())>>
    : std::integral_constant<std::size_t, std::experimental::native_simd<T>::size()> {};
#endif

/// @brief Natural SIMD width: std::simd when advertised, else compiler ISA macros.
constexpr std::size_t detect_simd_parallelism() noexcept {
#if defined(KD3_HAS_STD_SIMD)
    constexpr auto w = std_native_simd_width<default_scalar_t>::value;
    if constexpr (w > 0) return w;
    else return fallback_simd_parallelism();
#elif defined(KD3_HAS_STD_EXPERIMENTAL_SIMD)
    constexpr auto w = exp_native_simd_width<default_scalar_t>::value;
    if constexpr (w > 0) return w;
    else return fallback_simd_parallelism();
#else
    return fallback_simd_parallelism();
#endif
}

}  // namespace detail

namespace detail {

/// Predicate used as default by the unfiltered query entry points.
inline constexpr auto accept_all =
    [](auto&&, const auto&) constexpr noexcept { return true; };

using accept_all_t = std::remove_cvref_t<decltype(accept_all)>;

template <class T>
concept accept_all_predicate = std::same_as<std::remove_cvref_t<T>, accept_all_t>;

/// @brief Optional per-leaf payload storage with no footprint when disabled.
///
/// The enabled specialization keeps the original contiguous payload array, so
/// bucket layout and device buffers are unchanged. The disabled specialization
/// is empty and only provides a safety fallback for discarded/dead accesses.
template <bool Enabled, class T, size_t N>
struct payload_ids {
    constexpr T operator[](size_t) const noexcept { return std::numeric_limits<T>::max(); }
    constexpr T operator[](size_t) noexcept { return std::numeric_limits<T>::max(); }
};

template <class T, size_t N>
struct payload_ids<true, T, N> {
    T ids[N];

    constexpr T& operator[](size_t i) noexcept { return ids[i]; }
    constexpr const T& operator[](size_t i) const noexcept { return ids[i]; }
};

}  // namespace detail

template<typename Scalar, size_t Dims = 3, typename Distance=float, typename Payload=uint32_t>
struct limits{
    using scalar_t = Scalar;
    using distance_t = Distance;
    using payload_t = Payload;
    static constexpr size_t D = Dims;
    using point_t = detail::array<scalar_t, D>;

    template<typename T>
    constexpr static T INF_v(){
        if constexpr (std::is_same_v<T,int32_t>){return 2147483647;}    //Not used
        else if constexpr (std::is_same_v<T,int16_t>){return 32767;}    //Not used
        else if constexpr (std::is_same_v<T,int8_t>){return 127;}       //Not used
        else if constexpr (std::is_same_v<T,float>){return 1e15f;}
        else return std::numeric_limits<T>::max() / 2; // Generic fallback
    }

    template<typename T>
    constexpr static T INF2_v(){
        if constexpr (std::is_same_v<T,int32_t>){return 2147483647;}
        else if constexpr (std::is_same_v<T,int16_t>){return 32767;}
        else if constexpr (std::is_same_v<T,int8_t>){return 127;}
        else if constexpr (std::is_same_v<T,float>){return 1e29f;}
        else return std::numeric_limits<T>::max() / 2; // Generic fallback
    }

    template<typename T>
    constexpr static T INF_IDX_v(){
        return std::numeric_limits<T>::max();
    }

    /// @brief Absolute tolerance used by the ray query when the ray has no radius.
    ///
    /// Compared against a squared distance, so it is a squared-distance epsilon.
    /// Parameterized per scalar type the same way as INF/INF2.
    template<typename T>
    constexpr static T EPS_v(){
        if constexpr (std::is_same_v<T,double>) return 1e-12;
        else if constexpr (std::is_same_v<T,float>) return 1e-5f;
        else if constexpr (std::is_floating_point_v<T>) return static_cast<T>(1e-5);
        else return T{};  // Integers have no epsilon; exact match only.
    }
    
    /// @brief D-dimensional point structure used for building the tree.
    struct FatPoint {
        point_t coords;
        payload_t payload_id;
    };

    /// @brief Information for ray hits.
    struct RayHit {
        distance_t t;
        payload_t payload_id;
    };

    /// @brief Represents a nearest neighbor search result.
    struct KnnResult {
        distance_t dist_sq;
        payload_t payload_id;
        KD3_HD bool operator<(const KnnResult& o) const { return dist_sq < o.dist_sq; }
    };

    /// @brief Outcome of a buffered range query.
    ///
    /// `matches` is the total number of points in the region, regardless of the
    /// caller buffer size. `written` is `min(matches, buffer.size())`, so a
    /// truncated result is always detectable (`written < matches`).
    struct RangeResult {
        size_t matches;
        size_t written;
    };

    constexpr static scalar_t INF = INF_v<scalar_t>();
    constexpr static distance_t INF2 = INF2_v<distance_t>();
    constexpr static payload_t INF_IDX = INF_IDX_v<payload_t>();
    constexpr static scalar_t EPS = EPS_v<scalar_t>();

    [[deprecated("kd3: integer Scalar with has_payload==NONE cannot filter padding; "
                 "boundary distance queries may be wrong. Use has_payload==INDEX.")]]
    constexpr static void warn_integer_without_payload() noexcept {}
};

struct cfg_t{
#ifndef KD3_SIMD_PARALLELISM
    constexpr static size_t simd_parallelism = detail::detect_simd_parallelism();
#else
    constexpr static  size_t simd_parallelism = KD3_SIMD_PARALLELISM;
    #undef KD3_SIMD_PARALLELISM
#endif
    /// Minimum traversal stack. Must be >= ceil(log2(2*B-1)) + 1 for the
    /// largest tree you build (B = ceil(n / leaf_size)); too small a value can
    /// overflow the query stack.
    size_t max_stack_depth = 48*2;
    size_t thres_thread = 10'000;
    size_t leaf_size = simd_parallelism*4;
    enum has_payload_t{NONE, INDEX} has_payload= has_payload_t::INDEX;
    /// Store a tight AABB per subtree at build time, so far-from-data queries can
    /// discard whole subtrees with one point-to-box test instead of plane tests only.
    /// Default enabled.
    bool has_aabb = true;
    /// Width (in floats) for the hand-written SIMD query view: 0 = native, else 8/16.
    size_t vector_width = 0;
    /// Width of the traversal's index/stack values.
    /// `size_t` behaviour everywhere, or 32 to force the compact form.
    size_t index_bits = (KD3_DEVICE || sizeof(size_t) < 8) ? 32 : 64;
};

namespace detail {

/// @brief Compile-time validation shared by KdTree and KdTreeView.
template <cfg_t Cfg, class Limits>
inline constexpr bool valid_cfg = [] {
    static_assert(Cfg.leaf_size > 0, "kd3: cfg.leaf_size must be greater than 0");
    static_assert(Cfg.max_stack_depth >= 8,
                  "kd3: cfg.max_stack_depth is too small; increase it for large trees");
    static_assert(Limits::D >= 1, "kd3: Limits::D must be at least 1");
    static_assert(Cfg.vector_width == 0 || Cfg.vector_width == 8
                      || Cfg.vector_width == 16,
                  "kd3: cfg.vector_width must be 0 (native), 8, or 16");
    static_assert(Cfg.simd_parallelism > 0, "kd3: cfg.simd_parallelism must be > 0");
    static_assert(Cfg.index_bits == 32 || Cfg.index_bits == 64,
                  "kd3: cfg.index_bits must be 32 or 64");
    return true;
}();

/// @brief Axis-aligned hyper-box region for range queries.
///
/// Inclusive on every axis: a point is contained when `bmin[d] <= p[d] <= bmax[d]`.
template <class Limits>
struct BoxRegion {
    using scalar_t = typename Limits::scalar_t;
    using distance_t = typename Limits::distance_t;
    using point_t = typename Limits::point_t;

    point_t bmin;
    point_t bmax;

    KD3_INLINE bool empty() const noexcept {
        for (size_t d = 0; d < Limits::D; ++d)
            if (bmin[d] > bmax[d]) return true;
        return false;
    }

    KD3_INLINE bool contains(const point_t& p) const noexcept {
        bool inside = true;
        for (size_t d = 0; d < Limits::D; ++d)
            inside = inside & (p[d] >= bmin[d]) & (p[d] <= bmax[d]);
        return inside;
    }

    /// @brief SoA leaf filter: mark every point of the bucket inside the box.
    ///
    /// Branchless per axis (bitwise `&`, no early exits) so the compiler can
    /// vectorise across the leaf's points, matching the sphere leaf path.
    template <size_t N, class Bucket>
    KD3_INLINE void mark(const Bucket& b, bool (&ok)[N]) const noexcept {
        for (size_t i = 0; i < N; ++i) ok[i] = true;
        for (size_t d = 0; d < Limits::D; ++d) {
            const scalar_t lo = bmin[d];
            const scalar_t hi = bmax[d];
            for (size_t i = 0; i < N; ++i)
                ok[i] = ok[i] & (b.coords[d][i] >= lo) & (b.coords[d][i] <= hi);
        }
    }

    template <class NodeBox>
    KD3_INLINE bool intersects(const NodeBox& b) const noexcept {
        for (size_t d = 0; d < Limits::D; ++d)
            if (bmax[d] < b.minc[d] || bmin[d] > b.maxc[d]) return false;
        return true;
    }

    KD3_INLINE distance_t bounds_lo(size_t d) const noexcept {
        return static_cast<distance_t>(bmin[d]);
    }
    KD3_INLINE distance_t bounds_hi(size_t d) const noexcept {
        return static_cast<distance_t>(bmax[d]);
    }
};

/// @brief Euclidean hyper-sphere region for range queries.
///
/// Inclusive boundary: a point is contained when `||p - center||^2 <= radius^2`.
/// Subtree pruning uses the exact sphere-vs-AABB distance, not the sphere's
/// bounding box, so this is strictly tighter than a box filter over the AABB.
template <class Limits>
struct SphereRegion {
    using scalar_t = typename Limits::scalar_t;
    using distance_t = typename Limits::distance_t;
    using point_t = typename Limits::point_t;

    point_t center;
    scalar_t radius;
    distance_t radius_sq;

    KD3_INLINE bool empty() const noexcept { return radius < scalar_t{}; }

    KD3_INLINE bool contains(const point_t& p) const noexcept {
        distance_t total = {};
        for (size_t d = 0; d < Limits::D; ++d) {
            const distance_t diff =
                static_cast<distance_t>(p[d]) - static_cast<distance_t>(center[d]);
            total += diff * diff;
        }
        return total <= radius_sq;
    }

    /// @brief SoA leaf filter: squared distance per point, then threshold.
    ///
    /// Axis-major accumulation over the bucket, mirroring the k-NN leaf scan.
    template <size_t N, class Bucket>
    KD3_INLINE void mark(const Bucket& b, bool (&ok)[N]) const noexcept {
        distance_t dists[N] = {};
        for (size_t d = 0; d < Limits::D; ++d) {
            const distance_t c = static_cast<distance_t>(center[d]);
            for (size_t i = 0; i < N; ++i) {
                const distance_t diff = static_cast<distance_t>(b.coords[d][i]) - c;
                dists[i] += diff * diff;
            }
        }
        for (size_t i = 0; i < N; ++i) ok[i] = dists[i] <= radius_sq;
    }

    template <class NodeBox>
    KD3_INLINE bool intersects(const NodeBox& b) const noexcept {
        distance_t total = {};
        for (size_t d = 0; d < Limits::D; ++d) {
            const distance_t v = static_cast<distance_t>(center[d]);
            const distance_t diff =
                max(max(static_cast<distance_t>(b.minc[d]) - v,
                        v - static_cast<distance_t>(b.maxc[d])),
                    distance_t{});
            total += diff * diff;
        }
        return total <= radius_sq;
    }

    KD3_INLINE distance_t bounds_lo(size_t d) const noexcept {
        return static_cast<distance_t>(center[d]) - static_cast<distance_t>(radius);
    }
    KD3_INLINE distance_t bounds_hi(size_t d) const noexcept {
        return static_cast<distance_t>(center[d]) + static_cast<distance_t>(radius);
    }
};

}  // namespace detail

/// @brief Non-owning view of a kd-tree, capable of querying and device offload.
/// 
/// This class consists only of spans, making it trivially copyable and safe to 
/// map to device memory (e.g., via OpenMP target offload) for parallel queries.
/// 
/// @tparam Limits picking types for its content.
/// @tparam _cfg configuration flags and constants
template <typename Limits=limits<default_scalar_t>, cfg_t _cfg = cfg_t{}>
class KdTreeView {
public:
    using limits_t = Limits;
    using scalar_t = Limits::scalar_t;
    using distance_t = Limits::distance_t;
    using payload_t = Limits::payload_t;
    using point_t = Limits::point_t;
    using RayHit = Limits::RayHit;
    using FatPoint = Limits::FatPoint;
    using KnnResult = Limits::KnnResult;
    using RangeResult = Limits::RangeResult;

    constexpr static cfg_t cfg = _cfg;
    static_assert(detail::valid_cfg<_cfg, Limits>);

    /// @brief Type used for node indices, stack depth and thresholds.
    using index_t = std::conditional_t<(_cfg.index_bits == 32), std::uint32_t, std::size_t>;

    // Dynamic bit-packing based on dimensions. Small trees stay compact; past
    // 256 dims an axis needs 16 bits, which still fits 4 axes per 64-bit word.
    static constexpr size_t dim_bits = []() {
        if constexpr (Limits::D <= 2) return 1;
        else if constexpr (Limits::D <= 4) return 2;
        else if constexpr (Limits::D <= 16) return 4;
        else if constexpr (Limits::D <= 256) return 8;
        else return 16;
    }();
    static_assert(Limits::D <= 65536, "kd3 supports at most 65536 dimensions");
    static constexpr size_t dim_mask = (1ULL << dim_bits) - 1;
    static constexpr size_t dims_per_word = 64 / dim_bits;

    /// @brief A bucket representing a leaf node in the kd-tree containing multiple points.
    struct LeafBucket {
        alignas(detail::min<size_t>(64, cfg.simd_parallelism*8)) scalar_t coords[Limits::D][cfg.leaf_size];
        [[no_unique_address]] detail::payload_ids<cfg.has_payload == cfg_t::has_payload_t::INDEX,
                                                  payload_t, cfg.leaf_size> ids;
    };

    /// @brief Tight axis-aligned bounding box of one subtree, indexed by node index.
    struct NodeBox {
        point_t minc;
        point_t maxc;
    };

    /// @brief Error codes for KdTree operations.
    enum struct error_t { Ok, EmptyInput, EmptyContainer, NotSupported, NotImplemented, NotFound, InsufficientStorage, OutOfMemory };

    detail::span<const scalar_t> split_vals;
    detail::span<const uint64_t> split_dims;
    detail::span<const LeafBucket> buckets;
    point_t min_root;
    point_t max_root;
    detail::span<const NodeBox> node_boxes;

    /// @brief Default constructor creating an empty view.
    KdTreeView() = default;

    /// @brief Construct a view from existing data arrays.
    ///
    /// @param vals Span of split values.
    /// @param dims Span of split dimensions (packed).
    /// @param bks Span of leaf buckets.
    /// @param min_root Root BBOX min point
    /// @param max_root Root BBOX max point
    /// @param boxes Optional per-subtree AABBs (2B-1 entries, indexed by node index).
    KD3_HD KdTreeView(detail::span<const scalar_t> vals,
               detail::span<const uint64_t> dims,
               detail::span<const LeafBucket> bks,
               point_t min_root,
               point_t max_root,
               detail::span<const NodeBox> boxes = {}
    ) : split_vals(vals), split_dims(dims), buckets(bks), min_root(min_root), max_root(max_root),
        node_boxes(boxes) {}

protected:
    /// @brief Shared 1-NN traversal used by both filtered and unfiltered queries.
    ///
    /// Filtered is the baseline; unfiltered callers pass detail::accept_all,
    /// whose checks are removed at compile time.
    template <bool WithPayload, class Accept>
    KD3_INLINE detail::expected<std::conditional_t<WithPayload, KnnResult, distance_t>, error_t>
    nn1_impl_if(const point_t target, Accept&& accept) const noexcept {
        if constexpr ((WithPayload || !detail::accept_all_predicate<Accept>)
                      && cfg.has_payload!=cfg_t::has_payload_t::INDEX)
            return detail::unexpected{error_t::NotSupported};
        if constexpr (!WithPayload && std::is_integral_v<scalar_t> && cfg.has_payload==cfg_t::has_payload_t::NONE)
            Limits::warn_integer_without_payload();
        if (buckets.empty()) [[unlikely]] return detail::unexpected{error_t::EmptyContainer};

        distance_t min_dist_sq = std::numeric_limits<distance_t>::max();
        [[maybe_unused]] payload_t best_id = {};

        struct SearchNode { index_t idx; distance_t node_min_dist_sq; };
        SearchNode stack[cfg.max_stack_depth];
        index_t stack_sz = 0;

        stack[stack_sz++] = {0, scalar_t{}};

        const index_t LEAF_THRESHOLD = static_cast<index_t>(buckets.size() - 1);
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;

        while (stack_sz > 0) {
            auto [curr, node_min_dist_sq] = stack[--stack_sz];

            if (node_min_dist_sq >= min_dist_sq) continue;

            if (curr >= LEAF_THRESHOLD) {
                index_t bucket_idx = curr - LEAF_THRESHOLD;
                const auto& b = buckets[bucket_idx];

                distance_t dists[cfg.leaf_size] = {};
                for (size_t d = 0; d < Limits::D; ++d) {
                    for (size_t i = 0; i < cfg.leaf_size; ++i) {
                        distance_t diff = target[d] - b.coords[d][i];
                        dists[i] += diff * diff;
                    }
                }

                if constexpr (detail::accept_all_predicate<Accept>) {
                    constexpr bool skip_pad = std::is_integral_v<scalar_t>
                        && cfg.has_payload == cfg_t::has_payload_t::INDEX;

                    if constexpr (skip_pad) {
                        distance_t leaf_min = std::numeric_limits<distance_t>::max();
                        for (size_t i = 0; i < cfg.leaf_size; ++i)
                            if (dists[i] < leaf_min) leaf_min = dists[i];
                        if (leaf_min >= min_dist_sq) continue;

                        for (size_t i = 0; i < cfg.leaf_size; ++i) {
                            if (b.ids[i] == Limits::INF_IDX) continue;
                            if (dists[i] < min_dist_sq) {
                                min_dist_sq = dists[i];
                                if constexpr (WithPayload) best_id = b.ids[i];
                            }
                        }
                    } else if constexpr (WithPayload
                                         && cfg.has_payload == cfg_t::has_payload_t::INDEX) {
                        distance_t leaf_min = std::numeric_limits<distance_t>::max();
                        for (size_t i = 0; i < cfg.leaf_size; ++i)
                            if (dists[i] < leaf_min) leaf_min = dists[i];

                        if (leaf_min < min_dist_sq) {
                            min_dist_sq = leaf_min;
                            for (size_t i = 0; i < cfg.leaf_size; ++i)
                                if (dists[i] == leaf_min) { best_id = b.ids[i]; break; }
                        }
                    } else {
                        for (size_t i = 0; i < cfg.leaf_size; ++i)
                            if (dists[i] < min_dist_sq) min_dist_sq = dists[i];
                    }
                } else if constexpr (cfg.has_payload == cfg_t::has_payload_t::INDEX) {
                    for (size_t i = 0; i < cfg.leaf_size; ++i) {
                        if (b.ids[i] == Limits::INF_IDX) continue;
                        if (dists[i] >= min_dist_sq) continue;
                        if (!accept(b.ids[i], target)) continue;
                        min_dist_sq = dists[i];
                        if constexpr (WithPayload) best_id = b.ids[i];
                    }
                }
                continue;
            }

            const index_t left = static_cast<index_t>(2 * curr + 1);
            const index_t right = static_cast<index_t>(2 * curr + 2);

            if (tight && min_dist_sq < Limits::INF2) {
                const distance_t dl = node_dist_sq(left, target);
                const distance_t dr = node_dist_sq(right, target);
                const index_t f = dl <= dr ? left : right;
                const index_t s = dl <= dr ? right : left;
                const distance_t df = dl <= dr ? dl : dr;
                const distance_t ds = dl <= dr ? dr : dl;
                if (ds < min_dist_sq) stack[stack_sz++] = {s, ds};
                if (df < min_dist_sq) stack[stack_sz++] = {f, df};
            } else {
                uint16_t dim = get_dim(curr);
                scalar_t split = split_vals[curr];

                distance_t axis_dist = target[dim] - split;
                distance_t axis_dist_sq = axis_dist * axis_dist;

                index_t first = (axis_dist < scalar_t{}) ? left : right;
                index_t second = (axis_dist < scalar_t{}) ? right : left;

                if (axis_dist_sq < min_dist_sq) {
                    stack[stack_sz++] = {second, axis_dist_sq};
                }
                stack[stack_sz++] = {first, distance_t{}};
            }
        }

        if (min_dist_sq >= Limits::INF2) [[unlikely]] return detail::unexpected{error_t::NotFound};

        if constexpr (WithPayload) return KnnResult{min_dist_sq, best_id};
        else return min_dist_sq;
    }

    /// @brief Squared distance between a target point and the tight box of a subtree.
    ///
    /// A valid lower bound for the distance to any point stored in that subtree.
    KD3_INLINE distance_t node_dist_sq(size_t node_idx, const point_t target) const noexcept {
        const NodeBox& b = node_boxes[node_idx];
        distance_t total = {};
        for (size_t d = 0; d < Limits::D; ++d) {
            const distance_t v = static_cast<distance_t>(target[d]);
            const distance_t diff =
                detail::max(detail::max(static_cast<distance_t>(b.minc[d]) - v,
                                  v - static_cast<distance_t>(b.maxc[d])),
                         distance_t{});
            total += diff * diff;
        }
        return total;
    }

    /// @brief Invoke a range-query sink; a `bool` return means "continue".
    template <class Sink>
    KD3_INLINE static bool invoke_sink(Sink& sink, payload_t id, const point_t& p) noexcept {
        using result_t = std::invoke_result_t<Sink&, payload_t, const point_t&>;
        if constexpr (std::is_same_v<std::remove_cvref_t<result_t>, bool>) {
            return sink(id, p);
        } else {
            sink(id, p);
            return true;
        }
    }

    /// @brief Shared range traversal for box / sphere regions.
    ///
    /// Prunes with the tight per-subtree AABB when available, else with the
    /// region bounds against the split plane. Returns the number of points
    /// reported to the sink (all matches unless the sink stopped early).
    template <class Region, class Accept, class Sink>
    KD3_INLINE detail::expected<size_t, error_t>
    range_impl(const Region& region, Accept&& accept, Sink&& sink) const noexcept {
        if constexpr (!detail::accept_all_predicate<Accept>
                      && cfg.has_payload != cfg_t::has_payload_t::INDEX)
            return detail::unexpected{error_t::NotSupported};
        if (buckets.empty()) [[unlikely]] return detail::unexpected{error_t::EmptyContainer};
        if constexpr (requires(const Region& r) { r.empty(); }) {
            if (region.empty()) return size_t{0};
        }

        size_t found = 0;
        bool stopped = false;

        struct RangeNode { index_t idx; };
        RangeNode stack[cfg.max_stack_depth];
        index_t stack_sz = 0;
        stack[stack_sz++] = {0};

        const index_t LEAF_THRESHOLD = static_cast<index_t>(buckets.size() - 1);
        bool tight = false;
        if constexpr (cfg.has_aabb)
            tight = node_boxes.size() >= 2 * buckets.size() - 1;

        while (stack_sz > 0 && !stopped) {
            const index_t curr = stack[--stack_sz].idx;

            if (tight && !region.intersects(node_boxes[curr])) continue;

            if (curr >= LEAF_THRESHOLD) {
                const index_t bucket_idx = curr - LEAF_THRESHOLD;
                const auto& b = buckets[bucket_idx];

                // Region-specific SoA prefilter over the whole leaf. Both box
                // and sphere provide `mark`, so the per-point geometry test is
                // branchless and vectorisable across the leaf in either case.
                bool ok[cfg.leaf_size];
                if constexpr (requires { region.template mark<cfg.leaf_size>(b, ok); }) {
                    region.template mark<cfg.leaf_size>(b, ok);
                } else {
                    for (size_t i = 0; i < cfg.leaf_size; ++i) {
                        point_t p;
                        for (size_t d = 0; d < Limits::D; ++d) p[d] = b.coords[d][i];
                        ok[i] = region.contains(p);
                    }
                }

                for (size_t i = 0; i < cfg.leaf_size; ++i) {
                    if (!ok[i]) continue;

                    payload_t id = Limits::INF_IDX;
                    if constexpr (cfg.has_payload == cfg_t::has_payload_t::INDEX) {
                        if (b.ids[i] == Limits::INF_IDX) continue;
                        id = b.ids[i];
                    } else {
                        if (b.coords[0][i] == Limits::INF) continue;
                    }

                    point_t p;
                    for (size_t d = 0; d < Limits::D; ++d) p[d] = b.coords[d][i];

                    if constexpr (!detail::accept_all_predicate<Accept>) {
                        if (!accept(id, p)) continue;
                    }

                    ++found;
                    if (!invoke_sink(sink, id, p)) {
                        stopped = true;
                        break;
                    }
                }
                continue;
            }

            const index_t left = static_cast<index_t>(2 * curr + 1);
            const index_t right = static_cast<index_t>(2 * curr + 2);

            if (tight) {
                stack[stack_sz++] = {left};
                stack[stack_sz++] = {right};
            } else {
                const uint16_t dim = get_dim(curr);
                const scalar_t split = split_vals[curr];
                const distance_t lo = region.bounds_lo(dim);
                const distance_t hi = region.bounds_hi(dim);
                const distance_t split_d = static_cast<distance_t>(split);

                if (hi < split_d) {
                    stack[stack_sz++] = {left};
                } else if (lo > split_d) {
                    stack[stack_sz++] = {right};
                } else {
                    stack[stack_sz++] = {right};
                    stack[stack_sz++] = {left};
                }
            }
        }

        return found;
    }

    /// @brief Buffered range traversal: fills payload ids, reports truncation.
    template <class Region, class Accept>
    KD3_INLINE detail::expected<RangeResult, error_t>
    range_span_impl(const Region& region, detail::span<payload_t> out,
                    Accept&& accept) const noexcept {
        if constexpr (cfg.has_payload != cfg_t::has_payload_t::INDEX) {
            return detail::unexpected{error_t::NotSupported};
        } else {
            const size_t cap = out.size();
            size_t written = 0;
            auto sink = [&](payload_t id, const point_t&) noexcept {
                if (written < cap) out[written++] = id;
                return true;
            };
            auto r = range_impl(region, static_cast<Accept&&>(accept), sink);
            if (!r) return detail::unexpected{r.error()};
            return RangeResult{*r, written};
        }
    }

    /// @brief Ray-vs-subtree-box slab test; clamps the [t_in_min,t_in_max] interval.
    ///
    /// The box is conservatively thickened by @p radius (Minkowski per axis), so
    /// points within that distance of the ray line are never pruned.
    ///
    /// @return true if the interval survives the intersection; outputs entry/exit.
    KD3_INLINE bool node_slab(size_t node_idx, const point_t& ro, const point_t& rd,
                              scalar_t radius, scalar_t t_in_min, scalar_t t_in_max,
                              scalar_t& out_enter, scalar_t& out_exit) const noexcept {
        const NodeBox& b = node_boxes[node_idx];
        scalar_t enter = t_in_min;
        scalar_t exit  = t_in_max;
        for (size_t d = 0; d < Limits::D; ++d) {
            if (rd[d] == scalar_t{}) {
                if (ro[d] < b.minc[d] - radius || ro[d] > b.maxc[d] + radius) return false;
            } else {
                const scalar_t inv = scalar_t{1} / rd[d];
                scalar_t ta = (b.minc[d] - radius - ro[d]) * inv;
                scalar_t tb = (b.maxc[d] + radius - ro[d]) * inv;
                if (ta > tb) { const scalar_t tmp = ta; ta = tb; tb = tmp; }
                enter = detail::max(enter, ta);
                exit  = detail::min(exit, tb);
                if (enter > exit) return false;
            }
        }
        out_enter = enter;
        out_exit  = exit;
        return true;
    }

    /// @brief Retrieves the split dimension for a given node index.
    /// 
    /// @param i Node index.
    /// @return uint16_t The split dimension index (0-based).
    KD3_INLINE uint16_t get_dim(size_t i) const noexcept {
        size_t block = i / dims_per_word;
        size_t offset = (i % dims_per_word) * dim_bits;
        return static_cast<uint16_t>((split_dims[block] >> offset) & dim_mask);
    }

    template <bool WithIndex, class Accept, bool Splat = false>
    KD3_INLINE detail::expected<std::conditional_t<WithIndex, RayHit, distance_t>, error_t>
    ray_impl_if(const point_t ro, const point_t rd, scalar_t max_t, scalar_t radius,
                Accept&& accept) const noexcept {
        if constexpr ((WithIndex || !detail::accept_all_predicate<Accept>)
                      && cfg.has_payload!=cfg_t::has_payload_t::INDEX) return detail::unexpected{error_t::NotSupported};
        if constexpr (!std::is_floating_point_v<distance_t>) return detail::unexpected{error_t::NotSupported};
        if (buckets.empty()) [[unlikely]] return detail::unexpected{error_t::EmptyContainer};

        struct RayNode { index_t idx; scalar_t t_min; scalar_t t_max; };
        RayNode stack[cfg.max_stack_depth];
        index_t stack_sz = 0;
        
        scalar_t best_t = max_t;
        [[maybe_unused]] payload_t best_id = Limits::INF_IDX;
        bool hit = false;
        
        point_t inv_rd;
        for (size_t i = 0; i < Limits::D; ++i) {
            inv_rd[i] = (rd[i] == 0.0f) ? 0.0f : (1.0f / rd[i]); 
        }

        scalar_t tN = scalar_t{};
        scalar_t tF = max_t;
        for (size_t i = 0; i < Limits::D; ++i) {
            if (rd[i] == scalar_t{}) {
                if (ro[i] < min_root[i] - radius || ro[i] > max_root[i] + radius)
                    return detail::unexpected{error_t::NotFound};
            } else {
                scalar_t t1 = (min_root[i] - radius - ro[i]) * inv_rd[i];
                scalar_t t2 = (max_root[i] + radius - ro[i]) * inv_rd[i];
                if (t1 > t2) { const scalar_t tmp = t1; t1 = t2; t2 = tmp; }
                tN = detail::max(tN, t1);
                tF = detail::min(tF, t2);
            }
        }

        if (tN > tF) return detail::unexpected{error_t::NotFound};
        
        stack[stack_sz++] = {0, tN, tF};

        scalar_t rd_len_sq = 0.0f;
        for (size_t d = 0; d < Limits::D; ++d) rd_len_sq += rd[d]*rd[d];

        scalar_t inv_rd_len_sq = rd_len_sq > 0.0f ? 1.0f / rd_len_sq : 0.0f;
        scalar_t radius_sq = radius * radius;
        scalar_t eps = radius_sq > scalar_t{} ? scalar_t{} : Limits::EPS;

        const index_t LEAF_THRESHOLD = static_cast<index_t>(buckets.size() - 1);
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;

        while (stack_sz > 0) {
            auto [curr, t_min, node_t_max] = stack[--stack_sz];
            
            // Front-to-back culling
            if (t_min >= best_t) continue;
            
            if (curr >= LEAF_THRESHOLD) {
                index_t bucket_idx = curr - LEAF_THRESHOLD;
                const auto& b = buckets[bucket_idx];
                
                if constexpr (Splat) {
                    // Point modelled as an axis-aligned box of half-size `radius`.
                    // Reports the box entry parameter, not the closest approach.
                    //
                    // Axis-major, batched over the leaf's points: the bucket is
                    // SoA, so vectorising across `i` is what the layout wants.
                    // (The per-point form is a serial min/max chain and only
                    // suits a GPU, where a lane is a different ray.)
                    scalar_t tn[cfg.leaf_size];
                    scalar_t tf[cfg.leaf_size];
                    for (size_t i = 0; i < cfg.leaf_size; ++i) {
                        tn[i] = scalar_t{};
                        tf[i] = best_t;
                    }
                    for (size_t d = 0; d < Limits::D; ++d) {
                        if (rd[d] == scalar_t{}) {
                            // Parallel ray: the point stays a candidate only if
                            // it lies inside the box on this axis. Eliminate the
                            // rest by forcing an empty interval.
                            const scalar_t r = radius;
                            for (size_t i = 0; i < cfg.leaf_size; ++i) {
                                const scalar_t delta = b.coords[d][i] - ro[d];
                                if (delta > r || delta < -r) tn[i] = Limits::INF;
                            }
                        } else {
                            // Hoisted out of the point loop (and out of the
                            // traversal: `inv` is 1/rd[d] for this query).
                            const scalar_t inv = scalar_t{1} / rd[d];
                            const scalar_t inv_abs = inv < scalar_t{} ? -inv : inv;
                            const scalar_t ext = radius * inv_abs;
                            for (size_t i = 0; i < cfg.leaf_size; ++i) {
                                const scalar_t c1 = (b.coords[d][i] - ro[d]) * inv;
                                tn[i] = detail::max(tn[i], c1 - ext);
                                tf[i] = detail::min(tf[i], c1 + ext);
                            }
                        }
                    }
                    for (size_t i = 0; i < cfg.leaf_size; ++i) {
                        // Equivalent to checking tn > tf per axis: tn only
                        // grows and tf only shrinks, so the final interval is
                        // empty iff an intermediate one was.
                        if (tn[i] > tf[i] || tn[i] >= best_t) continue;
                        if constexpr (!detail::accept_all_predicate<Accept>
                                          && cfg.has_payload == cfg_t::has_payload_t::INDEX) {
                            if (b.ids[i] == Limits::INF_IDX) continue;
                            if (!accept(b.ids[i], ro, rd)) continue;
                        }
                        best_t = tn[i];
                        if constexpr (WithIndex && cfg.has_payload == cfg_t::has_payload_t::INDEX) best_id = b.ids[i];
                        hit = true;
                    }
                } else if constexpr (cfg.simd_parallelism > 1) {
                    scalar_t ts[cfg.leaf_size] = {};
                    for (size_t d = 0; d < Limits::D; ++d) {
                        for (size_t i = 0; i < cfg.leaf_size; ++i)
                            ts[i] += (b.coords[d][i] - ro[d]) * rd[d];
                    }
                    for (size_t i = 0; i < cfg.leaf_size; ++i)
                        ts[i] *= inv_rd_len_sq;

                    scalar_t ds[cfg.leaf_size] = {};
                    for (size_t d = 0; d < Limits::D; ++d) {
                        for (size_t i = 0; i < cfg.leaf_size; ++i) {
                            scalar_t px = ro[d] + ts[i] * rd[d];
                            scalar_t diff = b.coords[d][i] - px;
                            ds[i] += diff * diff;
                        }
                    }

                    for (size_t i = 0; i < cfg.leaf_size; ++i) {
                        if (ts[i] >= 0.0f && ts[i] < best_t && ds[i] <= radius_sq + eps) {
                            if constexpr (!detail::accept_all_predicate<Accept>
                                              && cfg.has_payload == cfg_t::has_payload_t::INDEX) {
                                if (b.ids[i] == Limits::INF_IDX) continue;
                                if (!accept(b.ids[i], ro, rd)) continue;
                            }
                            best_t = ts[i];
                            if constexpr (WithIndex && cfg.has_payload == cfg_t::has_payload_t::INDEX) best_id = b.ids[i];
                            hit = true;
                        }
                    }
                }
                // Legacy path is faster if SIMD word size is too small.
                else {
                    for (size_t i = 0; i < cfg.leaf_size; ++i) {
                        scalar_t t_num = 0.0f;
                        for (size_t d = 0; d < Limits::D; ++d)
                            t_num += (b.coords[d][i] - ro[d]) * rd[d];

                        scalar_t t = t_num * inv_rd_len_sq;
                        if (t >= 0.0f && t < best_t) {
                            scalar_t dist_sq = 0.0f;
                            for (size_t d = 0; d < Limits::D; ++d) {
                                scalar_t px = ro[d] + t * rd[d];
                                scalar_t diff = b.coords[d][i] - px;
                                dist_sq += diff * diff;
                            }
                            if (dist_sq <= radius_sq + eps) {
                                if constexpr (!detail::accept_all_predicate<Accept>
                                                  && cfg.has_payload == cfg_t::has_payload_t::INDEX) {
                                    if (b.ids[i] == Limits::INF_IDX) continue;
                                    if (!accept(b.ids[i], ro, rd)) continue;
                                }
                                best_t = t;
                                if constexpr (WithIndex && cfg.has_payload == cfg_t::has_payload_t::INDEX) best_id = b.ids[i];
                                hit = true;
                            }
                        }
                    }
                }
                continue;
            }
            
            const index_t left_child = static_cast<index_t>(2 * curr + 1);
            const index_t right_child = static_cast<index_t>(2 * curr + 2);

            if (tight) {
                scalar_t l_enter = t_min, l_exit = node_t_max;
                scalar_t r_enter = t_min, r_exit = node_t_max;
                const bool hl = node_slab(left_child, ro, rd, radius, t_min, node_t_max, l_enter, l_exit);
                const bool hr = node_slab(right_child, ro, rd, radius, t_min, node_t_max, r_enter, r_exit);
                const bool vl = hl && l_enter < best_t;
                const bool vr = hr && r_enter < best_t;
                if (vl && vr) {
                    if (l_enter <= r_enter) {
                        stack[stack_sz++] = {right_child, r_enter, r_exit};
                        stack[stack_sz++] = {left_child,  l_enter,  l_exit };
                    } else {
                        stack[stack_sz++] = {left_child,  l_enter,  l_exit };
                        stack[stack_sz++] = {right_child, r_enter, r_exit};
                    }
                } else if (vl) {
                    stack[stack_sz++] = {left_child,  l_enter,  l_exit };
                } else if (vr) {
                    stack[stack_sz++] = {right_child, r_enter, r_exit};
                }
                continue;
            }

            uint16_t dim = get_dim(curr);
            scalar_t split = split_vals[curr];
            
            // Handle ray traveling exactly parallel to the partition plane
            if (rd[dim] == 0.0f) {
                scalar_t dist_to_split = split - ro[dim];
                if (dist_to_split > radius) {
                    stack[stack_sz++] = {left_child, t_min, node_t_max};
                } else if (dist_to_split < -radius) {
                    stack[stack_sz++] = {right_child, t_min, node_t_max};
                } else {
                    stack[stack_sz++] = {right_child, t_min, node_t_max};
                    stack[stack_sz++] = {left_child, t_min, node_t_max};
                }
                continue;
            }
            
            index_t first  = rd[dim] >= 0.0f ? left_child : right_child;
            index_t second = rd[dim] >= 0.0f ? right_child : left_child;
            
            scalar_t t_split = (split - ro[dim]) * inv_rd[dim];
            scalar_t abs_inv_rd = inv_rd[dim] < 0.0f ? -inv_rd[dim] : inv_rd[dim];
            scalar_t t_margin = radius * abs_inv_rd;
            
            scalar_t t_enter_second = t_split - t_margin;
            scalar_t t_leave_first  = t_split + t_margin;
            
            bool visit_first  = t_min <= t_leave_first;
            bool visit_second = node_t_max >= t_enter_second;
            
            if (visit_first && visit_second) {
                // Front-to-back: Push furthest child 'second' first, so we evaluate 'first' child first.
                scalar_t max_t_enter = t_min > t_enter_second ? t_min : t_enter_second;
                scalar_t min_t_leave = node_t_max < t_leave_first ? node_t_max : t_leave_first;
                
                stack[stack_sz++] = {second, max_t_enter, node_t_max};
                stack[stack_sz++] = {first, t_min, min_t_leave};
            } else if (visit_first) {
                stack[stack_sz++] = {first, t_min, node_t_max};
            } else if (visit_second) {
                stack[stack_sz++] = {second, t_min, node_t_max};
            }
        }
        
        // Filter out dummy padding points safely
        if (hit) {
            if constexpr (WithIndex) {
                if (best_id != Limits::INF_IDX) return RayHit{best_t, best_id};
            } else {
                return static_cast<distance_t>(best_t);
            }
        }

        return detail::unexpected{error_t::NotFound};
    }

    /**
     * @brief Shared k-NN traversal used by both filtered and unfiltered queries.
     *
     * Filtered is the baseline; unfiltered callers pass detail::accept_all,
     * whose checks are removed at compile time.
     */
    template <class Accept>
    KD3_INLINE detail::expected<detail::span<KnnResult>, error_t>
    knn_impl_if(const point_t target, detail::span<KnnResult> buffer, Accept&& accept) const noexcept {
        if constexpr (cfg.has_payload!=cfg_t::has_payload_t::INDEX) return detail::unexpected{error_t::NotSupported};
        if (buckets.empty()) [[unlikely]] return detail::unexpected{error_t::EmptyContainer};

        const size_t k = buffer.size();
        if (buckets.empty() || k == 0) [[unlikely]] return {};
        
        size_t heap_size = 0;

        auto push_heap = [&](distance_t dist, payload_t id) {
            if (heap_size < k) {
                buffer[heap_size] = {dist, id};
                heap_size++;
                detail::sift_up(buffer.begin(), buffer.begin() + heap_size);
            } else if (dist < buffer.front().dist_sq) {
                size_t i = 0;
                const size_t n = heap_size;
                while (true) {
                    const size_t l = 2 * i + 1;
                    if (l >= n) break;
                    const size_t r = l + 1;
                    size_t child = l;
                    if (r < n && buffer[r].dist_sq > buffer[l].dist_sq) child = r;
                    if (buffer[child].dist_sq <= dist) break;
                    buffer[i] = buffer[child];
                    i = child;
                }
                buffer[i] = {dist, id};
            }
        };

        struct SearchNode { index_t idx; distance_t min_dist_sq; };
        SearchNode stack[cfg.max_stack_depth]; 
        index_t stack_sz = 0;
        stack[stack_sz++] = {0, distance_t{}};

        const index_t LEAF_THRESHOLD = static_cast<index_t>(buckets.size() - 1);
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;

        while (stack_sz > 0) {
            auto [curr, node_min_dist] = stack[--stack_sz];

            if (heap_size == k && node_min_dist >= buffer.front().dist_sq) continue;

            if (curr >= LEAF_THRESHOLD) {
                index_t bucket_idx = curr - LEAF_THRESHOLD;
                const auto& b = buckets[bucket_idx];

                distance_t dists[cfg.leaf_size] = {};
                for (size_t d = 0; d < Limits::D; ++d) {
                    for (size_t i = 0; i < cfg.leaf_size; ++i) {
                        distance_t diff = target[d] - b.coords[d][i];
                        dists[i] += diff * diff;
                    }
                }

                distance_t leaf_min = std::numeric_limits<distance_t>::max();
                for (size_t i = 0; i < cfg.leaf_size; ++i)
                    if (dists[i] < leaf_min) leaf_min = dists[i];

                const distance_t bound_now =
                    heap_size < k ? Limits::INF2 : buffer.front().dist_sq;
                if constexpr (detail::accept_all_predicate<Accept>) {
                    if constexpr (cfg.has_payload == cfg_t::has_payload_t::INDEX) {
                        constexpr bool skip_pad = std::is_integral_v<scalar_t>;
                        if (leaf_min < bound_now)
                            for (size_t i = 0; i < cfg.leaf_size; ++i) {
                                if constexpr (skip_pad) {
                                    if (b.ids[i] == Limits::INF_IDX) continue;
                                }
                                push_heap(dists[i], b.ids[i]);
                            }
                    }
                } else if constexpr (cfg.has_payload == cfg_t::has_payload_t::INDEX) {
                    if (leaf_min < bound_now)
                        for (size_t i = 0; i < cfg.leaf_size; ++i) {
                            if (b.ids[i] == Limits::INF_IDX) continue;
                            const distance_t bound =
                                heap_size < k ? Limits::INF2 : buffer.front().dist_sq;
                            if (dists[i] >= bound) continue;
                            if (!accept(b.ids[i], target)) continue;
                            push_heap(dists[i], b.ids[i]);
                        }
                }
                continue;
            }

            const index_t left = static_cast<index_t>(2 * curr + 1);
            const index_t right = static_cast<index_t>(2 * curr + 2);
            const distance_t bound = heap_size < k ? Limits::INF2 : buffer.front().dist_sq;

            if (tight && bound < Limits::INF2) {
                const distance_t dl = node_dist_sq(left, target);
                const distance_t dr = node_dist_sq(right, target);
                const index_t   f = dl <= dr ? left : right;
                const index_t   s = dl <= dr ? right : left;
                const distance_t df = dl <= dr ? dl : dr;
                const distance_t ds = dl <= dr ? dr : dl;
                if (ds < bound) stack[stack_sz++] = {s, ds};
                if (df < bound) stack[stack_sz++] = {f, df};
            } else {
                uint16_t dim = get_dim(curr);
                scalar_t split = split_vals[curr];

                distance_t axis_dist = target[dim] - split;
                distance_t axis_dist_sq = axis_dist * axis_dist;

                index_t first = (axis_dist < distance_t{}) ? left : right;
                index_t second = (axis_dist < distance_t{}) ? right : left;

                if (heap_size < k || axis_dist_sq < buffer.front().dist_sq) {
                    stack[stack_sz++] = {second, axis_dist_sq};
                }
                stack[stack_sz++] = {first, distance_t{}};
            }
        }

        detail::sort_small(buffer.begin(), buffer.begin() + heap_size);
        
        // Filter out pseudo-infinity padded points if the user asked for 
        // more nearest-neighbors than points exist in the tree
        size_t valid_results = 0;
        for (size_t i = 0; i < heap_size; ++i) {
            if (buffer[i].dist_sq < Limits::INF2) {
                valid_results++;
            } else {
                break;
            }
        }
        
        return buffer.subspan(0, valid_results);
    }
    
public:

    /// @name Query interface
    ///
    /// Every query family (`ray`, `ray_distance`, `splat`, `1nn`, `distance2`,
    /// `knn`) exposes the same four entry points:
    ///
    /// | variant             | filtering | inlining              |
    /// |---------------------|-----------|-----------------------|
    /// | `query_X`           | none      | regular               |
    /// | `query_X_if`        | predicate | regular               |
    /// | `query_X_inline`    | none      | forced (`KD3_INLINE`) |
    /// | `query_X_if_inline` | predicate | forced (`KD3_INLINE`) |
    ///
    /// Unfiltered variants are implemented as their `_if` counterpart with
    /// `detail::accept_all`; predicate checks disappear at compile time and
    /// id/payload handling is emitted only when the result needs it. The
    /// `_inline` variants are the hot-path entries for tight loops, while the
    /// plain variants keep the public surface compact.
    /// @{

    /// @brief Find the closest intersection between a ray and points in the Kd-Tree.
    ///
    /// Requires payload ids (`cfg.has_payload == INDEX`) because the hit
    /// includes the payload id.
    ///
    /// @note `rd` must be unit length for `t` and `max_t` to be Euclidean
    /// distances. For non-unit directions they are ray-parameter values.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction (unit length for distance semantics).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query), in world units.
    /// @return The closest hit (ray parameter and payload id), or error.
    KD3_HD detail::expected<RayHit, error_t> query_ray(const point_t ro, const point_t rd, scalar_t max_t = Limits::INF, scalar_t radius = scalar_t{}) const noexcept {
        return query_ray_inline(ro, rd, max_t, radius);
    }
    /// @brief Find the closest ray hit accepted by a predicate.
    ///
    /// The predicate is a hard filter evaluated per candidate point. Rejected
    /// points never update the closest hit and never tighten the traversal bound.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return The closest accepted hit, or error.
    template <class Accept>
    detail::expected<RayHit, error_t> query_ray_if(const point_t ro, const point_t rd, Accept&& accept,
                                                scalar_t max_t = Limits::INF,
                                                scalar_t radius = scalar_t{}) const noexcept {
        return ray_impl_if<true>(ro, rd, max_t, radius, accept);
    }

    /// @brief Force-inlined variant of query_ray_if.
    ///
    /// Intended for hot paths; semantics are identical to query_ray_if.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return The closest accepted hit, or error.
    template <class Accept>
    KD3_INLINE detail::expected<RayHit, error_t> query_ray_if_inline(const point_t ro, const point_t rd,
                                                                  Accept&& accept,
                                                                  scalar_t max_t = Limits::INF,
                                                                  scalar_t radius = scalar_t{}) const noexcept {
        return ray_impl_if<true>(ro, rd, max_t, radius, accept);
    }

    /// @brief Force-inlined variant of query_ray.
    ///
    /// Intended for hot paths; semantics are identical to query_ray.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return The closest hit, or error.
    KD3_INLINE detail::expected<RayHit, error_t> query_ray_inline(const point_t ro, const point_t rd, scalar_t max_t = Limits::INF, scalar_t radius = scalar_t{}) const noexcept {
        return query_ray_if_inline(ro, rd, detail::accept_all_t{}, max_t, radius);
    }

    /// @brief Nearest point whose axis-aligned box of half-size @p half_extent is hit.
    ///
    /// Distinct semantics from query_ray: each point is a cube, and the returned
    /// @c t is the box *entry* parameter (earlier than the closest approach).
    /// This is the primitive that the GPU voxel/splat path implements; prefer
    /// query_ray unless splat semantics are what you want.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction (unit length for distance semantics).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param half_extent Half-size of the box around each point, in world units.
    /// @return The first box entry (parameter and payload id), or error.
    KD3_HD detail::expected<RayHit, error_t> query_splat(const point_t ro, const point_t rd,
                                                scalar_t max_t = Limits::INF,
                                                scalar_t half_extent = scalar_t{}) const noexcept {
        return query_splat_inline(ro, rd, max_t, half_extent);
    }

    /// @brief Force-inlined variant of query_splat.
    KD3_INLINE detail::expected<RayHit, error_t> query_splat_inline(
        const point_t ro, const point_t rd, scalar_t max_t = Limits::INF,
        scalar_t half_extent = scalar_t{}) const noexcept {
        return query_splat_if_inline(ro, rd, detail::accept_all_t{}, max_t, half_extent);
    }

    /// @brief Nearest box entry accepted by a predicate.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`). Rejected
    /// points never update the closest hit and never tighten the traversal bound.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param half_extent Half-size of the box around each point, in world units.
    /// @return The first accepted box entry (parameter and payload id), or error.
    template <class Accept>
    detail::expected<RayHit, error_t> query_splat_if(const point_t ro, const point_t rd,
                                                     Accept&& accept,
                                                     scalar_t max_t = Limits::INF,
                                                     scalar_t half_extent = scalar_t{}) const noexcept {
        return query_splat_if_inline(ro, rd, accept, max_t, half_extent);
    }

    /// @brief Force-inlined variant of query_splat_if.
    template <class Accept>
    KD3_INLINE detail::expected<RayHit, error_t> query_splat_if_inline(
        const point_t ro, const point_t rd, Accept&& accept,
        scalar_t max_t = Limits::INF, scalar_t half_extent = scalar_t{}) const noexcept {
        return ray_impl_if<true, Accept, true>(ro, rd, max_t, half_extent,
                                               static_cast<Accept&&>(accept));
    }

    /// @brief Find the closest intersection distance between a ray and points in the Kd-Tree.
    ///
    /// Does not require payload ids unless the filtered variant is used.
    ///
    /// @note `rd` must be unit length for the returned value and `max_t` to be
    /// Euclidean distances. For non-unit directions they are ray-parameter values.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction (unit length for distance semantics).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query), in world units.
    /// @return Distance along the ray to the closest hit, or error.
    detail::expected<distance_t, error_t> query_ray_distance(const point_t ro, const point_t rd, scalar_t max_t = Limits::INF, scalar_t radius = scalar_t{}) const noexcept {
        return query_ray_distance_inline(ro,rd,max_t,radius);
    }

    /// @brief Force-inlined variant of query_ray_distance.
    ///
    /// Intended for hot paths; semantics are identical to query_ray_distance.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return Distance to the closest hit, or error.
    KD3_INLINE detail::expected<distance_t, error_t> query_ray_distance_inline(const point_t ro, const point_t rd, scalar_t max_t = Limits::INF, scalar_t radius = scalar_t{}) const noexcept {
        return query_ray_distance_if_inline(ro, rd, detail::accept_all_t{}, max_t, radius);
    }

    /// @brief Distance to the closest ray hit accepted by a predicate.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`). Rejected
    /// points never update the closest hit.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return Distance to the closest accepted hit, or error.
    template <class Accept>
    detail::expected<distance_t, error_t> query_ray_distance_if(const point_t ro, const point_t rd,
                                                             Accept&& accept,
                                                             scalar_t max_t = Limits::INF,
                                                             scalar_t radius = scalar_t{}) const noexcept {
        return ray_impl_if<false>(ro, rd, max_t, radius, accept);
    }

    /// @brief Force-inlined variant of query_ray_distance_if.
    ///
    /// Intended for hot paths; semantics are identical to query_ray_distance_if.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return Distance to the closest accepted hit, or error.
    template <class Accept>
    KD3_INLINE detail::expected<distance_t, error_t> query_ray_distance_if_inline(
        const point_t ro, const point_t rd, Accept&& accept,
        scalar_t max_t = Limits::INF, scalar_t radius = scalar_t{}) const noexcept {
        return ray_impl_if<false>(ro, rd, max_t, radius, accept);
    }

    /// @brief Find the single nearest neighbour (1-NN) for a given target.
    ///
    /// Requires payload ids (`cfg.has_payload == INDEX`) because the result
    /// includes the payload id.
    ///
    /// @param target Query coordinates.
    /// @return The closest point (squared distance and payload id), or error.
    detail::expected<KnnResult, error_t> query_1nn(const point_t target) const noexcept {
        return query_1nn_inline(target);
    }

    /// @brief Force-inlined variant of query_1nn.
    ///
    /// Intended for hot paths; semantics are identical to query_1nn.
    ///
    /// @param target Query coordinates.
    /// @return The closest point (squared distance and payload id), or error.
    KD3_INLINE detail::expected<KnnResult, error_t> query_1nn_inline(const point_t target) const noexcept {
        return query_1nn_if_inline(target, detail::accept_all);
    }

    /// @brief Find the nearest neighbour accepted by a predicate.
    ///
    /// The predicate is a hard filter: rejected points are never returned and do
    /// not affect the pruning bound. Traversal can still prune on the geometric
    /// distance because accepted points are a subset of the subtree.
    ///
    /// @param target Query coordinates.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return The nearest accepted point, or error_t::NotFound if none is accepted.
    template <class Accept>
    detail::expected<KnnResult, error_t> query_1nn_if(const point_t target, Accept&& accept) const noexcept {
        return query_1nn_if_inline(target, accept);
    }

    /// @brief Force-inlined variant of query_1nn_if.
    ///
    /// Intended for hot paths; semantics are identical to query_1nn_if.
    ///
    /// @param target Query coordinates.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return The nearest accepted point, or error.
    template <class Accept>
    KD3_INLINE detail::expected<KnnResult, error_t>
    query_1nn_if_inline(const point_t target, Accept&& accept) const noexcept {
        return nn1_impl_if<true>(target, accept);
    }

    /// @brief Find the k-nearest neighbours (k-NN) for a given target.
    ///
    /// Requires payload ids (`cfg.has_payload == INDEX`) because results
    /// include payload ids.
    ///
    /// @param target Query coordinates.
    /// @param buffer Pre-allocated result storage; its size determines k.
    /// @return A subspan of the buffer with the found results, sorted
    ///         nearest-first, or error.
    detail::expected<detail::span<KnnResult>, error_t> query_knn(const point_t target, detail::span<KnnResult> buffer) const noexcept {
        return query_knn_inline(target, buffer);
    }

    /// @brief Force-inlined variant of query_knn.
    ///
    /// Intended for hot paths; semantics are identical to query_knn.
    ///
    /// @param target Query coordinates.
    /// @param buffer Pre-allocated result storage; its size determines k.
    /// @return A subspan of the buffer with the found results, sorted
    ///         nearest-first, or error.
    KD3_INLINE detail::expected<detail::span<KnnResult>, error_t> query_knn_inline(const point_t target, detail::span<KnnResult> buffer) const noexcept {
        return knn_impl_if(target, buffer, detail::accept_all);
    }

    /// @brief Find the k-nearest neighbours accepted by a predicate.
    ///
    /// Rejected points are treated as absent: they never enter the result heap and
    /// never tighten its bound. As with query_1nn_if, this is a hard filter, not
    /// a post-filtered k-NN.
    ///
    /// @param target Query coordinates.
    /// @param buffer Pre-allocated result storage; its size is k.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return Accepted results sorted nearest-first, or an error.
    template <class Accept>
    detail::expected<detail::span<KnnResult>, error_t>
    query_knn_if(const point_t target, detail::span<KnnResult> buffer, Accept&& accept) const noexcept {
        return query_knn_if_inline(target, buffer, accept);
    }

    /// @brief Force-inlined variant of query_knn_if.
    ///
    /// Intended for hot paths; semantics are identical to query_knn_if.
    ///
    /// @param target Query coordinates.
    /// @param buffer Pre-allocated result storage; its size determines k.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return A subspan of the accepted results, sorted nearest-first, or error.
    template <class Accept>
    KD3_INLINE detail::expected<detail::span<KnnResult>, error_t>
    query_knn_if_inline(const point_t target, detail::span<KnnResult> buffer, Accept&& accept) const noexcept {
        return knn_impl_if(target, buffer, accept);
    }

    /// @brief Squared distance to the nearest neighbour (1-NN) of a target.
    ///
    /// This is the 1-NN traversal without payload/id tracking.
    ///
    /// @param target Query coordinates.
    /// @return Squared distance to the closest point, or error.
    detail::expected<distance_t,error_t> query_distance2(const point_t target) const noexcept {
        return query_distance2_inline(target);
    }

    /// @brief Force-inlined variant of query_distance2.
    ///
    /// Intended for hot paths; semantics are identical to query_distance2.
    ///
    /// @param target Query coordinates.
    /// @return Squared distance to the closest point, or error.
    KD3_INLINE detail::expected<distance_t,error_t> query_distance2_inline(const point_t target) const noexcept {
        return query_distance2_if_inline(target, detail::accept_all);
    }

    /// @brief Squared distance to the nearest neighbour accepted by a predicate.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`). Rejected
    /// points never update the pruning bound.
    ///
    /// @param target Query coordinates.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return Squared distance to the nearest accepted point, or error.
    template <class Accept>
    detail::expected<distance_t,error_t> query_distance2_if(const point_t target, Accept&& accept) const noexcept {
        return query_distance2_if_inline(target, accept);
    }

    /// @brief Force-inlined variant of query_distance2_if.
    ///
    /// Intended for hot paths; semantics are identical to query_distance2_if.
    ///
    /// @param target Query coordinates.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return Squared distance to the nearest accepted point, or error.
    template <class Accept>
    KD3_INLINE detail::expected<distance_t,error_t>
    query_distance2_if_inline(const point_t target, Accept&& accept) const noexcept {
        return nn1_impl_if<false>(target, accept);
    }

    /// @name Range queries
    ///
    /// Report every point inside a region. `query_box` uses an axis-aligned
    /// hyper-box; `query_sphere` uses a Euclidean ball and prunes subtrees with
    /// the exact sphere-vs-AABB distance (tighter than a box filter over the
    /// sphere's bounding box when `cfg.has_aabb` is enabled).
    ///
    /// The buffered forms write payload ids into the caller buffer and return
    /// `RangeResult{matches, written}` so truncation is detectable. The
    /// `_visit` forms invoke the caller for every match without a capacity
    /// limit; the visitor receives `(payload_t id, const point_t& coords)` and
    /// may return `bool` (false stops traversal). The coordinate reference is
    /// valid only for the duration of the call.
    ///
    /// Span forms require `cfg.has_payload == INDEX`; visitor forms also work
    /// with `NONE` (passing `Limits::INF_IDX` as the id).
    /// @{

    /// @brief Visit every point inside an inclusive axis-aligned box.
    ///
    /// @param bmin Lower corner (inclusive).
    /// @param bmax Upper corner (inclusive).
    /// @param visit Callable `(payload_t, const point_t&)`, optionally returning
    ///              `bool` (false stops traversal).
    /// @return Number of points visited, or error.
    template <class Visit>
    detail::expected<size_t, error_t>
    query_box_visit(const point_t bmin, const point_t bmax, Visit&& visit) const noexcept {
        return range_impl(detail::BoxRegion<Limits>{bmin, bmax}, detail::accept_all,
                          static_cast<Visit&&>(visit));
    }

    /// @brief Visit every point inside an inclusive box accepted by a predicate.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`).
    template <class Visit, class Accept>
    detail::expected<size_t, error_t>
    query_box_visit_if(const point_t bmin, const point_t bmax, Visit&& visit,
                       Accept&& accept) const noexcept {
        return range_impl(detail::BoxRegion<Limits>{bmin, bmax},
                          static_cast<Accept&&>(accept), static_cast<Visit&&>(visit));
    }

    /// @brief Collect payload ids of every point inside an inclusive box.
    ///
    /// @param bmin Lower corner (inclusive).
    /// @param bmax Upper corner (inclusive).
    /// @param out Caller buffer for matched payload ids.
    /// @return Total matches and number written (truncated to `out.size()`), or error.
    detail::expected<RangeResult, error_t>
    query_box(const point_t bmin, const point_t bmax, detail::span<payload_t> out) const noexcept {
        return query_box_inline(bmin, bmax, out);
    }

    /// @brief Force-inlined variant of query_box.
    KD3_INLINE detail::expected<RangeResult, error_t>
    query_box_inline(const point_t bmin, const point_t bmax, detail::span<payload_t> out) const noexcept {
        return range_span_impl(detail::BoxRegion<Limits>{bmin, bmax}, out, detail::accept_all);
    }

    /// @brief Collect payload ids inside a box, filtered by a predicate.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`).
    template <class Accept>
    detail::expected<RangeResult, error_t>
    query_box_if(const point_t bmin, const point_t bmax, detail::span<payload_t> out,
                 Accept&& accept) const noexcept {
        return query_box_if_inline(bmin, bmax, out, static_cast<Accept&&>(accept));
    }

    /// @brief Force-inlined variant of query_box_if.
    template <class Accept>
    KD3_INLINE detail::expected<RangeResult, error_t>
    query_box_if_inline(const point_t bmin, const point_t bmax, detail::span<payload_t> out,
                        Accept&& accept) const noexcept {
        return range_span_impl(detail::BoxRegion<Limits>{bmin, bmax}, out,
                              static_cast<Accept&&>(accept));
    }

    /// @brief Visit every point inside an inclusive Euclidean ball.
    ///
    /// @param center Sphere center.
    /// @param radius Sphere radius (negative yields no matches).
    /// @param visit Callable `(payload_t, const point_t&)`, optionally returning
    ///              `bool` (false stops traversal).
    /// @return Number of points visited, or error.
    template <class Visit>
    detail::expected<size_t, error_t>
    query_sphere_visit(const point_t center, scalar_t radius, Visit&& visit) const noexcept {
        const distance_t r = static_cast<distance_t>(radius);
        return range_impl(detail::SphereRegion<Limits>{center, radius, r * r},
                          detail::accept_all, static_cast<Visit&&>(visit));
    }

    /// @brief Visit every point inside a sphere accepted by a predicate.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`).
    template <class Visit, class Accept>
    detail::expected<size_t, error_t>
    query_sphere_visit_if(const point_t center, scalar_t radius, Visit&& visit,
                          Accept&& accept) const noexcept {
        const distance_t r = static_cast<distance_t>(radius);
        return range_impl(detail::SphereRegion<Limits>{center, radius, r * r},
                          static_cast<Accept&&>(accept), static_cast<Visit&&>(visit));
    }

    /// @brief Collect payload ids of every point inside an inclusive ball.
    ///
    /// @param center Sphere center.
    /// @param radius Sphere radius (negative yields no matches).
    /// @param out Caller buffer for matched payload ids.
    /// @return Total matches and number written (truncated to `out.size()`), or error.
    detail::expected<RangeResult, error_t>
    query_sphere(const point_t center, scalar_t radius, detail::span<payload_t> out) const noexcept {
        return query_sphere_inline(center, radius, out);
    }

    /// @brief Force-inlined variant of query_sphere.
    KD3_INLINE detail::expected<RangeResult, error_t>
    query_sphere_inline(const point_t center, scalar_t radius,
                        detail::span<payload_t> out) const noexcept {
        const distance_t r = static_cast<distance_t>(radius);
        return range_span_impl(detail::SphereRegion<Limits>{center, radius, r * r}, out,
                              detail::accept_all);
    }

    /// @brief Collect payload ids inside a sphere, filtered by a predicate.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`).
    template <class Accept>
    detail::expected<RangeResult, error_t>
    query_sphere_if(const point_t center, scalar_t radius, detail::span<payload_t> out,
                    Accept&& accept) const noexcept {
        return query_sphere_if_inline(center, radius, out, static_cast<Accept&&>(accept));
    }

    /// @brief Force-inlined variant of query_sphere_if.
    template <class Accept>
    KD3_INLINE detail::expected<RangeResult, error_t>
    query_sphere_if_inline(const point_t center, scalar_t radius, detail::span<payload_t> out,
                           Accept&& accept) const noexcept {
        const distance_t r = static_cast<distance_t>(radius);
        return range_span_impl(detail::SphereRegion<Limits>{center, radius, r * r}, out,
                              static_cast<Accept&&>(accept));
    }

    /// @}
};

}

#ifdef KD3_USE_SIMD_QUERY
  #include "query.simd.hpp"
  #if !defined(KD3_SIMD_QUERY_AVAILABLE)
    #warning "KD3_USE_SIMD_QUERY is set but no SIMD backend matches this target; using the scalar view"
  #endif
#endif

#undef KD3_HAS_STD_SIMD
#undef KD3_HAS_STD_EXPERIMENTAL_SIMD
