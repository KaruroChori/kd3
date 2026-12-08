#pragma once 
/// @file kd3.hpp
/// @author karurochari
/// @brief Main header file for a kd-tree, usually the one you want to use if not on embedded devices
/// @date 2026-05-04
/// 
/// @copyright Copyright (c) 2026

#include <span>
#include <vector>
#include <memory>
#include <utility>
#include <expected>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <omp.h>

#include "query.hpp"
#include "build.hpp"

namespace kd3 {

namespace detail {

/// Allocator that leaves default-inserted elements uninitialized. The builder
/// fills every byte of the tree storage, so the value-initialization (zeroing)
/// std::vector would otherwise perform is pure overhead.
template <class T>
struct no_init_allocator {
    using value_type = T;
    no_init_allocator() = default;
    template <class U> constexpr no_init_allocator(const no_init_allocator<U>&) noexcept {}

    T* allocate(std::size_t n) { return std::allocator<T>{}.allocate(n); }
    void deallocate(T* p, std::size_t n) noexcept { std::allocator<T>{}.deallocate(p, n); }

    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        if constexpr (sizeof...(Args) == 0) {
            // default-insertion: leave the storage untouched
        } else {
            ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
        }
    }
    template <class U> void destroy(U* p) { p->~U(); }

    template <class U> bool operator==(const no_init_allocator<U>&) const noexcept { return true; }
    template <class U> bool operator!=(const no_init_allocator<U>&) const noexcept { return false; }
};

}  // namespace detail


/// @brief Owning kd-tree container that handles memory allocation and building.
/// 
/// Can be implicitly converted to a KdTreeView to perform queries.
template <typename Limits=limits<default_scalar_t>, cfg_t _cfg = {}>
class KdTree {
public:
    constexpr static cfg_t cfg = _cfg;
    static_assert(detail::valid_cfg<_cfg, Limits>);

    using limits_t = Limits;
    using scalar_t = Limits::scalar_t;
    using distance_t = Limits::distance_t;
    using payload_t = Limits::payload_t;
    using point_t = Limits::point_t;
    using RayHit = Limits::RayHit;
    using FatPoint = Limits::FatPoint;
    using KnnResult = Limits::KnnResult;
    using RangeResult = Limits::RangeResult;
    using LeafBucket = KdTreeView<Limits,cfg>::LeafBucket;
    using NodeBox = KdTreeView<Limits,cfg>::NodeBox;
    using error_t = KdTreeView<Limits,cfg>::error_t;

#if defined(KD3_USE_SIMD_QUERY) && defined(KD3_SIMD_QUERY_AVAILABLE)
    using view_t = KdTreeViewSIMD<Limits, cfg>;
#else
    using view_t = KdTreeView<Limits, cfg>;
#endif

private:
    using BucketVec = std::vector<LeafBucket, detail::no_init_allocator<LeafBucket>>;
    using BoxVec = std::vector<NodeBox, detail::no_init_allocator<NodeBox>>;

    std::vector<scalar_t> split_vals;
    std::vector<uint64_t> split_dims;
    BucketVec buckets;
    BoxVec node_boxes;
    point_t min_root;
    point_t max_root;

    KdTree(std::vector<scalar_t> vals, std::vector<uint64_t> dims, BucketVec bks,
           BoxVec boxes = {})
        : split_vals(std::move(vals)), split_dims(std::move(dims)), buckets(std::move(bks)),
          node_boxes(std::move(boxes)) {
        for (size_t d = 0; d < Limits::D; ++d) {
            min_root[d] = -Limits::INF;
            max_root[d] = Limits::INF;
        }
    }

public:
    /// @brief Builds a kd-tree from a mutable span of points.
    /// 
    /// Note: The input span will be mutated (partially sorted) during construction.
    /// 
    /// @param temp_pts Mutable span of points to build the tree from.
    /// @return std::expected<KdTree, error_t> The built tree, or error_t::EmptyInput if the input was empty.
    static std::expected<KdTree, error_t> build(std::span<FatPoint> temp_pts) {
        if (temp_pts.empty()) return std::unexpected(error_t::EmptyInput);
        const size_t B = (temp_pts.size() + cfg.leaf_size - 1) / cfg.leaf_size;
        const size_t dims_per_word = KdTreeView<Limits, cfg>::dims_per_word;
        constexpr bool want_boxes = cfg.has_aabb;
        std::vector<scalar_t> vals(B > 0 ? B - 1 : 0);
        std::vector<uint64_t> dims((vals.size() + dims_per_word - 1) / dims_per_word, 0);
        BucketVec buckets(B);
        BoxVec boxes(want_boxes ? 2 * B - 1 : 0);
        auto view = build_into<Limits, cfg>(temp_pts,
                                            BuildTarget<Limits, cfg>{vals, dims, buckets, boxes});
        if (!view) return std::unexpected(view.error());
        return KdTree(std::move(vals), std::move(dims), std::move(buckets), std::move(boxes));
    }

    /// @brief Extracts the non-owning view capable of device offload.
    /// 
    /// @return KdTreeView The view of this tree after building.
    view_t view() const noexcept {
        return view_t(split_vals, split_dims, buckets, min_root, max_root, node_boxes);
    }

#if defined(KD3_USE_SIMD_QUERY) && defined(KD3_SIMD_QUERY_AVAILABLE)
    /// @brief Extracts the non-owning scalar view of this tree.
    KdTreeView<Limits, cfg> view_scalar() const noexcept {
        return KdTreeView<Limits, cfg>(split_vals, split_dims, buckets, min_root, max_root, node_boxes);
    }

    /// @brief Extracts the non-owning SIMD view of this tree.
    KdTreeViewSIMD<Limits, cfg> view_simd() const noexcept {
        return KdTreeViewSIMD<Limits, cfg>(split_vals, split_dims, buckets, min_root, max_root, node_boxes);
    }
#endif

    /// @brief Implicit conversion to view.
    operator view_t() const noexcept {
        return view();
    }

    /// @name Query forwarding
    ///
    /// Thin forwarding wrappers around the query interface documented in
    /// `KdTreeView` (`query.hpp`). Every query family provides the same four
    /// forms: `query_X`, `query_X_if`, `query_X_inline`, and
    /// `query_X_if_inline`.
    /// @{

    /// @brief Forwarding wrapper for `query_ray`.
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
    KD3_INLINE std::expected<RayHit, error_t> query_ray(const point_t ro, const point_t rd, scalar_t max_t=Limits::INF, scalar_t radius={}) const noexcept {
        return view().query_ray(ro, rd, max_t, radius);
    }

    /// @brief Forwarding wrapper for `query_splat`.
    ///
    /// Treats every point as an axis-aligned box of half-size `half_extent` and
    /// returns the box *entry* parameter. Distinct from `query_ray`, which uses
    /// the exact point-to-ray distance and reports the closest approach.
    ///
    /// Requires payload ids (`cfg.has_payload == INDEX`).
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param max_t Maximum traversal distance along the ray.
    /// @param half_extent Half-size of the box around each point, in world units.
    /// @return The first box entry (parameter and payload id), or error.
    KD3_INLINE std::expected<RayHit, error_t> query_splat(const point_t ro, const point_t rd, scalar_t max_t=Limits::INF, scalar_t half_extent={}) const noexcept {
        return view().query_splat(ro, rd, max_t, half_extent);
    }

    /// @brief Force-inlined forwarding wrapper for `query_splat`.
    KD3_INLINE std::expected<RayHit, error_t> query_splat_inline(const point_t ro, const point_t rd, scalar_t max_t=Limits::INF, scalar_t half_extent={}) const noexcept {
        return view().query_splat_inline(ro, rd, max_t, half_extent);
    }

    /// @brief Forwarding wrapper for `query_splat_if`.
    ///
    /// The predicate is a hard filter evaluated per candidate box.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param half_extent Half-size of the box around each point, in world units.
    /// @return The first accepted box entry (parameter and payload id), or error.
    template <class Accept>
    KD3_INLINE std::expected<RayHit, error_t> query_splat_if(const point_t ro, const point_t rd, Accept&& accept, scalar_t max_t=Limits::INF, scalar_t half_extent={}) const noexcept {
        return view().query_splat_if(ro, rd, accept, max_t, half_extent);
    }

    /// @brief Force-inlined forwarding wrapper for `query_splat_if`.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param half_extent Half-size of the box around each point, in world units.
    /// @return The first accepted box entry (parameter and payload id), or error.
    template <class Accept>
    KD3_INLINE std::expected<RayHit, error_t> query_splat_if_inline(const point_t ro, const point_t rd, Accept&& accept, scalar_t max_t=Limits::INF, scalar_t half_extent={}) const noexcept {
        return view().query_splat_if_inline(ro, rd, accept, max_t, half_extent);
    }

    /// @brief Forwarding wrapper for `query_ray_if`.
    ///
    /// The predicate is a hard filter evaluated per candidate point.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return The closest accepted hit, or error.
    template <class Accept>
    KD3_INLINE std::expected<RayHit, error_t> query_ray_if(const point_t ro, const point_t rd, Accept&& accept, scalar_t max_t=Limits::INF, scalar_t radius={}) const noexcept {
        return view().query_ray_if(ro, rd, accept, max_t, radius);
    }

    /// @brief Force-inlined forwarding wrapper for `query_ray`.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return The closest hit, or error.
    KD3_INLINE std::expected<RayHit, error_t> query_ray_inline(const point_t ro, const point_t rd, scalar_t max_t=Limits::INF, scalar_t radius={}) const noexcept {
        return view().query_ray_inline(ro, rd, max_t, radius);
    }

    /// @brief Force-inlined forwarding wrapper for `query_ray_if`.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return The closest accepted hit, or error.
    template <class Accept>
    KD3_INLINE std::expected<RayHit, error_t> query_ray_if_inline(const point_t ro, const point_t rd, Accept&& accept, scalar_t max_t=Limits::INF, scalar_t radius={}) const noexcept {
        return view().query_ray_if_inline(ro, rd, accept, max_t, radius);
    }

    /// @brief Forwarding wrapper for `query_ray_distance`.
    ///
    /// @note `rd` must be unit length for the returned value and `max_t` to be
    /// Euclidean distances. For non-unit directions they are ray-parameter values.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction (unit length for distance semantics).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query), in world units.
    /// @return Distance along the ray to the closest hit, or error.
    KD3_INLINE std::expected<distance_t, error_t> query_ray_distance(const point_t ro, const point_t rd, scalar_t max_t=Limits::INF, scalar_t radius={}) const noexcept {
        return view().query_ray_distance(ro, rd, max_t, radius);
    }

    /// @brief Forwarding wrapper for `query_ray_distance_if`.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`).
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return Distance to the closest accepted hit, or error.
    template <class Accept>
    KD3_INLINE std::expected<distance_t, error_t> query_ray_distance_if(const point_t ro, const point_t rd, Accept&& accept, scalar_t max_t=Limits::INF, scalar_t radius={}) const noexcept {
        return view().query_ray_distance_if(ro, rd, accept, max_t, radius);
    }

    /// @brief Force-inlined forwarding wrapper for `query_ray_distance`.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return Distance to the closest hit, or error.
    KD3_INLINE std::expected<distance_t, error_t> query_ray_distance_inline(const point_t ro, const point_t rd, scalar_t max_t=Limits::INF, scalar_t radius={}) const noexcept {
        return view().query_ray_distance_inline(ro, rd, max_t, radius);
    }

    /// @brief Force-inlined forwarding wrapper for `query_ray_distance_if`.
    ///
    /// @param ro Ray origin.
    /// @param rd Ray direction.
    /// @param accept Callable with signature bool(payload_t, const point_t&, const point_t&).
    /// @param max_t Maximum traversal distance along the ray.
    /// @param radius Optional thickness of the ray (cylinder query).
    /// @return Distance to the closest accepted hit, or error.
    template <class Accept>
    KD3_INLINE std::expected<distance_t, error_t> query_ray_distance_if_inline(const point_t ro, const point_t rd, Accept&& accept, scalar_t max_t=Limits::INF, scalar_t radius={}) const noexcept {
        return view().query_ray_distance_if_inline(ro, rd, accept, max_t, radius);
    }

    /// @brief Forwarding wrapper for `query_1nn`.
    ///
    /// Requires payload ids (`cfg.has_payload == INDEX`) because the result
    /// includes the payload id.
    ///
    /// @param target Query coordinates.
    /// @return The closest point (squared distance and payload id), or error.
    KD3_INLINE std::expected<KnnResult, error_t> query_1nn(const point_t target) const noexcept {
        return view().query_1nn(target);
    }

    /// @brief Forwarding wrapper for `query_1nn_if`.
    ///
    /// @param target Query coordinates.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return The nearest accepted point, or error.
    template <class Accept>
    KD3_INLINE std::expected<KnnResult, error_t> query_1nn_if(const point_t target, Accept&& accept) const noexcept {
        return view().query_1nn_if(target, accept);
    }

    /// @brief Force-inlined forwarding wrapper for `query_1nn`.
    ///
    /// @param target Query coordinates.
    /// @return The closest point (squared distance and payload id), or error.
    KD3_INLINE std::expected<KnnResult, error_t> query_1nn_inline(const point_t target) const noexcept {
        return view().query_1nn_inline(target);
    }

    /// @brief Force-inlined forwarding wrapper for `query_1nn_if`.
    ///
    /// @param target Query coordinates.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return The nearest accepted point, or error.
    template <class Accept>
    KD3_INLINE std::expected<KnnResult, error_t> query_1nn_if_inline(const point_t target, Accept&& accept) const noexcept {
        return view().query_1nn_if_inline(target, accept);
    }

    /// @brief Forwarding wrapper for `query_distance2`.
    ///
    /// This is the 1-NN traversal without payload/id tracking.
    ///
    /// @param target Query coordinates.
    /// @return Squared distance to the closest point, or error.
    KD3_INLINE std::expected<distance_t, error_t> query_distance2(const point_t target) const noexcept {
        return view().query_distance2(target);
    }

    /// @brief Forwarding wrapper for `query_distance2_if`.
    ///
    /// Filtering requires payload ids (`cfg.has_payload == INDEX`).
    ///
    /// @param target Query coordinates.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return Squared distance to the nearest accepted point, or error.
    template <class Accept>
    KD3_INLINE std::expected<distance_t, error_t> query_distance2_if(const point_t target, Accept&& accept) const noexcept {
        return view().query_distance2_if(target, accept);
    }

    /// @brief Force-inlined forwarding wrapper for `query_distance2`.
    ///
    /// @param target Query coordinates.
    /// @return Squared distance to the closest point, or error.
    KD3_INLINE std::expected<distance_t, error_t> query_distance2_inline(const point_t target) const noexcept {
        return view().query_distance2_inline(target);
    }

    /// @brief Force-inlined forwarding wrapper for `query_distance2_if`.
    ///
    /// @param target Query coordinates.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return Squared distance to the nearest accepted point, or error.
    template <class Accept>
    KD3_INLINE std::expected<distance_t, error_t> query_distance2_if_inline(const point_t target, Accept&& accept) const noexcept {
        return view().query_distance2_if_inline(target, accept);
    }

    /// @brief Forwarding wrapper for `query_knn`.
    ///
    /// Requires payload ids (`cfg.has_payload == INDEX`) because results
    /// include payload ids.
    ///
    /// @param target Query coordinates.
    /// @param buffer Pre-allocated result storage; its size determines k.
    /// @return A subspan of the buffer with the found results, sorted
    ///         nearest-first, or error.
    KD3_INLINE std::expected<std::span<KnnResult>, error_t> query_knn(const point_t target, std::span<KnnResult> buffer) const noexcept {
        return view().query_knn(target, buffer);
    }

    /// @brief Forwarding wrapper for `query_knn_if`.
    ///
    /// @param target Query coordinates.
    /// @param buffer Pre-allocated result storage; its size determines k.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return A subspan of the accepted results, sorted nearest-first, or error.
    template <class Accept>
    KD3_INLINE std::expected<std::span<KnnResult>, error_t> query_knn_if(const point_t target, std::span<KnnResult> buffer, Accept&& accept) const noexcept {
        return view().query_knn_if(target, buffer, accept);
    }

    /// @brief Force-inlined forwarding wrapper for `query_knn`.
    ///
    /// @param target Query coordinates.
    /// @param buffer Pre-allocated result storage; its size determines k.
    /// @return A subspan of the buffer with the found results, sorted
    ///         nearest-first, or error.
    KD3_INLINE std::expected<std::span<KnnResult>, error_t> query_knn_inline(const point_t target, std::span<KnnResult> buffer) const noexcept {
        return view().query_knn_inline(target, buffer);
    }

    /// @brief Force-inlined forwarding wrapper for `query_knn_if`.
    ///
    /// @param target Query coordinates.
    /// @param buffer Pre-allocated result storage; its size determines k.
    /// @param accept Callable with signature bool(payload_t, const point_t&).
    /// @return A subspan of the accepted results, sorted nearest-first, or error.
    template <class Accept>
    KD3_INLINE std::expected<std::span<KnnResult>, error_t> query_knn_if_inline(const point_t target, std::span<KnnResult> buffer, Accept&& accept) const noexcept {
        return view().query_knn_if_inline(target, buffer, accept);
    }

    /// @brief Forwarding wrapper for `query_box_visit`.
    template <class Visit>
    KD3_INLINE std::expected<size_t, error_t> query_box_visit(const point_t bmin, const point_t bmax, Visit&& visit) const noexcept {
        return view().query_box_visit(bmin, bmax, static_cast<Visit&&>(visit));
    }

    /// @brief Forwarding wrapper for `query_box_visit_if`.
    template <class Visit, class Accept>
    KD3_INLINE std::expected<size_t, error_t> query_box_visit_if(const point_t bmin, const point_t bmax, Visit&& visit, Accept&& accept) const noexcept {
        return view().query_box_visit_if(bmin, bmax, static_cast<Visit&&>(visit), static_cast<Accept&&>(accept));
    }

    /// @brief Forwarding wrapper for `query_box`.
    KD3_INLINE std::expected<RangeResult, error_t> query_box(const point_t bmin, const point_t bmax, std::span<payload_t> out) const noexcept {
        return view().query_box(bmin, bmax, out);
    }

    /// @brief Force-inlined forwarding wrapper for `query_box`.
    KD3_INLINE std::expected<RangeResult, error_t> query_box_inline(const point_t bmin, const point_t bmax, std::span<payload_t> out) const noexcept {
        return view().query_box_inline(bmin, bmax, out);
    }

    /// @brief Forwarding wrapper for `query_box_if`.
    template <class Accept>
    KD3_INLINE std::expected<RangeResult, error_t> query_box_if(const point_t bmin, const point_t bmax, std::span<payload_t> out, Accept&& accept) const noexcept {
        return view().query_box_if(bmin, bmax, out, static_cast<Accept&&>(accept));
    }

    /// @brief Force-inlined forwarding wrapper for `query_box_if`.
    template <class Accept>
    KD3_INLINE std::expected<RangeResult, error_t> query_box_if_inline(const point_t bmin, const point_t bmax, std::span<payload_t> out, Accept&& accept) const noexcept {
        return view().query_box_if_inline(bmin, bmax, out, static_cast<Accept&&>(accept));
    }

    /// @brief Forwarding wrapper for `query_sphere_visit`.
    template <class Visit>
    KD3_INLINE std::expected<size_t, error_t> query_sphere_visit(const point_t center, scalar_t radius, Visit&& visit) const noexcept {
        return view().query_sphere_visit(center, radius, static_cast<Visit&&>(visit));
    }

    /// @brief Forwarding wrapper for `query_sphere_visit_if`.
    template <class Visit, class Accept>
    KD3_INLINE std::expected<size_t, error_t> query_sphere_visit_if(const point_t center, scalar_t radius, Visit&& visit, Accept&& accept) const noexcept {
        return view().query_sphere_visit_if(center, radius, static_cast<Visit&&>(visit), static_cast<Accept&&>(accept));
    }

    /// @brief Forwarding wrapper for `query_sphere`.
    KD3_INLINE std::expected<RangeResult, error_t> query_sphere(const point_t center, scalar_t radius, std::span<payload_t> out) const noexcept {
        return view().query_sphere(center, radius, out);
    }

    /// @brief Force-inlined forwarding wrapper for `query_sphere`.
    KD3_INLINE std::expected<RangeResult, error_t> query_sphere_inline(const point_t center, scalar_t radius, std::span<payload_t> out) const noexcept {
        return view().query_sphere_inline(center, radius, out);
    }

    /// @brief Forwarding wrapper for `query_sphere_if`.
    template <class Accept>
    KD3_INLINE std::expected<RangeResult, error_t> query_sphere_if(const point_t center, scalar_t radius, std::span<payload_t> out, Accept&& accept) const noexcept {
        return view().query_sphere_if(center, radius, out, static_cast<Accept&&>(accept));
    }

    /// @brief Force-inlined forwarding wrapper for `query_sphere_if`.
    template <class Accept>
    KD3_INLINE std::expected<RangeResult, error_t> query_sphere_if_inline(const point_t center, scalar_t radius, std::span<payload_t> out, Accept&& accept) const noexcept {
        return view().query_sphere_if_inline(center, radius, out, static_cast<Accept&&>(accept));
    }

    /// @}

    void set_bbox(point_t min, point_t max){
        min_root = min;
        max_root = max;
    }
};

}