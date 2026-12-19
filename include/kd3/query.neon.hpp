#pragma once
/// @file query.neon.hpp
/// @brief hand-rolled SIMD implementation for AArch64 NEON
/// @copyright Copyright (c) 2026

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <bit>
#include <type_traits>
#include <limits>
#include <algorithm>

#include "query.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define KD3_SIMD_NEON 1
#endif

namespace kd3 {

/// @brief Natural vector width available in this translation unit (0 if none).
constexpr std::size_t simd_native_width() noexcept {
#if defined(KD3_SIMD_NEON)
    return 4;
#else
    return 0;
#endif
}

/// @brief Register-resident sorted top-k buffers for the k-NN leaf heap.
namespace simd_detail {

#if defined(KD3_SIMD_NEON)
inline constexpr std::int32_t lane_id[4] = {0, 1, 2, 3};

struct TopK4 {
    static constexpr unsigned W = 4;
    float32x4_t d;
    uint32x4_t p;
    unsigned k;
    KD3_INLINE TopK4(unsigned k_) noexcept
        : d(vdupq_n_f32(std::numeric_limits<float>::max())),
          p(vdupq_n_u32(0)), k(k_) {}

    KD3_INLINE void insert(float dv, unsigned pv) noexcept {
        const float32x4_t vd = vdupq_n_f32(dv);
        const uint32x4_t lt = vcltq_f32(d, vd);
        const unsigned pos = vaddvq_u32(vandq_u32(lt, vdupq_n_u32(1)));
        const float32x4_t dshift = vextq_f32(vdupq_laneq_f32(d, 0), d, 3);
        const uint32x4_t pshift = vextq_u32(vdupq_laneq_u32(p, 0), p, 3);
        const int32x4_t lvec = vld1q_s32(lane_id);
        const uint32x4_t ge = vcgeq_s32(lvec, vdupq_n_s32(static_cast<int>(pos)));
        d = vbslq_f32(ge, dshift, d);
        p = vbslq_u32(ge, pshift, p);
        const uint32x4_t eq = vceqq_s32(lvec, vdupq_n_s32(static_cast<int>(pos)));
        d = vbslq_f32(eq, vd, d);
        p = vbslq_u32(eq, vdupq_n_u32(pv), p);
    }

    KD3_INLINE float bound() const noexcept {
        alignas(16) float tmp[4];
        vst1q_f32(tmp, d);
        return tmp[k - 1];
    }

    KD3_INLINE void store(float* ds, unsigned* ps) const noexcept {
        vst1q_f32(ds, d);
        vst1q_u32(ps, p);
    }
};
#endif

}  // namespace simd_detail

/// @brief SIMD view over a kd-tree; same storage and interface as KdTreeView.
///
/// @note This backend is experimental. The scalar/SIMD crossover and the best
/// `leaf_size` are distribution- and query-dependent; do not assume SIMD is a
/// blanket speedup. Profile the concrete workload instead.
///
/// @note k-NN uses the register-resident top-k kernel only when
/// `(W / 8) * knn_topk_min <= k <= W` (for AVX2: 4–8; for AVX-512: 8–16).
template <typename Limits, cfg_t _cfg>
class KdTreeViewSIMD : private KdTreeView<Limits,_cfg>{
public:
    using limits_t = Limits;
    using scalar_t = typename Limits::scalar_t;
    using distance_t = typename Limits::distance_t;
    using payload_t = typename Limits::payload_t;
    using point_t = typename Limits::point_t;
    using RayHit = typename Limits::RayHit;
    using FatPoint = typename Limits::FatPoint;
    using KnnResult = typename Limits::KnnResult;
    using RangeResult = typename Limits::RangeResult;

    using ScalarView = KdTreeView<Limits, _cfg>;
    using LeafBucket = typename ScalarView::LeafBucket;
    using NodeBox = typename ScalarView::NodeBox;
    using error_t = typename ScalarView::error_t;

    using ScalarView::split_vals;
    using ScalarView::split_dims;
    using ScalarView::buckets;
    using ScalarView::min_root;
    using ScalarView::max_root;
    using ScalarView::node_boxes;

    constexpr static cfg_t cfg = _cfg;

    constexpr static std::size_t knn_topk_min = 4;

    KdTreeViewSIMD() = default;

    KdTreeViewSIMD(std::span<const scalar_t> vals,
                   std::span<const uint64_t> dims,
                   std::span<const LeafBucket> bks,
                   point_t min_root,
                   point_t max_root,
                   std::span<const NodeBox> boxes = {})
        : ScalarView(vals,dims,bks,min_root,max_root, boxes){}

    /// @brief Adopt the spans of an existing scalar view (zero-copy).
    KdTreeViewSIMD(const ScalarView& v) noexcept
        : ScalarView(v) {}

    /// @brief Scalar view over the same storage (used for fallback paths).
    KD3_INLINE const ScalarView& as_scalar() const noexcept {
        return (const ScalarView&)*this;
    }

    /// @brief Scalar view over the same storage (used for fallback paths).
    KD3_INLINE ScalarView& as_scalar() noexcept {
        return (ScalarView&)*this;
    }

    /// @brief True when the compiled-in ISA and scalar type support the float path.
    constexpr static bool simd_available() noexcept {
#if defined(KD3_SIMD_NEON)
        return std::is_same_v<scalar_t, float> && std::is_same_v<distance_t, float>;
#else
        return false;
#endif
    }

    /// @brief True when the fixed-point (integer key) SIMD path can be used.
    constexpr static bool int_simd_available() noexcept {
#if defined(KD3_SIMD_NEON)
        return (std::is_same_v<scalar_t, std::int8_t> || std::is_same_v<scalar_t, std::int16_t>)
               && std::is_integral_v<distance_t> && std::is_signed_v<distance_t>
               && sizeof(distance_t) >= 4;
#else
        return false;
#endif
    }

    /// @brief Width the compiled-in ISA can provide (independent of user choice).
    constexpr static std::size_t native_simd_width() noexcept {
        return simd_native_width();
    }

    /// @brief Effective width. NEON exposes one 128-bit lane group (4 floats).
    constexpr static std::size_t simd_width() noexcept {
        constexpr std::size_t native = native_simd_width();
        if constexpr (native == 0) return 1;
        else return native;
    }

protected:
    // Internal traversal helpers, mirroring KdTreeView's protected interface.

    KD3_INLINE uint16_t get_dim(size_t i) const noexcept {
        constexpr size_t dims_per_word = ScalarView::dims_per_word;
        constexpr size_t dim_bits = ScalarView::dim_bits;
        const size_t block = i / dims_per_word;
        const size_t offset = (i % dims_per_word) * dim_bits;
        return static_cast<uint16_t>((split_dims[block] >> offset) & ScalarView::dim_mask);
    }

    KD3_INLINE distance_t node_dist_sq(size_t node_idx, const point_t target) const noexcept {
        const NodeBox& b = node_boxes[node_idx];
        distance_t total = {};
        for (size_t d = 0; d < Limits::D; ++d) {
            const distance_t v = static_cast<distance_t>(target[d]);
            const distance_t diff =
                std::max(std::max(static_cast<distance_t>(b.minc[d]) - v,
                                  v - static_cast<distance_t>(b.maxc[d])),
                         distance_t{});
            total += diff * diff;
        }
        return total;
    }

    /// @brief Shared 1-NN traversal used by both filtered and unfiltered queries.
    ///
    /// Filtered is the baseline; unfiltered callers pass detail::accept_all,
    /// whose checks are removed at compile time.
    template <bool WithPayload, class Accept>
    KD3_INLINE std::expected<std::conditional_t<WithPayload, KnnResult, distance_t>, error_t>
    nn1_impl_if(const point_t target, Accept&& accept) const noexcept {
        if constexpr ((WithPayload || !detail::accept_all_predicate<Accept>)
                      && cfg.has_payload != cfg_t::has_payload_t::INDEX)
            return std::unexpected{error_t::NotSupported};
        if (buckets.empty()) [[unlikely]] return std::unexpected{error_t::EmptyContainer};
        if constexpr (!simd_available() && !int_simd_available())
            return this->ScalarView::template nn1_impl_if<WithPayload>(target, accept);
        if constexpr (!WithPayload && int_simd_available()
                      && cfg.has_payload == cfg_t::has_payload_t::NONE)
            Limits::warn_integer_without_payload();

        distance_t min_dist_sq = std::numeric_limits<distance_t>::max();
        [[maybe_unused]] payload_t best_id = {};

        struct SearchNode { size_t idx; distance_t node_min_dist_sq; };
        SearchNode stack[cfg.max_stack_depth];
        size_t stack_sz = 0;
        stack[stack_sz++] = {0, scalar_t{}};

        const size_t LEAF_THRESHOLD = buckets.size() - 1;
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;

        while (stack_sz > 0) {
            auto [curr, node_min_dist_sq] = stack[--stack_sz];
            if (node_min_dist_sq >= min_dist_sq) continue;

            if (curr >= LEAF_THRESHOLD) {
                const LeafBucket& b = buckets[curr - LEAF_THRESHOLD];
                if constexpr (detail::accept_all_predicate<Accept>) {
                    if constexpr (simd_available())
                        nn1_leaf_simd<WithPayload>(b, target, min_dist_sq, best_id);
                    else if constexpr (int_simd_available())
                        nn1_leaf_int<WithPayload>(b, target, min_dist_sq, best_id);
                } else {
                    // The lane-reduced kernel keeps only the nearest point per
                    // lane. A predicate may reject those, so filtered leaves
                    // need every distance.
                    constexpr size_t L = cfg.leaf_size;
                    if constexpr (simd_available()) {
                        alignas(64) float dists[L];
                        leaf_dists_wide<simd_width()>(b, target, dists);
                        for (size_t i = 0; i < L; ++i) {
                            const payload_t id = b.ids[i];
                            if (id == Limits::INF_IDX) continue;
                            if (dists[i] >= min_dist_sq) continue;
                            if (!accept(id, target)) continue;
                            min_dist_sq = static_cast<distance_t>(dists[i]);
                            best_id = id;
                        }
                    } else if constexpr (int_simd_available()) {
                        alignas(64) distance_t dists[L];
                        leaf_dists_int(b, target, dists);
                        for (size_t i = 0; i < L; ++i) {
                            const payload_t id = b.ids[i];
                            if (id == Limits::INF_IDX) continue;
                            if (dists[i] >= min_dist_sq) continue;
                            if (!accept(id, target)) continue;
                            min_dist_sq = dists[i];
                            best_id = id;
                        }
                    }
                }
                continue;
            }

            const size_t left = 2 * curr + 1;
            const size_t right = 2 * curr + 2;

            if (tight && min_dist_sq < Limits::INF2) {
                const distance_t dl = node_dist_sq(left, target);
                const distance_t dr = node_dist_sq(right, target);
                const size_t f = dl <= dr ? left : right;
                const size_t s = dl <= dr ? right : left;
                const distance_t df = dl <= dr ? dl : dr;
                const distance_t ds = dl <= dr ? dr : dl;
                if (ds < min_dist_sq) stack[stack_sz++] = {s, ds};
                if (df < min_dist_sq) stack[stack_sz++] = {f, df};
            } else {
                uint16_t dim = get_dim(curr);
                scalar_t split = split_vals[curr];
                distance_t axis_dist = target[dim] - split;
                distance_t axis_dist_sq = axis_dist * axis_dist;
                size_t first = (axis_dist < scalar_t{}) ? left : right;
                size_t second = (axis_dist < scalar_t{}) ? right : left;
                if (axis_dist_sq < min_dist_sq) stack[stack_sz++] = {second, axis_dist_sq};
                stack[stack_sz++] = {first, distance_t{}};
            }
        }

        if (min_dist_sq >= Limits::INF2) [[unlikely]] return std::unexpected{error_t::NotFound};
        if constexpr (WithPayload) return KnnResult{min_dist_sq, best_id};
        else return min_dist_sq;
    }

    template <bool WithIndex, class Accept>
    KD3_INLINE std::expected<std::conditional_t<WithIndex, RayHit, distance_t>, error_t>
    ray_impl_if(const point_t ro, const point_t rd, scalar_t max_t, scalar_t radius,
                Accept&& accept) const noexcept {
        if constexpr ((WithIndex || !detail::accept_all_predicate<Accept>)
                      && cfg.has_payload != cfg_t::has_payload_t::INDEX)
            return std::unexpected{error_t::NotSupported};
        if constexpr (!std::is_floating_point_v<distance_t>)
            return std::unexpected{error_t::NotSupported};
        if (buckets.empty()) [[unlikely]] return std::unexpected{error_t::EmptyContainer};
        if constexpr (!simd_available())
            return this->ScalarView::template ray_impl_if<WithIndex>(ro, rd, max_t, radius, accept);

        struct RayNode { size_t idx; scalar_t t_min; scalar_t t_max; };
        RayNode stack[cfg.max_stack_depth];
        size_t stack_sz = 0;

        scalar_t best_t = max_t;
        [[maybe_unused]] payload_t best_id = Limits::INF_IDX;
        bool hit = false;

        point_t inv_rd;
        for (size_t i = 0; i < Limits::D; ++i)
            inv_rd[i] = (rd[i] == 0.0f) ? 0.0f : (1.0f / rd[i]);

        scalar_t tN = scalar_t{};
        scalar_t tF = max_t;
        for (size_t i = 0; i < Limits::D; ++i) {
            if (rd[i] == scalar_t{}) {
                if (ro[i] < min_root[i] - radius || ro[i] > max_root[i] + radius)
                    return std::unexpected{error_t::NotFound};
            } else {
                scalar_t t1 = (min_root[i] - radius - ro[i]) * inv_rd[i];
                scalar_t t2 = (max_root[i] + radius - ro[i]) * inv_rd[i];
                if (t1 > t2) { const scalar_t tmp = t1; t1 = t2; t2 = tmp; }
                tN = std::max(tN, t1);
                tF = std::min(tF, t2);
            }
        }
        if (tN > tF) return std::unexpected{error_t::NotFound};

        stack[stack_sz++] = {0, tN, tF};

        scalar_t rd_len_sq = 0.0f;
        for (size_t d = 0; d < Limits::D; ++d) rd_len_sq += rd[d] * rd[d];
        const scalar_t inv_rd_len_sq = rd_len_sq > 0.0f ? 1.0f / rd_len_sq : 0.0f;
        const scalar_t radius_sq = radius * radius;
        const scalar_t eps = radius_sq > scalar_t{} ? scalar_t{} : Limits::EPS;

        const size_t LEAF_THRESHOLD = buckets.size() - 1;
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;

        while (stack_sz > 0) {
            auto [curr, t_min, node_t_max] = stack[--stack_sz];
            if (t_min >= best_t) continue;

            if (curr >= LEAF_THRESHOLD) {
                const LeafBucket& b = buckets[curr - LEAF_THRESHOLD];
                if constexpr (detail::accept_all_predicate<Accept>)
                    ray_leaf_simd<WithIndex>(b, ro, rd, inv_rd_len_sq, radius_sq, eps,
                                             best_t, best_id, hit);
                else if constexpr (cfg.has_payload == cfg_t::has_payload_t::INDEX)
                    ray_leaf_simd_if<WithIndex>(b, ro, rd, inv_rd_len_sq, radius_sq, eps,
                                                best_t, best_id, hit, accept);
                continue;
            }

            const size_t left_child = 2 * curr + 1;
            const size_t right_child = 2 * curr + 2;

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
                        stack[stack_sz++] = {left_child, l_enter, l_exit};
                    } else {
                        stack[stack_sz++] = {left_child, l_enter, l_exit};
                        stack[stack_sz++] = {right_child, r_enter, r_exit};
                    }
                } else if (vl) {
                    stack[stack_sz++] = {left_child, l_enter, l_exit};
                } else if (vr) {
                    stack[stack_sz++] = {right_child, r_enter, r_exit};
                }
                continue;
            }

            uint16_t dim = get_dim(curr);
            scalar_t split = split_vals[curr];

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

            size_t first = rd[dim] >= 0.0f ? left_child : right_child;
            size_t second = rd[dim] >= 0.0f ? right_child : left_child;

            scalar_t t_split = (split - ro[dim]) * inv_rd[dim];
            scalar_t abs_inv_rd = inv_rd[dim] < 0.0f ? -inv_rd[dim] : inv_rd[dim];
            scalar_t t_margin = radius * abs_inv_rd;

            scalar_t t_enter_second = t_split - t_margin;
            scalar_t t_leave_first = t_split + t_margin;

            bool visit_first = t_min <= t_leave_first;
            bool visit_second = node_t_max >= t_enter_second;

            if (visit_first && visit_second) {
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

        if (hit) {
            if constexpr (WithIndex) {
                if (best_id != Limits::INF_IDX) return RayHit{best_t, best_id};
            } else {
                return static_cast<distance_t>(best_t);
            }
        }
        return std::unexpected{error_t::NotFound};
    }

    KD3_INLINE bool node_slab(size_t node_idx, const point_t& ro, const point_t& rd,
                              scalar_t radius, scalar_t t_in_min, scalar_t t_in_max,
                              scalar_t& out_enter, scalar_t& out_exit) const noexcept {
        const NodeBox& b = node_boxes[node_idx];
        scalar_t enter = t_in_min;
        scalar_t exit = t_in_max;
        for (size_t d = 0; d < Limits::D; ++d) {
            if (rd[d] == scalar_t{}) {
                if (ro[d] < b.minc[d] - radius || ro[d] > b.maxc[d] + radius) return false;
            } else {
                const scalar_t inv = scalar_t{1} / rd[d];
                scalar_t ta = (b.minc[d] - radius - ro[d]) * inv;
                scalar_t tb = (b.maxc[d] + radius - ro[d]) * inv;
                if (ta > tb) { const scalar_t tmp = ta; ta = tb; tb = tmp; }
                enter = std::max(enter, ta);
                exit = std::min(exit, tb);
                if (enter > exit) return false;
            }
        }
        out_enter = enter;
        out_exit = exit;
        return true;
    }

    /// @brief True when the SIMD top-k buffer can hold the requested k.
    template <size_t W>
    constexpr static bool knn_usable(std::size_t k) noexcept {
        return simd_available() && sizeof(payload_t) == 4 && std::is_integral_v<payload_t>
               && k <= W && cfg.has_payload == cfg_t::has_payload_t::INDEX;
    }

    /// @brief Shared k-NN traversal used by both filtered and unfiltered queries.
    ///
    /// Filtered is the baseline; unfiltered callers pass detail::accept_all,
    /// whose checks are removed at compile time.
    template <class Accept>
    KD3_INLINE std::expected<std::span<KnnResult>, error_t>
    knn_impl_if(const point_t target, std::span<KnnResult> buffer, Accept&& accept) const noexcept {
        if constexpr (cfg.has_payload != cfg_t::has_payload_t::INDEX)
            return std::unexpected{error_t::NotSupported};
        if (buckets.empty()) [[unlikely]] return std::unexpected{error_t::EmptyContainer};
        const size_t k = buffer.size();
        if (k == 0) [[unlikely]] return {};

        constexpr size_t W = simd_width();
        if constexpr (simd_available()) {
            if (k == 1) {
                auto r = nn1_impl_if<true>(target, accept);
                if (!r) return buffer.subspan(0, 0);
                buffer[0] = *r;
                return buffer.subspan(0, 1);
            }
            constexpr size_t topk_min = knn_topk_min;
            if (k >= topk_min && knn_usable<W>(k))
                return knn_simd<simd_detail::TopK4>(target, buffer, accept);
            return knn_heap_wide<W>(target, buffer, accept);
        } else if constexpr (int_simd_available()) {
            if (k == 1) {
                auto r = nn1_impl_if<true>(target, accept);
                if (!r) return buffer.subspan(0, 0);
                buffer[0] = *r;
                return buffer.subspan(0, 1);
            }
            return knn_heap_int(target, buffer, accept);
        }
        if constexpr (detail::accept_all_predicate<Accept>)
            return this->ScalarView::query_knn_inline(target, buffer);
        else
            return this->ScalarView::query_knn_if_inline(target, buffer, accept);
    }

public:
    std::expected<KnnResult, error_t> query_1nn(const point_t target) const noexcept {
        return query_1nn_inline(target);
    }

    KD3_INLINE std::expected<KnnResult, error_t> query_1nn_inline(const point_t target) const noexcept {
        return query_1nn_if_inline(target, detail::accept_all);
    }

    /// @brief Filtered 1-NN. The predicate is a hard filter on payload ids.
    template <class Accept>
    std::expected<KnnResult, error_t> query_1nn_if(const point_t target, Accept&& accept) const noexcept {
        return query_1nn_if_inline(target, accept);
    }

    template <class Accept>
    KD3_INLINE std::expected<KnnResult, error_t>
    query_1nn_if_inline(const point_t target, Accept&& accept) const noexcept {
        return nn1_impl_if<true>(target, accept);
    }

    std::expected<distance_t, error_t> query_distance2(const point_t target) const noexcept {
        return query_distance2_inline(target);
    }

    KD3_INLINE std::expected<distance_t, error_t> query_distance2_inline(const point_t target) const noexcept {
        return query_distance2_if_inline(target, detail::accept_all);
    }

    /// @brief Distance to the nearest neighbour accepted by a predicate.
    template <class Accept>
    std::expected<distance_t, error_t> query_distance2_if(const point_t target, Accept&& accept) const noexcept {
        return query_distance2_if_inline(target, accept);
    }

    template <class Accept>
    KD3_INLINE std::expected<distance_t, error_t>
    query_distance2_if_inline(const point_t target, Accept&& accept) const noexcept {
        return nn1_impl_if<false>(target, accept);
    }

    std::expected<RayHit, error_t> query_ray(const point_t ro, const point_t rd,
                                                        scalar_t max_t = Limits::INF,
                                                        scalar_t radius = scalar_t{}) const noexcept {
        return query_ray_inline(ro, rd, max_t, radius);
    }

    KD3_INLINE std::expected<RayHit, error_t> query_ray_inline(const point_t ro, const point_t rd,
                                                               scalar_t max_t = Limits::INF,
                                                               scalar_t radius = scalar_t{}) const noexcept {
        return query_ray_if_inline(ro, rd, detail::accept_all, max_t, radius);
    }

    /// @brief Nearest point whose axis-aligned box of half-size `half_extent` is hit.
    ///
    /// Distinct from query_ray: the point is a cube and the returned `t` is the
    /// box entry parameter. Uses the scalar traversal (the per-axis min/max
    /// chain does not vectorise) over the same storage.
    std::expected<RayHit, error_t> query_splat(const point_t ro, const point_t rd,
                                               scalar_t max_t = Limits::INF,
                                               scalar_t half_extent = scalar_t{}) const noexcept {
        return query_splat_inline(ro, rd, max_t, half_extent);
    }

    KD3_INLINE std::expected<RayHit, error_t> query_splat_inline(
        const point_t ro, const point_t rd, scalar_t max_t = Limits::INF,
        scalar_t half_extent = scalar_t{}) const noexcept {
        return as_scalar().query_splat_inline(ro, rd, max_t, half_extent);
    }

    /// @brief Filtered splat query. The predicate is a hard filter on payload ids.
    template <class Accept>
    std::expected<RayHit, error_t> query_splat_if(const point_t ro, const point_t rd, Accept&& accept,
                                                  scalar_t max_t = Limits::INF,
                                                  scalar_t half_extent = scalar_t{}) const noexcept {
        return as_scalar().query_splat_if(ro, rd, accept, max_t, half_extent);
    }

    template <class Accept>
    KD3_INLINE std::expected<RayHit, error_t> query_splat_if_inline(const point_t ro, const point_t rd,
                                                                    Accept&& accept,
                                                                    scalar_t max_t = Limits::INF,
                                                                    scalar_t half_extent = scalar_t{}) const noexcept {
        return as_scalar().query_splat_if_inline(ro, rd, accept, max_t, half_extent);
    }

    /// @brief Filtered ray query. The predicate is a hard filter on payload ids.
    template <class Accept>
    std::expected<RayHit, error_t> query_ray_if(const point_t ro, const point_t rd, Accept&& accept,
                                                scalar_t max_t = Limits::INF,
                                                scalar_t radius = scalar_t{}) const noexcept {
        return ray_impl_if<true>(ro, rd, max_t, radius, accept);
    }

    template <class Accept>
    KD3_INLINE std::expected<RayHit, error_t> query_ray_if_inline(const point_t ro, const point_t rd,
                                                                  Accept&& accept,
                                                                  scalar_t max_t = Limits::INF,
                                                                  scalar_t radius = scalar_t{}) const noexcept {
        return ray_impl_if<true>(ro, rd, max_t, radius, accept);
    }

    std::expected<distance_t, error_t> query_ray_distance(const point_t ro, const point_t rd,
                                                                     scalar_t max_t = Limits::INF,
                                                                     scalar_t radius = scalar_t{}) const noexcept {
        return query_ray_distance_inline(ro, rd, max_t, radius);
    }

    KD3_INLINE std::expected<distance_t, error_t> query_ray_distance_inline(const point_t ro, const point_t rd,
                                                                             scalar_t max_t = Limits::INF,
                                                                             scalar_t radius = scalar_t{}) const noexcept {
        return query_ray_distance_if_inline(ro, rd, detail::accept_all, max_t, radius);
    }

    /// @brief Distance to the nearest accepted ray hit.
    template <class Accept>
    std::expected<distance_t, error_t> query_ray_distance_if(const point_t ro, const point_t rd,
                                                             Accept&& accept,
                                                             scalar_t max_t = Limits::INF,
                                                             scalar_t radius = scalar_t{}) const noexcept {
        return ray_impl_if<false>(ro, rd, max_t, radius, accept);
    }

    template <class Accept>
    KD3_INLINE std::expected<distance_t, error_t> query_ray_distance_if_inline(
        const point_t ro, const point_t rd, Accept&& accept,
        scalar_t max_t = Limits::INF, scalar_t radius = scalar_t{}) const noexcept {
        return ray_impl_if<false>(ro, rd, max_t, radius, accept);
    }

    std::expected<std::span<KnnResult>, error_t>
    query_knn(const point_t target, std::span<KnnResult> buffer) const noexcept {
        return query_knn_inline(target, buffer);
    }

    KD3_INLINE std::expected<std::span<KnnResult>, error_t>
    query_knn_inline(const point_t target, std::span<KnnResult> buffer) const noexcept {
        return knn_impl_if(target, buffer, detail::accept_all);
    }

    /// @brief Filtered k-NN. The predicate is a hard filter on payload ids.
    template <class Accept>
    std::expected<std::span<KnnResult>, error_t>
    query_knn_if(const point_t target, std::span<KnnResult> buffer, Accept&& accept) const noexcept {
        return query_knn_if_inline(target, buffer, accept);
    }

    template <class Accept>
    KD3_INLINE std::expected<std::span<KnnResult>, error_t>
    query_knn_if_inline(const point_t target, std::span<KnnResult> buffer, Accept&& accept) const noexcept {
        return knn_impl_if(target, buffer, accept);
    }

    /// @name Range queries
    ///
    /// NEON leaf kernels evaluate the region test in bulk over the SoA leaf.
    /// Non-float or non-NEON builds fall back to the scalar view.
    /// @{

    template <class Visit>
    std::expected<size_t, error_t>
    query_box_visit(const point_t bmin, const point_t bmax, Visit&& visit) const noexcept {
        if constexpr (simd_available())
            return range_impl(detail::BoxRegion<Limits>{bmin, bmax}, detail::accept_all,
                              static_cast<Visit&&>(visit));
        else
            return as_scalar().query_box_visit(bmin, bmax, static_cast<Visit&&>(visit));
    }

    template <class Visit, class Accept>
    std::expected<size_t, error_t>
    query_box_visit_if(const point_t bmin, const point_t bmax, Visit&& visit,
                       Accept&& accept) const noexcept {
        if constexpr (simd_available())
            return range_impl(detail::BoxRegion<Limits>{bmin, bmax},
                              static_cast<Accept&&>(accept), static_cast<Visit&&>(visit));
        else
            return as_scalar().query_box_visit_if(bmin, bmax, static_cast<Visit&&>(visit),
                                                  static_cast<Accept&&>(accept));
    }

    std::expected<RangeResult, error_t>
    query_box(const point_t bmin, const point_t bmax, std::span<payload_t> out) const noexcept {
        if constexpr (simd_available())
            return range_span_impl(detail::BoxRegion<Limits>{bmin, bmax}, out,
                                   detail::accept_all);
        else
            return as_scalar().query_box(bmin, bmax, out);
    }

    KD3_INLINE std::expected<RangeResult, error_t>
    query_box_inline(const point_t bmin, const point_t bmax, std::span<payload_t> out) const noexcept {
        return query_box(bmin, bmax, out);
    }

    template <class Accept>
    std::expected<RangeResult, error_t>
    query_box_if(const point_t bmin, const point_t bmax, std::span<payload_t> out,
                 Accept&& accept) const noexcept {
        if constexpr (simd_available())
            return range_span_impl(detail::BoxRegion<Limits>{bmin, bmax}, out,
                                   static_cast<Accept&&>(accept));
        else
            return as_scalar().query_box_if(bmin, bmax, out, static_cast<Accept&&>(accept));
    }

    template <class Accept>
    KD3_INLINE std::expected<RangeResult, error_t>
    query_box_if_inline(const point_t bmin, const point_t bmax, std::span<payload_t> out,
                        Accept&& accept) const noexcept {
        return query_box_if(bmin, bmax, out, static_cast<Accept&&>(accept));
    }

    template <class Visit>
    std::expected<size_t, error_t>
    query_sphere_visit(const point_t center, scalar_t radius, Visit&& visit) const noexcept {
        if constexpr (simd_available()) {
            const distance_t r = static_cast<distance_t>(radius);
            return range_impl(detail::SphereRegion<Limits>{center, radius, r * r},
                              detail::accept_all, static_cast<Visit&&>(visit));
        } else {
            return as_scalar().query_sphere_visit(center, radius, static_cast<Visit&&>(visit));
        }
    }

    template <class Visit, class Accept>
    std::expected<size_t, error_t>
    query_sphere_visit_if(const point_t center, scalar_t radius, Visit&& visit,
                          Accept&& accept) const noexcept {
        if constexpr (simd_available()) {
            const distance_t r = static_cast<distance_t>(radius);
            return range_impl(detail::SphereRegion<Limits>{center, radius, r * r},
                              static_cast<Accept&&>(accept), static_cast<Visit&&>(visit));
        } else {
            return as_scalar().query_sphere_visit_if(center, radius, static_cast<Visit&&>(visit),
                                                     static_cast<Accept&&>(accept));
        }
    }

    std::expected<RangeResult, error_t>
    query_sphere(const point_t center, scalar_t radius, std::span<payload_t> out) const noexcept {
        if constexpr (simd_available()) {
            const distance_t r = static_cast<distance_t>(radius);
            return range_span_impl(detail::SphereRegion<Limits>{center, radius, r * r}, out,
                                   detail::accept_all);
        } else {
            return as_scalar().query_sphere(center, radius, out);
        }
    }

    KD3_INLINE std::expected<RangeResult, error_t>
    query_sphere_inline(const point_t center, scalar_t radius, std::span<payload_t> out) const noexcept {
        return query_sphere(center, radius, out);
    }

    template <class Accept>
    std::expected<RangeResult, error_t>
    query_sphere_if(const point_t center, scalar_t radius, std::span<payload_t> out,
                    Accept&& accept) const noexcept {
        if constexpr (simd_available()) {
            const distance_t r = static_cast<distance_t>(radius);
            return range_span_impl(detail::SphereRegion<Limits>{center, radius, r * r}, out,
                                   static_cast<Accept&&>(accept));
        } else {
            return as_scalar().query_sphere_if(center, radius, out, static_cast<Accept&&>(accept));
        }
    }

    template <class Accept>
    KD3_INLINE std::expected<RangeResult, error_t>
    query_sphere_if_inline(const point_t center, scalar_t radius, std::span<payload_t> out,
                           Accept&& accept) const noexcept {
        return query_sphere_if(center, radius, out, static_cast<Accept&&>(accept));
    }

    /// @}

private:
    /// @brief Emit one already-accepted-candidate lane (padding and filter checked).
    template <class Accept, class Sink>
    KD3_INLINE void range_emit(size_t i, const LeafBucket& b, Accept& accept, Sink& sink,
                               size_t& found, bool& stopped) const noexcept {
        payload_t id = Limits::INF_IDX;
        if constexpr (cfg.has_payload == cfg_t::has_payload_t::INDEX) {
            if (b.ids[i] == Limits::INF_IDX) return;
            id = b.ids[i];
        } else {
            if (b.coords[0][i] == Limits::INF) return;
        }

        point_t p;
        for (size_t d = 0; d < Limits::D; ++d) p[d] = b.coords[d][i];

        if constexpr (!detail::accept_all_predicate<Accept>) {
            if (!accept(id, p)) return;
        }

        ++found;
        if (!this->ScalarView::template invoke_sink<Sink>(sink, id, p)) stopped = true;
    }

    template <class Accept, class Sink>
    KD3_INLINE void range_emit_mask(unsigned mask, size_t base, const LeafBucket& b,
                                    Accept& accept, Sink& sink, size_t& found,
                                    bool& stopped) const noexcept {
        while (mask != 0u && !stopped) {
            const unsigned lane = static_cast<unsigned>(std::countr_zero(mask));
            mask &= mask - 1u;
            range_emit(base + lane, b, accept, sink, found, stopped);
        }
    }

#if defined(KD3_SIMD_NEON)
    /// @brief Pack four all-zero/all-ones NEON lanes into a 4-bit lane mask.
    KD3_INLINE static unsigned range_mask_bits(uint32x4_t m) noexcept {
        alignas(16) uint32_t lanes[4];
        vst1q_u32(lanes, m);
        return (lanes[0] & 1u) | (lanes[1] & 2u) | (lanes[2] & 4u) | (lanes[3] & 8u);
    }
#endif

    /// @brief NEON leaf prefilter for box / sphere regions, then per-lane emit.
    template <size_t W, class Region, class Accept, class Sink>
    KD3_INLINE void range_leaf(const LeafBucket& b, const Region& region, Accept& accept,
                               Sink& sink, size_t& found, bool& stopped) const noexcept {
        constexpr size_t D = Limits::D;
        constexpr size_t L = cfg.leaf_size;
        size_t i = 0;

        if constexpr (std::is_same_v<Region, detail::BoxRegion<Limits>>) {
#if defined(KD3_SIMD_NEON)
            static_assert(W == 4);
            float32x4_t vlo[D], vhi[D];
            for (size_t d = 0; d < D; ++d) {
                vlo[d] = vdupq_n_f32(static_cast<float>(region.bmin[d]));
                vhi[d] = vdupq_n_f32(static_cast<float>(region.bmax[d]));
            }
            for (; i + 4 <= L; i += 4) {
                uint32x4_t inside = vdupq_n_u32(0xFFFFFFFFu);
                for (size_t d = 0; d < D; ++d) {
                    const float32x4_t c = vld1q_f32(&b.coords[d][i]);
                    inside = vandq_u32(inside, vcgeq_f32(c, vlo[d]));
                    inside = vandq_u32(inside, vcleq_f32(c, vhi[d]));
                }
                range_emit_mask(range_mask_bits(inside), i, b, accept, sink, found, stopped);
                if (stopped) return;
            }
#endif
            for (; i < L && !stopped; ++i) {
                point_t p;
                for (size_t d = 0; d < D; ++d) p[d] = b.coords[d][i];
                if (region.contains(p)) range_emit(i, b, accept, sink, found, stopped);
            }
        } else if constexpr (std::is_same_v<Region, detail::SphereRegion<Limits>>) {
            alignas(16) float dists[L];
            leaf_dists_wide<W>(b, region.center, dists);
#if defined(KD3_SIMD_NEON)
            static_assert(W == 4);
            const float32x4_t vr2 = vdupq_n_f32(static_cast<float>(region.radius_sq));
            for (; i + 4 <= L; i += 4) {
                const uint32x4_t m = vcleq_f32(vld1q_f32(&dists[i]), vr2);
                range_emit_mask(range_mask_bits(m), i, b, accept, sink, found, stopped);
                if (stopped) return;
            }
#endif
            for (; i < L && !stopped; ++i)
                if (dists[i] <= static_cast<float>(region.radius_sq))
                    range_emit(i, b, accept, sink, found, stopped);
        } else {
            for (; i < L && !stopped; ++i) {
                point_t p;
                for (size_t d = 0; d < D; ++d) p[d] = b.coords[d][i];
                if (region.contains(p)) range_emit(i, b, accept, sink, found, stopped);
            }
        }
    }

    template <class Region, class Accept, class Sink>
    KD3_INLINE std::expected<size_t, error_t>
    range_impl(const Region& region, Accept&& accept, Sink&& sink) const noexcept {
        if constexpr (!detail::accept_all_predicate<Accept>
                      && cfg.has_payload != cfg_t::has_payload_t::INDEX)
            return std::unexpected{error_t::NotSupported};
        if (buckets.empty()) [[unlikely]] return std::unexpected{error_t::EmptyContainer};
        if constexpr (requires(const Region& r) { r.empty(); }) {
            if (region.empty()) return size_t{0};
        }

        size_t found = 0;
        bool stopped = false;

        struct RangeNode { size_t idx; };
        RangeNode stack[cfg.max_stack_depth];
        size_t stack_sz = 0;
        stack[stack_sz++] = {0};

        const size_t LEAF_THRESHOLD = buckets.size() - 1;
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;
        constexpr size_t W = simd_width();

        while (stack_sz > 0 && !stopped) {
            const size_t curr = stack[--stack_sz].idx;
            if (tight && !region.intersects(node_boxes[curr])) continue;

            if (curr >= LEAF_THRESHOLD) {
                const LeafBucket& b = buckets[curr - LEAF_THRESHOLD];
                range_leaf<W>(b, region, accept, sink, found, stopped);
                continue;
            }

            const size_t left = 2 * curr + 1;
            const size_t right = 2 * curr + 2;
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

    template <class Region, class Accept>
    KD3_INLINE std::expected<RangeResult, error_t>
    range_span_impl(const Region& region, std::span<payload_t> out,
                    Accept&& accept) const noexcept {
        if constexpr (cfg.has_payload != cfg_t::has_payload_t::INDEX) {
            return std::unexpected{error_t::NotSupported};
        } else {
            const size_t cap = out.size();
            size_t written = 0;
            auto sink = [&](payload_t id, const point_t&) noexcept {
                if (written < cap) out[written++] = id;
                return true;
            };
            auto r = range_impl(region, static_cast<Accept&&>(accept), sink);
            if (!r) return std::unexpected{r.error()};
            return RangeResult{*r, written};
        }
    }

    template <bool WithPayload>
    KD3_INLINE void nn1_leaf_simd(const LeafBucket& b, const point_t target,
                                  distance_t& min_dist_sq, payload_t& best_id) const noexcept {
#if defined(KD3_SIMD_NEON)
        constexpr size_t D = Limits::D;
        constexpr size_t L = cfg.leaf_size;
        constexpr size_t W = simd_width();
        static_assert(W == 4);

        size_t i = 0;
        float32x4_t vmin = vdupq_n_f32(std::numeric_limits<float>::max());
        uint32x4_t vidx = vdupq_n_u32(0);
        const int32x4_t lane_base = vld1q_s32(simd_detail::lane_id);
        for (; i + 4 <= L; i += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t d = 0; d < D; ++d) {
                const float32x4_t c = vld1q_f32(&b.coords[d][i]);
                const float32x4_t diff = vsubq_f32(c, vdupq_n_f32(static_cast<float>(target[d])));
                acc = vfmaq_f32(acc, diff, diff);
            }
            const uint32x4_t mask = vcltq_f32(acc, vmin);
            vmin = vminq_f32(vmin, acc);
            const int32x4_t idxv = vaddq_s32(lane_base, vdupq_n_s32(static_cast<int>(i)));
            vidx = vbslq_u32(mask, vreinterpretq_u32_s32(idxv), vidx);
        }
        if (i != 0) {
            alignas(16) float mins[4];
            alignas(16) int idxs[4];
            vst1q_f32(mins, vmin);
            vst1q_s32(idxs, vreinterpretq_s32_u32(vidx));
            for (int k = 0; k < 4; ++k) {
                if (mins[k] < min_dist_sq) {
                    min_dist_sq = mins[k];
                    if constexpr (WithPayload && cfg.has_payload == cfg_t::has_payload_t::INDEX) best_id = b.ids[idxs[k]];
                }
            }
        }

        for (; i < L; ++i) {
            float dsq = 0.0f;
            for (size_t d = 0; d < D; ++d) {
                const float diff = static_cast<float>(target[d]) - b.coords[d][i];
                dsq += diff * diff;
            }
            if (dsq < min_dist_sq) {
                min_dist_sq = dsq;
                if constexpr (WithPayload && cfg.has_payload == cfg_t::has_payload_t::INDEX) best_id = b.ids[i];
            }
        }
#endif
    }

    template <bool WithIndex>
    KD3_INLINE void ray_leaf_simd(const LeafBucket& b, const point_t& ro, const point_t& rd,
                                  scalar_t inv_rd_len_sq, scalar_t radius_sq, scalar_t eps,
                                  scalar_t& best_t, payload_t& best_id, bool& hit) const noexcept {
#if defined(KD3_SIMD_NEON)
        constexpr size_t D = Limits::D;
        constexpr size_t L = cfg.leaf_size;
        constexpr size_t W = simd_width();
        static_assert(W == 4);

        const float best_in = static_cast<float>(best_t);
        size_t i = 0;
        float32x4_t vro[D], vrd[D];
        for (size_t d = 0; d < D; ++d) {
            vro[d] = vdupq_n_f32(static_cast<float>(ro[d]));
            vrd[d] = vdupq_n_f32(static_cast<float>(rd[d]));
        }
        const float32x4_t vinv = vdupq_n_f32(inv_rd_len_sq);
        const float32x4_t vbest = vdupq_n_f32(best_in);
        const float32x4_t vzero = vdupq_n_f32(0.0f);
        const float32x4_t vrad = vdupq_n_f32(radius_sq + eps);
        const float32x4_t vinf = vdupq_n_f32(Limits::template INF_v<float>());
        float32x4_t vmin = vinf;
        uint32x4_t vidx = vdupq_n_u32(0);
        const int32x4_t lane_base = vld1q_s32(simd_detail::lane_id);
        for (; i + 4 <= L; i += 4) {
            float32x4_t tsum = vdupq_n_f32(0.0f);
            for (size_t d = 0; d < D; ++d) {
                const float32x4_t c = vld1q_f32(&b.coords[d][i]);
                tsum = vfmaq_f32(tsum, vsubq_f32(c, vro[d]), vrd[d]);
            }
            const float32x4_t t = vmulq_f32(tsum, vinv);
            float32x4_t ds = vdupq_n_f32(0.0f);
            for (size_t d = 0; d < D; ++d) {
                const float32x4_t px = vfmaq_f32(vro[d], t, vrd[d]);
                const float32x4_t diff = vsubq_f32(vld1q_f32(&b.coords[d][i]), px);
                ds = vfmaq_f32(ds, diff, diff);
            }
            uint32x4_t m = vandq_u32(vcgeq_f32(t, vzero), vcltq_f32(t, vbest));
            m = vandq_u32(m, vcleq_f32(ds, vrad));
            const float32x4_t cand = vbslq_f32(m, t, vinf);
            const uint32x4_t cm = vcltq_f32(cand, vmin);
            vmin = vminq_f32(vmin, cand);
            const int32x4_t idxv = vaddq_s32(lane_base, vdupq_n_s32(static_cast<int>(i)));
            vidx = vbslq_u32(cm, vreinterpretq_u32_s32(idxv), vidx);
        }
        if (i != 0) {
            alignas(16) float mins[4];
            alignas(16) int idxs[4];
            vst1q_f32(mins, vmin);
            vst1q_s32(idxs, vreinterpretq_s32_u32(vidx));
            for (int k = 0; k < 4; ++k) {
                if (mins[k] < best_t) {
                    best_t = mins[k];
                    if constexpr (WithIndex && cfg.has_payload == cfg_t::has_payload_t::INDEX) best_id = b.ids[idxs[k]];
                    hit = true;
                }
            }
        }

        for (; i < L; ++i) {
            float t_num = 0.0f;
            for (size_t d = 0; d < D; ++d)
                t_num += (static_cast<float>(b.coords[d][i]) - ro[d]) * rd[d];
            const float t = t_num * inv_rd_len_sq;
            if (t >= 0.0f && t < best_t) {
                float dist_sq = 0.0f;
                for (size_t d = 0; d < D; ++d) {
                    const float px = ro[d] + t * rd[d];
                    const float diff = static_cast<float>(b.coords[d][i]) - px;
                    dist_sq += diff * diff;
                }
                if (dist_sq <= radius_sq + eps) {
                    best_t = t;
                    if constexpr (WithIndex && cfg.has_payload == cfg_t::has_payload_t::INDEX) best_id = b.ids[i];
                    hit = true;
                }
            }
        }
#endif
    }

    /// @brief Filtered ray leaf: vectorized slab/point tests, predicate applied
    /// to every candidate before it can update the closest hit.
    template <bool WithIndex, class Accept>
    KD3_INLINE void ray_leaf_simd_if(const LeafBucket& b, const point_t& ro, const point_t& rd,
                                     scalar_t inv_rd_len_sq, scalar_t radius_sq, scalar_t eps,
                                     scalar_t& best_t, payload_t& best_id, bool& hit,
                                     Accept&& accept) const noexcept {
#if defined(KD3_SIMD_NEON)
        constexpr size_t D = Limits::D;
        constexpr size_t L = cfg.leaf_size;
        constexpr size_t W = simd_width();
        static_assert(W == 4);

        alignas(16) float ts[L];
        const float best_in = static_cast<float>(best_t);
        size_t i = 0;
        float32x4_t vro[D], vrd[D];
        for (size_t d = 0; d < D; ++d) {
            vro[d] = vdupq_n_f32(static_cast<float>(ro[d]));
            vrd[d] = vdupq_n_f32(static_cast<float>(rd[d]));
        }
        const float32x4_t vinv = vdupq_n_f32(inv_rd_len_sq);
        const float32x4_t vbest = vdupq_n_f32(best_in);
        const float32x4_t vzero = vdupq_n_f32(0.0f);
        const float32x4_t vrad = vdupq_n_f32(radius_sq + eps);
        const float32x4_t vinf = vdupq_n_f32(Limits::template INF_v<float>());
        for (; i + 4 <= L; i += 4) {
            float32x4_t tsum = vdupq_n_f32(0.0f);
            for (size_t d = 0; d < D; ++d) {
                const float32x4_t c = vld1q_f32(&b.coords[d][i]);
                tsum = vfmaq_f32(tsum, vsubq_f32(c, vro[d]), vrd[d]);
            }
            const float32x4_t t = vmulq_f32(tsum, vinv);
            float32x4_t ds = vdupq_n_f32(0.0f);
            for (size_t d = 0; d < D; ++d) {
                const float32x4_t px = vfmaq_f32(vro[d], t, vrd[d]);
                const float32x4_t diff = vsubq_f32(vld1q_f32(&b.coords[d][i]), px);
                ds = vfmaq_f32(ds, diff, diff);
            }
            const uint32x4_t m = vandq_u32(vandq_u32(vcgeq_f32(t, vzero), vcltq_f32(t, vbest)),
                                           vcleq_f32(ds, vrad));
            vst1q_f32(&ts[i], vbslq_f32(m, t, vinf));
        }

        for (; i < L; ++i) {
            float t_num = 0.0f;
            for (size_t d = 0; d < D; ++d)
                t_num += (static_cast<float>(b.coords[d][i]) - ro[d]) * rd[d];
            const float t = t_num * inv_rd_len_sq;
            float dist_sq = 0.0f;
            for (size_t d = 0; d < D; ++d) {
                const float px = ro[d] + t * rd[d];
                const float diff = static_cast<float>(b.coords[d][i]) - px;
                dist_sq += diff * diff;
            }
            ts[i] = (t >= 0.0f && t < best_t && dist_sq <= radius_sq + eps)
                        ? t
                        : Limits::template INF_v<float>();
        }

        for (size_t j = 0; j < L; ++j) {
            if (!(ts[j] < best_t)) continue;
            const payload_t id = b.ids[j];
            if (id == Limits::INF_IDX) continue;
            if (!accept(id, ro, rd)) continue;
            best_t = static_cast<scalar_t>(ts[j]);
            if constexpr (WithIndex) best_id = id;
            hit = true;
        }
#endif
    }

    KD3_INLINE void leaf_dists_int(const LeafBucket& b, const point_t target,
                                   distance_t* dists) const noexcept {
        constexpr size_t D = Limits::D;
        constexpr size_t L = cfg.leaf_size;
        size_t i = 0;
        if constexpr (sizeof(scalar_t) == 1) {
#if defined(KD3_SIMD_NEON)
            for (; i + 8 <= L; i += 8) {
                int32x4_t acc_lo = vdupq_n_s32(0);
                int32x4_t acc_hi = vdupq_n_s32(0);
                for (size_t d = 0; d < D; ++d) {
                    const int8x8_t c8 = vld1_s8(&b.coords[d][i]);
                    const int16x8_t c = vmovl_s8(c8);
                    const int16x8_t diff =
                        vsubq_s16(c, vdupq_n_s16(static_cast<std::int16_t>(target[d])));
                    acc_lo = vaddq_s32(acc_lo,
                                       vmull_s16(vget_low_s16(diff), vget_low_s16(diff)));
                    acc_hi = vaddq_s32(acc_hi,
                                       vmull_s16(vget_high_s16(diff), vget_high_s16(diff)));
                }
                alignas(16) std::int32_t tmp[8];
                vst1q_s32(tmp, acc_lo);
                vst1q_s32(tmp + 4, acc_hi);
                for (size_t j = 0; j < 8; ++j)
                    dists[i + j] = static_cast<distance_t>(tmp[j]);
            }
#endif
        } else {
#if defined(KD3_SIMD_NEON)
            for (; i + 8 <= L; i += 8) {
                int64x2_t acc0 = vdupq_n_s64(0);
                int64x2_t acc1 = vdupq_n_s64(0);
                int64x2_t acc2 = vdupq_n_s64(0);
                int64x2_t acc3 = vdupq_n_s64(0);
                for (size_t d = 0; d < D; ++d) {
                    const int16x8_t c = vld1q_s16(&b.coords[d][i]);
                    const int32x4_t c_lo = vmovl_s16(vget_low_s16(c));
                    const int32x4_t c_hi = vmovl_s16(vget_high_s16(c));
                    const int32x4_t d_lo =
                        vsubq_s32(c_lo, vdupq_n_s32(static_cast<std::int32_t>(target[d])));
                    const int32x4_t d_hi =
                        vsubq_s32(c_hi, vdupq_n_s32(static_cast<std::int32_t>(target[d])));
                    acc0 = vaddq_s64(acc0, vmull_s32(vget_low_s32(d_lo), vget_low_s32(d_lo)));
                    acc1 = vaddq_s64(acc1, vmull_s32(vget_high_s32(d_lo), vget_high_s32(d_lo)));
                    acc2 = vaddq_s64(acc2, vmull_s32(vget_low_s32(d_hi), vget_low_s32(d_hi)));
                    acc3 = vaddq_s64(acc3, vmull_s32(vget_high_s32(d_hi), vget_high_s32(d_hi)));
                }
                alignas(16) std::int64_t tmp[8];
                vst1q_s64(tmp, acc0);
                vst1q_s64(tmp + 2, acc1);
                vst1q_s64(tmp + 4, acc2);
                vst1q_s64(tmp + 6, acc3);
                for (size_t j = 0; j < 8; ++j)
                    dists[i + j] = static_cast<distance_t>(tmp[j]);
            }
#endif
        }
        for (; i < L; ++i) {
            long long s = 0;
            for (size_t d = 0; d < D; ++d) {
                const long long diff =
                    static_cast<long long>(target[d]) - static_cast<long long>(b.coords[d][i]);
                s += diff * diff;
            }
            dists[i] = static_cast<distance_t>(s);
        }
    }

    template <bool WithPayload>
    KD3_INLINE void nn1_leaf_int(const LeafBucket& b, const point_t target,
                                 distance_t& min_dist_sq, payload_t& best_id) const noexcept {
        constexpr size_t L = cfg.leaf_size;
        alignas(64) distance_t dists[L];
        leaf_dists_int(b, target, dists);

        distance_t leaf_min = std::numeric_limits<distance_t>::max();
        for (size_t i = 0; i < L; ++i)
            if (dists[i] < leaf_min) leaf_min = dists[i];
        if (leaf_min >= min_dist_sq) return;

        constexpr bool skip_pad = cfg.has_payload == cfg_t::has_payload_t::INDEX;
        for (size_t i = 0; i < L; ++i) {
            if constexpr (skip_pad) {
                if (b.ids[i] == Limits::INF_IDX) continue;
            }
            if (dists[i] < min_dist_sq) {
                min_dist_sq = dists[i];
                if constexpr (WithPayload && cfg.has_payload == cfg_t::has_payload_t::INDEX) best_id = b.ids[i];
            }
        }
    }

    /// @brief k-NN for fixed-point keys: vectorized leaf distances + scalar heap.
    template <class Accept>
    KD3_INLINE std::expected<std::span<KnnResult>, error_t>
    knn_heap_int(const point_t target, std::span<KnnResult> buffer, Accept&& accept) const noexcept {
        constexpr size_t L = cfg.leaf_size;
        const size_t k = buffer.size();
        size_t heap_size = 0;

        auto push_heap = [&](distance_t dist, payload_t id) {
            if (heap_size < k) {
                buffer[heap_size] = {dist, id};
                heap_size++;
                std::push_heap(buffer.begin(), buffer.begin() + heap_size);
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

        struct SearchNode { size_t idx; distance_t min_dist_sq; };
        SearchNode stack[cfg.max_stack_depth];
        size_t stack_sz = 0;
        stack[stack_sz++] = {0, distance_t{}};

        const size_t LEAF_THRESHOLD = buckets.size() - 1;
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;

        while (stack_sz > 0) {
            auto [curr, node_min_dist] = stack[--stack_sz];
            if (heap_size == k && node_min_dist >= buffer.front().dist_sq) continue;

            if (curr >= LEAF_THRESHOLD) {
                const LeafBucket& b = buckets[curr - LEAF_THRESHOLD];
                alignas(64) distance_t dists[L];
                leaf_dists_int(b, target, dists);

                distance_t leaf_min = std::numeric_limits<distance_t>::max();
                for (size_t i = 0; i < L; ++i)
                    if (dists[i] < leaf_min) leaf_min = dists[i];

                const distance_t bound_now =
                    heap_size < k ? Limits::INF2 : buffer.front().dist_sq;
                if constexpr (detail::accept_all_predicate<Accept>) {
                    if (leaf_min < bound_now)
                        for (size_t i = 0; i < L; ++i)
                            if (b.ids[i] != Limits::INF_IDX) push_heap(dists[i], b.ids[i]);
                } else {
                    if (leaf_min < bound_now)
                        for (size_t i = 0; i < L; ++i) {
                            const payload_t id = b.ids[i];
                            if (id == Limits::INF_IDX) continue;
                            const distance_t bound =
                                heap_size < k ? Limits::INF2 : buffer.front().dist_sq;
                            if (dists[i] >= bound) continue;
                            if (!accept(id, target)) continue;
                            push_heap(dists[i], id);
                        }
                }
                continue;
            }

            const size_t left = 2 * curr + 1;
            const size_t right = 2 * curr + 2;
            const distance_t bound = heap_size < k ? Limits::INF2 : buffer.front().dist_sq;

            if (tight && bound < Limits::INF2) {
                const distance_t dl = node_dist_sq(left, target);
                const distance_t dr = node_dist_sq(right, target);
                const size_t f = dl <= dr ? left : right;
                const size_t s = dl <= dr ? right : left;
                const distance_t df = dl <= dr ? dl : dr;
                const distance_t ds = dl <= dr ? dr : dl;
                if (ds < bound) stack[stack_sz++] = {s, ds};
                if (df < bound) stack[stack_sz++] = {f, df};
            } else {
                uint16_t dim = get_dim(curr);
                scalar_t split = split_vals[curr];
                distance_t axis_dist = target[dim] - split;
                distance_t axis_dist_sq = axis_dist * axis_dist;
                size_t first = (axis_dist < scalar_t{}) ? left : right;
                size_t second = (axis_dist < scalar_t{}) ? right : left;
                if (heap_size < k || axis_dist_sq < buffer.front().dist_sq)
                    stack[stack_sz++] = {second, axis_dist_sq};
                stack[stack_sz++] = {first, distance_t{}};
            }
        }

        sort(buffer.begin(), buffer.begin() + heap_size);
        return buffer.subspan(0, heap_size);
    }

    /// @brief Squared distances of every point in a leaf, vectorized across lanes.
    template <size_t W>
    KD3_INLINE void leaf_dists_wide(const LeafBucket& b, const point_t target, float* dists) const noexcept {
        constexpr size_t D = Limits::D;
        constexpr size_t L = cfg.leaf_size;
        size_t i = 0;
#if defined(KD3_SIMD_NEON)
        static_assert(W == 4);
        for (; i + 4 <= L; i += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t d = 0; d < D; ++d) {
                const float32x4_t c = vld1q_f32(&b.coords[d][i]);
                const float32x4_t diff = vsubq_f32(c, vdupq_n_f32(static_cast<float>(target[d])));
                acc = vfmaq_f32(acc, diff, diff);
            }
            vst1q_f32(&dists[i], acc);
        }
#endif
        for (; i < L; ++i) {
            float dsq = 0.0f;
            for (size_t d = 0; d < D; ++d) {
                const float diff = static_cast<float>(target[d]) - b.coords[d][i];
                dsq += diff * diff;
            }
            dists[i] = dsq;
        }
    }

    template <class TK>
    KD3_INLINE void leaf_dists_tk(const LeafBucket& b, const point_t target, float* dists) const noexcept {
        leaf_dists_wide<TK::W>(b, target, dists);
    }

    template <class TK, class Accept>
    KD3_INLINE std::expected<std::span<KnnResult>, error_t>
    knn_simd(const point_t target, std::span<KnnResult> buffer, Accept&& accept) const noexcept {
        constexpr size_t W = TK::W;
        constexpr size_t L = cfg.leaf_size;
        const size_t k = buffer.size();

        TK tk(static_cast<unsigned>(k));

        struct SearchNode { size_t idx; distance_t min_dist_sq; };
        SearchNode stack[cfg.max_stack_depth];
        size_t stack_sz = 0;
        stack[stack_sz++] = {0, distance_t{}};

        const size_t LEAF_THRESHOLD = buckets.size() - 1;
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;

        float bound = static_cast<float>(Limits::INF2);

        while (stack_sz > 0) {
            auto [curr, node_min_dist] = stack[--stack_sz];
            if (node_min_dist >= bound) continue;

            if (curr >= LEAF_THRESHOLD) {
                const LeafBucket& b = buckets[curr - LEAF_THRESHOLD];
                alignas(64) float dists[L];
                leaf_dists_tk<TK>(b, target, dists);
                if constexpr (detail::accept_all_predicate<Accept>) {
                    for (size_t i = 0; i < L; ++i)
                        if (dists[i] < bound) tk.insert(dists[i], static_cast<unsigned>(b.ids[i]));
                } else {
                    for (size_t i = 0; i < L; ++i) {
                        if (dists[i] >= bound) continue;
                        const payload_t id = b.ids[i];
                        if (!accept(id, target)) continue;
                        tk.insert(dists[i], static_cast<unsigned>(id));
                    }
                }
                bound = tk.bound();
                if (bound > static_cast<float>(Limits::INF2)) bound = static_cast<float>(Limits::INF2);
                continue;
            }

            const size_t left = 2 * curr + 1;
            const size_t right = 2 * curr + 2;

            if (tight && bound < static_cast<float>(Limits::INF2)) {
                const distance_t dl = node_dist_sq(left, target);
                const distance_t dr = node_dist_sq(right, target);
                const size_t f = dl <= dr ? left : right;
                const size_t s = dl <= dr ? right : left;
                const distance_t df = dl <= dr ? dl : dr;
                const distance_t ds = dl <= dr ? dr : dl;
                if (ds < bound) stack[stack_sz++] = {s, ds};
                if (df < bound) stack[stack_sz++] = {f, df};
            } else {
                uint16_t dim = get_dim(curr);
                scalar_t split = split_vals[curr];
                distance_t axis_dist = target[dim] - split;
                distance_t axis_dist_sq = axis_dist * axis_dist;
                size_t first = (axis_dist < scalar_t{}) ? left : right;
                size_t second = (axis_dist < scalar_t{}) ? right : left;
                if (axis_dist_sq < bound) stack[stack_sz++] = {second, axis_dist_sq};
                stack[stack_sz++] = {first, distance_t{}};
            }
        }

        alignas(64) float ds[W];
        alignas(64) unsigned ps[W];
        tk.store(ds, ps);

        size_t valid = 0;
        for (size_t i = 0; i < k && i < W; ++i) {
            if (ds[i] < static_cast<float>(Limits::INF2)) {
                buffer[i] = KnnResult{static_cast<distance_t>(ds[i]), static_cast<payload_t>(ps[i])};
                ++valid;
            } else {
                break;
            }
        }
        return buffer.subspan(0, valid);
    }

    /// @brief k-NN with vectorized leaf distances but a scalar max-heap.
    template <size_t W, class Accept>
    KD3_INLINE std::expected<std::span<KnnResult>, error_t>
    knn_heap_wide(const point_t target, std::span<KnnResult> buffer, Accept&& accept) const noexcept {
        constexpr size_t L = cfg.leaf_size;
        const size_t k = buffer.size();
        size_t heap_size = 0;

        auto push_heap = [&](distance_t dist, payload_t id) {
            if (heap_size < k) {
                buffer[heap_size] = {dist, id};
                heap_size++;
                std::push_heap(buffer.begin(), buffer.begin() + heap_size);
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

        struct SearchNode { size_t idx; distance_t min_dist_sq; };
        SearchNode stack[cfg.max_stack_depth];
        size_t stack_sz = 0;
        stack[stack_sz++] = {0, distance_t{}};

        const size_t LEAF_THRESHOLD = buckets.size() - 1;
        bool tight = false;
        if constexpr (cfg.has_aabb) tight = node_boxes.size() >= 2 * buckets.size() - 1;

        while (stack_sz > 0) {
            auto [curr, node_min_dist] = stack[--stack_sz];
            if (heap_size == k && node_min_dist >= buffer.front().dist_sq) continue;

            if (curr >= LEAF_THRESHOLD) {
                const LeafBucket& b = buckets[curr - LEAF_THRESHOLD];
                alignas(64) float dists[L];
                leaf_dists_wide<W>(b, target, dists);

                distance_t leaf_min = std::numeric_limits<distance_t>::max();
                for (size_t i = 0; i < L; ++i)
                    if (dists[i] < leaf_min) leaf_min = dists[i];

                const distance_t bound_now = heap_size < k ? Limits::INF2 : buffer.front().dist_sq;
                if constexpr (detail::accept_all_predicate<Accept>) {
                    if (leaf_min < bound_now)
                        for (size_t i = 0; i < L; ++i)
                            push_heap(static_cast<distance_t>(dists[i]), b.ids[i]);
                } else {
                    if (leaf_min < bound_now)
                        for (size_t i = 0; i < L; ++i) {
                            const payload_t id = b.ids[i];
                            if (id == Limits::INF_IDX) continue;
                            const distance_t bound =
                                heap_size < k ? Limits::INF2 : buffer.front().dist_sq;
                            if (dists[i] >= bound) continue;
                            if (!accept(id, target)) continue;
                            push_heap(static_cast<distance_t>(dists[i]), id);
                        }
                }
                continue;
            }

            const size_t left = 2 * curr + 1;
            const size_t right = 2 * curr + 2;
            const distance_t bound = heap_size < k ? Limits::INF2 : buffer.front().dist_sq;

            if (tight && bound < Limits::INF2) {
                const distance_t dl = node_dist_sq(left, target);
                const distance_t dr = node_dist_sq(right, target);
                const size_t f = dl <= dr ? left : right;
                const size_t s = dl <= dr ? right : left;
                const distance_t df = dl <= dr ? dl : dr;
                const distance_t ds = dl <= dr ? dr : dl;
                if (ds < bound) stack[stack_sz++] = {s, ds};
                if (df < bound) stack[stack_sz++] = {f, df};
            } else {
                uint16_t dim = get_dim(curr);
                scalar_t split = split_vals[curr];
                distance_t axis_dist = target[dim] - split;
                distance_t axis_dist_sq = axis_dist * axis_dist;
                size_t first = (axis_dist < scalar_t{}) ? left : right;
                size_t second = (axis_dist < scalar_t{}) ? right : left;
                if (heap_size < k || axis_dist_sq < buffer.front().dist_sq)
                    stack[stack_sz++] = {second, axis_dist_sq};
                stack[stack_sz++] = {first, distance_t{}};
            }
        }

        sort(buffer.begin(), buffer.begin() + heap_size);
        size_t valid = 0;
        for (size_t i = 0; i < heap_size; ++i) {
            if (buffer[i].dist_sq < Limits::INF2) valid++;
            else break;
        }
        return buffer.subspan(0, valid);
    }
};

}  // namespace kd3

#undef KD3_SIMD_NEON
