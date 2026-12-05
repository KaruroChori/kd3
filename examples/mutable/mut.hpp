#pragma once
/**
 * @file mut.hpp
 * @brief Mutable, compaction-based wrapper over immutable kd3 trees (kd3-mut).
 *
 * Not owning and vector-free: the caller provides every buffer. The wrapper
 * keeps a rebuild workspace of points, a tombstone bitset, a delta tail, and
 * rebuilds a KdTreeView into caller storage via kd3::build_into when the
 * configured thresholds are exceeded.
 *
 * @copyright Copyright (c) 2026
 */

#include <kd3/build.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

namespace kd3::mut {

/// @brief Compaction policy. Rebuild when a ratio of the relevant capacity is
/// exceeded (tombstones relative to the current tree, delta relative to the
/// points workspace).
struct mcfg_t {
    float tombstone_fraction = 0.10f;
    float buffer_fraction    = 0.10f;
};

/**
 * @brief Mutable view over immutable kd3 storage.
 *
 * `points[0, tree_len)` is covered by the current tree (and may contain dead
 * entries), `points[tree_len, n)` is the delta. Compaction drops dead entries
 * in place and rebuilds the tree.
 */
template <class Limits = limits<default_scalar_t>, cfg_t Cfg = {}, mcfg_t MCfg = {}>
class MutableKdTreeView {
public:
    using scalar_t = typename Limits::scalar_t;
    using distance_t = typename Limits::distance_t;
    using payload_t = typename Limits::payload_t;
    using point_t = typename Limits::point_t;
    using FatPoint = typename Limits::FatPoint;
    using KnnResult = typename Limits::KnnResult;

    using View = KdTreeView<Limits, Cfg>;
    using LeafBucket = typename View::LeafBucket;
    using NodeBox = typename View::NodeBox;
    using error_t = typename View::error_t;

    static constexpr cfg_t cfg = Cfg;
    static constexpr mcfg_t mcfg = MCfg;

    static_assert(Cfg.has_payload == cfg_t::has_payload_t::INDEX,
                  "kd3-mut requires cfg.has_payload == INDEX");

    /// @brief Caller-provided storage.
    struct Storage {
        std::span<FatPoint> points;    ///< capacity N (tree + delta)
        std::span<uint64_t> dead;      ///< bitset over the id space, capacity ceil(ids/64)
        std::span<scalar_t> vals;
        std::span<uint64_t> dims;
        std::span<LeafBucket> buckets;
        std::span<NodeBox> boxes;
        std::span<KnnResult> scratch;  ///< capacity >= k + max tombstones in tree
    };

    // ---- helpers to size the caller buffers for `n` points ----
    static constexpr std::size_t buckets_for(std::size_t n) noexcept {
        return (n + Cfg.leaf_size - 1) / Cfg.leaf_size;
    }
    static constexpr std::size_t vals_for(std::size_t n) noexcept {
        const std::size_t b = buckets_for(n);
        return b > 0 ? b - 1 : 0;
    }
    static constexpr std::size_t dims_for(std::size_t n) noexcept {
        return (vals_for(n) + View::dims_per_word - 1) / View::dims_per_word;
    }
    static constexpr std::size_t boxes_for(std::size_t n) noexcept {
        return Cfg.has_aabb ? 2 * buckets_for(n) - 1 : 0;
    }

private:
    Storage s_{};
    std::size_t n_ = 0;             // points currently stored in `points`
    std::size_t tree_len_ = 0;      // prefix covered by `tree_`
    std::size_t dead_in_tree_ = 0;  // tombstoned points within [0, tree_len_)
    payload_t next_id_ = 0;
    std::size_t compactions_ = 0;
    View tree_{};

    KD3_INLINE bool is_dead(payload_t id) const noexcept {
        return (s_.dead[id >> 6] >> (id & 63)) & 1u;
    }
    KD3_INLINE void mark_dead(payload_t id) noexcept {
        s_.dead[id >> 6] |= (uint64_t(1) << (id & 63));
    }
    std::size_t id_capacity() const noexcept { return s_.dead.size() * 64; }

    bool should_compact() const noexcept {
        const std::size_t delta = n_ - tree_len_;
        const bool by_buffer =
            s_.points.size() > 0 &&
            static_cast<float>(delta) >= mcfg.buffer_fraction * static_cast<float>(s_.points.size());
        const bool by_tomb =
            tree_len_ > 0 &&
            static_cast<float>(dead_in_tree_) >= mcfg.tombstone_fraction * static_cast<float>(tree_len_);
        return by_buffer || by_tomb;
    }

    KD3_INLINE distance_t dist2(const point_t& a, const point_t& b) const noexcept {
        distance_t d{};
        for (std::size_t i = 0; i < Limits::D; ++i) {
            const distance_t diff = static_cast<distance_t>(a[i]) - static_cast<distance_t>(b[i]);
            d += diff * diff;
        }
        return d;
    }

public:
    static std::expected<MutableKdTreeView, error_t> create(Storage s) noexcept {
        MutableKdTreeView m;
        m.s_ = s;
        m.tree_ = View{};
        return m;
    }

    /// @brief Number of live points.
    std::size_t size() const noexcept {
        return (tree_len_ - dead_in_tree_) + (n_ - tree_len_);
    }
    std::size_t compactions() const noexcept { return compactions_; }
    View view() const noexcept { return tree_; }

    /**
     * @brief Append a new point. Returns its stable id.
     */
    std::expected<payload_t, error_t> insert(const point_t& p) noexcept {
        if (next_id_ >= static_cast<payload_t>(id_capacity()))
            return std::unexpected(error_t::InsufficientStorage);
        if (n_ >= s_.points.size()) {
            auto c = compact();
            if (!c) return std::unexpected(c.error());
            if (n_ >= s_.points.size()) return std::unexpected(error_t::InsufficientStorage);
        }
        if (should_compact()) {
            auto c = compact();
            if (!c) return std::unexpected(c.error());
        }
        const payload_t id = next_id_++;
        s_.points[n_++] = FatPoint{p, id};
        return id;
    }

    /**
     * @brief Mark a point as deleted. Returns false if it was not live.
     */
    bool erase(payload_t id) noexcept {
        if (id >= next_id_ || is_dead(id)) return false;
        mark_dead(id);
        bool in_delta = false;
        for (std::size_t i = tree_len_; i < n_; ++i) {
            if (s_.points[i].payload_id == id) {
                s_.points[i] = s_.points[n_ - 1];
                --n_;
                in_delta = true;
                break;
            }
        }
        if (!in_delta) ++dead_in_tree_;
        if (should_compact()) static_cast<void>(compact());
        return true;
    }

    /**
     * @brief Drop dead points and rebuild the tree in place.
     */
    std::expected<void, error_t> compact() noexcept {
        std::size_t w = 0;
        for (std::size_t r = 0; r < n_; ++r) {
            if (!is_dead(s_.points[r].payload_id)) {
                if (w != r) s_.points[w] = s_.points[r];
                ++w;
            }
        }
        n_ = w;
        tree_len_ = w;
        dead_in_tree_ = 0;
        ++compactions_;
        if (n_ == 0) {
            tree_ = View{};
            return {};
        }
        if (s_.buckets.size() < buckets_for(n_) || s_.vals.size() < vals_for(n_) ||
            s_.dims.size() < dims_for(n_))
            return std::unexpected(error_t::InsufficientStorage);
        if constexpr (Cfg.has_aabb) {
            if (s_.boxes.size() < boxes_for(n_))
                return std::unexpected(error_t::InsufficientStorage);
        }
        for (auto& d : s_.dims) d = 0;  // build_into ORs dimensions in
        BuildTarget<Limits, Cfg> target{s_.vals, s_.dims, s_.buckets, s_.boxes};
        auto res = build_into<Limits, Cfg>(s_.points.first(n_), target);
        if (!res) return std::unexpected(res.error());
        tree_ = *res;
        return {};
    }

    /**
     * @brief Exact k-nearest over (live tree points) union (delta).
     * @param out Caller buffer; its size is k.
     */
    std::expected<std::span<KnnResult>, error_t>
    query_knn(const point_t& target, std::span<KnnResult> out) const noexcept {
        if (out.empty()) return out;
        const std::size_t k = out.size();
        std::size_t heap = 0;
        auto push = [&](distance_t d, payload_t id) {
            if (heap < k) {
                out[heap++] = KnnResult{d, id};
                std::push_heap(out.begin(), out.begin() + heap);
            } else if (d < out.front().dist_sq) {
                std::pop_heap(out.begin(), out.begin() + heap);
                out[heap - 1] = KnnResult{d, id};
                std::push_heap(out.begin(), out.begin() + heap);
            }
        };

        for (std::size_t i = tree_len_; i < n_; ++i) {
            const auto& fp = s_.points[i];
            if (is_dead(fp.payload_id)) continue;
            push(dist2(target, fp.coords), fp.payload_id);
        }

        if (tree_len_ > 0 && !s_.scratch.empty()) {
            std::size_t m = k + dead_in_tree_;
            if (m > tree_len_) m = tree_len_;
            if (m > s_.scratch.size()) m = s_.scratch.size();
            auto res = tree_.query_knn(target, s_.scratch.first(m));
            if (res)
                for (const auto& r : *res)
                    if (!is_dead(r.payload_id)) push(r.dist_sq, r.payload_id);
        }

        std::sort_heap(out.begin(), out.begin() + heap);
        return out.first(heap);
    }

    std::expected<KnnResult, error_t> query_1nn(const point_t& target) const noexcept {
        KnnResult one{};
        auto r = query_knn(target, std::span<KnnResult>(&one, 1));
        if (!r) return std::unexpected(r.error());
        if (r->empty()) return std::unexpected(error_t::EmptyContainer);
        return (*r)[0];
    }
};

}  // namespace kd3::mut
