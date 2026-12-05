#pragma once
// Shared differential-test helpers for the kd3 query implementations.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace kd3test {

template <std::size_t D>
using Pt = std::array<float, D>;

inline bool close(float a, float b, float rel = 1e-4f) {
    return std::fabs(a - b) <= rel * std::max(1.0f, std::fabs(a));
}

template <std::size_t D>
std::vector<Pt<D>> make_coords(std::mt19937& g, std::size_t n, float lo = -1000.0f,
                               float hi = 1000.0f) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<Pt<D>> v(n);
    for (auto& p : v)
        for (auto& x : p) x = d(g);
    return v;
}

using BruteKnn = std::vector<std::pair<float, std::uint32_t>>;

template <std::size_t D>
BruteKnn brute_knn(const std::vector<Pt<D>>& c, const Pt<D>& t, std::size_t k) {
    std::vector<std::pair<float, std::uint32_t>> all(c.size());
    for (std::size_t i = 0; i < c.size(); ++i) {
        float s = 0.0f;
        for (std::size_t d = 0; d < D; ++d) {
            const float diff = t[d] - c[i][d];
            s += diff * diff;
        }
        all[i] = {s, static_cast<std::uint32_t>(i)};
    }
    k = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + k, all.end());
    all.resize(k);
    return all;
}

template <std::size_t D, class Pred>
std::optional<std::pair<float, std::uint32_t>>
brute_1nn_if(const std::vector<Pt<D>>& c, const Pt<D>& t, Pred&& pred) {
    std::optional<std::pair<float, std::uint32_t>> best;
    for (std::size_t i = 0; i < c.size(); ++i) {
        const auto id = static_cast<std::uint32_t>(i);
        if (!pred(id, t)) continue;
        float s = 0.0f;
        for (std::size_t d = 0; d < D; ++d) {
            const float diff = t[d] - c[i][d];
            s += diff * diff;
        }
        if (!best || s < best->first) best = std::make_pair(s, id);
    }
    return best;
}

template <std::size_t D, class Pred>
BruteKnn brute_knn_if(const std::vector<Pt<D>>& c, const Pt<D>& t, std::size_t k,
                      Pred&& pred) {
    std::vector<std::pair<float, std::uint32_t>> all;
    all.reserve(c.size());
    for (std::size_t i = 0; i < c.size(); ++i) {
        const auto id = static_cast<std::uint32_t>(i);
        if (!pred(id, t)) continue;
        float s = 0.0f;
        for (std::size_t d = 0; d < D; ++d) {
            const float diff = t[d] - c[i][d];
            s += diff * diff;
        }
        all.push_back({s, id});
    }
    k = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + k, all.end());
    all.resize(k);
    return all;
}

template <std::size_t D>
bool brute_ray(const std::vector<Pt<D>>& c, const Pt<D>& ro, const Pt<D>& rd, float max_t,
               float radius, float& out_t, std::uint32_t& out_id) {
    float rl2 = 0.0f;
    for (std::size_t d = 0; d < D; ++d) rl2 += rd[d] * rd[d];
    if (rl2 <= 0.0f) return false;
    const float inv = 1.0f / rl2;
    const float r2 = radius * radius;
    const float eps = radius > 0.0f ? 0.0f : 1e-5f;
    float best = max_t;
    std::uint32_t id = std::numeric_limits<std::uint32_t>::max();
    bool hit = false;
    for (std::size_t i = 0; i < c.size(); ++i) {
        float tn = 0.0f;
        for (std::size_t d = 0; d < D; ++d) tn += (c[i][d] - ro[d]) * rd[d];
        const float t = tn * inv;
        if (t < 0.0f || t >= best) continue;
        float d2 = 0.0f;
        for (std::size_t d = 0; d < D; ++d) {
            const float px = ro[d] + t * rd[d];
            const float diff = c[i][d] - px;
            d2 += diff * diff;
        }
        if (d2 <= r2 + eps) {
            best = t;
            id = static_cast<std::uint32_t>(i);
            hit = true;
        }
    }
    out_t = best;
    out_id = id;
    return hit;
}

template <std::size_t D, class Pred>
bool brute_ray_if(const std::vector<Pt<D>>& c, const Pt<D>& ro, const Pt<D>& rd, float max_t,
                  float radius, Pred&& pred, float& out_t, std::uint32_t& out_id) {
    float rl2 = 0.0f;
    for (std::size_t d = 0; d < D; ++d) rl2 += rd[d] * rd[d];
    if (rl2 <= 0.0f) return false;
    const float inv = 1.0f / rl2;
    const float r2 = radius * radius;
    const float eps = radius > 0.0f ? 0.0f : 1e-5f;
    float best = max_t;
    std::uint32_t id = std::numeric_limits<std::uint32_t>::max();
    bool hit = false;
    for (std::size_t i = 0; i < c.size(); ++i) {
        if (!pred(static_cast<std::uint32_t>(i), ro, rd)) continue;
        float tn = 0.0f;
        for (std::size_t d = 0; d < D; ++d) tn += (c[i][d] - ro[d]) * rd[d];
        const float t = tn * inv;
        if (t < 0.0f || t >= best) continue;
        float d2 = 0.0f;
        for (std::size_t d = 0; d < D; ++d) {
            const float px = ro[d] + t * rd[d];
            const float diff = c[i][d] - px;
            d2 += diff * diff;
        }
        if (d2 <= r2 + eps) {
            best = t;
            id = static_cast<std::uint32_t>(i);
            hit = true;
        }
    }
    out_t = best;
    out_id = id;
    return hit;
}

/// Entry parameter of a ray into the axis-aligned box of half-size @p e around @p p.
/// Returns false when the ray misses the box. Mirrors KdTreeView::query_splat.
template <std::size_t D>
bool splat_entry(const Pt<D>& p, const Pt<D>& ro, const Pt<D>& rd, float e, float& out_t) {
    float tn = 0.0f;
    float tf = std::numeric_limits<float>::infinity();
    for (std::size_t d = 0; d < D; ++d) {
        const float delta = p[d] - ro[d];
        if (rd[d] == 0.0f) {
            if (delta > e || delta < -e) return false;
        } else {
            const float inv = 1.0f / rd[d];
            const float ext = e * std::fabs(inv);
            tn = std::max(tn, delta * inv - ext);
            tf = std::min(tf, delta * inv + ext);
            if (tn > tf) return false;
        }
    }
    out_t = tn;
    return true;
}

template <std::size_t D>
bool brute_splat(const std::vector<Pt<D>>& c, const Pt<D>& ro, const Pt<D>& rd, float max_t,
                 float half_extent, float& out_t, std::uint32_t& out_id) {
    float best = max_t;
    std::uint32_t id = std::numeric_limits<std::uint32_t>::max();
    bool hit = false;
    for (std::size_t i = 0; i < c.size(); ++i) {
        float tn;
        if (!splat_entry(c[i], ro, rd, half_extent, tn)) continue;
        if (tn >= best) continue;
        best = tn;
        id = static_cast<std::uint32_t>(i);
        hit = true;
    }
    out_t = best;
    out_id = id;
    return hit;
}

template <std::size_t D, class Pred>
bool brute_splat_if(const std::vector<Pt<D>>& c, const Pt<D>& ro, const Pt<D>& rd, float max_t,
                    float half_extent, Pred&& pred, float& out_t, std::uint32_t& out_id) {
    float best = max_t;
    std::uint32_t id = std::numeric_limits<std::uint32_t>::max();
    bool hit = false;
    for (std::size_t i = 0; i < c.size(); ++i) {
        if (!pred(static_cast<std::uint32_t>(i), ro, rd)) continue;
        float tn;
        if (!splat_entry(c[i], ro, rd, half_extent, tn)) continue;
        if (tn >= best) continue;
        best = tn;
        id = static_cast<std::uint32_t>(i);
        hit = true;
    }
    out_t = best;
    out_id = id;
    return hit;
}

template <class Q>
using PtOf = typename Q::point_t;

template <class Q>
static constexpr std::size_t Dim = std::tuple_size_v<typename Q::point_t>;

template <class Q>
void check_1nn(const Q& q, const std::vector<PtOf<Q>>& coords, const std::vector<PtOf<Q>>& qs) {
    for (const auto& t : qs) {
        auto res = q.query_1nn_inline(t);
        REQUIRE(res.has_value());
        const auto b = brute_knn<Dim<Q>>(coords, t, 1);
        CHECK(close(res->dist_sq, b[0].first));
    }
}

template <class Q>
void check_dist2(const Q& q, const std::vector<PtOf<Q>>& coords, const std::vector<PtOf<Q>>& qs) {
    for (const auto& t : qs) {
        auto res = q.query_distance2_inline(t);
        REQUIRE(res.has_value());
        const auto b = brute_knn<Dim<Q>>(coords, t, 1);
        CHECK(close(*res, b[0].first));
    }
}

template <class Q>
void check_knn(const Q& q, const std::vector<PtOf<Q>>& coords, const std::vector<PtOf<Q>>& qs,
               std::size_t k) {
    std::vector<typename Q::KnnResult> buf(k);
    for (const auto& t : qs) {
        auto res = q.query_knn_inline(t, buf);
        REQUIRE(res.has_value());
        const auto b = brute_knn<Dim<Q>>(coords, t, k);
        REQUIRE(res->size() == b.size());
        for (std::size_t j = 0; j < b.size(); ++j) CHECK(close((*res)[j].dist_sq, b[j].first));
    }
}

template <class Q, class Pred>
void check_1nn_if(const Q& q, const std::vector<PtOf<Q>>& coords,
                  const std::vector<PtOf<Q>>& qs, Pred&& pred) {
    for (const auto& t : qs) {
        auto res = q.query_1nn_if_inline(t, pred);
        auto b = brute_1nn_if<Dim<Q>>(coords, t, pred);
        REQUIRE(res.has_value() == b.has_value());
        if (res && b) {
            CHECK(close(res->dist_sq, b->first));
            CHECK(pred(res->payload_id, t));
        }
    }
}

template <class Q, class Pred>
void check_dist2_if(const Q& q, const std::vector<PtOf<Q>>& coords,
                    const std::vector<PtOf<Q>>& qs, Pred&& pred) {
    for (const auto& t : qs) {
        auto res = q.query_distance2_if_inline(t, pred);
        auto b = brute_1nn_if<Dim<Q>>(coords, t, pred);
        REQUIRE(res.has_value() == b.has_value());
        if (res && b) CHECK(close(*res, b->first));
    }
}

template <class Q, class Pred>
void check_knn_if(const Q& q, const std::vector<PtOf<Q>>& coords,
                  const std::vector<PtOf<Q>>& qs, std::size_t k, Pred&& pred) {
    std::vector<typename Q::KnnResult> buf(k);
    for (const auto& t : qs) {
        auto res = q.query_knn_if_inline(t, buf, pred);
        REQUIRE(res.has_value());
        const auto b = brute_knn_if<Dim<Q>>(coords, t, k, pred);
        REQUIRE(res->size() == b.size());
        for (std::size_t j = 0; j < b.size(); ++j) {
            CHECK(close((*res)[j].dist_sq, b[j].first));
            CHECK(pred((*res)[j].payload_id, t));
        }
    }
}

template <class Q>
void check_ray(const Q& q, const std::vector<PtOf<Q>>& coords, std::mt19937& g, std::size_t nrays,
               float radius) {
    using P = PtOf<Q>;
    P mn, mx;
    for (std::size_t d = 0; d < Dim<Q>; ++d) { mn[d] = 1e30f; mx[d] = -1e30f; }
    for (const auto& p : coords)
        for (std::size_t d = 0; d < Dim<Q>; ++d) {
            mn[d] = std::min(mn[d], p[d]);
            mx[d] = std::max(mx[d], p[d]);
        }
    float diag = 0.0f;
    for (std::size_t d = 0; d < Dim<Q>; ++d) diag += (mx[d] - mn[d]) * (mx[d] - mn[d]);
    diag = std::sqrt(diag);
    const float max_t = diag;

    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t r = 0; r < nrays; ++r) {
        P ro, rd;
        for (std::size_t d = 0; d < Dim<Q>; ++d) ro[d] = mn[d] + u(g) * (mx[d] - mn[d]);
        float l = 0.0f;
        for (std::size_t d = 0; d < Dim<Q>; ++d) { rd[d] = nd(g); l += rd[d] * rd[d]; }
        l = std::sqrt(l);
        if (l < 1e-6f) continue;
        for (std::size_t d = 0; d < Dim<Q>; ++d) rd[d] /= l;

        float bt; std::uint32_t bid;
        const bool bhit = brute_ray<Dim<Q>>(coords, ro, rd, max_t, radius, bt, bid);

        auto res = q.query_ray_inline(ro, rd, max_t, radius);
        REQUIRE(res.has_value() == bhit);
        if (bhit) CHECK(close(res->t, bt, 1e-3f));

        auto resd = q.query_ray_distance_inline(ro, rd, max_t, radius);
        REQUIRE(resd.has_value() == bhit);
        if (bhit) CHECK(close(*resd, bt, 1e-3f));
    }
}

template <class Q>
void check_splat(const Q& q, const std::vector<PtOf<Q>>& coords, std::mt19937& g,
                 std::size_t nrays, float half_extent) {
    using P = PtOf<Q>;
    P mn, mx;
    for (std::size_t d = 0; d < Dim<Q>; ++d) { mn[d] = 1e30f; mx[d] = -1e30f; }
    for (const auto& p : coords)
        for (std::size_t d = 0; d < Dim<Q>; ++d) {
            mn[d] = std::min(mn[d], p[d]);
            mx[d] = std::max(mx[d], p[d]);
        }
    float diag = 0.0f;
    for (std::size_t d = 0; d < Dim<Q>; ++d) diag += (mx[d] - mn[d]) * (mx[d] - mn[d]);
    diag = std::sqrt(diag);
    const float max_t = diag;

    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t r = 0; r < nrays; ++r) {
        P ro, rd;
        for (std::size_t d = 0; d < Dim<Q>; ++d) ro[d] = mn[d] + u(g) * (mx[d] - mn[d]);
        float l = 0.0f;
        for (std::size_t d = 0; d < Dim<Q>; ++d) { rd[d] = nd(g); l += rd[d] * rd[d]; }
        l = std::sqrt(l);
        if (l < 1e-6f) continue;
        for (std::size_t d = 0; d < Dim<Q>; ++d) rd[d] /= l;

        float bt;
        std::uint32_t bid;
        const bool bhit =
            brute_splat<Dim<Q>>(coords, ro, rd, max_t, half_extent, bt, bid);

        auto res = q.query_splat_inline(ro, rd, max_t, half_extent);
        REQUIRE(res.has_value() == bhit);
        if (!bhit) continue;

        CHECK(close(res->t, bt, 1e-3f));
        CHECK(res->payload_id < coords.size());
        // Ties are possible: verify the reported point is itself a candidate
        // whose entry parameter matches the reported t.
        if (res->payload_id < coords.size()) {
            float entry;
            CHECK(splat_entry(coords[res->payload_id], ro, rd, half_extent, entry));
            CHECK(close(entry, res->t, 1e-3f));
            CHECK(entry <= max_t);
        }
    }
}

template <class Q, class Pred>
void check_splat_if(const Q& q, const std::vector<PtOf<Q>>& coords, std::mt19937& g,
                    std::size_t nrays, float half_extent, Pred&& pred) {
    using P = PtOf<Q>;
    P mn, mx;
    for (std::size_t d = 0; d < Dim<Q>; ++d) { mn[d] = 1e30f; mx[d] = -1e30f; }
    for (const auto& p : coords)
        for (std::size_t d = 0; d < Dim<Q>; ++d) {
            mn[d] = std::min(mn[d], p[d]);
            mx[d] = std::max(mx[d], p[d]);
        }
    float diag = 0.0f;
    for (std::size_t d = 0; d < Dim<Q>; ++d) diag += (mx[d] - mn[d]) * (mx[d] - mn[d]);
    diag = std::sqrt(diag);
    const float max_t = diag;

    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t r = 0; r < nrays; ++r) {
        P ro, rd;
        for (std::size_t d = 0; d < Dim<Q>; ++d) ro[d] = mn[d] + u(g) * (mx[d] - mn[d]);
        float l = 0.0f;
        for (std::size_t d = 0; d < Dim<Q>; ++d) { rd[d] = nd(g); l += rd[d] * rd[d]; }
        l = std::sqrt(l);
        if (l < 1e-6f) continue;
        for (std::size_t d = 0; d < Dim<Q>; ++d) rd[d] /= l;

        float bt;
        std::uint32_t bid;
        const bool bhit = brute_splat_if<Dim<Q>>(coords, ro, rd, max_t, half_extent, pred, bt, bid);

        auto res = q.query_splat_if_inline(ro, rd, pred, max_t, half_extent);
        REQUIRE(res.has_value() == bhit);
        if (!bhit) continue;

        CHECK(close(res->t, bt, 1e-3f));
        CHECK(res->payload_id < coords.size());
        CHECK(pred(res->payload_id, ro, rd));
        if (res->payload_id < coords.size()) {
            float entry;
            CHECK(splat_entry(coords[res->payload_id], ro, rd, half_extent, entry));
            CHECK(close(entry, res->t, 1e-3f));
            CHECK(entry <= max_t);
        }
    }
}

template <class Q, class Pred>
void check_ray_if(const Q& q, const std::vector<PtOf<Q>>& coords, std::mt19937& g,
                  std::size_t nrays, float radius, Pred&& pred) {
    using P = PtOf<Q>;
    P mn, mx;
    for (std::size_t d = 0; d < Dim<Q>; ++d) { mn[d] = 1e30f; mx[d] = -1e30f; }
    for (const auto& p : coords)
        for (std::size_t d = 0; d < Dim<Q>; ++d) {
            mn[d] = std::min(mn[d], p[d]);
            mx[d] = std::max(mx[d], p[d]);
        }
    float diag = 0.0f;
    for (std::size_t d = 0; d < Dim<Q>; ++d) diag += (mx[d] - mn[d]) * (mx[d] - mn[d]);
    diag = std::sqrt(diag);
    const float max_t = diag;

    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t r = 0; r < nrays; ++r) {
        P ro, rd;
        for (std::size_t d = 0; d < Dim<Q>; ++d) ro[d] = mn[d] + u(g) * (mx[d] - mn[d]);
        float l = 0.0f;
        for (std::size_t d = 0; d < Dim<Q>; ++d) { rd[d] = nd(g); l += rd[d] * rd[d]; }
        l = std::sqrt(l);
        if (l < 1e-6f) continue;
        for (std::size_t d = 0; d < Dim<Q>; ++d) rd[d] /= l;

        float bt; std::uint32_t bid;
        const bool bhit = brute_ray_if<Dim<Q>>(coords, ro, rd, max_t, radius, pred, bt, bid);

        auto res = q.query_ray_if_inline(ro, rd, pred, max_t, radius);
        REQUIRE(res.has_value() == bhit);
        if (bhit) {
            CHECK(close(res->t, bt, 1e-3f));
            CHECK(pred(res->payload_id, ro, rd));
        }

        auto resd = q.query_ray_distance_if_inline(ro, rd, pred, max_t, radius);
        REQUIRE(resd.has_value() == bhit);
        if (bhit) CHECK(close(*resd, bt, 1e-3f));
    }
}

template <class Tree, class View, std::size_t D>
struct Built {
    Tree tree;
    View view;
};

template <class Tree, class View, std::size_t D>
std::optional<Built<Tree, View, D>> build_pair(const std::vector<Pt<D>>& coords) {
    std::vector<typename Tree::FatPoint> fp(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        fp[i] = {coords[i], static_cast<std::uint32_t>(i)};
    auto t = Tree::build(fp);
    if (!t) return std::nullopt;
    Built<Tree, View, D> b{std::move(*t), View{}};
    b.view = View(b.tree.view());
    return b;
}

template <class Tree, class View>
void run_1nn(const std::vector<PtOf<View>>& coords, const std::vector<PtOf<View>>& qs) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_1nn(b->view, coords, qs);
}

template <class Tree, class View>
void run_dist2(const std::vector<PtOf<View>>& coords, const std::vector<PtOf<View>>& qs) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_dist2(b->view, coords, qs);
}

template <class Tree, class View>
void run_knn(const std::vector<PtOf<View>>& coords, const std::vector<PtOf<View>>& qs,
             std::size_t k) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_knn(b->view, coords, qs, k);
}

template <class Tree, class View, class Pred>
void run_1nn_if(const std::vector<PtOf<View>>& coords, const std::vector<PtOf<View>>& qs,
                Pred&& pred) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_1nn_if(b->view, coords, qs, pred);
}

template <class Tree, class View, class Pred>
void run_knn_if(const std::vector<PtOf<View>>& coords, const std::vector<PtOf<View>>& qs,
                std::size_t k, Pred&& pred) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_knn_if(b->view, coords, qs, k, pred);
}

template <class Tree, class View, class Pred>
void run_dist2_if(const std::vector<PtOf<View>>& coords, const std::vector<PtOf<View>>& qs,
                  Pred&& pred) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_dist2_if(b->view, coords, qs, pred);
}

template <class Tree, class View>
void run_ray(const std::vector<PtOf<View>>& coords, std::mt19937& g, std::size_t nrays,
             float radius) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_ray(b->view, coords, g, nrays, radius);
}

template <class Tree, class View>
void run_splat(const std::vector<PtOf<View>>& coords, std::mt19937& g, std::size_t nrays,
               float half_extent) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_splat(b->view, coords, g, nrays, half_extent);
}

template <class Tree, class View, class Pred>
void run_splat_if(const std::vector<PtOf<View>>& coords, std::mt19937& g, std::size_t nrays,
                  float half_extent, Pred&& pred) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_splat_if(b->view, coords, g, nrays, half_extent, pred);

    // Also instantiate the owning container's forwarding wrappers.
    REQUIRE(!coords.empty());
    auto ro = coords.front();
    typename View::point_t rd{};
    rd[0] = 1;
    auto plain = b->tree.query_splat_if(ro, rd, pred, 1e30f, half_extent);
    auto inl = b->tree.query_splat_if_inline(ro, rd, pred, 1e30f, half_extent);
    CHECK(plain.has_value() == inl.has_value());
    if (plain && inl) CHECK(close(plain->t, inl->t, 0.0f));
}

/// Splat differential test with exactly axis-aligned (zero-component) and
/// mixed directions: these hit the rd[d] == 0 branch of the leaf scan, which
/// random normalised directions never exercise.
template <class Tree, class View>
void run_splat_axes(const std::vector<PtOf<View>>& coords) {
    static_assert(std::tuple_size_v<PtOf<View>> == 3,
                  "run_splat_axes uses a fixed 3D direction set");
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    using P = PtOf<View>;
    constexpr float s2 = 0.70710678f;
    constexpr float s3 = 0.57735027f;
    const std::array<P, 14> dirs = {{
        P{1, 0, 0},   P{-1, 0, 0},  P{0, 1, 0},   P{0, -1, 0},
        P{0, 0, 1},   P{0, 0, -1},  P{s2, s2, 0}, P{s2, 0, -s2},
        P{0, s2, -s2}, P{-s2, s2, 0}, P{s3, s3, s3}, P{-s3, s3, s3},
        P{s3, -s3, s3}, P{s3, s3, -s3},
    }};
    const float max_t = 1e30f;
    const std::size_t step = std::max<std::size_t>(1, coords.size() / 16);
    for (std::size_t o = 0; o < coords.size(); o += step) {
        for (int variant = 0; variant < 2; ++variant) {
            P ro = coords[o];
            if (variant) ro[0] += 37.0f;  // off-cloud origin
            for (const auto& rd : dirs) {
                for (float e : {0.0f, 5.0f, 20.0f}) {
                    float bt;
                    std::uint32_t bid;
                    const bool bh = brute_splat<3>(coords, ro, rd, max_t, e, bt, bid);
                    auto res = b->view.query_splat_inline(ro, rd, max_t, e);
                    REQUIRE(res.has_value() == bh);
                    if (!bh) continue;
                    CHECK(close(res->t, bt, 1e-3f));
                    CHECK(res->payload_id < coords.size());
                    if (res->payload_id < coords.size()) {
                        float entry;
                        CHECK(splat_entry(coords[res->payload_id], ro, rd, e, entry));
                        CHECK(close(entry, res->t, 1e-3f));
                    }
                }
            }
        }
    }
}

template <class Tree, class View, class Pred>
void run_ray_if(const std::vector<PtOf<View>>& coords, std::mt19937& g, std::size_t nrays,
                float radius, Pred&& pred) {
    auto b = build_pair<Tree, View>(coords);
    REQUIRE(b.has_value());
    check_ray_if(b->view, coords, g, nrays, radius, pred);
}

}  // namespace kd3test
