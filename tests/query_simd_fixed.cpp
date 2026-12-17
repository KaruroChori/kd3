// Differential test suite for the fixed-point (integer key) SIMD path.
#define KD3_USE_SIMD_QUERY
#include <doctest/doctest.h>

#include <kd3/kd3.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <tuple>
#include <type_traits>
#include <vector>

#ifdef KD3_SIMD_QUERY_AVAILABLE

namespace {

template <class Limits>
using Pt = typename Limits::point_t;

template <class Limits>
static std::vector<Pt<Limits>> make_coords(std::mt19937& g, std::size_t n, int lo, int hi) {
    std::uniform_int_distribution<int> d(lo, hi);
    std::vector<Pt<Limits>> v(n);
    for (auto& p : v)
        for (auto& x : p) x = static_cast<typename Limits::scalar_t>(d(g));
    return v;
}

template <class Limits>
static std::vector<std::pair<std::int64_t, std::uint32_t>>
brute_knn(const std::vector<Pt<Limits>>& c, const Pt<Limits>& t, std::size_t k) {
    std::vector<std::pair<std::int64_t, std::uint32_t>> all(c.size());
    for (std::size_t i = 0; i < c.size(); ++i) {
        std::int64_t s = 0;
        for (std::size_t d = 0; d < Limits::D; ++d) {
            const std::int64_t diff =
                static_cast<std::int64_t>(t[d]) - static_cast<std::int64_t>(c[i][d]);
            s += diff * diff;
        }
        all[i] = {s, static_cast<std::uint32_t>(i)};
    }
    k = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + k, all.end());
    all.resize(k);
    return all;
}

template <class Limits, class Pred>
static std::vector<std::pair<std::int64_t, std::uint32_t>>
brute_knn_if(const std::vector<Pt<Limits>>& c, const Pt<Limits>& t, std::size_t k, Pred&& pred) {
    std::vector<std::pair<std::int64_t, std::uint32_t>> all;
    all.reserve(c.size());
    for (std::size_t i = 0; i < c.size(); ++i) {
        const auto id = static_cast<std::uint32_t>(i);
        if (!pred(id, t)) continue;
        std::int64_t s = 0;
        for (std::size_t d = 0; d < Limits::D; ++d) {
            const std::int64_t diff =
                static_cast<std::int64_t>(t[d]) - static_cast<std::int64_t>(c[i][d]);
            s += diff * diff;
        }
        all.push_back({s, id});
    }
    k = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + k, all.end());
    all.resize(k);
    return all;
}

template <class Limits, kd3::cfg_t Cfg>
static void run_filtered_case(std::uint32_t seed, std::size_t n, std::size_t nq, std::size_t k) {
    using Tree = kd3::KdTree<Limits, Cfg>;
    using Simd = kd3::KdTreeViewSIMD<Limits, Cfg>;

    constexpr int R = sizeof(typename Limits::scalar_t) == 1 ? 100 : 1000;
    std::mt19937 g(seed);
    auto coords = make_coords<Limits>(g, n, -R, R);
    auto qs = make_coords<Limits>(g, nq, -R, R);

    std::vector<typename Tree::FatPoint> fp(n);
    for (std::size_t i = 0; i < n; ++i)
        fp[i] = {coords[i], static_cast<std::uint32_t>(i)};
    auto built = Tree::build(fp);
    REQUIRE(built.has_value());
    Simd view = built->view_simd();
    kd3::KdTreeView<Limits, Cfg> scalar = built->view_scalar();

    auto accept = [](std::uint32_t id, const auto&) { return (id % 3u) != 0u; };

    for (const auto& t : qs) {
        auto r = view.query_1nn_if_inline(t, accept);
        auto sr = scalar.query_1nn_if_inline(t, accept);
        const auto b = brute_knn_if<Limits>(coords, t, 1, accept);
        REQUIRE(r.has_value() == !b.empty());
        REQUIRE(sr.has_value() == r.has_value());
        if (!b.empty()) {
            CHECK(static_cast<std::int64_t>(r->dist_sq) == b[0].first);
            CHECK(static_cast<std::int64_t>(sr->dist_sq) == b[0].first);
            CHECK(r->payload_id == sr->payload_id);

            auto rd = view.query_distance2_if_inline(t, accept);
            auto srd = scalar.query_distance2_if_inline(t, accept);
            REQUIRE(rd.has_value());
            REQUIRE(srd.has_value());
            CHECK(static_cast<std::int64_t>(*rd) == b[0].first);
            CHECK(static_cast<std::int64_t>(*srd) == b[0].first);
        }

        std::vector<typename Tree::KnnResult> buf(k), sbuf(k);
        auto rk = view.query_knn_if_inline(t, buf, accept);
        auto srk = scalar.query_knn_if_inline(t, sbuf, accept);
        REQUIRE(rk.has_value());
        REQUIRE(srk.has_value());
        const auto bk = brute_knn_if<Limits>(coords, t, k, accept);
        REQUIRE(rk->size() == bk.size());
        REQUIRE(srk->size() == rk->size());
        for (std::size_t j = 0; j < bk.size(); ++j) {
            CHECK(static_cast<std::int64_t>((*rk)[j].dist_sq) == bk[j].first);
            CHECK(static_cast<std::int64_t>((*srk)[j].dist_sq) == bk[j].first);
            CHECK((*rk)[j].payload_id == (*srk)[j].payload_id);
        }
    }
}

template <class Limits, kd3::cfg_t Cfg>
static void run_case(std::uint32_t seed, std::size_t n, std::size_t nq, std::size_t k,
                     bool check_extremes = true) {
    using Tree = kd3::KdTree<Limits, Cfg>;
    using Simd = kd3::KdTreeViewSIMD<Limits, Cfg>;
    static_assert(Simd::native_simd_width() == 0 || Simd::int_simd_available(),
                  "test config must hit the integer SIMD path");

    constexpr int R = sizeof(typename Limits::scalar_t) == 1 ? 100 : 1000;
    std::mt19937 g(seed);
    auto coords = make_coords<Limits>(g, n, -R, R);
    auto qs = make_coords<Limits>(g, nq, -R, R);

    std::vector<typename Tree::FatPoint> fp(n);
    for (std::size_t i = 0; i < n; ++i)
        fp[i] = {coords[i], static_cast<std::uint32_t>(i)};
    auto built = Tree::build(fp);
    REQUIRE(built.has_value());
    Simd view = built->view_simd();
    kd3::KdTreeView<Limits, Cfg> scalar = built->view_scalar();

    std::vector<Pt<Limits>> extra;
    {
        Pt<Limits> lo{}, hi{};
        for (std::size_t d = 0; d < Limits::D; ++d) {
            lo[d] = std::numeric_limits<typename Limits::scalar_t>::lowest();
            hi[d] = std::numeric_limits<typename Limits::scalar_t>::max();
        }
        extra.push_back(lo);
        extra.push_back(hi);
    }

    auto check = [&](const Pt<Limits>& t) {
        auto r = view.query_1nn_inline(t);
        REQUIRE(r.has_value());
        const auto b1 = brute_knn<Limits>(coords, t, 1);
        CHECK(static_cast<std::int64_t>(r->dist_sq) == b1[0].first);

        auto rd = view.query_distance2_inline(t);
        REQUIRE(rd.has_value());
        CHECK(static_cast<std::int64_t>(*rd) == b1[0].first);

        std::vector<typename Tree::KnnResult> buf(k);
        auto rk = view.query_knn_inline(t, buf);
        REQUIRE(rk.has_value());
        const auto bk = brute_knn<Limits>(coords, t, k);
        REQUIRE(rk->size() == bk.size());
        for (std::size_t j = 0; j < bk.size(); ++j)
            CHECK(static_cast<std::int64_t>((*rk)[j].dist_sq) == bk[j].first);

        auto sr = scalar.query_1nn_inline(t);
        REQUIRE(sr.has_value());
        CHECK(sr->dist_sq == r->dist_sq);
        CHECK(sr->payload_id == r->payload_id);

        auto srd = scalar.query_distance2_inline(t);
        REQUIRE(srd.has_value());
        CHECK(*srd == *rd);

        std::vector<typename Tree::KnnResult> sbuf(k);
        auto srk = scalar.query_knn_inline(t, sbuf);
        REQUIRE(srk.has_value());
        REQUIRE(srk->size() == rk->size());
        for (std::size_t j = 0; j < srk->size(); ++j) {
            CHECK((*srk)[j].dist_sq == (*rk)[j].dist_sq);
            CHECK((*srk)[j].payload_id == (*rk)[j].payload_id);
        }
    };

    for (const auto& t : qs) check(t);
    if (check_extremes) {
        for (const auto& t : extra) check(t);
    }
}

using I16x3 = kd3::limits<std::int16_t, 3, std::int64_t, std::uint32_t>;
using I16x2 = kd3::limits<std::int16_t, 2, std::int64_t, std::uint32_t>;
using I16x3_32 = kd3::limits<std::int16_t, 3, std::int32_t, std::uint32_t>;
using I16x2_32 = kd3::limits<std::int16_t, 2, std::int32_t, std::uint32_t>;
using I8x3 = kd3::limits<std::int8_t, 3, std::int32_t, std::uint32_t>;
using I32x3 = kd3::limits<std::int32_t, 3, std::int64_t, std::uint32_t>;

}  // namespace

TEST_CASE("fixed: int16 3D 1-NN/distance2/k-NN match brute force (plane + aabb)") {
    for (std::size_t n : {1u, 5u, 40u, 1000u}) {
        run_case<I16x3, {.leaf_size = 16, .has_aabb = false}>(1u + static_cast<std::uint32_t>(n), n, 20, 8);
        run_case<I16x3, {.leaf_size = 16, .has_aabb = true}>(2u + static_cast<std::uint32_t>(n), n, 20, 8);
        run_case<I16x3, {.leaf_size = 8, .has_aabb = false}>(3u + static_cast<std::uint32_t>(n), n, 20, 4);
    }
}

TEST_CASE("fixed: k larger than n returns exactly n results") {
    run_case<I16x3, {.leaf_size = 8, .has_aabb = false}>(77u, 3, 20, 10);
    run_case<I16x3, {.leaf_size = 8, .has_aabb = true}>(78u, 5, 20, 32);
}


TEST_CASE("fixed: int16 with int32 accumulator uses 8/16-wide SIMD path") {
    for (std::size_t n : {1u, 5u, 40u, 1000u}) {
        run_case<I16x3_32, {.leaf_size = 16, .has_aabb = false}>(501u + static_cast<std::uint32_t>(n), n, 20, 8, false);
        run_case<I16x3_32, {.leaf_size = 16, .has_aabb = true}>(502u + static_cast<std::uint32_t>(n), n, 20, 8, false);
        run_case<I16x3_32, {.leaf_size = 8, .has_aabb = true}>(503u + static_cast<std::uint32_t>(n), n, 20, 4, false);
    }
    run_case<I16x2_32, {.leaf_size = 8, .has_aabb = true}>(504u, 300, 20, 5, false);
}

TEST_CASE("fixed: int8 3D with int32 accumulator") {
    for (std::size_t n : {1u, 7u, 100u, 500u})
        run_case<I8x3, {.leaf_size = 16, .has_aabb = true}>(10u + static_cast<std::uint32_t>(n), n, 20, 6);
}

TEST_CASE("fixed: int16 2D") {
    run_case<I16x2, {.leaf_size = 8, .has_aabb = true}>(20u, 300, 20, 5);
}

TEST_CASE("fixed: filtered 1-NN and k-NN match brute force") {
    run_filtered_case<I16x3, {.leaf_size = 16, .has_aabb = false}>(101u, 500, 20, 8);
    run_filtered_case<I16x3, {.leaf_size = 8, .has_aabb = true}>(102u, 300, 20, 4);
    run_filtered_case<I8x3, {.leaf_size = 16, .has_aabb = true}>(103u, 500, 20, 6);
}

TEST_CASE("fixed: int32 keys are not routed to SIMD but still work") {
    using Tree = kd3::KdTree<I32x3, {.leaf_size = 16, .has_aabb = true}>;
    using Simd = kd3::KdTreeViewSIMD<I32x3, {.leaf_size = 16, .has_aabb = true}>;
    CHECK_FALSE(Simd::int_simd_available());

    std::mt19937 g(99);
    auto coords = make_coords<I32x3>(g, 200, -100000, 100000);
    std::vector<Tree::FatPoint> fp(200);
    for (std::size_t i = 0; i < 200; ++i) fp[i] = {coords[i], static_cast<std::uint32_t>(i)};
    auto built = Tree::build(fp);
    REQUIRE(built.has_value());
    Simd view = built->view_simd();
    auto qs = make_coords<I32x3>(g, 10, -100000, 100000);
    for (const auto& t : qs) {
        auto r = view.query_1nn_inline(t);
        REQUIRE(r.has_value());
        CHECK(static_cast<std::int64_t>(r->dist_sq) == brute_knn<I32x3>(coords, t, 1)[0].first);
    }
}

#endif
