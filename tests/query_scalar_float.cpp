// Differential test suite for basic floating point parametrizations.
#include <doctest/doctest.h>

#include <kd3/kd3.hpp>

#include "query_common.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using kd3test::Pt;
using kd3test::close;
using kd3test::make_coords;
using kd3test::brute_knn;
using kd3test::brute_ray;

using Limits2 = kd3::limits<float, 2>;
using Limits3 = kd3::limits<float, 3>;
using Limits4 = kd3::limits<float, 4>;
using Limits5 = kd3::limits<float, 5>;
using Limits6 = kd3::limits<float, 6>;

template <class Tree>
using PtOf = typename Tree::point_t;

template <class Tree>
static constexpr std::size_t Dim = std::tuple_size_v<typename Tree::point_t>;

template <class Tree>
static void check_1nn(const std::vector<PtOf<Tree>>& coords, const std::vector<PtOf<Tree>>& qs) {
    kd3test::run_1nn<Tree, typename Tree::view_t>(coords, qs);
}

template <class Tree>
static void check_knn(const std::vector<PtOf<Tree>>& coords, const std::vector<PtOf<Tree>>& qs,
                      std::size_t k) {
    kd3test::run_knn<Tree, typename Tree::view_t>(coords, qs, k);
}

template <class Tree>
static void check_ray(const std::vector<PtOf<Tree>>& coords, std::mt19937& g, std::size_t nrays,
                      float radius) {
    kd3test::run_ray<Tree, typename Tree::view_t>(coords, g, nrays, radius);
}

template <class Tree>
static void check_splat(const std::vector<PtOf<Tree>>& coords, std::mt19937& g,
                        std::size_t nrays, float half_extent) {
    kd3test::run_splat<Tree, typename Tree::view_t>(coords, g, nrays, half_extent);
}

}  // namespace

// ---------------------------------------------------------------------------
// API / smoke
// ---------------------------------------------------------------------------

TEST_CASE("build rejects empty input") {
    kd3::KdTree<Limits3, {.leaf_size = 8}>::FatPoint dummy{};
    std::span<kd3::KdTree<Limits3, {.leaf_size = 8}>::FatPoint> empty(&dummy, 0);
    auto t = kd3::KdTree<Limits3, {.leaf_size = 8}>::build(empty);
    CHECK_FALSE(t.has_value());
    CHECK(t.error() == kd3::KdTree<Limits3, {.leaf_size = 8}>::error_t::EmptyInput);
}

TEST_CASE("README quick-start example") {
    using Tree = kd3::KdTree<kd3::limits<float>, {.leaf_size = 32}>;
    std::vector<Tree::FatPoint> pts = {
        {{0.0f, 0.0f, 0.0f}, 100},
        {{1.0f, 2.5f, -3.0f}, 101},
        {{4.2f, -1.0f, 0.0f}, 102},
    };
    auto t = Tree::build(pts);
    REQUIRE(t.has_value());
    auto r = t->query_1nn({1.0f, 2.0f, -2.0f});
    REQUIRE(r.has_value());
    CHECK(r->payload_id == 101);

    std::array<Tree::KnnResult, 2> buf{};
    auto knn = t->query_knn({1.0f, 2.0f, -2.0f}, buf);
    REQUIRE(knn.has_value());
    CHECK(knn->size() == 2);
}

// ---------------------------------------------------------------------------
// Exactness vs brute force (representative configs)
// ---------------------------------------------------------------------------

TEST_CASE("1-NN matches brute force across configs") {
    using T_plain = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = false}>;
    using T_aabb = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = true}>;
    using T_leaves1 = kd3::KdTree<Limits3, {.leaf_size = 1, .has_aabb = false}>;
    using T_leaves64 = kd3::KdTree<Limits3, {.leaf_size = 64, .has_aabb = true}>;

    std::mt19937 g(1);
    for (std::size_t n : {1u, 7u, 33u, 257u, 4096u}) {
        auto c = make_coords<3>(g, n);
        auto q = make_coords<3>(g, 50);
        check_1nn<T_plain>(c, q);
        check_1nn<T_aabb>(c, q);
        check_1nn<T_leaves1>(c, q);
        check_1nn<T_leaves64>(c, q);
    }
}

TEST_CASE("k-NN matches brute force across configs and k") {
    using T_plain = kd3::KdTree<Limits3, {.leaf_size = 16, .has_aabb = false}>;
    using T_aabb = kd3::KdTree<Limits3, {.leaf_size = 16, .has_aabb = true}>;

    std::mt19937 g(2);
    for (std::size_t n : {1u, 5u, 40u, 1000u}) {
        auto c = make_coords<3>(g, n);
        auto q = make_coords<3>(g, 30);
        for (std::size_t k : {1u, 2u, 5u, 10u, 32u}) {
            check_knn<T_plain>(c, q, k);
            check_knn<T_aabb>(c, q, k);
        }
    }
}

TEST_CASE("filtered 1-NN and k-NN match brute force") {
    using T_plain = kd3::KdTree<Limits3, {.leaf_size = 16, .has_aabb = false}>;
    using T_aabb = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = true}>;

    auto accept = [](std::uint32_t id, const auto& target) {
        return (id % 3u) != 0u || target[0] >= 0.0f;
    };

    std::mt19937 g(21);
    for (std::size_t n : {1u, 17u, 200u, 1000u}) {
        auto c = make_coords<3>(g, n);
        auto q = make_coords<3>(g, 40);
        kd3test::run_1nn_if<T_plain, T_plain::view_t>(c, q, accept);
        kd3test::run_1nn_if<T_aabb, T_aabb::view_t>(c, q, accept);
        kd3test::run_dist2_if<T_plain, T_plain::view_t>(c, q, accept);
        kd3test::run_dist2_if<T_aabb, T_aabb::view_t>(c, q, accept);
        for (std::size_t k : {1u, 2u, 5u, 16u}) {
            kd3test::run_knn_if<T_plain, T_plain::view_t>(c, q, k, accept);
            kd3test::run_knn_if<T_aabb, T_aabb::view_t>(c, q, k, accept);
        }
    }
}

TEST_CASE("filtered queries handle empty acceptance sets") {
    using Tree = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = true}>;
    std::vector<Tree::FatPoint> pts(32);
    for (std::size_t i = 0; i < pts.size(); ++i)
        pts[i] = {{static_cast<float>(i), 0.0f, 0.0f}, static_cast<std::uint32_t>(i)};

    auto tree = Tree::build(pts);
    REQUIRE(tree.has_value());

    auto reject_all = [](std::uint32_t, const auto&) { return false; };

    auto r = tree->query_1nn_if({4.0f, 0.0f, 0.0f}, reject_all);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error() == Tree::error_t::NotFound);

    std::array<Tree::KnnResult, 4> buf{};
    auto rk = tree->query_knn_if({4.0f, 0.0f, 0.0f}, buf, reject_all);
    REQUIRE(rk.has_value());
    CHECK(rk->empty());
}

TEST_CASE("5D and 6D CPU queries match brute force") {
    using T5 = kd3::KdTree<Limits5, {.leaf_size = 8, .has_aabb = true}>;
    using T6 = kd3::KdTree<Limits6, {.leaf_size = 8, .has_aabb = true}>;

    auto accept = [](std::uint32_t id, const auto&) { return (id % 4u) != 0u; };

    std::mt19937 g(22);
    {
        auto c = make_coords<5>(g, 600);
        auto q = make_coords<5>(g, 50);
        kd3test::run_1nn<T5, T5::view_t>(c, q);
        kd3test::run_knn<T5, T5::view_t>(c, q, 8);
        kd3test::run_1nn_if<T5, T5::view_t>(c, q, accept);
        kd3test::run_dist2_if<T5, T5::view_t>(c, q, accept);
        kd3test::run_knn_if<T5, T5::view_t>(c, q, 8, accept);
    }
    {
        auto c = make_coords<6>(g, 600);
        auto q = make_coords<6>(g, 50);
        kd3test::run_1nn<T6, T6::view_t>(c, q);
        kd3test::run_knn<T6, T6::view_t>(c, q, 8);
        kd3test::run_1nn_if<T6, T6::view_t>(c, q, accept);
        kd3test::run_dist2_if<T6, T6::view_t>(c, q, accept);
        kd3test::run_knn_if<T6, T6::view_t>(c, q, 8, accept);
    }
}

TEST_CASE("distance2 (payload-free) matches brute force") {
    using T = kd3::KdTree<Limits3, {.leaf_size = 16, .has_payload = kd3::cfg_t::has_payload_t::NONE, .has_aabb = false}>;
    std::mt19937 g(3);
    auto c = make_coords<3>(g, 777);
    auto q = make_coords<3>(g, 100);
    std::vector<T::FatPoint> fp(c.size());
    for (std::size_t i = 0; i < c.size(); ++i) fp[i] = {c[i], static_cast<std::uint32_t>(i)};
    auto t = T::build(fp);
    REQUIRE(t.has_value());
    for (const auto& p : q) {
        auto r = t->query_distance2_inline(p);
        REQUIRE(r.has_value());
        CHECK(close(*r, brute_knn<3>(c, p, 1)[0].first));
    }
}

TEST_CASE("ray queries match brute force (radius 0 and >0)") {
    using T_plain = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = false}>;
    using T_aabb = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = true}>;
    std::mt19937 g(4);
    auto c = make_coords<3>(g, 500);
    check_ray<T_plain>(c, g, 400, 0.0f);
    check_ray<T_aabb>(c, g, 400, 0.0f);
    check_ray<T_plain>(c, g, 400, 5.0f);
    check_ray<T_aabb>(c, g, 400, 5.0f);

    auto accept = [](std::uint32_t id, const auto& ro, const auto& rd) {
        return (id % 3u) != 0u || ro[0] + rd[0] >= 0.0f;
    };
    kd3test::run_ray_if<T_plain, typename T_plain::view_t>(c, g, 300, 0.0f, accept);
    kd3test::run_ray_if<T_aabb, typename T_aabb::view_t>(c, g, 300, 5.0f, accept);
}

TEST_CASE("splat queries match brute force (half-extent 0 and >0)") {
    using T_plain = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = false}>;
    using T_aabb = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = true}>;
    std::mt19937 g(5);
    auto c = make_coords<3>(g, 500);
    check_splat<T_plain>(c, g, 300, 0.0f);
    check_splat<T_aabb>(c, g, 300, 0.0f);
    check_splat<T_plain>(c, g, 300, 5.0f);
    check_splat<T_aabb>(c, g, 300, 5.0f);
    // Large enough that most rays actually enter a box.
    check_splat<T_plain>(c, g, 300, 40.0f);
    check_splat<T_aabb>(c, g, 300, 40.0f);
    // Exact zero components in rd (axis-aligned / planar directions).
    kd3test::run_splat_axes<T_plain, typename T_plain::view_t>(c);
    kd3test::run_splat_axes<T_aabb, typename T_aabb::view_t>(c);

    auto accept = [](std::uint32_t id, const auto& ro, const auto& rd) {
        return (id % 3u) != 0u || ro[0] + rd[0] >= 0.0f;
    };
    kd3test::run_splat_if<T_plain, typename T_plain::view_t>(c, g, 300, 0.0f, accept);
    kd3test::run_splat_if<T_aabb, typename T_aabb::view_t>(c, g, 300, 40.0f, accept);
}

TEST_CASE("dimensionality: 2D and 4D 1-NN match brute force") {
    using T2 = kd3::KdTree<Limits2, {.leaf_size = 8, .has_aabb = true}>;
    using T4 = kd3::KdTree<Limits4, {.leaf_size = 8, .has_aabb = true}>;
    std::mt19937 g(5);
    {
        auto c = make_coords<2>(g, 600);
        auto q = make_coords<2>(g, 80);
        check_1nn<T2>(c, q);
    }
    {
        auto c = make_coords<4>(g, 600);
        auto q = make_coords<4>(g, 80);
        check_1nn<T4>(c, q);
    }
}

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

TEST_CASE("degenerate clouds do not break queries") {
    using Tree = kd3::KdTree<Limits3, {.leaf_size = 16, .has_aabb = true}>;
    std::mt19937 g(7);

    // all-identical points
    {
        auto c = make_coords<3>(g, 200);
        std::fill(c.begin(), c.end(), c[0]);
        auto q = make_coords<3>(g, 50);
        check_1nn<Tree>(c, q);
        check_knn<Tree>(c, q, 8);
    }
    // collinear points
    {
        std::vector<Pt<3>> c(300);
        for (std::size_t i = 0; i < c.size(); ++i) c[i] = {static_cast<float>(i), 0.0f, 0.0f};
        auto q = make_coords<3>(g, 50);
        check_1nn<Tree>(c, q);
    }
}

// ---------------------------------------------------------------------------
// Differential fuzzer (bounded, deterministic)
// ---------------------------------------------------------------------------

template <class Tree>
static void fuzz_scenarios(std::uint32_t seed, int iters, std::size_t max_n) {
    std::mt19937 g(seed);
    std::uniform_int_distribution<std::size_t> dn(1, max_n);
    std::uniform_int_distribution<int> kind(0, 3);

    for (int it = 0; it < iters; ++it) {
        const std::size_t n = dn(g);
        auto c = make_coords<Dim<Tree>>(g, n);
        switch (kind(g)) {
            case 0: if (n > 2) std::fill(c.begin(), c.end(), c[0]); break;            // duplicates
            case 1:                                                                  // collinear-ish
                for (std::size_t i = 0; i < n; ++i) { Pt<Dim<Tree>> p{}; p[0] = static_cast<float>(i); c[i] = p; }
                break;
            case 2: for (auto& p : c) for (auto& x : p) x = std::round(x); break;     // lattice / many ties
            default: break;
        }
        auto q = make_coords<Dim<Tree>>(g, 8);
        check_1nn<Tree>(c, q);
        check_knn<Tree>(c, q, 1 + (std::size_t)kind(g));
        check_ray<Tree>(c, g, 8, 10.0f);
    }
}

TEST_CASE("fuzz: differential vs brute force (leaf 8)") {
    using Tree = kd3::KdTree<Limits3, {.leaf_size = 8, .has_aabb = false}>;
    fuzz_scenarios<Tree>(0xC0FFEEu, 150, 700);
}

TEST_CASE("fuzz: differential vs brute force (leaf 1, aabb)") {
    using Tree = kd3::KdTree<Limits3, {.leaf_size = 1, .has_aabb = true}>;
    fuzz_scenarios<Tree>(0xBEEFu, 120, 500);
}

TEST_CASE("fuzz: differential 2D (leaf 32, aabb)") {
    using Tree = kd3::KdTree<Limits2, {.leaf_size = 32, .has_aabb = true}>;
    fuzz_scenarios<Tree>(0x1234u, 120, 500);
}

TEST_CASE("fuzz: differential 4D (leaf 16)") {
    using Tree = kd3::KdTree<Limits4, {.leaf_size = 16, .has_aabb = false}>;
    fuzz_scenarios<Tree>(0xABCDu, 120, 500);
}
