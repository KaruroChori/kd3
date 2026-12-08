// Differential test suite for kd3::KdTreeViewSIMD.
#define KD3_USE_SIMD_QUERY
#include <doctest/doctest.h>

#include <kd3/kd3.hpp>

#include "query_common.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#ifdef KD3_SIMD_QUERY_AVAILABLE

namespace {

using Limits2 = kd3::limits<float, 2>;
using Limits3 = kd3::limits<float, 3>;
using Limits4 = kd3::limits<float, 4>;
using Pt3 = kd3test::Pt<3>;

template <class Limits, kd3::cfg_t Cfg>
struct Simd {
    using Tree = kd3::KdTree<Limits, Cfg>;
    using View = kd3::KdTreeViewSIMD<Limits, Cfg>;
    using Scalar = kd3::KdTreeView<Limits, Cfg>;
};

template <class Limits, kd3::cfg_t Cfg>
static void cross_check(const std::vector<typename Limits::point_t>& coords, std::mt19937& g,
                        std::size_t nq, std::size_t k) {
    using Tree = kd3::KdTree<Limits, Cfg>;
    constexpr std::size_t D = Limits::D;
    auto b = kd3test::build_pair<Tree, kd3::KdTreeViewSIMD<Limits, Cfg>>(coords);
    REQUIRE(b.has_value());
    auto scalar = b->tree.view_scalar();
    const auto& simd = b->view;

    auto qs = kd3test::make_coords<D>(g, nq);
    std::vector<typename Limits::KnnResult> bs(k), bd(k);
    for (const auto& t : qs) {
        auto a1 = scalar.query_1nn_inline(t);
        auto b1 = simd.query_1nn_inline(t);
        REQUIRE(a1.has_value() == b1.has_value());
        if (a1) CHECK(a1->dist_sq == doctest::Approx(b1->dist_sq).epsilon(1e-4));

        auto a2 = scalar.query_knn_inline(t, bs);
        auto b2 = simd.query_knn_inline(t, bd);
        REQUIRE(a2->size() == b2->size());
        for (std::size_t j = 0; j < a2->size(); ++j)
            CHECK((*a2)[j].dist_sq == doctest::Approx((*b2)[j].dist_sq).epsilon(1e-4));
    }
}

}  // namespace

TEST_CASE("simd: 1-NN matches brute force across configs") {
    using T_plain = Simd<Limits3, {.leaf_size = 8, .has_aabb = false}>;
    using T_aabb = Simd<Limits3, {.leaf_size = 8, .has_aabb = true}>;
    using T_leaves1 = Simd<Limits3, {.leaf_size = 1, .has_aabb = false}>;
    using T_leaves64 = Simd<Limits3, {.leaf_size = 64, .has_aabb = true}>;

    std::mt19937 g(1);
    for (std::size_t n : {1u, 7u, 33u, 257u, 4096u}) {
        auto c = kd3test::make_coords<3>(g, n);
        auto q = kd3test::make_coords<3>(g, 50);
        kd3test::run_1nn<T_plain::Tree, T_plain::View>(c, q);
        kd3test::run_1nn<T_aabb::Tree, T_aabb::View>(c, q);
        kd3test::run_1nn<T_leaves1::Tree, T_leaves1::View>(c, q);
        kd3test::run_1nn<T_leaves64::Tree, T_leaves64::View>(c, q);
    }
}

TEST_CASE("simd: k-NN matches brute force across configs and k") {
    using T_plain = Simd<Limits3, {.leaf_size = 16, .has_aabb = false}>;
    using T_aabb = Simd<Limits3, {.leaf_size = 16, .has_aabb = true}>;

    std::mt19937 g(2);
    for (std::size_t n : {1u, 5u, 40u, 1000u}) {
        auto c = kd3test::make_coords<3>(g, n);
        auto q = kd3test::make_coords<3>(g, 30);
        for (std::size_t k : {1u, 2u, 3u, 4u, 5u, 8u, 10u, 16u, 32u}) {
            kd3test::run_knn<T_plain::Tree, T_plain::View>(c, q, k);
            kd3test::run_knn<T_aabb::Tree, T_aabb::View>(c, q, k);
        }
    }
}

TEST_CASE("simd: filtered 1-NN and k-NN match brute force") {
    using T_plain = Simd<Limits3, {.leaf_size = 16, .has_aabb = false}>;
    using T_aabb = Simd<Limits3, {.leaf_size = 8, .has_aabb = true}>;

    auto accept = [](std::uint32_t id, const auto& target) {
        return (id % 3u) != 0u || target[0] >= 0.0f;
    };

    std::mt19937 g(21);
    for (std::size_t n : {1u, 17u, 200u, 1000u}) {
        auto c = kd3test::make_coords<3>(g, n);
        auto q = kd3test::make_coords<3>(g, 40);
        kd3test::run_1nn_if<T_plain::Tree, T_plain::View>(c, q, accept);
        kd3test::run_1nn_if<T_aabb::Tree, T_aabb::View>(c, q, accept);
        kd3test::run_dist2_if<T_plain::Tree, T_plain::View>(c, q, accept);
        kd3test::run_dist2_if<T_aabb::Tree, T_aabb::View>(c, q, accept);
        for (std::size_t k : {1u, 2u, 5u, 16u}) {
            kd3test::run_knn_if<T_plain::Tree, T_plain::View>(c, q, k, accept);
            kd3test::run_knn_if<T_aabb::Tree, T_aabb::View>(c, q, k, accept);
        }
    }
}

TEST_CASE("simd: 6D CPU queries match brute force") {
    using Limits6 = kd3::limits<float, 6>;
    using T6 = Simd<Limits6, {.leaf_size = 8, .has_aabb = true}>;
    auto accept = [](std::uint32_t id, const auto&) { return (id % 4u) != 0u; };

    std::mt19937 g(22);
    auto c = kd3test::make_coords<6>(g, 600);
    auto q = kd3test::make_coords<6>(g, 50);
    kd3test::run_1nn<T6::Tree, T6::View>(c, q);
    kd3test::run_knn<T6::Tree, T6::View>(c, q, 8);
    kd3test::run_1nn_if<T6::Tree, T6::View>(c, q, accept);
    kd3test::run_dist2_if<T6::Tree, T6::View>(c, q, accept);
    kd3test::run_knn_if<T6::Tree, T6::View>(c, q, 8, accept);
}

TEST_CASE("simd: distance2 (payload-free) matches brute force") {
    using T = Simd<Limits3, {.leaf_size = 16, .has_payload = kd3::cfg_t::has_payload_t::NONE, .has_aabb = false}>;
    std::mt19937 g(3);
    auto c = kd3test::make_coords<3>(g, 777);
    auto q = kd3test::make_coords<3>(g, 100);
    kd3test::run_dist2<T::Tree, T::View>(c, q);
}

TEST_CASE("simd: ray queries match brute force (radius 0 and >0)") {
    using T_plain = Simd<Limits3, {.leaf_size = 8, .has_aabb = false}>;
    using T_aabb = Simd<Limits3, {.leaf_size = 8, .has_aabb = true}>;
    std::mt19937 g(4);
    auto c = kd3test::make_coords<3>(g, 500);
    kd3test::run_ray<T_plain::Tree, T_plain::View>(c, g, 400, 0.0f);
    kd3test::run_ray<T_aabb::Tree, T_aabb::View>(c, g, 400, 0.0f);
    kd3test::run_ray<T_plain::Tree, T_plain::View>(c, g, 400, 5.0f);
    kd3test::run_ray<T_aabb::Tree, T_aabb::View>(c, g, 400, 5.0f);

    auto accept = [](std::uint32_t id, const auto& ro, const auto& rd) {
        return (id % 3u) != 0u || ro[0] + rd[0] >= 0.0f;
    };
    kd3test::run_ray_if<T_plain::Tree, T_plain::View>(c, g, 300, 0.0f, accept);
    kd3test::run_ray_if<T_aabb::Tree, T_aabb::View>(c, g, 300, 5.0f, accept);
}

TEST_CASE("simd: splat queries match brute force (half-extent 0 and >0)") {
    using T_plain = Simd<Limits3, {.leaf_size = 8, .has_aabb = false}>;
    using T_aabb = Simd<Limits3, {.leaf_size = 8, .has_aabb = true}>;
    std::mt19937 g(5);
    auto c = kd3test::make_coords<3>(g, 500);
    kd3test::run_splat<T_plain::Tree, T_plain::View>(c, g, 300, 0.0f);
    kd3test::run_splat<T_aabb::Tree, T_aabb::View>(c, g, 300, 0.0f);
    kd3test::run_splat<T_plain::Tree, T_plain::View>(c, g, 300, 5.0f);
    kd3test::run_splat<T_aabb::Tree, T_aabb::View>(c, g, 300, 5.0f);
    kd3test::run_splat<T_aabb::Tree, T_aabb::View>(c, g, 300, 40.0f);
    kd3test::run_splat_axes<T_plain::Tree, T_plain::View>(c);
    kd3test::run_splat_axes<T_aabb::Tree, T_aabb::View>(c);

    auto accept = [](std::uint32_t id, const auto& ro, const auto& rd) {
        return (id % 3u) != 0u || ro[0] + rd[0] >= 0.0f;
    };
    kd3test::run_splat_if<T_plain::Tree, T_plain::View>(c, g, 300, 0.0f, accept);
    kd3test::run_splat_if<T_aabb::Tree, T_aabb::View>(c, g, 300, 40.0f, accept);
}

TEST_CASE("simd: dimensionality 2D and 4D 1-NN match brute force") {
    using T2 = Simd<Limits2, {.leaf_size = 8, .has_aabb = true}>;
    using T4 = Simd<Limits4, {.leaf_size = 8, .has_aabb = true}>;
    std::mt19937 g(5);
    {
        auto c = kd3test::make_coords<2>(g, 600);
        auto q = kd3test::make_coords<2>(g, 80);
        kd3test::run_1nn<T2::Tree, T2::View>(c, q);
    }
    {
        auto c = kd3test::make_coords<4>(g, 600);
        auto q = kd3test::make_coords<4>(g, 80);
        kd3test::run_1nn<T4::Tree, T4::View>(c, q);
    }
}

TEST_CASE("simd: degenerate clouds do not break queries") {
    using T = Simd<Limits3, {.leaf_size = 16, .has_aabb = true}>;
    std::mt19937 g(7);
    {
        auto c = kd3test::make_coords<3>(g, 200);
        std::fill(c.begin(), c.end(), c[0]);
        auto q = kd3test::make_coords<3>(g, 50);
        kd3test::run_1nn<T::Tree, T::View>(c, q);
        kd3test::run_knn<T::Tree, T::View>(c, q, 8);
    }
    {
        std::vector<Pt3> c(300);
        for (std::size_t i = 0; i < c.size(); ++i)
            c[i] = {static_cast<float>(i), 0.0f, 0.0f};
        auto q = kd3test::make_coords<3>(g, 50);
        kd3test::run_1nn<T::Tree, T::View>(c, q);
    }
}

TEST_CASE("simd: results agree with the scalar view") {
    std::mt19937 g(11);
    for (std::size_t n : {1u, 50u, 2000u}) {
        auto c3 = kd3test::make_coords<3>(g, n);
        cross_check<Limits3, {.leaf_size = 32, .has_aabb = true}>(c3, g, 40, 8);
        cross_check<Limits3, {.leaf_size = 16, .has_aabb = false}>(c3, g, 40, 4);
        auto c2 = kd3test::make_coords<2>(g, n);
        cross_check<Limits2, {.leaf_size = 64, .has_aabb = true}>(c2, g, 40, 8);
    }
}

template <class Limits, kd3::cfg_t Cfg>
static void range_cross_check(const std::vector<typename Limits::point_t>& c, std::mt19937& g) {
    using T = Simd<Limits, Cfg>;
    auto b = kd3test::build_pair<typename T::Tree, typename T::View>(c);
    REQUIRE(b.has_value());
    auto scalar = b->tree.view_scalar();
    const auto& simd = b->view;

    using P = typename Limits::point_t;
    std::uniform_real_distribution<float> u(-1200.0f, 1200.0f);
    std::uniform_real_distribution<float> e(0.0f, 300.0f);
    std::vector<std::uint32_t> a(c.size()), d(c.size());

    for (int iter = 0; iter < 40; ++iter) {
        P bmin{}, bmax{}, center{};
        for (std::size_t k = 0; k < Limits::D; ++k) {
            const float x = u(g);
            const float h = e(g);
            bmin[k] = x - h;
            bmax[k] = x + h;
            center[k] = u(g);
        }
        const float radius = e(g);

        auto ba = scalar.query_box(bmin, bmax, a);
        auto bd = simd.query_box(bmin, bmax, d);
        REQUIRE(ba.has_value());
        REQUIRE(bd.has_value());
        CHECK(ba->matches == bd->matches);
        CHECK(ba->written == bd->written);
        std::vector<std::uint32_t> va(a.begin(), a.begin() + ba->written);
        std::vector<std::uint32_t> vd(d.begin(), d.begin() + bd->written);
        std::sort(va.begin(), va.end());
        std::sort(vd.begin(), vd.end());
        CHECK(va == vd);

        auto sa = scalar.query_sphere(center, radius, a);
        auto sd = simd.query_sphere(center, radius, d);
        REQUIRE(sa.has_value());
        REQUIRE(sd.has_value());
        CHECK(sa->matches == sd->matches);
        CHECK(sa->written == sd->written);
        std::vector<std::uint32_t> wa(a.begin(), a.begin() + sa->written);
        std::vector<std::uint32_t> wd(d.begin(), d.begin() + sd->written);
        std::sort(wa.begin(), wa.end());
        std::sort(wd.begin(), wd.end());
        CHECK(wa == wd);
    }
}

TEST_CASE("simd: range queries agree with scalar view") {
    std::mt19937 g(31);
    auto c3 = kd3test::make_coords<3>(g, 900);
    range_cross_check<Limits3, {.leaf_size = 8, .has_aabb = true}>(c3, g);
    range_cross_check<Limits3, {.leaf_size = 32, .has_aabb = true}>(c3, g);
    range_cross_check<Limits3, {.leaf_size = 16, .has_aabb = false}>(c3, g);

    auto c5 = kd3test::make_coords<5>(g, 600);
    range_cross_check<kd3::limits<float, 5>, {.leaf_size = 32, .has_aabb = true}>(c5, g);
}

template <class Limits, kd3::cfg_t Cfg>
static void fuzz_scenarios(std::uint32_t seed, int iters, std::size_t max_n) {
    using Tree = kd3::KdTree<Limits, Cfg>;
    using View = kd3::KdTreeViewSIMD<Limits, Cfg>;
    constexpr std::size_t D = Limits::D;
    using P = typename Limits::point_t;

    std::mt19937 g(seed);
    std::uniform_int_distribution<std::size_t> dn(1, max_n);
    std::uniform_int_distribution<int> kind(0, 3);

    for (int it = 0; it < iters; ++it) {
        const std::size_t n = dn(g);
        auto c = kd3test::make_coords<D>(g, n);
        switch (kind(g)) {
            case 0: if (n > 2) std::fill(c.begin(), c.end(), c[0]); break;
            case 1:
                for (std::size_t i = 0; i < n; ++i) { P p{}; p[0] = static_cast<float>(i); c[i] = p; }
                break;
            case 2: for (auto& p : c) for (auto& x : p) x = std::round(x); break;
            default: break;
        }
        auto q = kd3test::make_coords<D>(g, 8);
        auto b = kd3test::build_pair<Tree, View>(c);
        REQUIRE(b.has_value());
        kd3test::check_1nn(b->view, c, q);
        kd3test::check_knn(b->view, c, q, 1 + static_cast<std::size_t>(kind(g)));
        kd3test::check_ray(b->view, c, g, 8, 10.0f);
    }
}

TEST_CASE("simd fuzz: differential vs brute force (leaf 8)") {
    fuzz_scenarios<Limits3, {.leaf_size = 8, .has_aabb = false}>(0xC0FFEEu, 150, 700);
}

TEST_CASE("simd fuzz: differential vs brute force (leaf 1, aabb)") {
    fuzz_scenarios<Limits3, {.leaf_size = 1, .has_aabb = true}>(0xBEEFu, 120, 500);
}

TEST_CASE("simd fuzz: differential 2D (leaf 32, aabb)") {
    fuzz_scenarios<Limits2, {.leaf_size = 32, .has_aabb = true}>(0x1234u, 120, 500);
}

TEST_CASE("simd fuzz: differential 4D (leaf 16)") {
    fuzz_scenarios<Limits4, {.leaf_size = 16, .has_aabb = false}>(0xABCDu, 120, 500);
}

#endif
