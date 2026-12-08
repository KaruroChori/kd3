// Differential tests for the box / sphere range queries.
#include <doctest/doctest.h>

#include <kd3/kd3.hpp>

#include "query_common.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

using kd3test::Pt;

template <std::size_t D>
std::vector<std::uint32_t> brute_box(const std::vector<Pt<D>>& c, const Pt<D>& bmin,
                                     const Pt<D>& bmax) {
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i < c.size(); ++i) {
        bool inside = true;
        for (std::size_t d = 0; d < D; ++d)
            if (c[i][d] < bmin[d] || c[i][d] > bmax[d]) { inside = false; break; }
        if (inside) out.push_back(static_cast<std::uint32_t>(i));
    }
    return out;
}

template <std::size_t D>
std::vector<std::uint32_t> brute_sphere(const std::vector<Pt<D>>& c, const Pt<D>& center,
                                        float radius) {
    std::vector<std::uint32_t> out;
    const float r2 = radius * radius;
    for (std::size_t i = 0; i < c.size(); ++i) {
        float s = 0.0f;
        for (std::size_t d = 0; d < D; ++d) {
            const float diff = c[i][d] - center[d];
            s += diff * diff;
        }
        if (radius >= 0.0f && s <= r2) out.push_back(static_cast<std::uint32_t>(i));
    }
    return out;
}

void sort_ids(std::vector<std::uint32_t>& v) { std::sort(v.begin(), v.end()); }

void check_same_ids(std::vector<std::uint32_t> got, std::vector<std::uint32_t> want) {
    sort_ids(got);
    sort_ids(want);
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < got.size(); ++i) CHECK(got[i] == want[i]);
}

template <class Limits, kd3::cfg_t Cfg>
void run_float_case(const std::vector<typename Limits::point_t>& coords, std::mt19937& g) {
    using Tree = kd3::KdTree<Limits, Cfg>;
    constexpr std::size_t D = Limits::D;

    std::vector<typename Tree::FatPoint> fp(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        fp[i] = {coords[i], static_cast<std::uint32_t>(i)};

    auto built = Tree::build(fp);
    REQUIRE(built.has_value());
    auto view = built->view();

    std::vector<typename Limits::point_t> pts(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i) {
        pts[i] = {};
        for (std::size_t d = 0; d < D; ++d) pts[i][d] = coords[i][d];
    }

    std::vector<std::uint32_t> buf(pts.size());

    std::uniform_real_distribution<float> center_d(-1200.0f, 1200.0f);
    std::uniform_real_distribution<float> extent_d(0.0f, 400.0f);
    std::uniform_real_distribution<float> radius_d(0.0f, 400.0f);

    for (int iter = 0; iter < 40; ++iter) {
        typename Limits::point_t bmin{}, bmax{}, center{};
        for (std::size_t d = 0; d < D; ++d) {
            const float c = center_d(g);
            const float e = extent_d(g);
            bmin[d] = c - e;
            bmax[d] = c + e;
            center[d] = center_d(g);
        }
        const float radius = radius_d(g);

        // Box against brute force.
        {
            auto want = brute_box<D>(pts, bmin, bmax);
            auto res = view.query_box(bmin, bmax, buf);
            REQUIRE(res.has_value());
            CHECK(res->matches == want.size());
            CHECK(res->written == want.size());
            check_same_ids(std::vector<std::uint32_t>(buf.begin(), buf.begin() + res->written), want);

            std::size_t visited = 0;
            auto vres = view.query_box_visit(bmin, bmax,
                [&](std::uint32_t, const typename Limits::point_t&) { ++visited; return true; });
            REQUIRE(vres.has_value());
            CHECK(*vres == want.size());
            CHECK(visited == want.size());

            // Predicate variant.
            auto pred = [](std::uint32_t id, const typename Limits::point_t&) { return (id & 1u) == 0; };
            std::vector<std::uint32_t> want_even;
            for (auto id : want) if ((id & 1u) == 0) want_even.push_back(id);
            auto fres = view.query_box_if(bmin, bmax, buf, pred);
            REQUIRE(fres.has_value());
            CHECK(fres->matches == want_even.size());
            check_same_ids(std::vector<std::uint32_t>(buf.begin(), buf.begin() + fres->written),
                           want_even);
        }

        // Sphere against brute force.
        {
            auto want = brute_sphere<D>(pts, center, radius);
            auto res = view.query_sphere(center, radius, buf);
            REQUIRE(res.has_value());
            CHECK(res->matches == want.size());
            check_same_ids(std::vector<std::uint32_t>(buf.begin(), buf.begin() + res->written), want);

            std::size_t visited = 0;
            auto vres = view.query_sphere_visit(center, radius,
                [&](std::uint32_t, const typename Limits::point_t&) { ++visited; return true; });
            REQUIRE(vres.has_value());
            CHECK(*vres == want.size());
            CHECK(visited == want.size());

            // The dedicated sphere must match the sphere-AABB + distance-filter baseline.
            typename Limits::point_t amin{}, amax{};
            for (std::size_t d = 0; d < D; ++d) {
                amin[d] = center[d] - radius;
                amax[d] = center[d] + radius;
            }
            const float r2 = radius * radius;
            auto sphere_pred = [center, r2](std::uint32_t, const typename Limits::point_t& p) {
                float s = 0.0f;
                for (std::size_t d = 0; d < D; ++d) {
                    const float diff = p[d] - center[d];
                    s += diff * diff;
                }
                return s <= r2;
            };
            auto base = view.query_box_if(amin, amax, buf, sphere_pred);
            REQUIRE(base.has_value());
            CHECK(base->matches == want.size());
            check_same_ids(std::vector<std::uint32_t>(buf.begin(), buf.begin() + base->written),
                           want);
        }
    }

    // Exact-point box includes duplicates at that coordinate.
    {
        typename Limits::point_t p = pts.front();
        auto want = brute_box<D>(pts, p, p);
        auto res = view.query_box(p, p, buf);
        REQUIRE(res.has_value());
        CHECK(res->matches == want.size());
        check_same_ids(std::vector<std::uint32_t>(buf.begin(), buf.begin() + res->written), want);
    }

    // Inverted box and negative radius produce no matches.
    {
        typename Limits::point_t lo{}, hi{};
        for (std::size_t d = 0; d < D; ++d) { lo[d] = 1.0f; hi[d] = -1.0f; }
        auto res = view.query_box(lo, hi, buf);
        REQUIRE(res.has_value());
        CHECK(res->matches == 0);
        CHECK(res->written == 0);

        auto sres = view.query_sphere(lo, -1.0f, buf);
        REQUIRE(sres.has_value());
        CHECK(sres->matches == 0);
        CHECK(sres->written == 0);
    }

    // Truncation is reported, not silently lost.
    {
        typename Limits::point_t bmin{}, bmax{};
        for (std::size_t d = 0; d < D; ++d) { bmin[d] = -1e9f; bmax[d] = 1e9f; }
        std::vector<std::uint32_t> tiny(3);
        auto res = view.query_box(bmin, bmax, tiny);
        REQUIRE(res.has_value());
        CHECK(res->matches == pts.size());
        CHECK(res->written == std::min<std::size_t>(3, pts.size()));
    }

    // Visitor early exit stops after the first match.
    {
        typename Limits::point_t bmin{}, bmax{};
        for (std::size_t d = 0; d < D; ++d) { bmin[d] = -1e9f; bmax[d] = 1e9f; }
        std::size_t visited = 0;
        auto res = view.query_box_visit(bmin, bmax,
            [&](std::uint32_t, const typename Limits::point_t&) { ++visited; return false; });
        REQUIRE(res.has_value());
        CHECK(*res == 1);
        CHECK(visited == 1);
    }
}

template <class Limits, kd3::cfg_t Cfg>
void run_payload_free_case(const std::vector<typename Limits::point_t>& coords) {
    using Tree = kd3::KdTree<Limits, Cfg>;
    constexpr std::size_t D = Limits::D;

    std::vector<typename Tree::FatPoint> fp(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        fp[i] = {coords[i], static_cast<typename Limits::payload_t>(i)};

    auto built = Tree::build(fp);
    REQUIRE(built.has_value());
    auto view = built->view();

    typename Limits::point_t bmin{}, bmax{}, center{};
    for (std::size_t d = 0; d < D; ++d) { bmin[d] = -1e30f; bmax[d] = 1e30f; center[d] = 0.0f; }

    std::size_t box_count = 0;
    auto bres = view.query_box_visit(bmin, bmax,
        [&](typename Limits::payload_t, const typename Limits::point_t&) { ++box_count; return true; });
    REQUIRE(bres.has_value());
    CHECK(*bres == coords.size());
    CHECK(box_count == coords.size());

    std::size_t sphere_count = 0;
    auto sres = view.query_sphere_visit(center, 1e9f,
        [&](typename Limits::payload_t, const typename Limits::point_t&) { ++sphere_count; return true; });
    REQUIRE(sres.has_value());
    CHECK(*sres == coords.size());
    CHECK(sphere_count == coords.size());

    // Span forms cannot identify points without payload ids.
    std::vector<std::uint32_t> out(4);
    auto span = view.query_box(bmin, bmax, out);
    CHECK_FALSE(span.has_value());
    CHECK(span.error() == Tree::error_t::NotSupported);
}

}  // namespace

TEST_CASE("range: box and sphere match brute force (aabb, float, 3D)") {
    constexpr kd3::cfg_t Cfg{.leaf_size = 8, .has_aabb = true};
    using Limits = kd3::limits<float, 3>;
    std::mt19937 g(1234);
    auto coords = kd3test::make_coords<3>(g, 400);
    std::vector<typename Limits::point_t> pts(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        for (std::size_t d = 0; d < 3; ++d) pts[i][d] = coords[i][d];
    run_float_case<Limits, Cfg>(pts, g);
}

TEST_CASE("range: box and sphere match brute force (no aabb, float, 3D)") {
    constexpr kd3::cfg_t Cfg{.leaf_size = 8, .has_aabb = false};
    using Limits = kd3::limits<float, 3>;
    std::mt19937 g(4321);
    auto coords = kd3test::make_coords<3>(g, 257);
    std::vector<typename Limits::point_t> pts(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        for (std::size_t d = 0; d < 3; ++d) pts[i][d] = coords[i][d];
    run_float_case<Limits, Cfg>(pts, g);
}

TEST_CASE("range: box and sphere match brute force (2D/4D/5D, padding leaves)") {
    constexpr kd3::cfg_t CfgA{.leaf_size = 16, .has_aabb = true};
    constexpr kd3::cfg_t CfgP{.leaf_size = 16, .has_aabb = false};
    std::mt19937 g(999);

    {
        using Limits = kd3::limits<float, 2>;
        auto c = kd3test::make_coords<2>(g, 333);
        std::vector<Limits::point_t> pts(c.size());
        for (std::size_t i = 0; i < c.size(); ++i) for (std::size_t d = 0; d < 2; ++d) pts[i][d] = c[i][d];
        run_float_case<Limits, CfgA>(pts, g);
    }
    {
        using Limits = kd3::limits<float, 4>;
        auto c = kd3test::make_coords<4>(g, 501);
        std::vector<Limits::point_t> pts(c.size());
        for (std::size_t i = 0; i < c.size(); ++i) for (std::size_t d = 0; d < 4; ++d) pts[i][d] = c[i][d];
        run_float_case<Limits, CfgP>(pts, g);
    }
    {
        using Limits = kd3::limits<float, 5>;
        auto c = kd3test::make_coords<5>(g, 700);
        std::vector<Limits::point_t> pts(c.size());
        for (std::size_t i = 0; i < c.size(); ++i) for (std::size_t d = 0; d < 5; ++d) pts[i][d] = c[i][d];
        run_float_case<Limits, CfgA>(pts, g);
    }
}

TEST_CASE("range: padding slots are excluded from unbounded queries") {
    constexpr kd3::cfg_t Cfg{.leaf_size = 32, .has_aabb = true};
    using Limits = kd3::limits<float, 3>;
    std::mt19937 g(77);
    auto c = kd3test::make_coords<3>(g, 1000);  // not a multiple of 32
    std::vector<Limits::point_t> pts(c.size());
    for (std::size_t i = 0; i < c.size(); ++i)
        for (std::size_t d = 0; d < 3; ++d) pts[i][d] = c[i][d];

    using Tree = kd3::KdTree<Limits, Cfg>;
    std::vector<Tree::FatPoint> fp(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i)
        fp[i] = {pts[i], static_cast<std::uint32_t>(i)};
    auto built = Tree::build(fp);
    REQUIRE(built.has_value());
    auto view = built->view();

    Limits::point_t bmin{}, bmax{};
    // Wider than the INF padding sentinel (1e15) so padding would be included
    // unless the leaf scan explicitly skips it.
    for (std::size_t d = 0; d < 3; ++d) { bmin[d] = -1e30f; bmax[d] = 1e30f; }
    std::vector<std::uint32_t> out(pts.size() + 64);
    auto res = view.query_box(bmin, bmax, out);
    REQUIRE(res.has_value());
    CHECK(res->matches == pts.size());
    CHECK(res->written == pts.size());
}

TEST_CASE("range: visitor works without payload ids") {
    constexpr kd3::cfg_t Cfg{.leaf_size = 8,
                             .has_payload = kd3::cfg_t::has_payload_t::NONE,
                             .has_aabb = true};
    using Limits = kd3::limits<float, 3>;
    std::mt19937 g(2024);
    auto c = kd3test::make_coords<3>(g, 150);
    std::vector<Limits::point_t> pts(c.size());
    for (std::size_t i = 0; i < c.size(); ++i)
        for (std::size_t d = 0; d < 3; ++d) pts[i][d] = c[i][d];
    run_payload_free_case<Limits, Cfg>(pts);
}

TEST_CASE("range: integer scalar matches brute force") {
    constexpr kd3::cfg_t Cfg{.leaf_size = 8, .has_aabb = true};
    using Limits = kd3::limits<std::int32_t, 3, std::int64_t>;
    using Tree = kd3::KdTree<Limits, Cfg>;

    std::mt19937 g(31415);
    std::uniform_int_distribution<std::int32_t> di(-1000, 1000);
    std::vector<Limits::FatPoint> fp(321);
    for (std::size_t i = 0; i < fp.size(); ++i)
        fp[i] = {{di(g), di(g), di(g)}, static_cast<std::uint32_t>(i)};

    std::vector<Limits::point_t> pts(fp.size());
    for (std::size_t i = 0; i < fp.size(); ++i)
        for (std::size_t d = 0; d < 3; ++d) pts[i][d] = fp[i].coords[d];

    auto built = Tree::build(fp);
    REQUIRE(built.has_value());
    auto view = built->view();

    std::vector<std::uint32_t> out(pts.size());
    for (int iter = 0; iter < 20; ++iter) {
        Limits::point_t bmin{}, bmax{}, center{};
        for (std::size_t d = 0; d < 3; ++d) {
            const std::int32_t c = di(g) / 2;
            const std::int32_t e = std::abs(di(g) / 8);
            bmin[d] = c - e;
            bmax[d] = c + e;
            center[d] = di(g);
        }
        const std::int32_t radius = std::abs(di(g) / 4);

        std::vector<std::uint32_t> want_box;
        std::vector<std::uint32_t> want_sphere;
        const std::int64_t r2 = static_cast<std::int64_t>(radius) * radius;
        for (std::size_t i = 0; i < pts.size(); ++i) {
            bool in_box = true;
            for (std::size_t d = 0; d < 3; ++d)
                if (pts[i][d] < bmin[d] || pts[i][d] > bmax[d]) { in_box = false; break; }
            if (in_box) want_box.push_back(static_cast<std::uint32_t>(i));

            std::int64_t s = 0;
            for (std::size_t d = 0; d < 3; ++d) {
                const std::int64_t diff = static_cast<std::int64_t>(pts[i][d]) - center[d];
                s += diff * diff;
            }
            if (s <= r2) want_sphere.push_back(static_cast<std::uint32_t>(i));
        }

        auto bres = view.query_box(bmin, bmax, out);
        REQUIRE(bres.has_value());
        CHECK(bres->matches == want_box.size());
        check_same_ids(std::vector<std::uint32_t>(out.begin(), out.begin() + bres->written), want_box);

        auto sres = view.query_sphere(center, radius, out);
        REQUIRE(sres.has_value());
        CHECK(sres->matches == want_sphere.size());
        check_same_ids(std::vector<std::uint32_t>(out.begin(), out.begin() + sres->written),
                       want_sphere);
    }
}

TEST_CASE("range: empty view returns EmptyContainer") {
    using Limits = kd3::limits<float, 3>;
    kd3::KdTreeView<Limits> view;
    Limits::point_t lo{}, hi{};
    std::vector<std::uint32_t> out(4);
    auto b = view.query_box(lo, hi, out);
    CHECK_FALSE(b.has_value());
    CHECK(b.error() == kd3::KdTreeView<Limits>::error_t::EmptyContainer);
    auto s = view.query_sphere(lo, 1.0f, out);
    CHECK_FALSE(s.has_value());
    CHECK(s.error() == kd3::KdTreeView<Limits>::error_t::EmptyContainer);
}
