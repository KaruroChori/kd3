// Builder contract tests: preallocated storage, dirty-buffer policy, and the
// C++/C default alignment for has_aabb.
#include <doctest/doctest.h>

#include <kd3/kd3.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

using Limits3 = kd3::limits<float, 3>;

// cfg_t::has_aabb is now true by default, matching KD3_HAS_AABB in the C API.
static_assert(kd3::cfg_t{}.has_aabb, "C++ default has_aabb should match the C interface");

constexpr kd3::cfg_t Cfg{.leaf_size = 4};

float brute_dist2(const std::vector<Limits3::FatPoint>& pts, const Limits3::point_t& t) {
    float best = std::numeric_limits<float>::max();
    for (const auto& p : pts) {
        float s = 0.0f;
        for (std::size_t d = 0; d < Limits3::D; ++d) {
            const float diff = t[d] - p.coords[d];
            s += diff * diff;
        }
        best = std::min(best, s);
    }
    return best;
}

std::vector<Limits3::FatPoint> make_points(std::size_t n, std::mt19937& g) {
    std::uniform_real_distribution<float> d(-100.0f, 100.0f);
    std::vector<Limits3::FatPoint> pts(n);
    for (std::size_t i = 0; i < n; ++i)
        pts[i] = {{d(g), d(g), d(g)}, static_cast<std::uint32_t>(i)};
    return pts;
}

template <kd3::cfg_t C>
void check_into(const std::vector<Limits3::FatPoint>& src) {
    using View = kd3::KdTreeView<Limits3, C>;
    const std::size_t n = src.size();
    const std::size_t B = (n + C.leaf_size - 1) / C.leaf_size;
    const std::size_t n_vals = B - 1;
    const std::size_t n_dims = (n_vals + View::dims_per_word - 1) / View::dims_per_word;
    const std::size_t n_nodes = 2 * B - 1;

    std::vector<float> vals(n_vals);
    // Caller contract: dims must be zeroed before build_into; the builder ORs
    // packed split dimensions into these words.
    std::vector<std::uint64_t> dims(n_dims, 0);
    std::vector<typename View::LeafBucket> buckets(B);
    std::vector<typename View::NodeBox> boxes(C.has_aabb ? n_nodes : 0);

    std::vector<Limits3::FatPoint> pts = src;
    kd3::BuildTarget<Limits3, C> target{vals, dims, buckets, boxes};
    auto view = kd3::build_into<Limits3, C>(pts, target);
    REQUIRE(view.has_value());
    CHECK(view->buckets.size() == B);

    std::mt19937 g(99);
    std::uniform_real_distribution<float> ud(-100.0f, 100.0f);
    for (int i = 0; i < 32; ++i) {
        const Limits3::point_t t = {ud(g), ud(g), ud(g)};
        const auto r = view->query_1nn(t);
        REQUIRE(r.has_value());
        CHECK(r->dist_sq == doctest::Approx(brute_dist2(src, t)).epsilon(1e-5));
    }
}

}  // namespace

TEST_CASE("build_into: preallocated storage matches brute force (aabb)") {
    std::mt19937 g(1234);
    check_into<Cfg>(make_points(512, g));
}

TEST_CASE("build_into: preallocated storage matches brute force (no aabb)") {
    std::mt19937 g(5678);
    constexpr kd3::cfg_t NoAabb{.leaf_size = 8, .has_aabb = false};
    check_into<NoAabb>(make_points(257, g));
}
