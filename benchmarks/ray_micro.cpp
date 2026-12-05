//Scalar vs SIMD quick round of validation for speed.
#include <kd3/kd3.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using L = kd3::limits<float, 3>;
using Pt = L::point_t;

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

template <class F>
static double time_once(F&& f) {
    const double t0 = now_ms();
    f();
    return now_ms() - t0;
}

template <class A, class B>
static std::pair<double, double> time_pair(int reps, A&& a, B&& b) {
    a();
    b();
    double best_a = 1e100, best_b = 1e100;
    for (int r = 0; r < reps; ++r) {
        if (r & 1) {
            best_b = std::min(best_b, time_once(b));
            best_a = std::min(best_a, time_once(a));
        } else {
            best_a = std::min(best_a, time_once(a));
            best_b = std::min(best_b, time_once(b));
        }
    }
    return {best_a, best_b};
}

template <int Leaf, bool Aabb>
static void run(const std::string& machine, const std::vector<Pt>& coords,
                const std::vector<Pt>& qs, int reps) {
    constexpr kd3::cfg_t C{.leaf_size = Leaf, .has_aabb = Aabb};
    using Tree = kd3::KdTree<L, C>;
    using Scal = kd3::KdTreeView<L, C>;
    using Simd = kd3::KdTreeViewSIMD<L, C>;

    std::vector<typename Tree::FatPoint> fp(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        fp[i] = {coords[i], static_cast<std::uint32_t>(i)};
    auto built = Tree::build(fp);
    if (!built) { std::printf("# build failed\n"); return; }
    Scal sv = built->view_scalar();
    Simd dv = built->view_simd();
    volatile float sink = 0.0f;

    std::mt19937 rg(7);
    std::uniform_real_distribution<float> u(-1000.0f, 1000.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<Pt> ro(qs.size()), rd(qs.size());
    for (std::size_t r = 0; r < qs.size(); ++r) {
        for (int d = 0; d < 3; ++d) ro[r][d] = u(rg);
        float l = 0.0f;
        for (int d = 0; d < 3; ++d) { rd[r][d] = nd(rg); l += rd[r][d] * rd[r][d]; }
        l = std::sqrt(l);
        for (int d = 0; d < 3; ++d) rd[r][d] /= l;
    }

    for (float radius : {0.0f, 5.0f}) {
        std::size_t bad = 0;
        for (std::size_t r = 0; r < qs.size(); ++r) {
            auto a = sv.query_ray_inline(ro[r], rd[r], 1e15f, radius);
            auto b = dv.query_ray_inline(ro[r], rd[r], 1e15f, radius);
            if (a.has_value() != b.has_value()) { ++bad; continue; }
            if (a && std::fabs(a->t - b->t) > 1e-3f * std::max(1.0f, std::fabs(a->t))) ++bad;
        }
        auto [ts, td] = time_pair(reps,
            [&] { for (std::size_t r = 0; r < qs.size(); ++r) { auto h = sv.query_ray_inline(ro[r], rd[r], 1e15f, radius); if (h) sink += h->t; } },
            [&] { for (std::size_t r = 0; r < qs.size(); ++r) { auto h = dv.query_ray_inline(ro[r], rd[r], 1e15f, radius); if (h) sink += h->t; } });
        std::printf("%s,%s,%d,%d,%s,%.3f,%.3f,%.3f,%zu\n", machine.c_str(),
                    Aabb ? "aabb" : "plain", Leaf, radius == 0.0f ? 0 : 1,
                    radius == 0.0f ? "ray0" : "ray5", ts, td, ts / td, bad);
    }
    (void)sink;
}

int main(int argc, char** argv) {
    const std::string machine = argc > 1 ? argv[1] : "local";
    std::mt19937 g(123);
    std::uniform_real_distribution<float> u(-1000.0f, 1000.0f);
    const std::size_t n = 200000, nq = 8000;
    std::vector<Pt> c(n), q(nq);
    for (auto& p : c) for (int d = 0; d < 3; ++d) p[d] = u(g);
    for (auto& p : q) for (int d = 0; d < 3; ++d) p[d] = u(g);

    std::printf("machine,layout,leaf,radius,op,scalar_ms,simd_ms,speedup,bad\n");
    const int reps = 5;
    run<8, false>(machine, c, q, reps);
    run<32, false>(machine, c, q, reps);
    run<64, false>(machine, c, q, reps);
    run<128, false>(machine, c, q, reps);
    run<32, true>(machine, c, q, reps);
    run<64, true>(machine, c, q, reps);
    run<128, true>(machine, c, q, reps);
    return 0;
}
