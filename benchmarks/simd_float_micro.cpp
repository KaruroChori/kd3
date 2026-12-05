// Scalar-vs-SIMD query micro-benchmark for the hand-written query kernels
// (include/kd3/query.avx.hpp on x86, include/kd3/query.neon.hpp on AArch64).
#include <kd3/kd3.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

constexpr std::size_t bench_vector_width =
#if defined(KD3_BENCH_VW)
    KD3_BENCH_VW;
#else
    0;
#endif

using Limits3 = kd3::limits<float, 3>;
using Pt = Limits3::point_t;

static const char* isa_label() {
    constexpr std::size_t native = kd3::simd_native_width();
    if constexpr (native == 16) return bench_vector_width == 8 ? "avx512/vw8" : "avx512";
    else if constexpr (native == 8) return "avx2";
    else if constexpr (native == 4) return "neon";
    else return "scalar";
}

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

template <class F>
static double timeit(int reps, F&& f) {
    f();
    const double t0 = now_ms();
    for (int r = 0; r < reps; ++r) f();
    const double t1 = now_ms();
    return (t1 - t0) / reps;
}

static void emit(const std::string& machine, int leaf, bool aabb, const char* op, int k,
                 double ts, double td, std::size_t bad) {
    std::printf("%s,%s,%d,%d,%s,%d,%.3f,%.3f,%.3f,%zu\n", machine.c_str(), isa_label(), leaf,
                aabb ? 1 : 0, op, k, ts, td, td > 0 ? ts / td : 0.0, bad);
}

template <int Leaf, bool Aabb>
static void run_config(const std::string& machine, const std::vector<Limits3::FatPoint>& base,
                       const std::vector<Pt>& qs, int reps) {
    constexpr kd3::cfg_t C{.leaf_size = Leaf, .has_aabb = Aabb, .vector_width = bench_vector_width};
    using Tree = kd3::KdTree<Limits3, C>;
    using Scal = kd3::KdTreeView<Limits3, C>;
    using Simd = kd3::KdTreeViewSIMD<Limits3, C>;

    auto pts = base;
    auto built = Tree::build(pts);
    if (!built) { std::printf("# leaf=%d build failed\n", Leaf); return; }
    Scal sv = built->view_scalar();
    Simd dv = built->view_simd();

    volatile float sink = 0.0f;

    {
        std::size_t bad = 0;
        for (auto& q : qs) {
            auto a = sv.query_1nn_inline(q);
            auto b = dv.query_1nn_inline(q);
            if (a.has_value() != b.has_value()) { ++bad; continue; }
            if (a && a->payload_id != b->payload_id &&
                std::fabs(a->dist_sq - b->dist_sq) > 1e-4f * std::max(1.0f, std::fabs(a->dist_sq)))
                ++bad;
        }
        double ts = timeit(reps, [&] { for (auto& q : qs) { auto r = sv.query_1nn_inline(q); if (r) sink += r->dist_sq; } });
        double td = timeit(reps, [&] { for (auto& q : qs) { auto r = dv.query_1nn_inline(q); if (r) sink += r->dist_sq; } });
        emit(machine, Leaf, Aabb, "1nn", 1, ts, td, bad);
    }

    {
        std::size_t bad = 0;
        for (auto& q : qs) {
            auto a = sv.query_distance2_inline(q);
            auto b = dv.query_distance2_inline(q);
            if (a.has_value() != b.has_value()) { ++bad; continue; }
            if (a && std::fabs(*a - *b) > 1e-4f * std::max(1.0f, std::fabs(*a))) ++bad;
        }
        double ts = timeit(reps, [&] { for (auto& q : qs) { auto r = sv.query_distance2_inline(q); if (r) sink += *r; } });
        double td = timeit(reps, [&] { for (auto& q : qs) { auto r = dv.query_distance2_inline(q); if (r) sink += *r; } });
        emit(machine, Leaf, Aabb, "distance2", 1, ts, td, bad);
    }

    for (int k : {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32}) {
        std::vector<typename Scal::KnnResult> bs(k), bd(k);
        std::size_t bad = 0;
        for (auto& q : qs) {
            auto a = sv.query_knn_inline(q, bs);
            auto b = dv.query_knn_inline(q, bd);
            if (a->size() != b->size()) { ++bad; continue; }
            for (std::size_t j = 0; j < a->size(); ++j)
                if (std::fabs((*a)[j].dist_sq - (*b)[j].dist_sq) >
                    1e-4f * std::max(1.0f, std::fabs((*a)[j].dist_sq)))
                    ++bad;
        }
        double ts = timeit(reps, [&] { for (auto& q : qs) { auto r = sv.query_knn_inline(q, bs); if (r && !r->empty()) sink += r->front().dist_sq; } });
        double td = timeit(reps, [&] { for (auto& q : qs) { auto r = dv.query_knn_inline(q, bd); if (r && !r->empty()) sink += r->front().dist_sq; } });
        emit(machine, Leaf, Aabb, "knn", k, ts, td, bad);
    }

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
        double ts = timeit(reps, [&] { for (std::size_t r = 0; r < qs.size(); ++r) { auto h = sv.query_ray_inline(ro[r], rd[r], 1e15f, radius); if (h) sink += h->t; } });
        double td = timeit(reps, [&] { for (std::size_t r = 0; r < qs.size(); ++r) { auto h = dv.query_ray_inline(ro[r], rd[r], 1e15f, radius); if (h) sink += h->t; } });
        emit(machine, Leaf, Aabb, radius == 0.0f ? "ray0" : "ray5", 1, ts, td, bad);
    }
    (void)sink;
}

int main(int argc, char** argv) {
    const std::string machine = argc > 1 ? argv[1] : "local";

    std::mt19937 g(123);
    std::uniform_real_distribution<float> u(-1000.0f, 1000.0f);

    const std::size_t n = 200000;
    std::vector<Limits3::FatPoint> base(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) base[i].coords[d] = u(g);
        base[i].payload_id = static_cast<std::uint32_t>(i);
    }
    const std::size_t nq = 8000;
    std::vector<Pt> qs(nq);
    for (auto& q : qs)
        for (int d = 0; d < 3; ++d) q[d] = u(g);

    std::printf("machine,isa,leaf,aabb,op,k,scalar_ms,simd_ms,speedup,bad\n");
    const int reps = 5;
    run_config<8, false>(machine, base, qs, reps);
    run_config<8, true>(machine, base, qs, reps);
    run_config<32, false>(machine, base, qs, reps);
    run_config<32, true>(machine, base, qs, reps);
    run_config<64, true>(machine, base, qs, reps);
    run_config<128, false>(machine, base, qs, reps);
    run_config<128, true>(machine, base, qs, reps);
    run_config<256, true>(machine, base, qs, reps);
    return 0;
}
