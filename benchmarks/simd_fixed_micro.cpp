// Fixed-point (integer key) scalar-vs-SIMD micro-benchmark.
#include <kd3/kd3.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

constexpr std::size_t bench_vector_width =
#if defined(KD3_BENCH_VW)
    KD3_BENCH_VW;
#else
    0;
#endif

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
    return (now_ms() - t0) / reps;
}

static void emit(const std::string& machine, int key_bits, int dist_bits, int leaf, int aabb,
                 const char* op, int k, double ts, double td, std::size_t bad) {
    std::printf("%s,%s,%d,%d,%d,%d,%s,%d,%.3f,%.3f,%.3f,%zu\n", machine.c_str(), isa_label(),
                key_bits, dist_bits, leaf, aabb, op, k, ts, td, td > 0 ? ts / td : 0.0, bad);
}

template <class Limits, int Leaf, bool Aabb>
static void run(const std::string& machine, const std::vector<typename Limits::point_t>& coords,
                const std::vector<typename Limits::point_t>& qs, int reps) {
    using Tree = kd3::KdTree<Limits, {.leaf_size = Leaf, .has_aabb = Aabb, .vector_width = bench_vector_width}>;
    using Scal = kd3::KdTreeView<Limits, {.leaf_size = Leaf, .has_aabb = Aabb, .vector_width = bench_vector_width}>;
    using Simd = kd3::KdTreeViewSIMD<Limits, {.leaf_size = Leaf, .has_aabb = Aabb, .vector_width = bench_vector_width}>;
    using Knn = typename Limits::KnnResult;
    using Dist = typename Limits::distance_t;

    constexpr int key_bits = static_cast<int>(sizeof(typename Limits::scalar_t) * 8);
    constexpr int dist_bits = static_cast<int>(sizeof(Dist) * 8);

    std::vector<typename Tree::FatPoint> fp(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        fp[i] = {coords[i], static_cast<std::uint32_t>(i)};
    auto built = Tree::build(fp);
    if (!built) { std::printf("# build failed\n"); return; }
    Scal sv = built->view_scalar();
    Simd dv = built->view_simd();
    volatile long long sink = 0;

    std::size_t bad = 0;
    for (auto& q : qs) {
        auto a = sv.query_1nn_inline(q);
        auto b = dv.query_1nn_inline(q);
        if (a.has_value() != b.has_value() || (a && a->dist_sq != b->dist_sq)) ++bad;
    }
    double ts = timeit(reps, [&] { for (auto& q : qs) { auto r = sv.query_1nn_inline(q); if (r) sink += (long long)r->dist_sq; } });
    double td = timeit(reps, [&] { for (auto& q : qs) { auto r = dv.query_1nn_inline(q); if (r) sink += (long long)r->dist_sq; } });
    emit(machine, key_bits, dist_bits, Leaf, Aabb, "1nn", 1, ts, td, bad);

    bad = 0;
    for (auto& q : qs) {
        auto a = sv.query_distance2_inline(q);
        auto b = dv.query_distance2_inline(q);
        if (a.has_value() != b.has_value() || (a && *a != *b)) ++bad;
    }
    ts = timeit(reps, [&] { for (auto& q : qs) { auto r = sv.query_distance2_inline(q); if (r) sink += (long long)*r; } });
    td = timeit(reps, [&] { for (auto& q : qs) { auto r = dv.query_distance2_inline(q); if (r) sink += (long long)*r; } });
    emit(machine, key_bits, dist_bits, Leaf, Aabb, "distance2", 1, ts, td, bad);

    for (int k : {1, 4, 8, 16}) {
        std::vector<Knn> bs(k), bd(k);
        bad = 0;
        for (auto& q : qs) {
            auto a = sv.query_knn_inline(q, bs);
            auto b = dv.query_knn_inline(q, bd);
            if (a->size() != b->size()) { ++bad; continue; }
            for (std::size_t j = 0; j < a->size(); ++j)
                if ((*a)[j].dist_sq != (*b)[j].dist_sq) ++bad;
        }
        ts = timeit(reps, [&] { for (auto& q : qs) { auto r = sv.query_knn_inline(q, bs); if (r && !r->empty()) sink += (long long)r->front().dist_sq; } });
        td = timeit(reps, [&] { for (auto& q : qs) { auto r = dv.query_knn_inline(q, bd); if (r && !r->empty()) sink += (long long)r->front().dist_sq; } });
        emit(machine, key_bits, dist_bits, Leaf, Aabb, "knn", k, ts, td, bad);
    }
    (void)sink;
}

int main(int argc, char** argv) {
    const std::string machine = argc > 1 ? argv[1] : "local";
    std::mt19937 g(123);
    std::uniform_int_distribution<int> di(-1200, 1200);
    const std::size_t n = 200000, nq = 8000;

    std::printf("machine,isa,key_bits,dist_bits,leaf,aabb,op,k,scalar_ms,simd_ms,speedup,bad\n");

    {
        using L = kd3::limits<std::int16_t, 3, std::int64_t, std::uint32_t>;
        std::vector<L::point_t> c(n), q(nq);
        for (auto& p : c) for (auto& x : p) x = static_cast<std::int16_t>(di(g));
        for (auto& p : q) for (auto& x : p) x = static_cast<std::int16_t>(di(g));
        run<L, 32, true>(machine, c, q, 5);
    }
    {
        using L = kd3::limits<std::int8_t, 3, std::int32_t, std::uint32_t>;
        std::uniform_int_distribution<int> d8(-120, 120);
        std::vector<L::point_t> c(n), q(nq);
        for (auto& p : c) for (auto& x : p) x = static_cast<std::int8_t>(d8(g));
        for (auto& p : q) for (auto& x : p) x = static_cast<std::int8_t>(d8(g));
        run<L, 32, true>(machine, c, q, 5);
        run<L, 64, true>(machine, c, q, 5);
        run<L, 128, true>(machine, c, q, 5);
    }
    return 0;
}
