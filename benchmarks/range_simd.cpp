/// @file range_avx.cpp
/// @brief Scalar vs SIMD (AVX2/AVX-512 or NEON) range leaf-scan microbenchmark.
///
/// The same calibrated boxes and spheres are queried through the scalar
/// `KdTreeView` and `KdTreeViewSIMD`. Traversal is shared in spirit; this
/// isolates the bulk leaf prefilter. Results are checked for identical counts
/// and id checksums, so a speedup is never a different-result artefact.
///
/// Output is CSV: dim,layout,leaf,K,box_scalar_us,box_simd_us,box_speedup,
/// sphere_scalar_us,sphere_simd_us,sphere_speedup,bad
///
/// Usage: xmake run range-simd-micro

#ifndef KD3_USE_SIMD_QUERY
#define KD3_USE_SIMD_QUERY
#endif
#include <kd3/kd3.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

static double now_us() {
    return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count();
}

template <class F>
static double best_us(int reps, F&& f) {
    double best = 1e100;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_us();
        f();
        best = std::min(best, now_us() - t0);
    }
    return best;
}

template <std::size_t D>
using Pt = typename kd3::limits<float, D>::point_t;

template <std::size_t D>
struct Query {
    Pt<D> bmin, bmax;
    Pt<D> center;
    float radius;
};

template <std::size_t D>
std::vector<Query<D>> calibrate(const std::vector<Pt<D>>& coords,
                                const std::vector<Pt<D>>& centers, std::size_t K) {
    std::vector<Query<D>> out(centers.size());
    std::vector<float> l2(coords.size()), linf(coords.size()), tmp(coords.size());

    for (std::size_t qi = 0; qi < centers.size(); ++qi) {
        const auto& c = centers[qi];
        for (std::size_t i = 0; i < coords.size(); ++i) {
            float s = 0.0f, m = 0.0f;
            for (std::size_t d = 0; d < D; ++d) {
                const float diff = coords[i][d] - c[d];
                s += diff * diff;
                m = std::max(m, std::fabs(diff));
            }
            l2[i] = s;
            linf[i] = m;
        }
        std::copy(l2.begin(), l2.end(), tmp.begin());
        std::nth_element(tmp.begin(), tmp.begin() + K, tmp.end());
        const float r_hi = tmp[K];
        const float r_lo = *std::max_element(tmp.begin(), tmp.begin() + K);
        const float radius = std::nextafter(
            std::sqrt(0.5 * (static_cast<double>(r_lo) + r_hi)),
            std::numeric_limits<float>::infinity());

        std::copy(linf.begin(), linf.end(), tmp.begin());
        std::nth_element(tmp.begin(), tmp.begin() + K, tmp.end());
        const float l_hi = tmp[K];
        const float l_lo = *std::max_element(tmp.begin(), tmp.begin() + K);
        const float half = static_cast<float>(0.5 * (static_cast<double>(l_lo) + l_hi));

        Query<D>& q = out[qi];
        q.center = c;
        q.radius = radius;
        for (std::size_t d = 0; d < D; ++d) {
            q.bmin[d] = c[d] - half;
            q.bmax[d] = c[d] + half;
        }
    }
    return out;
}

template <std::size_t D, std::size_t Leaf, bool Aabb>
void run_config(const char* dim_label, const std::vector<Pt<D>>& coords,
                const std::vector<Query<D>>& qs, std::size_t K, int reps) {
    constexpr kd3::cfg_t Cfg{.leaf_size = Leaf, .has_aabb = Aabb};
    using Limits = kd3::limits<float, D>;
    using Tree = kd3::KdTree<Limits, Cfg>;

    std::vector<typename Tree::FatPoint> fp(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        fp[i] = {coords[i], static_cast<std::uint32_t>(i)};

    auto built = Tree::build(fp);
    if (!built) {
        std::printf("#%s,%s,%zu,%zu,build_failed\n", dim_label, Aabb ? "aabb" : "plain", Leaf, K);
        return;
    }
    auto scalar = built->view_scalar();
    auto avx = built->view_simd();

    volatile std::uint64_t sink = 0;
    std::size_t bad = 0;

    auto run_box = [&](const auto& view, std::size_t& count, std::uint64_t& checksum) {
        return best_us(reps, [&] {
            std::size_t n = 0;
            std::uint64_t h = 0;
            for (const auto& q : qs) {
                auto r = view.query_box_visit(q.bmin, q.bmax,
                    [&](std::uint32_t id, const Pt<D>&) { ++n; h += id + 1u; return true; });
                if (!r) ++bad;
            }
            count = n;
            checksum = h;
            sink += n;
        });
    };
    auto run_sphere = [&](const auto& view, std::size_t& count, std::uint64_t& checksum) {
        return best_us(reps, [&] {
            std::size_t n = 0;
            std::uint64_t h = 0;
            for (const auto& q : qs) {
                auto r = view.query_sphere_visit(q.center, q.radius,
                    [&](std::uint32_t id, const Pt<D>&) { ++n; h += id + 1u; return true; });
                if (!r) ++bad;
            }
            count = n;
            checksum = h;
            sink += n;
        });
    };

    std::size_t bcs = 0, bca = 0, scs = 0, sca = 0;
    std::uint64_t bhs = 0, bha = 0, shs = 0, sha = 0;
    const double box_s = run_box(scalar, bcs, bhs);
    const double box_a = run_box(avx, bca, bha);
    const double sph_s = run_sphere(scalar, scs, shs);
    const double sph_a = run_sphere(avx, sca, sha);

    if (bcs != bca || bhs != bha) ++bad;
    if (scs != sca || shs != sha) ++bad;

    const double nq = static_cast<double>(qs.size());
    std::printf("%s,%s,%zu,%zu,%.4f,%.4f,%.3f,%.4f,%.4f,%.3f,%zu\n",
                dim_label, Aabb ? "aabb" : "plain", Leaf, K,
                box_s / nq, box_a / nq, box_s / box_a,
                sph_s / nq, sph_a / nq, sph_s / sph_a, bad);
    (void)sink;
}

template <std::size_t D>
void run_dim(const char* dim_label, std::size_t n, std::size_t nq, int reps) {
    std::mt19937 g(1234 + static_cast<unsigned>(D));
    std::uniform_real_distribution<float> u(-1000.0f, 1000.0f);
    std::vector<Pt<D>> coords(n), centers(nq);
    for (auto& p : coords) for (auto& x : p) x = u(g);
    for (auto& p : centers) for (auto& x : p) x = u(g);

    for (std::size_t K : {std::size_t{16}, std::size_t{64}, std::size_t{512},
                          std::size_t{4096}}) {
        auto qs = calibrate<D>(coords, centers, K);
        run_config<D, 8, true>(dim_label, coords, qs, K, reps);
        run_config<D, 32, true>(dim_label, coords, qs, K, reps);
        run_config<D, 64, true>(dim_label, coords, qs, K, reps);
        run_config<D, 128, true>(dim_label, coords, qs, K, reps);
        run_config<D, 8, false>(dim_label, coords, qs, K, reps);
        run_config<D, 32, false>(dim_label, coords, qs, K, reps);
        run_config<D, 64, false>(dim_label, coords, qs, K, reps);
        run_config<D, 128, false>(dim_label, coords, qs, K, reps);
    }
}

}  // namespace

int main() {
    std::printf("dim,layout,leaf,K,box_scalar_us,box_simd_us,box_speedup,"
                "sphere_scalar_us,sphere_simd_us,sphere_speedup,bad\n");
    run_dim<3>("3D", 65536, 256, 3);
    run_dim<5>("5D", 65536, 256, 3);
    return 0;
}
