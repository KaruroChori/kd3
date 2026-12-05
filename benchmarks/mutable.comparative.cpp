/// Mutable kd3 vs nanoflann benchmark.
///
/// Build:
///   xmake f --with_mutable_bench=y --native=y
///   xmake build benchmarks.mutable
///
/// Run:
///   OMP_NUM_THREADS=1 xmake run benchmarks.mutable

#include "mut.hpp"
#include <nanoflann.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <utility>
#include <vector>

using Limits = kd3::limits<float, 3>;
constexpr kd3::cfg_t Cfg{.leaf_size = 16, .has_aabb = true};
#ifndef KD3_MUT_FRACTION
#define KD3_MUT_FRACTION 0.05f
#endif
constexpr kd3::mut::mcfg_t MCfg{KD3_MUT_FRACTION, KD3_MUT_FRACTION};
using Mut = kd3::mut::MutableKdTreeView<Limits, Cfg, MCfg>;
using Pt = Limits::point_t;
using Knn = Limits::KnnResult;
using Fat = Limits::FatPoint;

constexpr std::size_t N0 = 50'000;
constexpr std::size_t CAP = 70'000;
constexpr std::size_t IDS = 1u << 18;
constexpr std::size_t K = 10;
constexpr std::size_t ROUNDS = 5;
constexpr std::size_t UPDATES_PER_ROUND = 2'000;
constexpr std::size_t QUERIES_PER_ROUND = 10'000;
constexpr std::size_t VALIDATE_PER_ROUND = 20;

struct Cloud {
    const std::vector<Pt>& pts;
    std::size_t count = 0;

    std::size_t kdtree_get_point_count() const { return count; }
    float kdtree_get_pt(std::size_t idx, std::size_t dim) const { return pts[idx][dim]; }
    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static std::vector<std::pair<float, uint32_t>> brute(
    const std::vector<Pt>& points, const std::vector<uint8_t>& alive, std::size_t count,
    const Pt& q, std::size_t k) {
    std::vector<std::pair<float, uint32_t>> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (!alive[i]) continue;
        float d = 0.0f;
        for (std::size_t c = 0; c < Limits::D; ++c) {
            const float df = q[c] - points[i][c];
            d += df * df;
        }
        out.push_back({d, static_cast<uint32_t>(i)});
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });
    if (out.size() > k) out.resize(k);
    return out;
}

static bool same_results(const std::vector<std::pair<float, uint32_t>>& a,
                         const std::vector<std::pair<float, uint32_t>>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i].first - b[i].first) > 1e-4f) return false;
        if (a[i].second != b[i].second) return false;
    }
    return true;
}

int main() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> pos(-1.0f, 1.0f);
    auto random_point = [&] {
        Pt p;
        for (auto& x : p) x = pos(rng);
        return p;
    };

    std::vector<Pt> all_points(IDS);
    std::vector<uint8_t> alive(IDS, 0);
    std::vector<uint32_t> live_ids;
    live_ids.reserve(IDS);

    for (std::size_t i = 0; i < N0; ++i) {
        all_points[i] = random_point();
        alive[i] = 1;
        live_ids.push_back(static_cast<uint32_t>(i));
    }
    std::size_t next_id = N0;

    std::vector<Fat> points(CAP);
    std::vector<uint64_t> dead((IDS + 63) / 64, 0);
    std::vector<float> vals(Mut::vals_for(CAP));
    std::vector<uint64_t> dims(Mut::dims_for(CAP));
    std::vector<Mut::LeafBucket> buckets(Mut::buckets_for(CAP));
    std::vector<Mut::NodeBox> boxes(Mut::boxes_for(CAP));
    std::vector<float> delta_vals(Mut::vals_for(CAP));
    std::vector<uint64_t> delta_dims(Mut::dims_for(CAP));
    std::vector<Mut::LeafBucket> delta_buckets(Mut::buckets_for(CAP));
    std::vector<Mut::NodeBox> delta_boxes(Mut::boxes_for(CAP));
    std::vector<Knn> scratch(2 * K);

    auto t0 = std::chrono::steady_clock::now();
    auto built = Mut::create_bulk(
        Mut::Storage{points, dead, vals, dims, buckets, boxes, scratch,
                     delta_vals, delta_dims, delta_buckets, delta_boxes},
        std::span<const Pt>(all_points.data(), N0), MCfg);
    const double kd3_build_ms = ms_since(t0);
    if (!built) {
        std::printf("kd3-mut bulk create failed\n");
        return 1;
    }
    Mut& tree = *built;
    const std::size_t kd3_insert_failures = 0;
    const std::size_t kd3_build_compactions = tree.compactions();

    Cloud cloud{all_points};
    cloud.count = N0;
    using Distance = nanoflann::L2_Simple_Adaptor<float, Cloud>;
    nanoflann::KDTreeSingleIndexIncrementalAdaptor<Distance, Cloud, 3> nf(3, cloud);

    t0 = std::chrono::steady_clock::now();
    nf.addPoints(0, static_cast<uint32_t>(N0 - 1));
    const double nf_build_ms = ms_since(t0);

    using Forest = nanoflann::KDTreeSingleIndexDynamicAdaptor<Distance, Cloud, 3>;
    nanoflann::KDTreeSingleIndexAdaptorParams forest_params(16);
    t0 = std::chrono::steady_clock::now();
    Forest forest(3, cloud, forest_params, static_cast<std::size_t>(IDS));
    const double nf_forest_build_ms = ms_since(t0);

    double kd3_update_ms = 0.0;
    double nf_update_ms = 0.0;
    double nf_forest_update_ms = 0.0;
    double kd3_query_ms = 0.0;
    double nf_query_ms = 0.0;
    double nf_forest_query_ms = 0.0;
    double kd3_compact_ms = 0.0;
    double kd3_compact_query_ms = 0.0;
    std::size_t mismatches = 0;
    std::size_t kd3_update_failures = 0;
    std::size_t nf_query_failures = 0;
    std::size_t nf_forest_query_failures = 0;
    std::size_t total_updates = 0;
    std::size_t total_queries = 0;
    std::size_t compactions = 0;

    std::vector<Knn> out(K);
    std::vector<uint32_t> nf_idx(K);
    std::vector<float> nf_dist(K);
    std::vector<uint32_t> nf_forest_idx(K);
    std::vector<float> nf_forest_dist(K);

    for (std::size_t round = 0; round < ROUNDS; ++round) {
        struct Op {
            bool insert;
            uint32_t id;
        };
        std::vector<Op> ops;
        ops.reserve(UPDATES_PER_ROUND);

        for (std::size_t u = 0; u < UPDATES_PER_ROUND; ++u) {
            bool do_insert = (rng() % 2) == 0 || live_ids.empty();
            if (do_insert && next_id < IDS) {
                const uint32_t id = static_cast<uint32_t>(next_id++);
                all_points[id] = random_point();
                alive[id] = 1;
                live_ids.push_back(id);
                ops.push_back({true, id});
            } else {
                if (live_ids.empty()) continue;
                const std::size_t idx = rng() % live_ids.size();
                const uint32_t id = live_ids[idx];
                live_ids[idx] = live_ids.back();
                live_ids.pop_back();
                alive[id] = 0;
                ops.push_back({false, id});
            }
        }
        total_updates += ops.size();
        cloud.count = next_id;

        t0 = std::chrono::steady_clock::now();
        for (const auto& op : ops) {
            if (op.insert) {
                auto id = tree.insert(all_points[op.id]);
                if (!id || *id != op.id) ++kd3_update_failures;
            } else if (!tree.erase(op.id)) {
                ++kd3_update_failures;
            }
        }
        kd3_update_ms += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        for (const auto& op : ops) {
            if (op.insert) {
                nf.addPoint(op.id);
            } else {
                nf.removePoint(op.id);
            }
        }
        nf_update_ms += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        for (const auto& op : ops) {
            if (op.insert) {
                forest.addPoints(op.id, op.id);
            } else {
                forest.removePoint(op.id);
            }
        }
        nf_forest_update_ms += ms_since(t0);

        std::vector<Pt> queries(QUERIES_PER_ROUND);
        for (auto& q : queries) q = random_point();

        t0 = std::chrono::steady_clock::now();
        for (const auto& q : queries) {
            auto r = tree.query_knn(q, std::span<Knn>(out.data(), K));
            if (!r) ++kd3_update_failures;
        }
        kd3_query_ms += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        for (const auto& q : queries) {
            const auto n = nf.knnSearch(q.data(), K, nf_idx.data(), nf_dist.data());
            if (n == 0) ++nf_query_failures;
        }
        nf_query_ms += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        for (const auto& q : queries) {
            nanoflann::KNNResultSet<float, uint32_t> rs(K);
            rs.init(nf_forest_idx.data(), nf_forest_dist.data());
            if (!forest.findNeighbors(rs, q.data())) ++nf_forest_query_failures;
        }
        nf_forest_query_ms += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        if (auto c = tree.compact(); !c) ++kd3_update_failures;
        kd3_compact_ms += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        for (const auto& q : queries) {
            auto r = tree.query_knn(q, std::span<Knn>(out.data(), K));
            if (!r) ++kd3_update_failures;
        }
        kd3_compact_query_ms += ms_since(t0);

        total_queries += queries.size();
        compactions = tree.compactions();

        for (std::size_t v = 0; v < VALIDATE_PER_ROUND; ++v) {
            const Pt& q = queries[v];
            const auto expected = brute(all_points, alive, next_id, q, K);

            std::vector<std::pair<float, uint32_t>> kd3_results;
            const auto kd3 = tree.query_knn(q, std::span<Knn>(out.data(), K));
            if (!kd3) {
                ++mismatches;
            } else {
                kd3_results.reserve(kd3->size());
                for (const auto& r : *kd3) kd3_results.push_back({r.dist_sq, r.payload_id});
                if (!same_results(kd3_results, expected)) ++mismatches;
            }

            const auto n = nf.knnSearch(q.data(), K, nf_idx.data(), nf_dist.data());
            std::vector<std::pair<float, uint32_t>> nf_results;
            nf_results.reserve(n);
            for (std::size_t i = 0; i < n; ++i) nf_results.push_back({nf_dist[i], nf_idx[i]});
            std::sort(nf_results.begin(), nf_results.end());
            if (!same_results(nf_results, expected)) ++mismatches;

            nanoflann::KNNResultSet<float, uint32_t> forest_rs(K);
            forest_rs.init(nf_forest_idx.data(), nf_forest_dist.data());
            forest.findNeighbors(forest_rs, q.data());
            const auto nf_forest_n = forest_rs.size();
            std::vector<std::pair<float, uint32_t>> nf_forest_results;
            nf_forest_results.reserve(nf_forest_n);
            for (std::size_t i = 0; i < nf_forest_n; ++i)
                nf_forest_results.push_back({nf_forest_dist[i], nf_forest_idx[i]});
            std::sort(nf_forest_results.begin(), nf_forest_results.end());
            if (!same_results(nf_forest_results, expected)) ++mismatches;
        }
    }

    const double kd3_qps = total_queries / (kd3_query_ms / 1000.0);
    const double nf_qps = total_queries / (nf_query_ms / 1000.0);
    const double nf_forest_qps = total_queries / (nf_forest_query_ms / 1000.0);
    const double kd3_compact_qps = total_queries / (kd3_compact_query_ms / 1000.0);
    const double kd3_update_total_ms = kd3_update_ms + kd3_compact_ms;
    const char* threads = std::getenv("OMP_NUM_THREADS");

#if defined(KD3_SIMD_QUERY_AVAILABLE)
    constexpr const char* simd = "available";
#else
    constexpr const char* simd = "unavailable";
#endif

    std::printf("config: leaf_size=%zu aabb=%s simd=%s omp_threads=%s\n", Cfg.leaf_size,
                Cfg.has_aabb ? "true" : "false", simd, threads ? threads : "auto");
    std::printf("workload: N0=%zu CAP=%zu updates=%zu queries=%zu k=%zu rounds=%zu\n", N0, CAP,
                total_updates, total_queries, K, ROUNDS);
    std::printf("kd3-mut mutable: build=%.2f ms (%zu compactions), updates=%.2f ms, queries=%.2f ms, %.0f qps, final_live=%zu, compactions=%zu, delta_builds=%zu\n",
                kd3_build_ms, kd3_build_compactions, kd3_update_ms, kd3_query_ms, kd3_qps, tree.size(),
                compactions, tree.delta_builds());
    std::printf("kd3-mut compacted queries: compact=%.2f ms, queries=%.2f ms, %.0f qps\n",
                kd3_compact_ms, kd3_compact_query_ms, kd3_compact_qps);
    std::printf("nanoflann incremental: build=%.2f ms, updates=%.2f ms, queries=%.2f ms, %.0f qps\n",
                nf_build_ms, nf_update_ms, nf_query_ms, nf_qps);
    std::printf("nanoflann forest: build=%.2f ms, updates=%.2f ms, queries=%.2f ms, %.0f qps\n",
                nf_forest_build_ms, nf_forest_update_ms, nf_forest_query_ms, nf_forest_qps);
    std::printf("kd3 update total (updates+compaction)=%.2f ms\n", kd3_update_total_ms);
    std::printf("query ratio kd3-mut/incremental=%.2fx  compacted/incremental=%.2fx\n",
                kd3_qps / nf_qps, kd3_compact_qps / nf_qps);
    std::printf("query ratio kd3-mut/forest=%.2fx  compacted/forest=%.2fx\n",
                kd3_qps / nf_forest_qps, kd3_compact_qps / nf_forest_qps);
    std::printf("update ratio kd3/incremental=%.2fx  kd3/forest=%.2fx\n",
                kd3_update_total_ms / nf_update_ms, kd3_update_total_ms / nf_forest_update_ms);
    std::printf("failures: kd3_build=%zu kd3_update=%zu nf_query=%zu nf_forest_query=%zu mismatches=%zu\n",
                kd3_insert_failures, kd3_update_failures, nf_query_failures, nf_forest_query_failures,
                mismatches);

    return mismatches == 0 ? 0 : 2;
}
