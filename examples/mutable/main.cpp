#include "mut.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <utility>
#include <vector>

using Limits = kd3::limits<float, 3>;
constexpr kd3::cfg_t Cfg{.leaf_size = 16, .has_aabb = true};
constexpr kd3::mut::mcfg_t MCfg{0.05f, 0.05f, 128};
using Mut = kd3::mut::MutableKdTreeView<Limits, Cfg, MCfg>;

using Pt = Limits::point_t;
using Knn = Limits::KnnResult;
using Fat = Limits::FatPoint;

int main() {
    constexpr std::size_t N = 4096;      // points workspace
    constexpr std::size_t IDS = 1u << 16;  // id space
    constexpr std::size_t K = 16;

    std::vector<Fat> points(N);
    std::vector<uint64_t> dead(IDS / 64);
    std::vector<float> vals(Mut::vals_for(N));
    std::vector<uint64_t> dims(Mut::dims_for(N));
    std::vector<Mut::LeafBucket> buckets(Mut::buckets_for(N));
    std::vector<Mut::NodeBox> boxes(Mut::boxes_for(N));
    std::vector<float> delta_vals(Mut::vals_for(N));
    std::vector<uint64_t> delta_dims(Mut::dims_for(N));
    std::vector<Mut::LeafBucket> delta_buckets(Mut::buckets_for(N));
    std::vector<Mut::NodeBox> delta_boxes(Mut::boxes_for(N));
    std::vector<Knn> scratch(2 * K);

    auto built = Mut::create(Mut::Storage{points, dead, vals, dims, buckets, boxes, scratch,
                                          delta_vals, delta_dims, delta_buckets, delta_boxes});
    if (!built) { std::printf("create failed\n"); return 1; }
    Mut& tree = *built;

    // The compaction policy is runtime-configurable.
    const auto policy = tree.policy();
    tree.set_policy(policy);

    std::mt19937 g(1234);
    std::uniform_real_distribution<float> pos(-1.f, 1.f);
    auto rnd_point = [&] { Pt p; for (auto& x : p) x = pos(g); return p; };

    std::vector<Pt> ref;         // indexed by stable id
    std::vector<char> ref_alive; // indexed by stable id

    auto ref_knn = [&](const Pt& t, std::size_t k,
                       std::vector<std::pair<float, uint32_t>>& out) {
        out.clear();
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (!ref_alive[i]) continue;
            float d = 0.f;
            for (std::size_t c = 0; c < Limits::D; ++c) { const float df = t[c] - ref[i][c]; d += df * df; }
            out.push_back({d, static_cast<uint32_t>(i)});
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        if (out.size() > k) out.resize(k);
    };

    std::size_t inserts = 0, erases = 0, queries = 0, mismatches = 0, failures = 0;
    std::vector<std::pair<float, uint32_t>> expected;
    std::vector<Knn> res(K);

    for (int step = 0; step < 30000; ++step) {
        const int op = static_cast<int>(g() % 100);
        if (op < 55) {
            const Pt p = rnd_point();
            auto id = tree.insert(p);
            if (id) {
                ref.push_back(p);      // id == ref.size() - 1 (contiguous, monotonic)
                ref_alive.push_back(1);
                ++inserts;
            } else {
                ++failures;
            }
        } else if (op < 75) {
            if (!ref.empty()) {
                const std::size_t id = g() % ref.size();
                if (ref_alive[id] && tree.erase(static_cast<uint32_t>(id))) {
                    ref_alive[id] = 0;
                    ++erases;
                }
            }
        } else {
            const Pt t = rnd_point();
            const std::size_t k = 1 + g() % K;
            auto r = tree.query_knn(t, std::span<Knn>(res.data(), k));
            if (!r) continue;
            ++queries;
            ref_knn(t, k, expected);
            if (r->size() != expected.size()) {
                ++mismatches;
            } else {
                for (std::size_t i = 0; i < r->size(); ++i) {
                    if (std::fabs((*r)[i].dist_sq - expected[i].first) > 1e-4f ||
                        (*r)[i].payload_id != expected[i].second) {
                        ++mismatches;
                        break;
                    }
                }
            }
        }
    }

    std::printf("inserts=%zu erases=%zu queries=%zu compactions=%zu delta_builds=%zu live=%zu failures=%zu mismatches=%zu\n",
                inserts, erases, queries, tree.compactions(), tree.delta_builds(), tree.size(),
                failures, mismatches);

    const Pt t = rnd_point();
    auto r = tree.query_knn(t, std::span<Knn>(res.data(), 5),
                            std::span<Knn>(scratch.data(), scratch.size()));
    if (r) {
        std::printf("sample k=5:");
        for (const auto& x : *r) std::printf(" (%u, %.5f)", x.payload_id, x.dist_sq);
        std::printf("\n");
    }

    auto one = tree.query_1nn(t, std::span<Knn>(scratch.data(), scratch.size()));
    if (one) std::printf("sample 1nn: (%u, %.5f)\n", one->payload_id, one->dist_sq);

    return mismatches == 0 ? 0 : 2;
}
