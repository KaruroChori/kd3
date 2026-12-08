/// @file range_micro.cpp
/// @brief Apples-to-apples microbenchmark for box vs sphere range queries.
///
/// For every query the box half-side and the sphere radius are calibrated
/// independently so that BOTH return the same number of points K. The
/// `sphere_box_if` baseline uses the exact same sphere region (AABB traversal +
/// distance predicate), so it returns exactly the same point set as the
/// dedicated `query_sphere`.
///
/// Comparisons:
///   box            vs sphere            : same result cardinality K, different shape.
///   sphere         vs sphere_box_if     : identical region and identical result set;
///                                         isolates the dedicated geometry/leaf path
///                                         from a generic predicate over the AABB.
///
/// Writes a CSV, a human-readable table on stdout, and a Plotly HTML report.
///
/// Usage: xmake run range-micro [machine-name]

#include <kd3/kd3.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <limits>
#include <string>
#include <vector>

namespace {

using clock_t_ = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846;

static volatile std::uint64_t g_sink = 0;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(clock_t_::now().time_since_epoch()).count();
}

template <std::size_t D>
using Point = typename kd3::limits<float, D>::point_t;

template <std::size_t D>
using scalar_arr = std::array<float, D>;

template <std::size_t D>
struct Query {
    Point<D> bmin, bmax;   // cube containing exactly K points
    Point<D> amin, amax;   // sphere AABB (baseline traversal box)
    Point<D> center;
    float radius;
    float radius_sq;
};

struct Row {
    std::string machine;
    int dim;
    bool aabb;
    int leaf;
    std::size_t k;
    std::size_t queries;
    double box_ms;
    double sphere_ms;
    double boxif_ms;
    double knn_ms;
    std::size_t matches;
    std::size_t bad;
};

template <std::size_t D>
std::vector<Point<D>> make_points(std::mt19937& g, std::size_t n) {
    std::uniform_real_distribution<float> u(-1000.0f, 1000.0f);
    std::vector<Point<D>> p(n);
    for (auto& x : p)
        for (std::size_t d = 0; d < D; ++d) x[d] = u(g);
    return p;
}

/// Calibrate one box and one sphere per center so both hold exactly K points.
/// The sphere count is measured with the same radius_sq the query will use; the
/// box rank is then set to that measured count, so tiny rounding differences do
/// not desynchronise the two result cardinalities.
template <std::size_t D>
std::vector<Query<D>> make_queries(const std::vector<Point<D>>& coords,
                                   const std::vector<Point<D>>& centers, std::size_t K) {
    std::vector<Query<D>> out;
    out.reserve(centers.size());
    std::vector<float> l2(coords.size());
    std::vector<float> linf(coords.size());
    std::vector<float> tmp(coords.size());

    // Strictly between the K-th and (K+1)-th order statistic: no point sits
    // exactly on the threshold, so float rounding cannot change the count.
    auto kth_and_next = [&](const std::vector<float>& src) {
        std::copy(src.begin(), src.end(), tmp.begin());
        std::nth_element(tmp.begin(), tmp.begin() + K, tmp.end());
        const float hi = tmp[K];
        const float lo = *std::max_element(tmp.begin(), tmp.begin() + K);
        return std::pair<float, float>{lo, hi};
    };

    for (std::size_t qi = 0; qi < centers.size(); ++qi) {
        const auto& c = centers[qi];
        for (std::size_t i = 0; i < coords.size(); ++i) {
            float s = 0.0f;
            float m = 0.0f;
            for (std::size_t d = 0; d < D; ++d) {
                const float diff = coords[i][d] - c[d];
                s += diff * diff;
                m = std::max(m, std::fabs(diff));
            }
            l2[i] = s;
            linf[i] = m;
        }

        // Sphere: midpoint of the squared thresholds, kept strictly between
        // the two ranks in the same float arithmetic the query uses.
        auto [l2_lo, l2_hi] = kth_and_next(l2);
        float radius_sq = static_cast<float>(0.5 * (static_cast<double>(l2_lo) + l2_hi));
        float radius = std::sqrt(radius_sq);
        auto sphere_count = [&](float r) {
            const float r2 = r * r;
            std::size_t n = 0;
            for (float v : l2)
                if (v <= r2) ++n;
            return n;
        };
        std::size_t ns = sphere_count(radius);
        for (int t = 0; t < 64 && ns != K; ++t) {
            radius = std::nextafter(radius, ns > K ? -std::numeric_limits<float>::infinity()
                                                   : std::numeric_limits<float>::infinity());
            ns = sphere_count(radius);
        }
        radius_sq = radius * radius;

        // Box: midpoint of the two Linf ranks, then verify with the actual
        // outward-rounded bounds used by the query.
        auto [li_lo, li_hi] = kth_and_next(linf);
        float half = static_cast<float>(0.5 * (static_cast<double>(li_lo) + li_hi));
        scalar_arr<D> lo{}, hi{};
        auto box_count = [&](float h) {
            for (std::size_t d = 0; d < D; ++d) {
                lo[d] = std::nextafter(c[d] - h, -std::numeric_limits<float>::infinity());
                hi[d] = std::nextafter(c[d] + h, std::numeric_limits<float>::infinity());
            }
            std::size_t n = 0;
            for (std::size_t i = 0; i < coords.size(); ++i) {
                bool in = true;
                for (std::size_t d = 0; d < D; ++d)
                    in = in & (coords[i][d] >= lo[d]) & (coords[i][d] <= hi[d]);
                if (in) ++n;
            }
            return n;
        };
        std::size_t nb = box_count(half);
        for (int t = 0; t < 64 && nb != K; ++t) {
            half = std::nextafter(half, nb > K ? -std::numeric_limits<float>::infinity()
                                               : std::numeric_limits<float>::infinity());
            nb = box_count(half);
        }

        // If a tie forces the cube to a nearby count instead of exactly K,
        // move the sphere to the cube's achievable count so the pair stays
        // matched. If even that is impossible, skip this query rather than
        // compare unequal cardinalities.
        ns = sphere_count(radius);
        for (int t = 0; t < 128 && ns != nb; ++t) {
            radius = std::nextafter(radius, ns > nb ? -std::numeric_limits<float>::infinity()
                                                    : std::numeric_limits<float>::infinity());
            ns = sphere_count(radius);
        }
        if (ns != nb) continue;
        radius_sq = radius * radius;

        Query<D> q;
        q.center = c;
        q.radius = radius;
        q.radius_sq = radius_sq;
        for (std::size_t d = 0; d < D; ++d) {
            q.bmin[d] = lo[d];
            q.bmax[d] = hi[d];
            q.amin[d] = c[d] - radius;
            q.amax[d] = c[d] + radius;
            for (int e = 0; e < 4; ++e) {
                q.amin[d] = std::nextafter(q.amin[d], -std::numeric_limits<float>::infinity());
                q.amax[d] = std::nextafter(q.amax[d], std::numeric_limits<float>::infinity());
            }
        }
        out.push_back(q);
    }
    return out;
}

template <class F>
static double time_batch(int reps, F&& f) {
    double best = 1e100;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_ms();
        f();
        best = std::min(best, now_ms() - t0);
    }
    return best;
}

template <std::size_t D, int Leaf, bool Aabb>
Row run_config(const std::string& machine, const std::vector<Point<D>>& coords,
               const std::vector<Query<D>>& qs, std::size_t K, int reps) {
    constexpr kd3::cfg_t Cfg{.leaf_size = static_cast<std::size_t>(Leaf), .has_aabb = Aabb};
    using Limits = kd3::limits<float, D>;
    using Tree = kd3::KdTree<Limits, Cfg>;

    std::vector<typename Tree::FatPoint> fp(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i)
        fp[i] = {coords[i], static_cast<std::uint32_t>(i)};

    auto built = Tree::build(fp);
    if (!built) {
        std::printf("# build failed\n");
        return {};
    }
    auto view = built->view();

    auto sphere_pred = [](const Query<D>& q, std::uint32_t, const Point<D>& p) {
        float s = 0.0f;
        for (std::size_t d = 0; d < D; ++d) {
            const float diff = p[d] - q.center[d];
            s += diff * diff;
        }
        return s <= q.radius_sq;
    };

    // Validation: box and sphere must both return K per query; sphere and the
    // AABB+predicate baseline must return the same set.
    std::size_t bad = 0;
    std::size_t bad_box = 0, bad_set = 0;
    for (const auto& q : qs) {
        std::size_t nb = 0, ns = 0, nf = 0;
        std::uint64_t cb = 0, cs = 0, cf = 0;
        auto rb = view.query_box_visit(q.bmin, q.bmax,
            [&](std::uint32_t id, const Point<D>&) { ++nb; cb += id + 1u; return true; });
        auto rs = view.query_sphere_visit(q.center, q.radius,
            [&](std::uint32_t id, const Point<D>&) { ++ns; cs += id + 1u; return true; });
        auto rf = view.query_box_visit_if(q.amin, q.amax,
            [&](std::uint32_t id, const Point<D>&) { ++nf; cf += id + 1u; return true; },
            [&](std::uint32_t id, const Point<D>& p) { return sphere_pred(q, id, p); });
        if (!rb || !rs || !rf) { ++bad; continue; }
        if (nb != ns) { ++bad; ++bad_box; }
        if (ns != nf || cs != cf) { ++bad; ++bad_set; }
    }
    if (bad_box || bad_set)
        std::fprintf(stderr, "dim=%zu leaf=%d aabb=%d K=%zu bad_box=%zu bad_set=%zu matches=%zu\n",
                     D, Leaf, int(Aabb), K, bad_box, bad_set);

    std::size_t matches = 0;
    const double box_ms = time_batch(reps, [&] {
        std::size_t n = 0;
        for (const auto& q : qs) {
            auto r = view.query_box_visit(q.bmin, q.bmax,
                [&](std::uint32_t, const Point<D>&) { ++n; return true; });
            if (!r) ++bad;
        }
        matches = n;
        g_sink += n;
    });
    const double sphere_ms = time_batch(reps, [&] {
        std::size_t n = 0;
        for (const auto& q : qs) {
            auto r = view.query_sphere_visit(q.center, q.radius,
                [&](std::uint32_t, const Point<D>&) { ++n; return true; });
            if (!r) ++bad;
        }
        matches = n;
        g_sink += n;
    });
    const double boxif_ms = time_batch(reps, [&] {
        std::size_t n = 0;
        for (const auto& q : qs) {
            auto r = view.query_box_visit_if(q.amin, q.amax,
                [&](std::uint32_t, const Point<D>&) { ++n; return true; },
                [&](std::uint32_t id, const Point<D>& p) { return sphere_pred(q, id, p); });
            if (!r) ++bad;
        }
        matches = n;
        g_sink += n;
    });

    std::vector<typename Tree::KnnResult> knn_buf(K);
    const double knn_ms = time_batch(reps, [&] {
        std::size_t n = 0;
        for (const auto& q : qs) {
            auto r = view.query_knn_inline(q.center, knn_buf);
            if (r) n += r->size(); else ++bad;
        }
        g_sink += n;
    });

    return Row{machine, static_cast<int>(D), Aabb, Leaf, K, qs.size(),
               box_ms, sphere_ms, boxif_ms, knn_ms, matches, bad};
}

template <std::size_t D, int Leaf>
void run_leaf(const std::string& machine, const std::vector<Point<D>>& coords,
              const std::vector<Query<D>>& qs, std::size_t K, int reps,
              std::vector<Row>& rows) {
    rows.push_back(run_config<D, Leaf, true>(machine, coords, qs, K, reps));
    rows.push_back(run_config<D, Leaf, false>(machine, coords, qs, K, reps));
}

template <std::size_t D>
void run_dim(const std::string& machine, std::size_t n, std::size_t nq, int reps,
             std::vector<Row>& rows) {
    std::mt19937 g(1234 + static_cast<unsigned>(D));
    auto coords = make_points<D>(g, n);
    auto centers = make_points<D>(g, nq);

    for (std::size_t K : {std::size_t{1}, std::size_t{4}, std::size_t{16},
                              std::size_t{64}, std::size_t{512}, std::size_t{4096}}) {
        auto qs = make_queries<D>(coords, centers, K);
        run_leaf<D, 8>(machine, coords, qs, K, reps, rows);
        run_leaf<D, 32>(machine, coords, qs, K, reps, rows);
        run_leaf<D, 64>(machine, coords, qs, K, reps, rows);
        run_leaf<D, 128>(machine, coords, qs, K, reps, rows);
    }
}

std::string json_num(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

void write_html(const std::string& path, const std::vector<Row>& rows) {
    std::ofstream html(path, std::ios::trunc);
    if (!html) return;

    html << "<!doctype html><html><head><meta charset='utf-8'>"
         << "<title>kd3 range query microbenchmark</title>"
         << "<style>body{font-family:system-ui,sans-serif;margin:2rem;max-width:1200px}"
            "table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:4px 8px;font-size:13px}"
            "th{background:#f3f3f3}td.num{text-align:right;font-variant-numeric:tabular-nums}"
            ".chart{width:100%;height:460px;margin:18px 0}</style>"
         << "<script src='https://cdn.plot.ly/plotly-2.32.0.min.js'></script></head><body>"
         << "<h1>kd3 range query microbenchmark</h1>"
         << "<p>Box and sphere are calibrated to the same result cardinality K per query. "
            "The <code>sphere_box_if</code> baseline returns exactly the same set as "
            "<code>sphere</code>.</p>";

    int chart_id = 0;
    for (int dim : {3, 5}) {
        for (int aabb = 1; aabb >= 0; --aabb) {
            std::vector<const Row*> group;
            for (const auto& r : rows)
                if (r.dim == dim && static_cast<int>(r.aabb) == aabb) group.push_back(&r);
            if (group.empty()) continue;

            std::string x = "[";
            for (std::size_t i = 0; i < group.size(); ++i) {
                if (i) x += ",";
                x += "'K=" + std::to_string(group[i]->k) + " leaf=" +
                     std::to_string(group[i]->leaf) + "'";
            }
            x += "]";

            auto trace = [&](const char* name, auto get) {
                std::string s = "{name:'";
                s += name;
                s += "',type:'bar',x:" + x + ",y:[";
                for (std::size_t i = 0; i < group.size(); ++i) {
                    if (i) s += ",";
                    s += json_num(get(*group[i]));
                }
                s += "]}";
                return s;
            };
            const std::string abs_id = "abs_" + std::to_string(chart_id);
            const std::string rel_id = "rel_" + std::to_string(chart_id);
            const std::string knn_id = "knn_" + std::to_string(chart_id);
            ++chart_id;
            const std::string title =
                std::to_string(dim) + "D " + (aabb ? "aabb" : "plain");

            html << "<h2>" << title << "</h2><div id='" << abs_id << "' class='chart'></div>"
                 << "<div id='" << rel_id << "' class='chart'></div>"
                 << "<div id='" << knn_id << "' class='chart'></div><script>"
                 << "Plotly.newPlot('" << abs_id << "',["
                 << trace("box (same K)", [](const Row& r) { return r.box_ms; }) << ","
                 << trace("sphere", [](const Row& r) { return r.sphere_ms; }) << ","
                 << trace("sphere_box_if", [](const Row& r) { return r.boxif_ms; })
                 << "],{barmode:'group',title:'" << title << ": absolute time (ms)',"
                 << "yaxis:{title:'ms'}});"
                 << "Plotly.newPlot('" << rel_id << "',["
                 << trace("box / sphere (same K)", [](const Row& r) { return r.box_ms / r.sphere_ms; }) << ","
                 << trace("sphere_box_if / sphere", [](const Row& r) { return r.boxif_ms / r.sphere_ms; })
                 << "],{barmode:'group',title:'" << title << ": time relative to sphere (higher = slower)',"
                 << "yaxis:{title:'x'}});"
                 << "Plotly.newPlot('" << knn_id << "',["
                 << trace("kNN (same K)", [](const Row& r) { return r.knn_ms; }) << ","
                 << trace("sphere", [](const Row& r) { return r.sphere_ms; }) << ","
                 << trace("box (same K)", [](const Row& r) { return r.box_ms; }) << ","
                 << trace("sphere_box_if", [](const Row& r) { return r.boxif_ms; })
                 << "],{barmode:'group',title:'" << title << ": kNN vs range (ms)',"
                 << "yaxis:{title:'ms',type:'log'}});"
                 << "</script>";
        }
    }

    html << "<h2>Raw rows</h2><table><tr><th>dim</th><th>aabb</th><th>leaf</th><th>K</th>"
            "<th>nq</th><th>box ms</th><th>sphere ms</th><th>sphere_box_if ms</th><th>kNN ms</th>"
            "<th>box/sphere</th><th>sphere_box_if/sphere</th><th>kNN/sphere</th><th>matches</th><th>bad</th></tr>";
    for (const auto& r : rows) {
        html << "<tr><td>" << r.dim << "</td><td>" << (r.aabb ? "aabb" : "plain")
             << "</td><td>" << r.leaf << "</td><td>" << r.k
             << "</td><td class='num'>" << r.queries
             << "</td><td class='num'>" << json_num(r.box_ms)
             << "</td><td class='num'>" << json_num(r.sphere_ms)
             << "</td><td class='num'>" << json_num(r.boxif_ms)
             << "</td><td class='num'>" << json_num(r.knn_ms)
             << "</td><td class='num'>" << json_num(r.box_ms / r.sphere_ms)
             << "</td><td class='num'>" << json_num(r.boxif_ms / r.sphere_ms)
             << "</td><td class='num'>" << json_num(r.knn_ms / r.sphere_ms)
             << "</td><td class='num'>" << r.matches
             << "</td><td class='num'>" << r.bad << "</td></tr>";
    }
    html << "</table></body></html>";
}

void print_table(const std::vector<Row>& rows) {
    std::printf("dim aabb  K     leaf   nq  box_ms  sphere_ms  if_ms  knn_ms  box/sph  if/sph  knn/sph  bad\n");
    std::printf("--- ----- ----- ----- ----  -------  ---------  -----  ------  -------  ------  -------  ---\n");
    for (const auto& r : rows) {
        std::printf("%3d %-5s %5zu %5d %4zu  %7.4f  %9.4f  %5.4f  %6.4f  %7.2f  %6.2f  %7.2f  %3zu\n",
                    r.dim, r.aabb ? "aabb" : "plain", r.k, r.leaf, r.queries, r.box_ms,
                    r.sphere_ms, r.boxif_ms, r.knn_ms, r.box_ms / r.sphere_ms,
                    r.boxif_ms / r.sphere_ms, r.knn_ms / r.sphere_ms, r.bad);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string machine = argc > 1 ? argv[1] : "local";
    const std::size_t n = 65536;
    const std::size_t nq = 256;
    const int reps = 3;

    std::vector<Row> rows;
    run_dim<3>(machine, n, nq, reps, rows);
    run_dim<5>(machine, n, nq, reps, rows);

    print_table(rows);
    write_html("range_micro_report.html", rows);
    std::printf("\nHTML report: range_micro_report.html\n");
    return 0;
}
