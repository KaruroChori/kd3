// Headless leaf-size characterization across scene *distributions* for kd3,
// because a uniform volume and a dense surface pick opposite leaf sizes and the
// synthetic volume-only benchmark does not represent the raytrace demo. Emits
// CSV: scene,n_prims,leaf,query,scalar_ms,simd_ms,speedup
//
#include <kd3/kd3.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using Limits3 = kd3::limits<float, 3>;
using Pt = Limits3::point_t;
using Fat = Limits3::FatPoint;

struct Vec3 {
    float x, y, z;
    Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(Vec3 o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    float dot(Vec3 o) const { return x * o.x + y * o.y + z * o.z; }
    float length() const { return std::sqrt(dot(*this)); }
    Vec3 normalize() const { float l = length(); return l > 0 ? (*this * (1.0f / l)) : Vec3{0, 0, 0}; }
    Vec3 cross(Vec3 o) const { return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x}; }
};
static float sdf_box(Vec3 p, Vec3 b) {
    Vec3 d{std::abs(p.x) - b.x, std::abs(p.y) - b.y, std::abs(p.z) - b.z};
    return std::sqrt(std::fmax(d.x, 0.f) * std::fmax(d.x, 0.f) + std::fmax(d.y, 0.f) * std::fmax(d.y, 0.f) +
                     std::fmax(d.z, 0.f) * std::fmax(d.z, 0.f)) + std::fmin(std::fmax(d.x, std::fmax(d.y, d.z)), 0.f);
}
static float sdf_twisted_box(Vec3 p) {
    float k = 2.0f, c = std::cos(k * p.y), s = std::sin(k * p.y);
    return sdf_box({c * p.x - s * p.z, p.y, s * p.x + c * p.z}, {0.8f, 1.2f, 0.8f});
}

struct Scene { std::vector<Pt> pts; std::vector<Pt> ro, rd, tgt; };

static void make_rays(std::mt19937& g, std::size_t nrays, std::size_t ntg, Scene& s) {
    std::uniform_real_distribution<float> u(-2.0f, 2.0f), a(0.f, 6.2831853f);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (std::size_t i = 0; i < nrays; ++i) {
        float ang = a(g);
        Vec3 ro{std::sin(ang) * 3.5f, 2.0f, std::cos(ang) * 3.5f};
        Vec3 ww = (Vec3{0, 0, 0} - ro).normalize();
        Vec3 uu = Vec3{0, 1, 0}.cross(ww).normalize();
        Vec3 vv = ww.cross(uu);
        Vec3 rd = (uu * u(g) + vv * u(g) + ww).normalize();
        s.ro.push_back({ro.x, ro.y, ro.z});
        s.rd.push_back({rd.x, rd.y, rd.z});
    }
    for (std::size_t i = 0; i < ntg; ++i) s.tgt.push_back({u(g), u(g), u(g)});
}

static Scene make_surface(float step, std::size_t nrays, std::size_t ntg) {
    Scene s;
    for (float x = -2.0f; x <= 2.0f; x += step)
        for (float y = -2.0f; y <= 2.0f; y += step)
            for (float z = -2.0f; z <= 2.0f; z += step)
                if (std::abs(sdf_twisted_box({x, y, z})) < step * 0.8f) s.pts.push_back({x, y, z});
    std::mt19937 g(7);
    make_rays(g, nrays, ntg, s);
    return s;
}

static Scene make_volume(std::size_t n, std::size_t nrays, std::size_t ntg) {
    Scene s;
    std::mt19937 g(7);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    for (std::size_t i = 0; i < n; ++i) s.pts.push_back({u(g), u(g), u(g)});
    make_rays(g, nrays, ntg, s);
    return s;
}

static double now_ms() {
    using c = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(c::now().time_since_epoch()).count();
}
template <class F>
static double timeit(int reps, F&& f) {
    f();
    double t0 = now_ms();
    for (int r = 0; r < reps; ++r) f();
    return (now_ms() - t0) / reps;
}

template <kd3::cfg_t Cfg>
static void run(const std::string& name, const Scene& s, int reps, float radius) {
    using Tree = kd3::KdTree<Limits3, Cfg>;
    using Scal = kd3::KdTreeView<Limits3, Cfg>;
    using Simd = kd3::KdTreeViewSIMD<Limits3, Cfg>;

    std::vector<Fat> fp(s.pts.size());
    for (std::size_t i = 0; i < s.pts.size(); ++i) fp[i] = {s.pts[i], (uint32_t)i};
    auto built = Tree::build(fp);
    if (!built) { std::printf("# build failed %s\n", name.c_str()); return; }
    Scal sv = built->view_scalar();
    Simd dv = built->view_simd();
    volatile float sink = 0.f;

    double ts = timeit(reps, [&] { for (std::size_t i = 0; i < s.ro.size(); ++i) { auto h = sv.query_ray_inline(s.ro[i], s.rd[i], 1000.0f, radius); if (h) sink += h->t; } });
    double td = timeit(reps, [&] { for (std::size_t i = 0; i < s.ro.size(); ++i) { auto h = dv.query_ray_inline(s.ro[i], s.rd[i], 1000.0f, radius); if (h) sink += h->t; } });
    std::printf("%s,%zu,%zu,ray,%.3f,%.3f,%.3f\n", name.c_str(), s.pts.size(), (std::size_t)Cfg.leaf_size, ts, td, td > 0 ? ts / td : 0.0);

    ts = timeit(reps, [&] { for (std::size_t i = 0; i < s.tgt.size(); ++i) { auto h = sv.query_1nn_inline(s.tgt[i]); if (h) sink += h->dist_sq; } });
    td = timeit(reps, [&] { for (std::size_t i = 0; i < s.tgt.size(); ++i) { auto h = dv.query_1nn_inline(s.tgt[i]); if (h) sink += h->dist_sq; } });
    std::printf("%s,%zu,%zu,1nn,%.3f,%.3f,%.3f\n", name.c_str(), s.pts.size(), (std::size_t)Cfg.leaf_size, ts, td, td > 0 ? ts / td : 0.0);
    (void)sink;
}

int main() {
    const std::size_t nrays = 100000, ntg = 100000;
    const int reps = 3;
    const float radius = 0.01f;
    std::printf("scene,n_prims,leaf,query,scalar_ms,simd_ms,speedup\n");

    Scene surface = make_surface(0.01f, nrays, ntg);
    Scene volume = make_volume(surface.pts.size(), nrays, ntg);

    for (auto name : {"surface", "volume"}) {
        const Scene& sc = (std::string(name) == "surface") ? surface : volume;
        run<kd3::cfg_t{.leaf_size = 1, .has_aabb = true}>(name, sc, reps, radius);
        run<kd3::cfg_t{.leaf_size = 4, .has_aabb = true}>(name, sc, reps, radius);
        run<kd3::cfg_t{.leaf_size = 16, .has_aabb = true}>(name, sc, reps, radius);
        run<kd3::cfg_t{.leaf_size = 32, .has_aabb = true}>(name, sc, reps, radius);
        run<kd3::cfg_t{.leaf_size = 64, .has_aabb = true}>(name, sc, reps, radius);
        run<kd3::cfg_t{.leaf_size = 128, .has_aabb = true}>(name, sc, reps, radius);
        run<kd3::cfg_t{.leaf_size = 256, .has_aabb = true}>(name, sc, reps, radius);
    }
    return 0;
}
