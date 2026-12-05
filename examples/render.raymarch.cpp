/// @author karurochari
/// @brief A very condensed demo to show how this kd-tree can be used for rendering via raymarching.
/// @version 0.1
/// @date 2026-05-07
/// 
/// @copyright Copyright (c) 2026

// Suggestion for the user, cap OMP_NUM_THREADS below the logical core count.
// Else the render/upload threads will be starved.

#include <raylib.h>
#include <rlgl.h>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <chrono>
#include <omp.h>
#include <string>

#include <kd3/kd3.hpp>
#include <kd3/glsl.hpp>
#ifndef KD3_DEMO_LEAF
#define KD3_DEMO_LEAF 32
#endif
using TreeType = kd3::KdTree<kd3::limits<float>,{.leaf_size=KD3_DEMO_LEAF, .has_aabb=true}>;
using ViewType = TreeType::view_t;

// ---------------------------------------------------------
// Core Math & Geometry
// ---------------------------------------------------------
struct Vec3 {
    float x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vec3 operator*(float s) const { return {x*s, y*s, z*s}; }
    Vec3 operator/(float s) const { return {x/s, y/s, z/s}; }
    float dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    float length() const { return std::sqrt(dot(*this)); }
    Vec3 normalize() const { float l = length(); return l > 0.0f ? (*this * (1.0f / l)) : Vec3{0,0,0}; }
    Vec3 cross(const Vec3& o) const { return {y*o.z - z*o.y, z*o.x - x*o.z, x*o.y - y*o.x}; }

    operator TreeType::point_t(){return {x,y,z};}
};

struct AABB {
    Vec3 min{1e9f, 1e9f, 1e9f};
    Vec3 max{-1e9f, -1e9f, -1e9f};
    void grow(const Vec3& p) {
        min = {std::fmin(min.x, p.x), std::fmin(min.y, p.y), std::fmin(min.z, p.z)};
        max = {std::fmax(max.x, p.x), std::fmax(max.y, p.y), std::fmax(max.z, p.z)};
    }
    float dist_sq(const Vec3& p) const {
        float dx = (p.x < min.x) ? (min.x - p.x) : ((p.x > max.x) ? (p.x - max.x) : 0.0f);
        float dy = (p.y < min.y) ? (min.y - p.y) : ((p.y > max.y) ? (p.y - max.y) : 0.0f);
        float dz = (p.z < min.z) ? (min.z - p.z) : ((p.z > max.z) ? (p.z - max.z) : 0.0f);
        return dx*dx + dy*dy + dz*dz;
    }
};

struct Surfel { Vec3 position; Vec3 normal; float radius; };

// ---------------------------------------------------------
// Twisted Box SDF. It breaks field conditions, but baking it into a kd-tree restores its exactness.
// ---------------------------------------------------------
float sdf_box(Vec3 p, Vec3 b) {
    Vec3 d = {std::abs(p.x) - b.x, std::abs(p.y) - b.y, std::abs(p.z) - b.z};
    return std::sqrt(std::fmax(d.x, 0.f)*std::fmax(d.x, 0.f) + std::fmax(d.y, 0.f)*std::fmax(d.y, 0.f) + std::fmax(d.z, 0.f)*std::fmax(d.z, 0.f)) + std::fmin(std::fmax(d.x, std::fmax(d.y, d.z)), 0.f);
}
float sdf_twisted_box(Vec3 p) {
    float k = 2.0f; 
    float c = std::cos(k * p.y), s = std::sin(k * p.y);
    return sdf_box({c * p.x - s * p.z, p.y, s * p.x + c * p.z}, {0.8f, 1.2f, 0.8f});
}
Vec3 sdf_gradient(Vec3 p) {
    float e = 0.005f;
    return Vec3{sdf_twisted_box({p.x+e, p.y, p.z}) - sdf_twisted_box({p.x-e, p.y, p.z}),
                sdf_twisted_box({p.x, p.y+e, p.z}) - sdf_twisted_box({p.x, p.y-e, p.z}),
                sdf_twisted_box({p.x, p.y, p.z+e}) - sdf_twisted_box({p.x, p.y, p.z-e})}.normalize();
}

// ---------------------------------------------------------
// GPU Data Layout
// ---------------------------------------------------------
struct alignas(16) GpuSurfel {
    float pos[3]; float radius;
    float norm[3]; float pad1;
};

struct QueryResult { float dist; Vec3 normal; };

QueryResult evaluate_surfel(const Vec3& p, float dist_to_point_sq, int idx, const std::vector<Surfel>& surfels) {
    if (idx == -1) return {1000.0f, {0,1,0}};
    float exact_dist = std::sqrt(dist_to_point_sq) - (surfels[idx].radius * 0.65f);
    return { exact_dist, surfels[idx].normal };
}


// ---------------------------------------------------------
// Application
// ---------------------------------------------------------
int main() {
    const int W = 640, H = 480;
    InitWindow(W, H, "kd3 demo renderer");
    SetTargetFPS(0); // VSYNC off to benchmark "raw" render time

    std::cout << "Sampling SDF Surface...\n";
    std::vector<Surfel> master_points;
    AABB root_aabb; // Track global limits

    const float step = 0.01f;
    for(float x = -2.0f; x <= 2.0f; x += step) {
        for(float y = -2.0f; y <= 2.0f; y += step) {
            for(float z = -2.0f; z <= 2.0f; z += step) {
                if (std::abs(sdf_twisted_box({x,y,z})) < step * 0.8f) {
                    master_points.push_back({{x,y,z}, sdf_gradient({x,y,z}), step * 1.5f});
                    root_aabb.grow({x, y, z});
                }
            }
        }
    }
    std::cout << "Points generated: " << master_points.size() << "\n\n";

    // 1. Prepare points for kd3
    std::vector<TreeType::FatPoint> build_points(master_points.size());
    for (size_t i = 0; i < master_points.size(); ++i) {
        build_points[i].coords[0] = master_points[i].position.x;
        build_points[i].coords[1] = master_points[i].position.y;
        build_points[i].coords[2] = master_points[i].position.z;
        build_points[i].payload_id = static_cast<decltype(build_points[i].payload_id)>(i);
    }

    // 2. Build KdTree natively utilizing LEAF_SIZE = 8 for 1:1 GLSL SSBO matching
    auto t1 = std::chrono::steady_clock::now();
    auto tree_expected = TreeType::build(build_points);
    if (!tree_expected) {
        std::cerr << "Failed to build tree! Empty input?\n";
        return 1;
    }
    TreeType kdtree = std::move(tree_expected.value());
    auto t2 = std::chrono::steady_clock::now();
    std::cout << "KdTree Built in: " 
              << std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count() 
              << " ms\n\n";

    // Obtain Trivially-Copyable View
    ViewType view(kdtree.view());  // TEMP: SIMD view

    // Generate GPU GLSL Code matching our C++ template exactly
    constexpr kd3::GlslConfig glsl_cfg {
        .binding_vals = 1,
        .binding_dims = 2,
        .binding_bks = 3,
        .binding_boxes = 4,
        .max_stack_depth = 128
    };

    std::string glsl_kd3 = kd3::generate_glsl<kd3::limits<float>, TreeType::cfg, glsl_cfg>();

    const std::string gpu_shader_code = std::string{} + R"(
#version 430 core
#extension GL_ARB_gpu_shader_int64 : require

out vec4 finalColor;

uniform vec3 ro;
uniform vec3 uu;
uniform vec3 vv;
uniform vec3 ww;
uniform float W;
uniform float H;

// Added for the Root BBox optimization
uniform vec3 root_bmin;
uniform vec3 root_bmax;

// --- Structs & Buffers ---
struct Surfel {
    vec3 pos; float radius;
    vec3 norm; float pad;
};

layout(std430, binding = 0) readonly buffer SurfelBuffer { Surfel surfels[]; };

)" + glsl_kd3 + R"(

// --- Raymarching ---
struct QueryResult { float dist; vec3 normal; };

float dist_sq_aabb(vec3 p, vec3 bmin, vec3 bmax) {
    float dx = max(0.0, max(bmin.x - p.x, p.x - bmax.x));
    float dy = max(0.0, max(bmin.y - p.y, p.y - bmax.y));
    float dz = max(0.0, max(bmin.z - p.z, p.z - bmax.z));
    return dx*dx + dy*dy + dz*dz;
}

QueryResult query(vec3 p) {
    // HUGE OPTIMIZATION: Check global bbox to step past empty space!
    float root_dist = dist_sq_aabb(p, root_bmin, root_bmax);
    if (root_dist > 0.001) return QueryResult(sqrt(root_dist), vec3(0,1,0));

    Kd3KnnResult knn;
    if (kd3_query_1nn(p, knn)) {
        float exact_dist = sqrt(knn.dist_sq) - (surfels[knn.payload_id].radius * 0.65);
        return QueryResult(exact_dist, surfels[knn.payload_id].norm);
    }
    return QueryResult(1000.0, vec3(0,1,0));
}

void main() {
    float u = (2.0 * gl_FragCoord.x - W) / H;
    float v = (2.0 * gl_FragCoord.y - H) / H;
    vec3 rd = normalize(uu * u + vv * v + ww);

    float t = 0.0;
    bool hit = false;
    vec3 n = vec3(0.0);
    vec3 p;

    for (int i = 0; i < 64; ++i) {
        p = ro + rd * t;
        QueryResult res = query(p);

        if (res.dist < 0.005) { hit = true; n = res.normal; break; }
        if (t > 8.0) break;
        t += res.dist;
    }

    if (hit) {
        float diff = max(0.1, dot(n, normalize(vec3(0.5, 1.0, -0.5))));
        vec3 c = vec3(0.3, 0.8, 0.4); // Greenish tree theme
        finalColor = vec4(c * diff, 1.0);
    } else {
        finalColor = vec4(30.0/255.0, 30.0/255.0, 45.0/255.0, 1.0);
    }
}
)";

    // 3. Setup GPU Environment
    Shader gpu_shader = LoadShaderFromMemory(nullptr, gpu_shader_code.c_str());
    int loc_ro = GetShaderLocation(gpu_shader, "ro");
    int loc_uu = GetShaderLocation(gpu_shader, "uu");
    int loc_vv = GetShaderLocation(gpu_shader, "vv");
    int loc_ww = GetShaderLocation(gpu_shader, "ww");
    int loc_W = GetShaderLocation(gpu_shader, "W");
    int loc_H = GetShaderLocation(gpu_shader, "H");
    int loc_root_bmin = GetShaderLocation(gpu_shader, "root_bmin");
    int loc_root_bmax = GetShaderLocation(gpu_shader, "root_bmax");

    // Convert surfels to GPU format
    std::vector<GpuSurfel> g_surfels(master_points.size());
    for(size_t i=0; i<master_points.size(); ++i) {
        g_surfels[i].pos[0] = master_points[i].position.x; 
        g_surfels[i].pos[1] = master_points[i].position.y; 
        g_surfels[i].pos[2] = master_points[i].position.z;
        g_surfels[i].norm[0] = master_points[i].normal.x;  
        g_surfels[i].norm[1] = master_points[i].normal.y;  
        g_surfels[i].norm[2] = master_points[i].normal.z;
        g_surfels[i].radius = master_points[i].radius; 
        g_surfels[i].pad1 = 0.0f;
    }

    // Allocate & populate SSBOs
    unsigned int surfel_ssbo = rlLoadShaderBuffer(static_cast<unsigned int>(g_surfels.size() * sizeof(GpuSurfel)), g_surfels.data(), RL_DYNAMIC_DRAW);
    unsigned int vals_ssbo   = rlLoadShaderBuffer(static_cast<unsigned int>(view.split_vals.size() * sizeof(float)), (void*)view.split_vals.data(), RL_DYNAMIC_DRAW);
    unsigned int dims_ssbo   = rlLoadShaderBuffer(static_cast<unsigned int>(view.split_dims.size() * sizeof(uint64_t)), (void*)view.split_dims.data(), RL_DYNAMIC_DRAW);
    unsigned int bks_ssbo    = rlLoadShaderBuffer(static_cast<unsigned int>(view.buckets.size() * sizeof(TreeType::LeafBucket)), (void*)view.buckets.data(), RL_DYNAMIC_DRAW);
    unsigned int boxes_ssbo  = 0;
    if constexpr (TreeType::cfg.has_aabb) {
        boxes_ssbo = rlLoadShaderBuffer(static_cast<unsigned int>(view.node_boxes.size() * sizeof(typename TreeType::NodeBox)), (void*)view.node_boxes.data(), RL_DYNAMIC_DRAW);
    }

    std::vector<Color> fb(W * H);
    Image img = { fb.data(), W, H, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 };
    Texture2D tex = LoadTextureFromImage(img);

    bool use_gpu = false;
    float time = 0.0f;
    double last_render_ms = 0.0;

    while (!WindowShouldClose()) {
        time += GetFrameTime();
        if (IsKeyPressed(KEY_G)) use_gpu = !use_gpu;

        Vec3 ro = { std::sin(time * 0.5f) * 3.5f, 2.0f, std::cos(time * 0.5f) * 3.5f };
        Vec3 ww = (Vec3{0,0,0} - ro).normalize();
        Vec3 uu = (Vec3{0,1,0}.cross(ww)).normalize();
        Vec3 vv = ww.cross(uu);

        if (use_gpu) {
            BeginDrawing();
            ClearBackground(BLACK);
            BeginShaderMode(gpu_shader);
            
            float ro_arr[3] = {ro.x, ro.y, ro.z}, uu_arr[3] = {uu.x, uu.y, uu.z}, vv_arr[3] = {vv.x, vv.y, vv.z}, ww_arr[3] = {ww.x, ww.y, ww.z};
            SetShaderValue(gpu_shader, loc_ro, ro_arr, SHADER_UNIFORM_VEC3);
            SetShaderValue(gpu_shader, loc_uu, uu_arr, SHADER_UNIFORM_VEC3);
            SetShaderValue(gpu_shader, loc_vv, vv_arr, SHADER_UNIFORM_VEC3);
            SetShaderValue(gpu_shader, loc_ww, ww_arr, SHADER_UNIFORM_VEC3);
            
            float fW = W, fH = H;
            SetShaderValue(gpu_shader, loc_W, &fW, SHADER_UNIFORM_FLOAT);
            SetShaderValue(gpu_shader, loc_H, &fH, SHADER_UNIFORM_FLOAT);

            float bmin_arr[3] = {root_aabb.min.x, root_aabb.min.y, root_aabb.min.z};
            float bmax_arr[3] = {root_aabb.max.x, root_aabb.max.y, root_aabb.max.z};
            SetShaderValue(gpu_shader, loc_root_bmin, bmin_arr, SHADER_UNIFORM_VEC3);
            SetShaderValue(gpu_shader, loc_root_bmax, bmax_arr, SHADER_UNIFORM_VEC3);

            rlBindShaderBuffer(surfel_ssbo, 0);
            rlBindShaderBuffer(vals_ssbo, 1);
            rlBindShaderBuffer(dims_ssbo, 2);
            rlBindShaderBuffer(bks_ssbo, 3);
            if constexpr (TreeType::cfg.has_aabb) rlBindShaderBuffer(boxes_ssbo, 4);
            
            DrawRectangle(0, 0, W, H, WHITE);
            EndShaderMode();

            last_render_ms = GetFrameTime() * 1000.0; 

        } else {
            double cpu_start = GetTime();

            long n_queries = 0, n_steps = 0;
            #pragma omp parallel for schedule(dynamic, 4) reduction(+:n_queries,n_steps)
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float u = (2.0f * (x + 0.5f) - W) / H;
                    float v = (2.0f * ((H - y - 1) + 0.5f) - H) / H;
                    Vec3 rd = (uu*u + vv*v + ww).normalize();

                    float t = 0.0f; bool hit = false; Vec3 p, n;
                    for (int i = 0; i < 64; ++i) {
                        p = ro + rd * t;
                        ++n_steps;
                        
                        QueryResult res;
                        
                        // HUGE CPU OPTIMIZATION: Check root BBOX first
                        float root_dist_sq = root_aabb.dist_sq(p);
                        if (root_dist_sq > 0.001f) {
                            res = { std::sqrt(root_dist_sq), {0,1,0} };
                        } else {
                            ++n_queries;
                            TreeType::point_t target = {p.x, p.y, p.z};
                            auto knn_opt = view.query_1nn(target);
                            
                            if (knn_opt.has_value()) {
                                res = evaluate_surfel(p, knn_opt->dist_sq, knn_opt->payload_id, master_points);
                            } else {
                                res = {1000.0f, {0,1,0}};
                            }
                        }

                        if (res.dist < 0.005f) { hit = true; n = res.normal; break; }
                        if (t > 8.0f) break;
                        t += res.dist;
                    }

                    if (hit) {
                        float diff = std::fmax(0.1f, n.dot(Vec3{0.5f, 1.0f, -0.5f}.normalize()));
                        Vec3 c = {0.3f, 0.8f, 0.4f}; // Green tree theme matching shader
                        fb[y * W + x] = {(unsigned char)(c.x*diff*255), (unsigned char)(c.y*diff*255), (unsigned char)(c.z*diff*255), 255};
                    } else { fb[y * W + x] = {30, 30, 45, 255}; }
                }
            }
            last_render_ms = (GetTime() - cpu_start) * 1000.0;
            if (std::getenv("KD3_DEMO_TRACE"))
                std::cout << "RENDER_MS " << last_render_ms << " QUERIES " << n_queries
                          << " STEPS " << n_steps << "\n" << std::flush;

            UpdateTexture(tex, fb.data());
            BeginDrawing();
            ClearBackground(BLACK);
            DrawTexture(tex, 0, 0, WHITE);
        }
        
        //The basic UI overlay.

        DrawRectangle(5, 5, 380, 130, Fade(BLACK, 0.8f));
        DrawText(TextFormat("ENGINE: [G] %s", use_gpu ? "GPU Compute (GLSL)" : "CPU Compute (OpenMP)"), 15, 15, 10, ORANGE);
        DrawText("ACTIVE: kd3::KdTree<32>", 15, 35, 16, GREEN);

        if (use_gpu) DrawText(TextFormat("GPU Frame Time: %.1f ms (%d FPS)", last_render_ms, GetFPS()), 15, 60, 16, YELLOW);
        else DrawText(TextFormat("CPU Render Time: %.1f ms (%d FPS)", last_render_ms, GetFPS()), 15, 60, 16, YELLOW);

        int num_points = (int)master_points.size();
        int num_splits = (int)view.split_vals.size();
        int num_leaves = (int)view.buckets.size();
        int total_nodes = num_splits + num_leaves;

        DrawText(TextFormat("Total Points: %d", num_points), 15, 85, 16, WHITE);
        DrawText(TextFormat("Total Nodes:  %d (%d splits, %d leaves)", total_nodes, num_splits, num_leaves), 15, 105, 16, LIGHTGRAY);

        EndDrawing();
    }

    CloseWindow(); 
    return 0;
}
