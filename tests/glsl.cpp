// GLSL generator configuration tests: stack depth default and override.
#include <doctest/doctest.h>

#include <kd3/glsl.hpp>

#include <string>

TEST_CASE("generate_glsl defaults max_stack_depth from tree cfg") {
    constexpr kd3::cfg_t cfg{
        .max_stack_depth = 24,
        .leaf_size = 4,
        .has_aabb = true,
    };
    const auto glsl = kd3::generate_glsl<kd3::limits<float, 2>, cfg>();
    CHECK(glsl.find("uint stack_idx[24];") != std::string::npos);
    CHECK(glsl.find("float stack_dist[24];") != std::string::npos);
}

TEST_CASE("generate_glsl honors explicit max_stack_depth override") {
    constexpr kd3::cfg_t cfg{
        .max_stack_depth = 24,
        .leaf_size = 4,
        .has_aabb = true,
    };
    constexpr kd3::GlslConfig glsl_cfg{
        .max_stack_depth = 48u,
    };
    const auto glsl = kd3::generate_glsl<kd3::limits<float, 2>, cfg, glsl_cfg>();
    CHECK(glsl.find("uint stack_idx[48];") != std::string::npos);
    CHECK(glsl.find("float stack_dist[48];") != std::string::npos);
}
