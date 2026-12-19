local version = os.getenv("KD3_VERSION") or "1.6.0"
local major, minor, patch = version:match("^(%d+)%.?(%d*)%.?(%d*)")
set_version(version)
set_license("AGPL-3.0-only")

add_repositories("xmake-chari-repo https://github.com/KaruroChori/xmake-chari-repo.git master")

option("use_openmp")
    set_default(true)
    set_showmenu(true)
    set_category("Build Options")
    set_description("Build with the real OpenMP package; disable to use omp-stub (fake OpenMP, runs serial)")
option_end()

option("native")
    set_default(true)
    set_showmenu(true)
    set_category("Build Options")
    set_description("Tune for the local CPU (-march=native, -ffast-math) in release builds")
option_end()

option("use_custom_simd")
    set_default(false)
    set_showmenu(true)
    set_category("Build Options")
    set_description("EXPERIMENTAL: use the hand-written custom SIMD query view (defines KD3_USE_SIMD_QUERY)")
option_end()

local custom_simd = has_config("use_custom_simd")

local omp_package = has_config("use_openmp") and "openmp" or "omp-stub"
add_requires(omp_package)
add_requires("doctest >=2.4.11")
add_rules("plugin.compile_commands.autoupdate")
add_rules("mode.debug", "mode.release")
set_languages("cxx23","c23")

target("kd3_headers")
    set_kind("headeronly")
    add_includedirs("include", {public = true})
    add_headerfiles("include/(**)", {prefixdir = ""})
    before_build(function (target)
        local ver = version
        local ma, mi, pa = ver:match("^(%d+)%.?(%d*)%.?(%d*)")
        local f = io.open(path.join(os.projectdir(), "include/kd3/version.h"), "w")
        -- f:write("#pragma once\n\n")
        f:write("#define KD3_VERSION_MAJOR " .. (ma or "0") .. "\n")
        f:write("#define KD3_VERSION_MINOR " .. (mi or "0") .. "\n")
        f:write("#define KD3_VERSION_PATCH " .. (pa or "0") .. "\n")
        f:write("#define KD3_VERSION_STRING \"" .. ver .. "\"\n")
        f:close()
    end)

target("kd3")
    set_kind("static")
    set_default(false)
    add_cxxflags("-fno-exceptions","-fno-unwind-tables","-fno-rtti","-nostdlib++")
    --add_ldflags("-nostdlib++")
    add_includedirs("include", {public=true})    
    add_headerfiles("include/(**)", {prefixdir = ""})
    add_files("lib/kd3/**.cpp")
    add_packages(omp_package)
    if custom_simd then
        add_defines("KD3_USE_SIMD_QUERY")
    end
    if is_mode("release") then
        set_optimize("fastest")
        -- Instruct the compiler to use AVX and fast-math to ensure auto-vectorization
        if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
    end

target("kd3-glslgen")
    set_kind("binary")
    add_files("tools/glslgen.cpp")
    add_includedirs("include", {public=true})
    if is_mode("release") then
        set_optimize("fastest")
        if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
    end
    set_default(false)

target("c-interface")
    set_kind("binary")
    add_files("examples/c-interface.c")
    add_includedirs("include", {public=true})    
    add_packages(omp_package)
    add_deps("kd3")
    if custom_simd then
        add_defines("KD3_USE_SIMD_QUERY")
    end
    if is_mode("release") then
        set_optimize("fastest")
        -- Instruct the compiler to use AVX and fast-math to ensure auto-vectorization
        if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
    end
    set_default(false)

target("tests")
    set_kind("binary")
    add_files("tests/main.cpp", "tests/build.cpp", "tests/query_scalar_float.cpp",
              "tests/query_range.cpp", "tests/c_api.cpp", "tests/glsl.cpp")
    add_includedirs("include", {public=true})
    add_packages(omp_package)
    add_packages("doctest")
    -- Dodge the known GCC auto-vectorizer bug on tiny trees (see README).
    add_cxxflags("-fno-tree-vectorize")
    if custom_simd then
        add_files("tests/query_simd_float.cpp", "tests/query_simd_fixed.cpp")
        if is_arch("x86_64", "i386") then
            add_cxxflags("-mavx2", "-mfma")
        end
    end
    if is_mode("release") then
        set_optimize("fastest")
    end
    set_default(false)

if custom_simd then

    target("simd-float-micro")
        set_kind("binary")
        add_files("benchmarks/simd_float_micro.cpp")
        add_defines("KD3_USE_SIMD_QUERY")
        add_includedirs("include", {public=true})
        add_packages(omp_package)
        if is_arch("x86_64", "i386") then
            add_cxxflags("-mavx2", "-mfma")
        end
        if is_mode("release") then
            set_optimize("fastest")
            if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
        end
        set_default(false)

    target("simd-fixed-micro")
        set_kind("binary")
        add_files("benchmarks/simd_fixed_micro.cpp")
        add_defines("KD3_USE_SIMD_QUERY")
        add_includedirs("include", {public=true})
        add_packages(omp_package)
        if is_arch("x86_64", "i386") then
            add_cxxflags("-mavx2", "-mfma")
        end
        if is_mode("release") then
            set_optimize("fastest")
            if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
        end
        set_default(false)

    target("range-simd-micro")
        set_kind("binary")
        add_files("benchmarks/range_simd.cpp")
        add_defines("KD3_USE_SIMD_QUERY")
        add_includedirs("include", {public=true})
        add_packages(omp_package)
        if is_arch("x86_64", "i386") then
            add_cxxflags("-mavx2", "-mfma")
        end
        if is_mode("release") then
            set_optimize("fastest")
            if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
        end
        set_default(false)

    target("ray-micro")
        set_kind("binary")
        add_files("benchmarks/ray_micro.cpp")
        add_defines("KD3_USE_SIMD_QUERY")
        add_includedirs("include", {public=true})
        add_packages(omp_package)
        if is_arch("x86_64", "i386") then
            add_cxxflags("-mavx2", "-mfma")
        end
        if is_mode("release") then
            set_optimize("fastest")
            if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
        end
        set_default(false)

end

-- Leaf-size characterization across scene distributions (surface vs volume).
target("benchmarks.leafscenes")
    set_kind("binary")
    add_files("benchmarks/leafscenes.cpp")
    add_defines("KD3_USE_SIMD_QUERY")
    add_includedirs("include", {public=true})
    add_packages(omp_package)
    if is_mode("release") then
        set_optimize("fastest")
        if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
    end
    set_default(false)

-- kd3-mut try-out: interleaved insert/erase/kNN differential check.
target("example.mutable")
    set_kind("binary")
    add_files("examples/mutable/main.cpp")
    add_includedirs("include", {public=true})
    add_packages(omp_package)
    if is_mode("release") then
        set_optimize("fastest")
        if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
    end
    set_default(false)

target("sweep")
    set_kind("binary")
    add_files("benchmarks/sweep.cpp")
    add_includedirs("include", {public=true})    
    add_packages(omp_package)
    if is_mode("release") then
        set_optimize("fastest")
        -- Instruct the compiler to use AVX and fast-math to ensure auto-vectorization
        if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
    end
    set_default(false)

-- Box vs sphere range-query microbenchmark. The decisive comparison is the
-- dedicated sphere against a box filter over the sphere AABB.
target("range-micro")
    set_kind("binary")
    add_files("benchmarks/range_micro.cpp")
    add_includedirs("include", {public=true})
    add_packages(omp_package)
    if is_mode("release") then
        set_optimize("fastest")
        if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
    end
    -- Write the HTML report next to the project, not inside the build tree.
    set_rundir(os.projectdir())
    set_default(false)

-- Option that allows to build the UI demos, disabled by default to avoid unwanted extra dependencies
option("with_demo")
    set_default(false)
    set_showmenu(true)
    set_category("Build Options")
    set_description("Build the graphical demos (render.raymarch, render.raytrace, render.autzen)")
option_end()

-- Option that enables the dataset-driven evaluation suite. gating expensive deps
option("with_evaluation")
    set_default(false)
    set_showmenu(true)
    set_category("Build Options")
    set_description("Build the real-world-dataset suite (fetch-datasets, laz2bin, benchmarks.comparative)")
option_end()

-- Option that builds the mutable wrapper benchmark.
option("with_mutable_bench")
    set_default(false)
    set_showmenu(true)
    set_category("Build Options")
    set_description("Build the mutable kd3 vs nanoflann benchmark")
option_end()

if has_config("with_evaluation") then
    add_requires("lastools", { configs = { shared = false } })
    add_requires("nanoflann")
end

if has_config("with_mutable_bench") then
    add_requires("nanoflann")
end

if has_config("with_demo") then
    add_requires("raylib", { configs = { cxflags = "-DGRAPHICS_API_OPENGL_43" } })
    add_requires("glm")
    add_requires("nanoflann")
end

if has_config("with_evaluation") then
    includes("tools/fetch-datasets.lua")

    -- Converts a downloaded LAS/LAZ cloud into the raw float32 XYZ format used
    -- by the renderer: `xmake run laz2bin datasets/autzen.laz`.
    target("laz2bin")
        set_kind("binary")
        add_files("tools/laz2bin.cpp")
        add_packages("lastools")
        -- Same static-linked, evaluation-only lastools caveat as the benchmark.
        set_policy("check.target_package_licenses", false)
        if is_mode("release") then
            set_optimize("fastest")
            if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
        end
        set_rundir(os.projectdir())
        set_default(false)

    target("benchmarks.comparative")
        set_kind("binary")
        add_files("benchmarks/benchmarks.comparative.cpp")
        add_includedirs("include", {public=true})
        add_includedirs("benchmarks")
        add_packages(omp_package)
        add_packages("lastools")
        -- Static-linked for full optimization; this evaluation-only binary is not
        -- distributed as part of the library, so we assert license compatibility here.
        set_policy("check.target_package_licenses", false)
        add_defines("KD3_BENCH_LIBLAS")
        if has_config("with_demo") then
        add_packages("nanoflann")
        add_defines("KD3_BENCH_NANOFLANN")
        end
        if is_mode("release") then
            set_optimize("fastest")
            if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
        end
        -- `xmake run` would otherwise start the binary from a build directory,
        -- hiding the datasets/ folder next to the project.
        set_rundir(os.projectdir())
        set_default(false)
end

if has_config("with_mutable_bench") then
    target("benchmarks.mutable")
        set_kind("binary")
        add_files("benchmarks/mutable.comparative.cpp")
        add_includedirs("include", {public=true})
        add_includedirs("examples/mutable")
        add_packages(omp_package)
        add_packages("nanoflann")
        add_defines("KD3_USE_SIMD_QUERY")
        if is_mode("release") then
            set_optimize("fastest")
            if has_config("native") then add_cxflags("-ffast-math", "-march=native") end
        end
        set_rundir(os.projectdir())
        set_default(false)
end

if has_config("with_demo") then

    target("render.raymarch")
        set_kind("binary")
        add_files("./examples/render.raymarch.cpp")
        add_deps("kd3")
        add_packages("raylib")
        add_packages(omp_package)
        if custom_simd then
            add_defines("KD3_USE_SIMD_QUERY")
        end
        if is_mode("release") then
            set_optimize("fastest")
            -- Instruct the compiler to use AVX and fast-math to ensure auto-vectorization
            if has_config("native") then add_cxflags( "-march=native") end
        end

    target("render.raytrace")
        set_kind("binary")
        add_files("./examples/render.raytrace.cpp")
        add_deps("kd3")
        add_packages("raylib")
        add_packages(omp_package)
        if custom_simd then
            add_defines("KD3_USE_SIMD_QUERY")
        end
        if is_mode("release") then
            set_optimize("fastest")
            -- Instruct the compiler to use AVX and fast-math to ensure auto-vectorization
            if has_config("native") then add_cxflags( "-march=native") end
        end

    target("render.autzen")
        set_kind("binary")
        set_rundir("$(projectdir)")
        add_files("./examples/render.autzen.cpp")
        add_deps("kd3")
        add_packages("raylib")
        add_packages(omp_package)
        if custom_simd then
            add_defines("KD3_USE_SIMD_QUERY")
        end
        if is_mode("release") then
            set_optimize("fastest")
            -- Instruct the compiler to use AVX and fast-math to ensure auto-vectorization
            if has_config("native") then add_cxflags( "-march=native") end
        end

end
