# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]


## [1.8.3] - 2026-12-17


### Removed

- Removed the unimplemented `cfg_t::has_payload_t::OTHER` configuration value. I initially wanted it to optionally inline data in the kd3, but never went around doing that, and I fear it would tank performance in almost 100% of cases.

### Fixed

- Fixed-point AVX2/AVX-512 leaf kernels for `int16_t` keys with 32-bit distance accumulators now process 8/16 points per vector.
- Minor edge cases with zero-lenth arrays addressed, and tighter guards based on the presence of payload in nodes.

## [1.8.2] - 2026-12-15

### Fixed

- Mark `KnnResult::operator<` as `KD3_HD` so device-side k-NN heap operations and result sorting work correctly.

## [1.8.1] - 2026-12-14

### Fixed

- Clang compilation of SIMD range queries.

## [1.8.0] - 2026-12-14

### Added

- Box and sphere range queries with buffered, visitor and `_if` variants, plus AVX2/AVX-512 and NEON kernels.

## [1.7.0] - 2026-12-05

### Added

- Custom arm64 neon kernels similar to those for AVX2/512. Same activation path on supported platforms.
- An arm64 real world benchmark, performed under undesirable conditions, please read the attached readme for info.
- `sweep` now accepts `--sizes=...` and `--trials=N` to better suite execution on lesser targets
- Alternative to expose library version information without leaking preprocessor symbols.

### Changed

- GLSL generation widely improved for compatibility and performance. Introduced `query_splat_*` family to match behaviour of older GPU code, and aligned `query_ray_*` with the CPU implementaiton.
- `cfg_t::index_bits` now defaults to the native word size on hosted 64-bit targets (64), while 32-bit hosts and device/freestanding builds keep the compact 32-bit form. Explicit 32/64 values still supported.

## [1.6.0] - 2026-11-21

### Added

- `query_ray_if` / `query_ray_distance_if` (and their `_inline` variants),
  extending predicate-constrained queries to ray/cylinder hits.

### Changed

- The mutable container remains an example for now, but the filtered-query redesign and the benchmark results are positive enough it might be deemed for promotion later on.
- Modified the inline attribute of some functions which were wrongly assigned, and minor fixes in the public interface.
- Improved the SIMD View to derive from base View class. Several functions moved to private/protected interface. In theory it breaks the interface, but those functions were never meant to be used by end users in the first place.
- Default `true` for aabb config field (speed gains are too good to ignore on general data). Breaking compatibility with previously built trees under default settings.

## [1.5.0] - 2026-11-06

### Added

- Support for dimensions higher than 256. Not meant for any real world usage per se, but it was needed for a super secret side project.
- Introduced machinery to support custom SIMD kernels for different architectures. The AVX2/AVX512 kernels remain experimental and opt-in.
- `_if` variants of the 1-NN, k-NN, and distance queries, allowing callers to filter candidates with a predicate without post-filtering results.
- `limits::EPS_v<T>` / `limits::EPS`, parameterizing the ray-query epsilon instead of a hard-coded `1e-5f`.
- Expanded the doctest suite to cover SIMD, fixed-point, higher-dimensional trees, and filtered-query differential tests.
- Extra benchmarks for SIMD profiling, leaf-size sweeps, and fixed-point microbenchmarks.
- An [example](./examples/mutable) wrapping the immutable kd3 tree into a mutable structure. Not production-ready.
- A `laz2bin` build target, clearer dataset instructions, and a mirror fallback for the Stanford bunny/dragon scans.
- Updated benchmark result sets for the 5950X, 9950X3D2, and Xeon 6252.

### Changed

- `node_dist_sq` is now branchless; the data-dependent branches were the dominant cost in AABB-pruned queries on both the scalar and SIMD views.
- `cfg_t::vector_width` selects the SIMD kernel width at compile time (`0` = native, otherwise `8` or `16`). Mostly meant for older Xeons with weak 512-bit paths without fully disabling AVX512 in the build.
- Refactored several operations to be more SIMD-friendly, improving non-`fast` query performance.
- Early attempt at getting SIMD kernel for the queries now lives in `query.avx.hpp`.
- Documentation and benchmarking tooling were cleaned up; dataset fetching now supports mirrors and better retry handling.

### Fixed

- The C GLSL configuration now exposes `binding_boxes` and `has_aabb`, matching the C++ shader generator. Keeping parity is a bit of a nightmare.

## [1.4.0] - 2026-10-05

### Added

- A first attempt at writing some test via doctest, LLM-generated as I honestly cannot be bothered.

### Changed

- Query path rewritten for SIMD optimization: 1-NN and k-NN throughput improved by roughly
  17–50% depending on the workload and tree configuration. The payload-free
  `fast` variants are unaffected.
- The tree builder no longer zero-initializes its storage, which gives a
  measurable build-time speed-up for bigger trees.
- Ray queries are now vectorized when SIMD is available.

### Removed

- The preordered/`build_from_ordered` builder. It was a leftover from an earlier dead-end design. Technically it is a breaking feature.

## [1.3.1] - 2026-09-23

### Added

- Header-only install target for easier distribution.
- `render.autzen` scene demo to show off.

### Changed

- CPU tuning (`-march=native`, `-ffast-math`) is now opt-in via the `native`
  build option instead of being forced on in release builds.

- Fixed a bug in the benchmarks which made nanoflann appear slighly worse compared to their real baseline. 

## [1.3.0] - 2026-08-26

### Added

- Optional per-subtree bounding boxes (`cfg_t::has_aabb`), which restore
  competitive pruning for queries far from the stored points.
- Plots and support for the payload-free `fast` query variants.
- Rewritten comparative benchmark suite against nanoflann, covering real-world
  point clouds (autzen, bunny, cities, dragon) and a range of synthetic
  distributions; results are emitted as CSV and reported via Plotly.

### Changed

- Query performance is now much more uniform across spatial distributions.
- OpenMP is optional, the library can be built without a hard dependency on it.

### Fixed

- Ray query edge cases fixed, CPU and GLSL are now producing equal results.