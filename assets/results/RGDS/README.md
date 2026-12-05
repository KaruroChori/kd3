Anbernic RG DS (RK3566, 4x Cortex-A55), 2.9 GiB RAM, Linux 7.1.8-edge-rockchip64.

## Primary result set: native GCC 14.2

Built on the device with:

```sh
g++ -std=c++23 -O3 -march=native -ffast-math \
    -DKD3_USE_SIMD_QUERY -fopenmp
```

`-march=native` resolves to `-mcpu=cortex-a55+crc+crypto`. OpenMP is enabled, so
sweep build times use 4 threads; query timings are single-threaded. All micro
rows report `bad=0` against the scalar view.

Compiler availability note: the device runs Debian trixie, whose newest packaged
GCC is **14.2**; `gcc-15`/`gcc-16` are not available in trixie or trixie-backports.
These numbers are therefore GCC 14.2, and newer GCC vectorizer changes are not
characterized by this result set.

## Clang comparison

Clang 21 via Zig 0.17.0 was cross-compiled for `aarch64-linux-musl`; Zig drops
`-march=native`, so that build is generic AArch64/NEON, and it used the serial
`omp-stub` fallback. Those files are kept as labeled comparisons.

A target-tuned Clang `-mcpu=cortex_a55` experiment was measured and rejected:
Clang unrolled the compile-time leaf loops into larger, slower code, causing
severe 1-NN/ray regressions at larger leaves. GCC 14.2 native did not show this.
Details in `clang-a55-experiment.md`.

## Sweep

The sweep characterizes the scalar `KdTree` query path (it does not use the
custom SIMD view). It is capped at 10M points; the default 50M/100M tail does not
fit in the device's memory and was deliberately skipped.

Best leaf size by minimum 1-NN P50, GCC 14.2 native:

```text
N        base  aabb  fast  fast-aabb
100k       8     8      8      32
500k       8     8      8      32
1M         8    16      8       8
5M        16    32     16      32
10M       16    32     16      32
```

## Evaluation suite

The full comparative run uses 100k queries per row, `k=10`, nanoflann, four real
clouds (`autzen`, `bunny`, `cities`, `dragon`) and seven synthetic clouds. It
produced 132 rows; all kd3 and nanoflann validations passed. Runtime was roughly
3.5 hours on the device. Like `sweep`, this benchmark uses the scalar `KdTree`
path; the custom NEON `KdTreeViewSIMD` is measured by the micros and `leafscenes`.

## Files

Primary (GCC 14.2 native):
- `kd3_sweep_report.html`: leaf-size sweep, 100k to 10M points, 3 trials.
- `sweep.log`: stdout from that sweep.
- `kd3_comparative_report.html`: kd3 vs nanoflann across all clouds/configurations.
- `kd3_relative_report.html`: kd3 throughput as a percentage of nanoflann.
- `kd3_datasets_report.csv`: raw evaluation-suite results.
- `comparative.log`: stdout from the comparative run.
- `leafscenes-neon.csv`: scalar vs NEON, synthetic surface/volume scenes.
- `simd-float-micro.csv`: scalar vs NEON, float point queries.
- `simd-fixed-micro.csv`: scalar vs NEON, int8/int16 fixed-point queries.
- `ray-micro.csv`: scalar vs NEON ray queries.

Comparison / provenance:
- `simd-float-micro-clang-generic.csv`: float micro under the Clang cross build.
- `simd-fixed-micro-clang-generic.csv`: fixed-point micro under Clang cross.
- `ray-micro-clang-generic.csv`: ray micro under Clang cross.
- `leafscenes-clang-generic.csv`: leafscenes under Clang cross.
- `sweep-clang-generic.log`, `kd3_sweep_report-clang-generic.html`: Clang sweep.
- `simd-float-micro-clang-generic-vs-gcc.csv`: merged Clang-generic vs GCC floats.
- `clang-a55-experiment.md`: rejected Clang Cortex-A55 experiment.
- `variants/`: saved single- and multi-accumulator `query.neon.hpp` variants.
- `tests-clang-generic.log`: doctest suite run under the Clang cross build.

## Commands used on the device

```sh
./sweep --sizes=100000,500000,1000000,5000000,10000000 --trials=3
./benchmarks-comparative --dir=/home/checkroom/kd3-datasets
./leafscenes-gcc > leafscenes-neon.csv
./simd-float-micro rgds-rk3566-gcc-native > simd-float-micro.csv
./simd-fixed-micro rgds-rk3566-gcc-native > simd-fixed-micro.csv
./ray-micro rgds-rk3566-gcc-native > ray-micro.csv
```
