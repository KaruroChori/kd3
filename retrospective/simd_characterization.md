# SIMD vs scalar — per-distribution / per-leaf characterization (kd3 v1.7.0, 5950X, AVX2)

Data: paired quality run, GCC scalar vs GCC SIMD, `bbox` query set, median over 5 rounds. Config is AABB for 1-NN/k-NN and fast-AABB for distance² (practical defaults). Ratio = scalar/SIMD, >1 means SIMD faster.

## 1nn

| dataset | class | L8 ratio | L16 ratio | L32 ratio | L64 ratio | scalar best | SIMD best | winner |
|---|---|---|---|---|---|---|---|---|---|
| uniform_solid | uniform | 1.00 | 1.04 | 1.05 | 1.04 | 175@L64 | 168@L64 | SIMD 1.04x |
| gaussian_mixture | clustered | 1.04 | 1.04 | 1.02 | 1.01 | 500@L64 | 496@L64 | SIMD 1.01x |
| anisotropic_gaussian | clustered | 0.99 | 0.99 | 0.97 | 0.99 | 753@L64 | 764@L64 | scalar 0.99x |
| sphere_shell | clustered | 0.99 | 0.99 | 0.98 | 0.99 | 867@L64 | 878@L64 | scalar 0.99x |
| torus | clustered | 1.02 | 1.02 | 1.00 | 0.99 | 590@L64 | 597@L64 | scalar 0.99x |
| sdf_blobs | clustered | 1.00 | 1.00 | 1.00 | 1.02 | 800@L64 | 786@L64 | SIMD 1.02x |
| power_law_radial | clustered | 1.00 | 1.03 | 1.02 | 1.02 | 195@L64 | 191@L64 | SIMD 1.02x |
| bunny | real cloud | 1.00 | 1.01 | 1.02 | 1.03 | 420@L64 | 408@L64 | SIMD 1.03x |
| dragon | real cloud | 1.00 | 1.02 | 1.05 | 1.05 | 497@L64 | 474@L64 | SIMD 1.05x |
| cities | real cloud | 1.03 | 1.05 | 1.05 | 1.06 | 128@L64 | 121@L64 | SIMD 1.06x |
| autzen | real cloud | 1.04 | 1.05 | 1.04 | 1.05 | 238@L64 | 228@L64 | SIMD 1.05x |

## knn (k=10)

| dataset | class | L8 ratio | L16 ratio | L32 ratio | L64 ratio | scalar best | SIMD best | winner |
|---|---|---|---|---|---|---|---|---|---|
| uniform_solid | uniform | 0.97 | 0.99 | 1.01 | 1.02 | 881@L32 | 868@L32 | SIMD 1.01x |
| gaussian_mixture | clustered | 1.02 | 1.02 | 1.02 | 1.02 | 1981@L32 | 1944@L32 | SIMD 1.02x |
| anisotropic_gaussian | clustered | 0.98 | 0.98 | 0.98 | 1.00 | 2967@L32 | 2979@L64 | scalar 1.00x |
| sphere_shell | clustered | 0.98 | 1.00 | 1.00 | 1.01 | 2297@L64 | 2265@L64 | SIMD 1.01x |
| torus | clustered | 1.01 | 1.02 | 1.02 | 1.01 | 1875@L64 | 1850@L64 | SIMD 1.01x |
| sdf_blobs | clustered | 1.00 | 1.01 | 1.02 | 1.03 | 2647@L32 | 2603@L32 | SIMD 1.02x |
| power_law_radial | clustered | 0.99 | 1.00 | 1.01 | 1.03 | 1003@L16 | 1007@L16 | scalar 1.00x |
| bunny | real cloud | 1.00 | 1.01 | 1.03 | 1.02 | 1404@L32 | 1368@L32 | SIMD 1.03x |
| dragon | real cloud | 0.99 | 1.02 | 1.04 | 1.04 | 1590@L32 | 1531@L32 | SIMD 1.04x |
| cities | real cloud | 1.00 | 1.01 | 1.04 | 1.04 | 527@L16 | 520@L16 | SIMD 1.01x |
| autzen | real cloud | 1.00 | 1.01 | 1.03 | 1.04 | 876@L16 | 861@L32 | SIMD 1.02x |

## knn (k=32)

| dataset | class | L8 ratio | L16 ratio | L32 ratio | L64 ratio | scalar best | SIMD best | winner |
|---|---|---|---|---|---|---|---|---|---|
| uniform_solid | uniform | 0.93 | 0.97 | 0.98 | 0.98 | 2225@L32 | 2267@L32 | scalar 0.98x |
| gaussian_mixture | clustered | 0.99 | 1.00 | 1.00 | 0.99 | 4618@L32 | 4635@L32 | scalar 1.00x |
| anisotropic_gaussian | clustered | 0.96 | 0.96 | 0.97 | 0.98 | 6426@L32 | 6622@L32 | scalar 0.97x |
| sphere_shell | clustered | 0.95 | 0.97 | 0.98 | 0.99 | 4627@L32 | 4709@L64 | scalar 0.98x |
| torus | clustered | 0.98 | 1.00 | 0.99 | 0.98 | 3884@L32 | 3924@L32 | scalar 0.99x |
| sdf_blobs | clustered | 0.98 | 0.99 | 0.99 | 1.01 | 5445@L32 | 5472@L32 | scalar 0.99x |
| power_law_radial | clustered | 0.96 | 0.97 | 0.99 | 1.01 | 2803@L32 | 2843@L32 | scalar 0.99x |
| bunny | real cloud | 0.96 | 0.98 | 0.99 | 0.99 | 3047@L32 | 3068@L32 | scalar 0.99x |
| dragon | real cloud | 0.96 | 0.99 | 1.01 | 1.01 | 3393@L32 | 3347@L32 | SIMD 1.01x |
| cities | real cloud | 0.95 | 0.97 | 1.00 | 0.99 | 1321@L16 | 1354@L32 | scalar 0.98x |
| autzen | real cloud | 0.96 | 0.97 | 0.98 | 0.99 | 1982@L32 | 2026@L32 | scalar 0.98x |

## dist2

| dataset | class | L8 ratio | L16 ratio | L32 ratio | L64 ratio | scalar best | SIMD best | winner |
|---|---|---|---|---|---|---|---|---|---|
| uniform_solid | uniform | 1.00 | 1.04 | 1.00 | 0.97 | 137@L64 | 142@L64 | scalar 0.97x |
| gaussian_mixture | clustered | 1.04 | 1.08 | 0.99 | 0.97 | 437@L64 | 448@L64 | scalar 0.97x |
| anisotropic_gaussian | clustered | 0.99 | 0.99 | 0.96 | 0.97 | 658@L64 | 676@L64 | scalar 0.97x |
| sphere_shell | clustered | 1.01 | 1.12 | 0.99 | 0.96 | 745@L64 | 778@L64 | scalar 0.96x |
| torus | clustered | 1.04 | 1.11 | 1.00 | 0.97 | 498@L64 | 513@L64 | scalar 0.97x |
| sdf_blobs | clustered | 1.03 | 1.10 | 1.01 | 1.00 | 674@L64 | 675@L64 | scalar 1.00x |
| power_law_radial | clustered | 1.01 | 1.03 | 1.00 | 0.98 | 162@L64 | 164@L64 | scalar 0.98x |
| bunny | real cloud | 1.03 | 1.10 | 1.01 | 0.98 | 339@L64 | 345@L64 | scalar 0.98x |
| dragon | real cloud | 1.03 | 1.12 | 1.02 | 1.02 | 417@L64 | 411@L64 | SIMD 1.02x |
| cities | real cloud | 1.05 | 1.06 | 1.01 | 0.96 | 94@L64 | 98@L64 | scalar 0.96x |
| autzen | real cloud | 1.04 | 1.09 | 1.02 | 1.01 | 203@L64 | 200@L64 | SIMD 1.01x |

## Class summary — median SIMD ratio and absolute-best winner

| query | class | L8 | L16 | L32 | L64 | SIMD wins / total | median best speedup |
|---|---|---|---|---|---|---|---|
| 1nn | uniform | 1.00 | 1.04 | 1.05 | 1.04 | 1/1 | 1.04x |
| 1nn | clustered | 1.00 | 1.01 | 1.00 | 1.00 | 3/6 | 1.00x |
| 1nn | real cloud | 1.02 | 1.03 | 1.04 | 1.05 | 4/4 | 1.05x |

| knn10 | uniform | 0.97 | 0.99 | 1.01 | 1.02 | 1/1 | 1.01x |
| knn10 | clustered | 0.99 | 1.00 | 1.01 | 1.02 | 4/6 | 1.01x |
| knn10 | real cloud | 1.00 | 1.01 | 1.03 | 1.04 | 4/4 | 1.02x |

| knn32 | uniform | 0.93 | 0.97 | 0.98 | 0.98 | 0/1 | 0.98x |
| knn32 | clustered | 0.97 | 0.98 | 0.99 | 0.99 | 0/6 | 0.99x |
| knn32 | real cloud | 0.96 | 0.98 | 1.00 | 0.99 | 1/4 | 0.99x |

| dist2 | uniform | 1.00 | 1.04 | 1.00 | 0.97 | 0/1 | 0.97x |
| dist2 | clustered | 1.02 | 1.09 | 1.00 | 0.97 | 0/6 | 0.97x |
| dist2 | real cloud | 1.04 | 1.10 | 1.02 | 1.00 | 2/4 | 1.00x |


## k-NN: SIMD ratio vs k (AVX2 register top-k is only k=4–8)

Ratio = scalar/SIMD at the per-dataset best leaf; median across datasets in the class. The register-resident top-k kernel applies only for `4 ≤ k ≤ 8` on AVX2; k=10/32 use the wider scalar-heap path.

| k | uniform | clustered | real cloud | register kernel? |
|---|---:|---:|---:|---|
| 1 | 1.37x | 1.29x | 1.36x | no |
| 4 | 1.19x | 1.04x | 1.16x | yes (4-8) |
| 10 | 1.01x | 1.01x | 1.02x | no |
| 32 | 0.98x | 0.99x | 0.99x | no |

## How to read this

- **Absolute vs relative leaf.** The `L8..L64` columns are scalar/SIMD ratios *at that leaf*. The absolute best leaf in this sweep is **L64** for 1-NN, k-NN and distance² (and L32 for k-NN k=10 on uniform/gaussian). The `dist2` SIMD advantage at L16 is real but irrelevant in absolute terms: scalar@L64 is ~2× faster than SIMD@L16 in the earlier aggregate (`distance2` 14225 vs 30088 summed ns). The microbenchmark on 200k uniform shows L128 can be slightly better than L64 for 1-NN, so L64 is a lower bound on the optimum, not a hard max.
- **`k=1` row caveat.** That row is `query_knn(k=1)`, not `query_1nn`. Scalar `query_knn(k=1)` is slower than scalar `query_1nn` (heap overhead), which inflates the ratio. The dedicated `query_1nn` SIMD win is only ~**1.03–1.06× on uniform/real clouds and ~parity on clustered** (see the `1nn` table). SIMD `knn(k=1)` ≈ SIMD `1nn`.
- **k dependence is the kernel range.** AVX2 register top-k only covers `4 ≤ k ≤ 8`. That is where k-NN SIMD actually wins (`k=4`: 1.04–1.19×). `k=10` is parity and `k≥32` is ~1–2% slower because it falls back to the wider scalar-heap path.

## Practical guidance (from this data, 5950X/AVX2)

- **1-NN:** SIMD is a small win on uniform and real point clouds (~4–6%), parity on clustered/synthetic clouds; use L64+. If in doubt, scalar at L64 is within ~5% and simpler.
- **k-NN:** use SIMD only for `k` in 4–8 (the register kernel). For `k ≥ 10` it is parity-to-slower; scalar at L32–L64 is the safe choice.
- **distance²:** the absolute best is **scalar at L64**. SIMD only wins at small leaves in relative terms and is ~3–4% slower at L64; use it only if you are already on the SIMD view for other reasons.
- **Distribution:** the SIMD benefit is real on uniform/smooth data and real clouds, and vanishes (or reverses) on clustered/synthetic distributions — matching the "SIMD is not a blanket win" caveat.

