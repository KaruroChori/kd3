> When should cfg_t::has_aabb be enabled?

Queries far from any stored point prune poorly against plain median splits: cells covering sparse regions span huge volumes. `has_aabb` stores one tight bounding box per subtree and restores competitive pruning there at the cost of some extra space.

Guidance:

- dense volumetric data or near-data access → `has_aabb: false`;
- same if you have very little memory and you care less about speed.
- scans, shells, or query patterns spread through empty space → `has_aabb: true`;

> How to optimize for speed?

- use smaller & compatible data types for the target architecture, for example fixed point integers;
- tweak the leaf size based on available registers and tree size; use the [sweep](../benchmarks/sweep.cpp) to characterize your system[^1];
- rule of thumb, keep leaves 1 element big to optimize GPU usage.
- rule for your second thumb, keep leaves very long if you are using the AVX2 and AVX512 kernels, some operations will be best at 256 length.
- use the force inlined versions of all functions if you are worried about your compiler not doing it by itself; it can boost performance up to 10% in our tests.
- if distance for the 1-NN is all you need, set the flag `has_index` to false; most functions will no longer work, but there is a meaningful improvement for the remaining specialized ones.
- set the openmp threads count (`OMP_NUM_THREADS`) for the visual demos with some breathing room for other tasks, else your basic operations get starved, unable to push frames out to the GPU.


> How to set the leaf size?

`cfg_t::leaf_size` has no single best value. Even at the same point count, the optimum depends on the query type and on how the points are distributed, specifically their intrinsic dimensionality:

- A cloud on a **surface** (points on a thin sheet, as in the raytrace demo) lets a ray meet only a handful of primitives, so **small leaves win** (best around 16–64; 256+ is clearly worse).
- A cloud that **fills a volume** makes a ray cross a long chain of leaves, so traversal dominates and **large leaves win** (best ≥64).
- Nearest-neighbour / distance queries (`query_1nn`, as used by the raymarching demo) prefer **large leaves** in both cases.

The two distributions can have identical point counts, so a synthetic volume-only benchmark does not predict surface raytracing. `benchmarks.leafscenes` sweeps both. Measure your own prototype scene before fixing a leaf size so that this choice is informed by your sampling needs.

Also, consider the optimal leaf size for CPU is not the same as for GPU (which usually preferes 1 in most tested scenarios).

> Do we have some hyper-optimized kernels?

If running on CPU, we have experimental kernels for SIMD execution, covering most operations. They have been hand-rolled for AVX2/AVX-512 and AArch64 NEON, so no love for riscv right now.
You can build `kd3` with `--use_custom_simd=y` to enable them; on supported systems the difference in performance is prettty impressive!

We are not currently supporting GPU kernels like CUDA or SYCL, for now we only provide a baseline GLSL generator which is "good enough". This might change later on.

[^1]: Benchmark you system if you seek maximum powaaa! The presence of AVX2 vs AVX512 and 3D-cache do have a major impact in determining the best configuration as visible from the [sample results](../assets/results/).