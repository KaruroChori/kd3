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
- SIMD leaves are a separate tuning problem: the hand-written AVX2/AVX-512/NEON kernels can prefer a different leaf size than the scalar path, and the best value changes with the query family and the distribution. Profile the actual workload rather than assuming “longer is better”.
- use the force inlined versions of all functions if you are worried about your compiler not doing it by itself; it can boost performance up to 10% in our tests.
- if distance for the 1-NN is all you need, set `cfg_t::has_payload` to `NONE`; most functions will no longer work, but there is a meaningful improvement for the remaining specialized ones.
- set the openmp threads count (`OMP_NUM_THREADS`) for the visual demos with some breathing room for other tasks, else your basic operations get starved, unable to push frames out to the GPU.


> How to set the leaf size?

`cfg_t::leaf_size` has no single best value. Even at the same point count, the optimum depends on the query type and on how the points are distributed, specifically their intrinsic dimensionality:

- A cloud on a **surface** (points on a thin sheet, as in the raytrace demo) lets a ray meet only a handful of primitives, so **small leaves win** (best around 16–64; 256+ is clearly worse).
- A cloud that **fills a volume** makes a ray cross a long chain of leaves, so traversal dominates and **large leaves win** (best ≥64).
- Nearest-neighbour / distance queries (`query_1nn`, as used by the raymarching demo) prefer **large leaves** in both cases.

The two distributions can have identical point counts, so a synthetic volume-only benchmark does not predict surface raytracing. `benchmarks.leafscenes` sweeps both. Measure your own prototype scene before fixing a leaf size so that this choice is informed by your sampling needs.

Also, consider the optimal leaf size for CPU is not the same as for GPU (which usually prefers 1 in most tested scenarios).

> Do we have some hyper-optimized kernels to go brr?

If running on CPU, we have experimental SIMD kernels covering several common operations. At the moment we support AVX2/AVX-512 and AArch64 NEON; apologies to riscv lovers, but I do not have proper hardware to test this onto.  
By default SIMD support is disabled as it is not nearly as tested, and it can lead to regressions in some scenarios. Please, build `kd3` with `--use_custom_simd=y` to enable them, or set the proper macro guards if including the library directly.

A complete boolean map of backends, scalar types and query families is maintained in [simd-support.md](./simd-support.md).

Please, notice that the current SIMD implementation only provides optimized code for the following k-NN k values:
- AVX2: `4 ≤ k ≤ 8`
- AVX-512: `8 ≤ k ≤ 16`
- NEON: `k == 4`

Outside those ranges k-NN uses vectorized leaf distances plus a scalar heap. Profile the queries and `k` values you actually use before switching the whole application to the SIMD view.

> Ok, and what if I want to tap the real power offered by GPUs?

In this economy? Well, you will be pleased to know the core `query.hpp` if perfectly usable as a CUDA header. Yep, it goes very fast.  
Not as fast as the hardware-accelerated BVH support on a 3090, but you knew that already. Still, portability matters, and `kd3` supports several operations which would not be possible on vendor specific or vulkan's raytracing extensions.  

While more constrained, the GLSL shader itself can be trivially compiled into SPIRV and run within vulkan. With some minor runtime configuration it basically matches CUDA performance on my 3090.  
On the same card instead, OpenGL caps around 50% of the baseline.  
I want to stress this is very much platform specific. The integrated vega 8 GPU in my 3500U prefers OpenGL over Vulkan, so it is something you will have to measure if it matters to you.  

As a footnote, [vcc](https://shady-gang.github.io/vcc/) is technically supported and compiles, but its performance are stupidly bad. Pretty much as bad as OpenMP via GCC. OpenMP via Clang is better, around 3/4 of CUDA if properly configured. 

Support in SYCL has not been tested yet but will come soon.
Sadly I do not have proper AMD hardware to test or extend compatibility.

[^1]: Benchmark you system if you seek maximum powaaa! The presence of AVX2 vs AVX512 and 3D-cache do have a major impact in determining the best configuration as visible from the [sample results](../assets/results/).