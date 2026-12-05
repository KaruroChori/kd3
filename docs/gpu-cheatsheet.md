### Quick guide

GPU rows: RTX 3090, SM clock **locked at 1950 MHz**, `iters=500`, autzen, 65,536 rays (same tree/rays for every row), median of 3 runs. CPU rows: Ryzen 9 5950X, 32 OpenMP threads, no pinning, best of 5.  
I am just providing this as reference, check your own hardware to know if a certain target is a good idea or not.  

| Path | Throughput | vs CUDA | Portability | Coverage (operations) | Speed | Use when |
|---|---:|---:|---|---|---|---|
| CUDA hand-ported kernel | ~410 Mq/s | 1.00× | 🔴 NVIDIA only | 🔴 ray only | 🏆 | You want the last drop and are already in CUDA. |
| CUDA C++ (`query.hpp` + nvcc) | ~383 Mq/s | ~0.93× | 🔴 NVIDIA only | ✅ full | ✅ | You want CUDA speed with the real header and the full operation set. |
| Vulkan (GLSL → SPIR-V) | ~175 Mq/s | ~0.43× | 🟢 Vulkan 1.2 + BDA | 🟡 limited & low-d | 🟡 | Portable GPU API; software-traversal speed is lower than CUDA here. |
| Vulkan hardware ray query (`VK_KHR_ray_query`) | ~3.1 Gq/s | ~7.6×[^1] | 🟡 Vulkan 1.2 + RT | 🔴 ray only | 🏆 | Pure ray casting on RT-capable GPUs; fastest, but ray-only and dataset-dependent (~4× on bunny). |
| clang OpenMP offload | ~326 Mq/s | ~0.80× | ✅ Portable C++ (clang 23) | ✅ full | 🟢 | You want GPU offload without a vendor API; build `-O3`, `thread_limit=256`. |
| OpenGL (GLSL) | ~141 Mq/s | ~0.34× | ✅ Very broad | 🟡 limited & low-d | 🟡 | Maximum compatibility; some GPUs will prefer it to Vulkan. |
| gcc OpenMP offload | ~16.5 Mq/s | ~0.04× | ✅ Portable C++ (gcc 16) | ✅ full | 🔴 | Correct but ~25× slower; basically don't. |
| vcc (C++ → SPIR-V) | ~16 Mq/s | ~0.04× | 🟢 SPIR-V runtime | 🟢 reduced, no predicates for `*_if` | 🔴 | Compiles, but as slow as gcc OpenMP; experimental. |
| CPU scalar (OpenMP, 32T) | ~5.8 Mq/s | ~0.014× | ✅ Portable C++ | ✅ full | 🔴 | No GPU; correctness baseline. |
| CPU SIMD (OpenMP, 32T) | ~12.7 Mq/s | ~0.031× | 🟡 Portable C++ + SIMD ISA | ✅ full | 🔴 | No GPU; ~2.2× faster than scalar, still far below a GPU. |
| SYCL | — | — | ❓ | ❓ | ❓ | Planned. |

### Notes

- **Speed:** 🏆 fastest · ✅ recommended · 🟢 good · 🟡 mid · 🔴 slow but correct · ❓ untested.
- **Portability:** ✅ broad (portable C++ / OpenGL) · 🟢 good (Vulkan / SPIR-V runtimes) · 🟡 mid (SIMD ISA or RT-capable Vulkan) · 🔴 narrow (NVIDIA only) · ❓ untested.
- **Coverage:** ✅ full (`query.hpp`, incl. `_if`) · 🟢 all but `_if` · 🟡 limited/low-dim GLSL set · 🔴 ray only · ❓ untested.

[^1] Hardware ray query is dataset-dependent: ~3.1 Gq/s on autzen (~7.6× the CUDA path) and ~2.5 Gq/s on bunny (~4×).
