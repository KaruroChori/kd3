# Performance & SIMD support map

This document is a boolean map of **when the optimized paths are expected to
help**, set against the scalar baseline. It intentionally avoids speedup
numbers; those depend on hardware and data distribution.

Legend:

- **Yes** — an optimized path is compiled and selected for this case.
- **Partial** — part of the work is vectorized, but a scalar component remains.
- **No** — the case falls back to the scalar path (still functionally correct).
- **Planned** — not implemented yet.

## 1. Single-query queries (`KdTreeView` / `KdTreeViewSIMD`)

`KdTreeViewSIMD` is enabled through the architecture-neutral
`query.simd.hpp` selector (auto-included by `query.hpp` when built with
`KD3_USE_SIMD_QUERY`, or via `xmake --use_custom_simd=y`), which picks the
AVX2/AVX-512 or NEON backend. Every unsupported case falls back to the scalar
`KdTreeView` implementation.

### 1.1 Backend capability matrix

| Backend | ISA gate | Native width | Float (`scalar=float, distance=float`) | Fixed point (`scalar=int8/int16`, signed integer `distance` >= 32-bit) |
|---|---|---:|---|---|
| AVX2 | `__AVX2__ && __FMA__` | 8 | Yes: 1-NN, distance2, kNN, ray, ray-distance, box/sphere range, filtered variants | Yes: 1-NN, distance2, kNN (range/ray/splat stay scalar) |
| AVX-512 | `__AVX512F__` | 16 | Yes: same families as AVX2; width can be clamped to 8 via `cfg.vector_width = 8` | Yes: same fixed-point families as AVX2 |
| NEON | AArch64 (`arm_neon.h`) | 4 (fixed) | Yes: same families as AVX2 | Yes: same fixed-point families as AVX2 |
| Other targets | none | — | No (scalar fallback) | No (scalar fallback) |

Notes:

- `cfg.vector_width` only clamps the single-query SIMD view width on AVX:
  `0` = native (8 AVX2 / 16 AVX-512), `8` forces the 8-wide path on AVX-512.
  NEON is always 4.
- `query_splat` / `query_splat_if` are **not** SIMD-accelerated on
  `KdTreeViewSIMD`; they always forward to the scalar view.
- With fixed-point keys, ray/splat queries are unsupported by the scalar
  implementation too unless `distance_t` is floating point.

### 1.2 Query-family map (`KdTreeViewSIMD`, float path)

| Query family | SIMD expected? | Requirement / notes |
|---|---|---|
| `query_1nn`, `query_distance2` (+ `_inline`, `_if`) | Yes | `scalar_t=float`, `distance_t=float`; 1-NN payload queries require `has_payload=INDEX`, distance2 works without payload. |
| `query_ray`, `query_ray_distance` (+ `_inline`, `_if`) | Yes | `distance_t` floating point and float path active; payload required for `query_ray`. |
| `query_knn` (+ `_inline`, `_if`) | Yes for `k == 1`; **Partial** otherwise | `k == 1` routes through the SIMD 1-NN path. Register-resident top-k: AVX2 `4 <= k <= 8`, AVX-512 `8 <= k <= 16`, NEON `k == 4`. Outside those ranges: vectorized leaf distances + scalar heap (**Partial**). Requires `has_payload=INDEX`; the register top-k path additionally requires a 4-byte integral `payload_t`. |
| `query_box*`, `query_sphere*` (visit / span / filtered) | Yes | Float path; filtered/span variants require `has_payload=INDEX` (unfiltered visitor can work without payload IDs, using the padded coordinate sentinel). |
| `query_splat*` | No | Always scalar fallback on `KdTreeViewSIMD`. |
| Filtered variants (`*_if`) | Yes where the base family is Yes/Partial | The predicate is applied after vectorized leaf distance/prefilter calculations; divergence can reduce the benefit. |

### 1.3 Query-family map (`KdTreeViewSIMD`, fixed-point path)

| Query family | SIMD expected? | Requirement / notes |
|---|---|---|
| `query_1nn`, `query_distance2` | Yes | `scalar_t=int8/int16`, signed integral `distance_t` with `sizeof(distance_t) >= 4`; payload rules as above. |
| `query_knn` | Yes for `k == 1`; **Partial** for `k > 1` | `k == 1` uses 1-NN; `k > 1` uses vectorized leaf distances + scalar heap. Requires `has_payload=INDEX`. |
| `query_ray*`, `query_splat*` | No | Fall back to scalar / unsupported for integral distances. |
| `query_box*`, `query_sphere*` | No | SIMD range kernels are float-only; falls back to scalar. |

## 2. Type and config support map

| Case | SIMD single-query (`KdTreeViewSIMD`) | Notes |
|---|---|---|
| `float` coords + `float` distances | Yes | Main optimized path. |
| `double` | No | Scalar baseline only. |
| `int8_t` / `int16_t` + signed `distance_t` >= 32-bit | Yes for 1-NN/distance2/kNN (Partial kNN) | Fixed-point SIMD kernels. |
| `int32_t` / other integers / unsigned | No | Scalar baseline. |
| `payload_t` = 4-byte integral + `has_payload=INDEX` | Yes where payload required | Required by 1-NN/ray/splat/kNN and by SIMD register top-k. |
| `payload_t` wider or `has_payload=NONE` | Partial/scalar fallback | Distance-only paths may still work without payload. |
| `has_aabb=false` | Functional, SIMD single-query still has leaf kernels | AABB is only needed by the tight box pruning paths. |
| Leaf size | SIMD leaf kernels need `leaf_size >= vector width` to use a full vector (otherwise scalar tail) | Profile the actual workload and query family. |
| Dimensions `D` | Any `D`; vectorization is across leaf points, so dimension loops are compile-time unrolled | Dimension-independent kernels. |
| `cfg.vector_width` | Clamps AVX width (0 native, 8 on AVX-512) | NEON is fixed at 4. |
| Compiler flags | Intrinsics path requires the ISA flags; scalar path needs none | Without ISA flags the SIMD view reports unavailable and falls back. |

## 3. Predictable checklist

Use this as a quick decision guide:

1. **Single-query speed:** use `KdTreeViewSIMD` with `scalar_t=float` (or
   `int8/int16` fixed-point) for 1-NN, distance2, kNN, ray/ray-distance, and
   float box/sphere range; check the k range for register top-k; `splat` stays
   scalar.
2. **C interface:** the same backend selection and restrictions apply to the
   C query entry points.
3. **AVX-512:** single-query SIMD supports the native width-16 path; width 8
   remains available via `cfg.vector_width = 8`.

See also [optimizing.md](./optimizing.md), [c-interface.md](./c-interface.md),
and the RGDS NEON notes in [assets/results/RGDS/README.md](../assets/results/RGDS/README.md).
