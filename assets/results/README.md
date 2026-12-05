# Benchmark result sets

Expected standard files per CPU:

- `kd3_sweep_report.html` + leaf-size sweep log/data
- `kd3_comparative_report.html`
- `kd3_relative_report.html`
- `kd3_datasets_report.csv`
- `leafscenes-<isa>.csv`
- `README.md` with machine notes

The standard sweep/comparative reports measure the scalar `KdTree` query path.
The hand-written SIMD `KdTreeViewSIMD` is measured separately by the
`simd-float-micro`, `simd-fixed-micro`, `ray-micro`, and `leafscenes` reports.

| CPU | sweep | comparative | relative | datasets | leafscenes | SIMD micros | notes |
|---|---|---|---|---|---|---|---|
| 5950X | yes | yes | yes | yes | AVX2 only | no | Zen3 has no AVX-512, so the AVX2 file is the correct set. |
| Xeon6252 | yes | yes | yes | yes | AVX2 + AVX-512 | no | Complete for the older report set. |
| 9950X3D2 | yes | yes | yes | yes | AVX2 + AVX-512 | no | Complete for the older report set. |
| RGDS | yes | yes | yes | yes | NEON | yes | Complete current-format set, including the evaluation-suite reports. |
| 8400F | text log only | **missing** | **missing** | **missing** | **missing** | **missing** | `8400F.txt` is explicitly marked outdated; it predates the current report set. |

## Missing pieces

- **Existing x86 sets:** no `simd-float-micro.csv`, `simd-fixed-micro.csv`, or
  `ray-micro.csv`. Those benchmarks were added later and must be run on the
  corresponding machines; they cannot be generated from this machine.
- **5950X:** no AVX-512 leafscenes file by design (Zen3 lacks AVX-512).
- **8400F:** out of date and intentionally excluded from the current comparison.
