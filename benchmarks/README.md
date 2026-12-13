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
