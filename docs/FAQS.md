> What about bvh-trees / octrees?

There are some sister libraries covering alternative tree types (but they have not been made public jet, ask me if you have any specific interest in that regard).  
See [bvh3](https://github.com/karurochori/bvh3) and [oc3](https://github.com/karurochori/oc3).  

I decided to ship them as separate libraries as their public interface cannot 100% overlap, but the overall design principles and structures are preserved.


> How do I run the benchmarks? Can I trust your claim?

Never, always check, and ideally bring your own benchmarks.  
That being said:

```sh
xmake f -m release --with_evaluation=y   # Gates the heavy dependencies
xmake run fetch-datasets                 # Optional: real clouds -> ./datasets/
xmake run benchmarks.comparative         # Single pass for 1-NN and 10-NN
```

`--with_demo=y` is needed if you also want to link nanoflann for the comparative tests.

`fetch-datasets` is an xmake target, so it only exists after the configure step. It downloads `bunny.ply`, `dragon.ply`, `cities.xyz` and `autzen.laz` into `./datasets/`, skips files already present, retries only the missing ones on the next run, and falls back to the Georgia Tech mirror if the Stanford graphics host is unreachable. The benchmark reads `./datasets` by default; pass `--dir=PATH` to use another folder. Synthetic clouds are generated on the fly, so they run even if you skip the download. The same download also provides the Autzen LiDAR scan used by the [stadium demo](../README.md#autzen-stadium-lidar).

Every batch measures build time and k-NN throughput under two query patterns, validated against brute force search:

- `bbox-volume`: queries uniform inside the cloud bounding box;
- `on-cloud`: queries sampled from the cloud itself with ~0.2% jitter, like very close to the original points.

Four configurations are compared per cloud, spanning {full-query, fast-query} x {basic split, bboxes}.  
Rows stream into `kd3_datasets_report.csv` and a Plotly comparison graph (`kd3_comparative_report.html`) is written next to the built binaries.

The comparative benchmark and the `sweep` target both use the scalar `KdTree` query path. The custom SIMD `KdTreeViewSIMD` is not part of those reports; it is exercised by `simd-float-micro`, `simd-fixed-micro`, `ray-micro`, and `leafscenes`.

You can check those I got on one of my workstations [here](../assets/results/5950X).

