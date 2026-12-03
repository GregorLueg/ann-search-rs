## Self-kNN graph benchmarks

Every index in this crate can produce a full self-kNN graph by querying itself,
but a handful build one as a by-product of construction and can hand it back
without a search pass at all. That is the cheap path, and it is what downstream
single-cell work (BBKNN, MNN, UMAP, Leiden) actually wants. This page collects
those paths and the searched ones they compete against.

```bash
# CPU NN-Descent: build, self-beam and raw extract in one table
cargo run --example gridsearch_nndescent --release

# GPU NN-Descent: the raw kNN graph across build_k and refinement
cargo run --example knn_comparison_gpu --features gpu --release

# Clustered GPU NN-Descent: cluster-count sweep for datasets past the binding limit
cargo run --example gridsearch_clustered_nndescent --features gpu --release
```

## Table of Contents

- [The three paths](#the-three-paths)
- [CPU NN-Descent](#cpu-nn-descent)
- [GPU NN-Descent](#gpu-nn-descent)
- [Scaling to millions of points](#scaling-to-millions-of-points)
- [Clustered GPU NN-Descent](#clustered-gpu-nn-descent)

### The three paths

| Path | API | Mechanism |
|---|---|---|
| **Extract** | `extract_nndescent_knn`, `extract_nndescent_knn_gpu`, `extract_knn_graph_gpu` | Reshapes the graph the descent already built. No search runs. |
| **Self-beam** | `query_nndescent_self`, `query_nndescent_index_gpu_self` | Beam search over the graph for every point in the index. |
| **Any other index** | `query_*_self` | The index's own self-query fast path. Costs a full search. |

Extract rows can come back shorter than `k` where the descent never filled a
row, which the search-based paths never produce. The extract path is also
capped by the build-time degree, so asking for more neighbours than the graph
holds gets you what it has.

All three extract functions take `include_self`. A kNN graph stores no `i -> i`
edge, but every `query_*_self` and any exhaustive ground truth counts a point as
its own nearest neighbour at distance zero. Set the flag to compare like for
like; leave it unset for a graph of true neighbours only. `k` is the total row
length either way, so the self-edge takes a slot rather than being added on top.

`build_knn_graph_gpu` and `build_clustered_knn_graph_gpu` are the slim
counterparts: they return a bare `KnnGraphGpu` with no query functions at all,
for NSG feeders and raw-kNN consumers. `extract_knn_graph_gpu` is the way out of
one.

### CPU NN-Descent

A random-projection forest seeds the graph by joining every leaf exhaustively,
then local joins over neighbours-of-neighbours refine it until the improving
fraction drops below `delta`. Three rows per configuration: `(query)` against held-out data,
`(self)` for the full self-kNN via beam search, and `(extract)` for the descent
graph as-is. The gap between `(self)` and `(extract)` is exactly what the beam
search buys on top of the graph.

The `(extract)` row is taken with `include_self`, so the trivial self-edge is
back before scoring. Without it the row would lose a flat `1/k` against every
other row and every other gridsearch.

**Tunable parameters:** see
[the standard benchmarks](benchmarks_standard.md#nndescent). The one that
matters most here is the graph degree `k`, which is the ceiling on what
`(extract)` can return.

<details>
<summary><b>CPU NN-Descent - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-20-g14eab34), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.21       654.43       665.63       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.21     6_444.84     6_456.04       1.0000          1.0000            1.0000        18.31
NNDescent-k:auto-nt4-e:auto-dp0 (query)                1_798.79        38.75     1_837.54       0.9830          1.0056            1.0000        74.66
NNDescent-k:auto-nt4-dp0 (self)                        1_798.79       322.17     2_120.96       0.9998          1.0000            1.0000        74.66
NNDescent-k:auto-nt4-dp0 (extract)                     1_798.79         3.74     1_802.52       0.9997          1.0000            1.0000        74.66
NNDescent-k:auto-nt8-e:auto-dp0 (query)                1_429.12        39.22     1_468.34       0.9830          1.0056            1.0000        79.50
NNDescent-k:auto-nt8-dp0 (self)                        1_429.12       320.31     1_749.42       0.9998          1.0000            1.0000        79.50
NNDescent-k:auto-nt8-dp0 (extract)                     1_429.12         2.89     1_432.00       0.9997          1.0000            1.0000        79.50
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)              1_467.75        22.80     1_490.55       0.9761          1.0072            1.0000        98.93
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)              1_467.75        61.66     1_529.42       0.9893          1.0041            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)            1_467.75        38.90     1_506.65       0.9830          1.0056            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0 (self)                    1_467.75       319.41     1_787.16       0.9999          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0 (extract)                 1_467.75         2.81     1_470.56       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)         1_595.27        53.34     1_648.61       0.9994          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.25 (self)                 1_595.27       453.78     2_049.05       0.9997          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.25 (extract)              1_595.27         2.76     1_598.03       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)          1_574.16        60.16     1_634.32       0.9996          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.5 (self)                  1_574.16       500.71     2_074.86       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.5 (extract)               1_574.16         3.12     1_577.28       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)            1_588.44        64.82     1_653.26       0.9997          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp1 (self)                    1_588.44       547.49     2_135.93       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp1 (extract)                 1_588.44         2.70     1_591.14       0.9998          1.0000            1.0000        98.93
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>CPU NN-Descent - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-20-g14eab34), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        12.27       683.20       695.46       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         12.27     6_792.50     6_804.76       1.0000          1.0000            1.0000        18.31
NNDescent-k:auto-nt4-e:auto-dp0 (query)                  918.87        32.20       951.06       0.9979          1.0005            1.0000        74.63
NNDescent-k:auto-nt4-dp0 (self)                          918.87       213.43     1_132.30       1.0000          1.0000            1.0000        74.63
NNDescent-k:auto-nt4-dp0 (extract)                       918.87         6.28       925.15       1.0000          1.0000            1.0000        74.63
NNDescent-k:auto-nt8-e:auto-dp0 (query)                  794.51        29.47       823.98       0.9979          1.0005            1.0000        79.46
NNDescent-k:auto-nt8-dp0 (self)                          794.51       209.53     1_004.04       1.0000          1.0000            1.0000        79.46
NNDescent-k:auto-nt8-dp0 (extract)                       794.51         4.13       798.64       1.0000          1.0000            1.0000        79.46
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)                717.44        22.21       739.65       0.9962          1.0008            1.0000        98.73
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)                717.44        39.04       756.48       0.9988          1.0004            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)              717.44        28.51       745.95       0.9979          1.0005            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0 (self)                      717.44       211.78       929.22       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0 (extract)                   717.44         3.27       720.71       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)           850.43        30.38       880.81       0.9998          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.25 (self)                   850.43       221.36     1_071.79       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.25 (extract)                850.43         3.23       853.66       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)            850.05        30.93       880.98       0.9998          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.5 (self)                    850.05       223.28     1_073.33       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.5 (extract)                 850.05         2.67       852.72       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)              822.74        31.05       853.78       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp1 (self)                      822.74       227.17     1_049.90       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp1 (extract)                   822.74         3.13       825.86       1.0000          1.0000            1.0000        98.73
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>CPU NN-Descent - Euclidean (NN embeddings; 128 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-20-g14eab34), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        49.18     1_241.48     1_290.66       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         49.18    12_398.50    12_447.68       1.0000          1.0000            1.0000        73.24
NNDescent-k:auto-nt4-e:auto-dp0 (query)                1_444.17        35.11     1_479.28       0.9999          1.0000            1.0000       135.30
NNDescent-k:auto-nt4-dp0 (self)                        1_444.17       182.96     1_627.13       1.0000          1.0000            1.0000       135.30
NNDescent-k:auto-nt4-dp0 (extract)                     1_444.17         4.38     1_448.55       0.9999          1.0000            1.0000       135.30
NNDescent-k:auto-nt8-e:auto-dp0 (query)                1_274.06        33.98     1_308.04       0.9999          1.0000            1.0000       145.90
NNDescent-k:auto-nt8-dp0 (self)                        1_274.06       180.56     1_454.63       1.0000          1.0000            1.0000       145.90
NNDescent-k:auto-nt8-dp0 (extract)                     1_274.06         3.40     1_277.46       1.0000          1.0000            1.0000       145.90
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)              1_309.09        30.48     1_339.56       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)              1_309.09        38.07     1_347.15       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)            1_309.09        32.86     1_341.95       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0 (self)                    1_309.09       177.39     1_486.48       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0 (extract)                 1_309.09         2.63     1_311.72       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)         1_514.40        35.35     1_549.75       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.25 (self)                 1_514.40       185.34     1_699.73       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.25 (extract)              1_514.40         3.32     1_517.72       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)          1_498.75        33.89     1_532.64       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.5 (self)                  1_498.75       182.36     1_681.11       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.5 (extract)               1_498.75         2.68     1_501.43       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)            1_464.43        33.64     1_498.06       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp1 (self)                    1_464.43       192.56     1_656.99       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp1 (extract)                 1_464.43         2.56     1_466.98       1.0000          1.0000            1.0000       188.18
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### GPU NN-Descent

The same algorithm with the local join on the GPU. `build_knn_graph_gpu` runs
the descent and stops there: no CAGRA rank-prune, no reverse-merge, no second
graph copy in memory. `extract_knn_graph_gpu` reshapes what comes out. The sweep
varies `build_k` (the internal working degree, as a multiple of `k`) and
`refine_knn` (2-hop refinement sweeps after convergence), with a CPU NN-Descent
row and a GPU exhaustive ground truth for reference.

Dimensions are kept deliberately low here to mimic single-cell embeddings.

As in the CPU section, the extract rows put the trivial self-edge back before
scoring. The GPU graph stores non-self neighbours only, so without the fix-up
every row here would lose a flat `1/k` against the ground truth and the numbers
would say nothing about the graph.

Where the GPU descent does genuinely differ from the CPU one: the forest
initialisation also joins leaves but runs fewer trees and keeps a capped number
of leaf proposals per point, reverse edges are capped at `build_k` per node, and proposals past
`MAX_PROPOSALS = 128` per node per iteration are dropped in arrival order.
`refine_knn` is the knob that buys those back.

**Tunable parameters:**

- *`build_k`*: Internal NN-Descent working degree, defaults to `1.5 * k`. A
  wider degree gives the descent more room to improve, at linear build cost.
- *`refine_knn`*: 2-hop refinement sweeps after convergence. Each sweep
  evaluates all neighbours-of-neighbours and merges improvements.
- *`n_trees`*: Random-partition trees for the forest initialisation. Defaults to
  `5 + n^0.25`, capped at 20.
- *`delta`*: Convergence threshold on the improving fraction.

<details>
<summary><b>kNN generation (250k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-38-g4bc6780), run on 2026-11-16
=====================================================================================================================================================
Benchmark: 250k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             25.80     4_149.98     4_175.78       1.0000          1.0000            1.0000        61.04
CPU-NNDescent (k=15)                                     687.73         0.00       687.73       0.9968          1.0002            1.0000        30.52
GPU-kNN bk=1x refine=0                                   622.52         0.00       622.52       0.9825          1.0015            1.0000        30.52
GPU-kNN bk=1x refine=1                                   433.98         0.00       433.98       0.9868          1.0011            1.0000        30.52
GPU-kNN bk=1x refine=2                                   410.06         0.00       410.06       0.9871          1.0011            1.0000        30.52
GPU-kNN bk=2x refine=0                                   775.72         0.00       775.72       0.9991          1.0001            1.0000        30.52
GPU-kNN bk=2x refine=1                                   729.85         0.00       729.85       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=2x refine=2                                   788.73         0.00       788.73       0.9996          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=0                                 1_123.31         0.00     1_123.31       0.9994          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=1                                 1_183.71         0.00     1_183.71       0.9999          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=2                                 1_321.67         0.00     1_321.67       0.9999          1.0000            1.0000        30.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (250k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-38-g4bc6780), run on 2026-11-16
=====================================================================================================================================================
Benchmark: 250k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             58.51     6_694.56     6_753.07       1.0000          1.0000            1.0000       122.07
CPU-NNDescent (k=15)                                     911.46         0.00       911.46       0.9967          1.0002            1.0000        30.52
GPU-kNN bk=1x refine=0                                   860.87         0.00       860.87       0.9822          1.0015            1.0000        30.52
GPU-kNN bk=1x refine=1                                   705.09         0.00       705.09       0.9865          1.0011            1.0000        30.52
GPU-kNN bk=1x refine=2                                   694.78         0.00       694.78       0.9868          1.0011            1.0000        30.52
GPU-kNN bk=2x refine=0                                 1_134.50         0.00     1_134.50       0.9991          1.0001            1.0000        30.52
GPU-kNN bk=2x refine=1                                 1_178.87         0.00     1_178.87       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=2x refine=2                                 1_318.33         0.00     1_318.33       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=0                                 1_773.98         0.00     1_773.98       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=1                                 2_089.95         0.00     2_089.95       0.9999          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=2                                 2_369.22         0.00     2_369.22       0.9999          1.0000            1.0000        30.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (500k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-38-g4bc6780), run on 2026-11-16
=====================================================================================================================================================
Benchmark: 500k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             58.37    14_748.84    14_807.21       1.0000          1.0000            1.0000       122.07
CPU-NNDescent (k=15)                                   1_601.75         0.00     1_601.75       0.9962          1.0002            1.0000        61.04
GPU-kNN bk=1x refine=0                                   973.31         0.00       973.31       0.9737          1.0023            1.0000        61.04
GPU-kNN bk=1x refine=1                                   868.58         0.00       868.58       0.9793          1.0018            1.0000        61.04
GPU-kNN bk=1x refine=2                                   881.33         0.00       881.33       0.9798          1.0017            1.0000        61.04
GPU-kNN bk=2x refine=0                                 1_310.18         0.00     1_310.18       0.9986          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=1                                 1_452.35         0.00     1_452.35       0.9992          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=2                                 1_611.36         0.00     1_611.36       0.9992          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=0                                 2_202.91         0.00     2_202.91       0.9993          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=1                                 2_525.09         0.00     2_525.09       0.9999          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=2                                 2_892.03         0.00     2_892.03       0.9999          1.0000            1.0000        61.04
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (500k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-38-g4bc6780), run on 2026-11-16
=====================================================================================================================================================
Benchmark: 500k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            149.09    25_224.60    25_373.68       1.0000          1.0000            1.0000       244.14
CPU-NNDescent (k=15)                                   2_254.70         0.00     2_254.70       0.9962          1.0002            1.0000        61.04
GPU-kNN bk=1x refine=0                                 1_541.88         0.00     1_541.88       0.9730          1.0023            1.0000        61.04
GPU-kNN bk=1x refine=1                                 1_497.61         0.00     1_497.61       0.9787          1.0018            1.0000        61.04
GPU-kNN bk=1x refine=2                                 1_527.12         0.00     1_527.12       0.9792          1.0017            1.0000        61.04
GPU-kNN bk=2x refine=0                                 2_103.86         0.00     2_103.86       0.9986          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=1                                 2_404.32         0.00     2_404.32       0.9992          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=2                                 2_741.23         0.00     2_741.23       0.9992          1.0001            1.0000        61.04
GPU-kNN bk=3x refine=0                                 3_869.75         0.00     3_869.75       0.9993          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=1                                 4_680.56         0.00     4_680.56       0.9999          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=2                                 5_334.06         0.00     5_334.06       0.9999          1.0000            1.0000        61.04
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Scaling to millions of points

Same benchmark, more data. Note the synthetic data here is contrived: the Annoy
initialisation on the CPU side is already close to right, so the CPU descent has
little left to refine. On real data it has to work considerably harder, and the
gap widens accordingly.

<details>
<summary><b>kNN generation (1m samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-38-g4bc6780), run on 2026-11-16
=====================================================================================================================================================
Benchmark: 1000k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            120.64    58_443.28    58_563.93       1.0000          1.0000            1.0000       244.14
CPU-NNDescent (k=15)                                   4_267.51         0.00     4_267.51       0.9963          1.0002            1.0000       122.07
GPU-kNN bk=1x refine=0                                 1_982.82         0.00     1_982.82       0.9623          1.0034            1.0000       122.07
GPU-kNN bk=1x refine=1                                 1_857.86         0.00     1_857.86       0.9694          1.0027            1.0000       122.07
GPU-kNN bk=1x refine=2                                 1_885.72         0.00     1_885.72       0.9701          1.0026            1.0000       122.07
GPU-kNN bk=2x refine=0                                 2_806.32         0.00     2_806.32       0.9979          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=1                                 3_231.32         0.00     3_231.32       0.9986          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=2                                 3_319.24         0.00     3_319.24       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=0                                 4_558.38         0.00     4_558.38       0.9992          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=1                                 5_239.53         0.00     5_239.53       0.9998          1.0000            1.0000       122.07
GPU-kNN bk=3x refine=2                                 5_968.42         0.00     5_968.42       0.9998          1.0000            1.0000       122.07
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (1m samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-38-g4bc6780), run on 2026-11-16
=====================================================================================================================================================
Benchmark: 1000k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            311.91    98_705.40    99_017.30       1.0000          1.0000            1.0000       488.28
CPU-NNDescent (k=15)                                   5_449.69         0.00     5_449.69       0.9962          1.0002            1.0000       122.07
GPU-kNN bk=1x refine=0                                 3_110.65         0.00     3_110.65       0.9620          1.0034            1.0000       122.07
GPU-kNN bk=1x refine=1                                 3_094.10         0.00     3_094.10       0.9691          1.0027            1.0000       122.07
GPU-kNN bk=1x refine=2                                 3_146.77         0.00     3_146.77       0.9698          1.0026            1.0000       122.07
GPU-kNN bk=2x refine=0                                 4_370.47         0.00     4_370.47       0.9979          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=1                                 5_025.39         0.00     5_025.39       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=2                                 5_659.71         0.00     5_659.71       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=0                                 7_904.51         0.00     7_904.51       0.9992          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=1                                 9_363.99         0.00     9_363.99       0.9998          1.0000            1.0000       122.07
GPU-kNN bk=3x refine=2                                10_862.34         0.00    10_862.34       0.9998          1.0000            1.0000       122.07
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (2.5m samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-38-g4bc6780), run on 2026-11-16
=====================================================================================================================================================
Benchmark: 2500k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            289.87   346_840.63   347_130.50       1.0000          1.0000            1.0000       610.35
CPU-NNDescent (k=15)                                  11_129.02         0.00    11_129.02       0.9943          1.0004            1.0000       305.18
GPU-kNN bk=1x refine=0                                 4_932.69         0.00     4_932.69       0.9415          1.0057            1.0000       305.18
GPU-kNN bk=1x refine=1                                 4_903.45         0.00     4_903.45       0.9510          1.0046            1.0000       305.18
GPU-kNN bk=1x refine=2                                 5_013.75         0.00     5_013.75       0.9523          1.0044            1.0000       305.18
GPU-kNN bk=2x refine=0                                 7_269.19         0.00     7_269.19       0.9965          1.0002            1.0000       305.18
GPU-kNN bk=2x refine=1                                 8_033.60         0.00     8_033.60       0.9976          1.0002            1.0000       305.18
GPU-kNN bk=2x refine=2                                 8_900.04         0.00     8_900.04       0.9977          1.0002            1.0000       305.18
GPU-kNN bk=3x refine=0                                12_056.01         0.00    12_056.01       0.9989          1.0001            1.0000       305.18
GPU-kNN bk=3x refine=1                                13_888.32         0.00    13_888.32       0.9996          1.0000            1.0000       305.18
GPU-kNN bk=3x refine=2                                15_764.37         0.00    15_764.37       0.9997          1.0000            1.0000       305.18
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Clustered GPU NN-Descent

The whole dataset goes onto the device as one tensor for the plain GPU path, so
it is bounded by the per-binding limit. Past that, `build_clustered_knn_graph_gpu`
runs balanced k-means on a subsample, has every point join its two nearest
clusters, runs NN-Descent per cluster against a shared client, and merges the
subgraphs on the host. The overlap is what stitches the batch boundaries back
together. `C = 1` dispatches straight to `build_knn_graph_gpu`, since the
overlap is pure cost when the data already fits.

**Tunable parameters:**

- *Cluster count (C)*: How many batches to split into. `plan_cluster_count`
  picks one from the device limits if you do not. The sweep runs 1, 2, 4, 8 and
  16, with `C = 1` as the unbatched baseline.
- *Sample fraction*: Fraction of the data used to train the batching centroids.
  10% here.
- *Assignments per point*: Clusters each point joins. Two here; one is the
  pessimistic case rather than the sane one.

Ground truth here is a CPU exhaustive self-query rather than the GPU one the
unbatched comparison uses, which is why the sizes stop lower on this table.

**Read the fill column first.** Every launch in this crate is
`launch_unchecked`, so a dispatch that busts a device limit does no work,
returns zeros and reports no error: the panic lands on a cubecl background
thread. A batched build that silently did nothing looks like a spectacular
speed-up. The timings only mean something once the fill count is at 100%.

<details>
<summary><b>Clustered GPU NN-Descent (250k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-55-gc4208e5), run on 2026-11-16
===================================================================================================================
Benchmark: 250k samples, 32D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -         535.47       0.9957        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=1)            1         451.10       0.9957        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=2)            2         927.44       0.9995        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=4)            4         974.71       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=8)            8        1001.50       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=16)          16        1098.29       0.9993        3_750_000 / 3_750_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Clustered GPU NN-Descent (250k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-55-gc4208e5), run on 2026-11-16
===================================================================================================================
Benchmark: 250k samples, 64D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -         821.84       0.9955        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=1)            1         720.57       0.9955        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=2)            2        1432.82       0.9995        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=4)            4        1459.23       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=8)            8        1475.14       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=16)          16        1551.38       0.9993        3_750_000 / 3_750_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Clustered GPU NN-Descent (500k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.13.0 (commit v0.12.2-55-gc4208e5), run on 2026-11-16
===================================================================================================================
Benchmark: 500k samples, 32D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -        1101.06       0.9931        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=1)            1         976.12       0.9931        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=2)            2        1976.69       0.9991        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=4)            4        1965.24       0.9988        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=8)            8        1994.25       0.9989        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=16)          16        2145.64       0.9989        7_500_000 / 7_500_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
*The GPU backend was the `wgpu` backend.*
