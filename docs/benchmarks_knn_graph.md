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
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.44       640.66       652.10       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.44     6_157.01     6_168.45       1.0000          1.0000            1.0000        18.31
NNDescent-k:auto-nt4-e:auto-dp0 (query)                1_659.74        38.10     1_697.84       0.9830          1.0056            1.0000        74.66
NNDescent-k:auto-nt4-dp0 (self)                        1_659.74       307.26     1_967.00       0.9998          1.0000            1.0000        74.66
NNDescent-k:auto-nt4-dp0 (extract)                     1_659.74         4.39     1_664.13       0.9997          1.0000            1.0000        74.66
NNDescent-k:auto-nt8-e:auto-dp0 (query)                1_447.61        36.50     1_484.10       0.9830          1.0056            1.0000        79.50
NNDescent-k:auto-nt8-dp0 (self)                        1_447.61       301.93     1_749.53       0.9998          1.0000            1.0000        79.50
NNDescent-k:auto-nt8-dp0 (extract)                     1_447.61         2.88     1_450.49       0.9997          1.0000            1.0000        79.50
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)              1_461.16        23.55     1_484.71       0.9761          1.0072            1.0000        98.93
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)              1_461.16        68.96     1_530.12       0.9893          1.0041            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)            1_461.16        37.49     1_498.65       0.9830          1.0056            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0 (self)                    1_461.16       313.52     1_774.67       0.9999          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0 (extract)                 1_461.16         2.75     1_463.91       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)         1_562.71        54.19     1_616.90       0.9994          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.25 (self)                 1_562.71       451.56     2_014.27       0.9997          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.25 (extract)              1_562.71         2.62     1_565.33       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)          1_511.53        55.97     1_567.50       0.9996          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.5 (self)                  1_511.53       474.42     1_985.96       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.5 (extract)               1_511.53         2.56     1_514.09       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)            1_495.88        59.14     1_555.02       0.9997          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp1 (self)                    1_495.88       511.70     2_007.58       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp1 (extract)                 1_495.88         2.73     1_498.60       0.9998          1.0000            1.0000        98.93
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>CPU NN-Descent - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.11       642.68       653.79       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.11     6_233.92     6_245.04       1.0000          1.0000            1.0000        18.31
NNDescent-k:auto-nt4-e:auto-dp0 (query)                  897.34        30.71       928.05       0.9979          1.0005            1.0000        74.63
NNDescent-k:auto-nt4-dp0 (self)                          897.34       216.15     1_113.49       1.0000          1.0000            1.0000        74.63
NNDescent-k:auto-nt4-dp0 (extract)                       897.34         4.89       902.23       1.0000          1.0000            1.0000        74.63
NNDescent-k:auto-nt8-e:auto-dp0 (query)                  783.57        28.51       812.08       0.9979          1.0005            1.0000        79.46
NNDescent-k:auto-nt8-dp0 (self)                          783.57       207.45       991.03       1.0000          1.0000            1.0000        79.46
NNDescent-k:auto-nt8-dp0 (extract)                       783.57         3.03       786.61       1.0000          1.0000            1.0000        79.46
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)                707.46        21.19       728.64       0.9962          1.0008            1.0000        98.73
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)                707.46        38.98       746.44       0.9988          1.0004            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)              707.46        28.15       735.60       0.9979          1.0005            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0 (self)                      707.46       214.23       921.69       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0 (extract)                   707.46         3.47       710.92       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)           893.08        32.27       925.36       0.9998          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.25 (self)                   893.08       244.13     1_137.21       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.25 (extract)                893.08         2.86       895.95       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)            858.16        30.14       888.30       0.9998          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.5 (self)                    858.16       220.79     1_078.96       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.5 (extract)                 858.16         2.83       860.99       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)              818.02        30.95       848.97       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp1 (self)                      818.02       220.58     1_038.60       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp1 (extract)                   818.02         2.58       820.60       1.0000          1.0000            1.0000        98.73
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>CPU NN-Descent - Euclidean (NN embeddings; 128 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        49.96     1_237.25     1_287.21       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         49.96    12_298.64    12_348.60       1.0000          1.0000            1.0000        73.24
NNDescent-k:auto-nt4-e:auto-dp0 (query)                1_423.27        35.11     1_458.39       0.9999          1.0000            1.0000       135.30
NNDescent-k:auto-nt4-dp0 (self)                        1_423.27       179.82     1_603.09       1.0000          1.0000            1.0000       135.30
NNDescent-k:auto-nt4-dp0 (extract)                     1_423.27         4.87     1_428.15       0.9999          1.0000            1.0000       135.30
NNDescent-k:auto-nt8-e:auto-dp0 (query)                1_274.97        33.83     1_308.80       0.9999          1.0000            1.0000       145.90
NNDescent-k:auto-nt8-dp0 (self)                        1_274.97       182.06     1_457.03       1.0000          1.0000            1.0000       145.90
NNDescent-k:auto-nt8-dp0 (extract)                     1_274.97         3.60     1_278.56       1.0000          1.0000            1.0000       145.90
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)              1_326.50        29.93     1_356.43       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)              1_326.50        36.71     1_363.21       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)            1_326.50        33.83     1_360.34       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0 (self)                    1_326.50       177.88     1_504.38       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0 (extract)                 1_326.50         3.36     1_329.86       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)         1_505.96        33.96     1_539.91       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.25 (self)                 1_505.96       187.97     1_693.92       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.25 (extract)              1_505.96         3.46     1_509.42       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)          1_456.92        33.91     1_490.83       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.5 (self)                  1_456.92       179.66     1_636.58       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.5 (extract)               1_456.92         2.85     1_459.77       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)            1_449.36        34.44     1_483.81       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp1 (self)                    1_449.36       180.68     1_630.04       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp1 (extract)                 1_449.36         2.80     1_452.16       1.0000          1.0000            1.0000       188.18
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
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 250k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             19.59     4_126.13     4_145.71       1.0000          1.0000            1.0000        61.04
CPU-NNDescent (k=15)                                     630.32         0.00       630.32       0.9968          1.0002            1.0000        30.52
GPU-kNN bk=1x refine=0                                   607.65         0.00       607.65       0.9824          1.0015            1.0000        30.52
GPU-kNN bk=1x refine=1                                   454.65         0.00       454.65       0.9868          1.0011            1.0000        30.52
GPU-kNN bk=1x refine=2                                   423.95         0.00       423.95       0.9871          1.0011            1.0000        30.52
GPU-kNN bk=2x refine=0                                   785.70         0.00       785.70       0.9991          1.0001            1.0000        30.52
GPU-kNN bk=2x refine=1                                   745.96         0.00       745.96       0.9996          1.0000            1.0000        30.52
GPU-kNN bk=2x refine=2                                   797.27         0.00       797.27       0.9996          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=0                                 1_144.89         0.00     1_144.89       0.9994          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=1                                 1_193.78         0.00     1_193.78       0.9999          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=2                                 1_338.53         0.00     1_338.53       0.9999          1.0000            1.0000        30.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (250k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 250k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             53.12     6_700.65     6_753.78       1.0000          1.0000            1.0000       122.07
CPU-NNDescent (k=15)                                     847.26         0.00       847.26       0.9967          1.0002            1.0000        30.52
GPU-kNN bk=1x refine=0                                   854.88         0.00       854.88       0.9823          1.0015            1.0000        30.52
GPU-kNN bk=1x refine=1                                   745.30         0.00       745.30       0.9866          1.0011            1.0000        30.52
GPU-kNN bk=1x refine=2                                   723.71         0.00       723.71       0.9869          1.0011            1.0000        30.52
GPU-kNN bk=2x refine=0                                 1_115.90         0.00     1_115.90       0.9991          1.0001            1.0000        30.52
GPU-kNN bk=2x refine=1                                 1_199.37         0.00     1_199.37       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=2x refine=2                                 1_331.59         0.00     1_331.59       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=0                                 1_804.57         0.00     1_804.57       0.9994          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=1                                 2_068.14         0.00     2_068.14       0.9999          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=2                                 2_384.11         0.00     2_384.11       0.9999          1.0000            1.0000        30.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (500k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 500k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             52.80    14_739.64    14_792.45       1.0000          1.0000            1.0000       122.07
CPU-NNDescent (k=15)                                   1_481.73         0.00     1_481.73       0.9962          1.0002            1.0000        61.04
GPU-kNN bk=1x refine=0                                   998.65         0.00       998.65       0.9737          1.0023            1.0000        61.04
GPU-kNN bk=1x refine=1                                   905.74         0.00       905.74       0.9793          1.0017            1.0000        61.04
GPU-kNN bk=1x refine=2                                   920.66         0.00       920.66       0.9798          1.0017            1.0000        61.04
GPU-kNN bk=2x refine=0                                 1_358.95         0.00     1_358.95       0.9986          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=1                                 1_473.83         0.00     1_473.83       0.9992          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=2                                 1_643.37         0.00     1_643.37       0.9992          1.0001            1.0000        61.04
GPU-kNN bk=3x refine=0                                 2_251.06         0.00     2_251.06       0.9993          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=1                                 2_566.50         0.00     2_566.50       0.9999          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=2                                 2_915.47         0.00     2_915.47       0.9999          1.0000            1.0000        61.04
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (500k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 500k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            138.32    25_255.78    25_394.10       1.0000          1.0000            1.0000       244.14
CPU-NNDescent (k=15)                                   2_074.80         0.00     2_074.80       0.9962          1.0002            1.0000        61.04
GPU-kNN bk=1x refine=0                                 1_598.25         0.00     1_598.25       0.9731          1.0023            1.0000        61.04
GPU-kNN bk=1x refine=1                                 1_548.35         0.00     1_548.35       0.9787          1.0018            1.0000        61.04
GPU-kNN bk=1x refine=2                                 1_572.69         0.00     1_572.69       0.9792          1.0017            1.0000        61.04
GPU-kNN bk=2x refine=0                                 2_159.75         0.00     2_159.75       0.9986          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=1                                 2_471.93         0.00     2_471.93       0.9992          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=2                                 2_816.17         0.00     2_816.17       0.9992          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=0                                 3_844.12         0.00     3_844.12       0.9993          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=1                                 4_554.18         0.00     4_554.18       0.9999          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=2                                 5_274.50         0.00     5_274.50       0.9999          1.0000            1.0000        61.04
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
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 1000k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            114.20    56_594.86    56_709.05       1.0000          1.0000            1.0000       244.14
CPU-NNDescent (k=15)                                   3_742.96         0.00     3_742.96       0.9963          1.0002            1.0000       122.07
GPU-kNN bk=1x refine=0                                 2_023.55         0.00     2_023.55       0.9623          1.0034            1.0000       122.07
GPU-kNN bk=1x refine=1                                 1_934.59         0.00     1_934.59       0.9694          1.0027            1.0000       122.07
GPU-kNN bk=1x refine=2                                 1_921.83         0.00     1_921.83       0.9701          1.0026            1.0000       122.07
GPU-kNN bk=2x refine=0                                 2_762.46         0.00     2_762.46       0.9979          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=1                                 3_063.30         0.00     3_063.30       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=2                                 3_370.19         0.00     3_370.19       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=0                                 4_674.92         0.00     4_674.92       0.9992          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=1                                 5_339.18         0.00     5_339.18       0.9998          1.0000            1.0000       122.07
GPU-kNN bk=3x refine=2                                 6_082.73         0.00     6_082.73       0.9998          1.0000            1.0000       122.07
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (1m samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 1000k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            298.93    99_019.33    99_318.26       1.0000          1.0000            1.0000       488.28
CPU-NNDescent (k=15)                                   5_409.72         0.00     5_409.72       0.9962          1.0002            1.0000       122.07
GPU-kNN bk=1x refine=0                                 3_405.08         0.00     3_405.08       0.9620          1.0034            1.0000       122.07
GPU-kNN bk=1x refine=1                                 3_380.76         0.00     3_380.76       0.9691          1.0027            1.0000       122.07
GPU-kNN bk=1x refine=2                                 3_434.28         0.00     3_434.28       0.9698          1.0026            1.0000       122.07
GPU-kNN bk=2x refine=0                                 4_730.19         0.00     4_730.19       0.9979          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=1                                 5_493.05         0.00     5_493.05       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=2                                 6_245.71         0.00     6_245.71       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=0                                 8_621.12         0.00     8_621.12       0.9992          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=1                                10_034.12         0.00    10_034.12       0.9998          1.0000            1.0000       122.07
GPU-kNN bk=3x refine=2                                11_559.95         0.00    11_559.95       0.9998          1.0000            1.0000       122.07
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (2.5m samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 2500k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            289.17   361_159.81   361_448.98       1.0000          1.0000            1.0000       610.35
CPU-NNDescent (k=15)                                  11_477.67         0.00    11_477.67       0.9943          1.0004            1.0000       305.18
GPU-kNN bk=1x refine=0                                 5_389.11         0.00     5_389.11       0.9415          1.0057            1.0000       305.18
GPU-kNN bk=1x refine=1                                 5_539.99         0.00     5_539.99       0.9510          1.0046            1.0000       305.18
GPU-kNN bk=1x refine=2                                 5_700.19         0.00     5_700.19       0.9523          1.0044            1.0000       305.18
GPU-kNN bk=2x refine=0                                 7_783.21         0.00     7_783.21       0.9965          1.0002            1.0000       305.18
GPU-kNN bk=2x refine=1                                 8_639.33         0.00     8_639.33       0.9976          1.0002            1.0000       305.18
GPU-kNN bk=2x refine=2                                 9_461.03         0.00     9_461.03       0.9977          1.0002            1.0000       305.18
GPU-kNN bk=3x refine=0                                12_816.95         0.00    12_816.95       0.9989          1.0001            1.0000       305.18
GPU-kNN bk=3x refine=1                                14_727.13         0.00    14_727.13       0.9996          1.0000            1.0000       305.18
GPU-kNN bk=3x refine=2                                16_664.49         0.00    16_664.49       0.9997          1.0000            1.0000       305.18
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
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
===================================================================================================================
Benchmark: 250k samples, 32D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -         667.99       0.9957        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=1)            1         493.43       0.9956        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=2)            2        1091.91       0.9995        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=4)            4        1058.94       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=8)            8        1066.11       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=16)          16        1174.35       0.9993        3_750_000 / 3_750_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Clustered GPU NN-Descent (250k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
===================================================================================================================
Benchmark: 250k samples, 64D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -         995.72       0.9955        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=1)            1         815.33       0.9955        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=2)            2        1598.08       0.9995        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=4)            4        1607.93       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=8)            8        1680.67       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=16)          16        1788.14       0.9993        3_750_000 / 3_750_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Clustered GPU NN-Descent (500k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
===================================================================================================================
Benchmark: 500k samples, 32D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -        1242.78       0.9932        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=1)            1        1044.12       0.9931        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=2)            2        2070.44       0.9991        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=4)            4        2149.91       0.9988        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=8)            8        2076.84       0.9989        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=16)          16        2128.06       0.9989        7_500_000 / 7_500_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
*The GPU backend was the `wgpu` backend.*
