## Quantised indices benchmarks and parameter gridsearch

Quantised indices compress the vectors the index stores, trading recall for a
smaller memory footprint. In several cases the query gets faster too, because
integer kernels beat float ones. Below is how to run each example.

**BF16:**

```bash
cargo run --example gridsearch_bf16 --release --features quantised
```

**SQ8:**

```bash
cargo run --example gridsearch_sq8 --release --features quantised
```

**Product quantisation (PQ):**

```bash
cargo run --example gridsearch_pq --release --features quantised -- --dim 512 --data embedding --n-samples 50000
```

**Optimised product quantisation (OPQ):**

```bash
cargo run --example gridsearch_opq --release --features quantised -- --dim 512 --data embedding --n-samples 50000
```

**HNSW on SQ8 codes:**

```bash
cargo run --example gridsearch_hnsw_quantised --release --features quantised -- --dim 128 --data cell
```

**SOAR-PQ and SOAR-OPQ:**

```bash
cargo run --example gridsearch_soar_pq  --release --features quantised -- --dim 512 --data embedding --n-samples 50000
cargo run --example gridsearch_soar_opq --release --features quantised -- --dim 512 --data embedding --n-samples 50000
```

As with the other benchmarks: index build, query against a 10% subsample with
noise added, and full self-kNN generation, plus the in-memory index size. The
PQ-family runs use `"correlated"`, `"lowrank"` and `"embedding"` at higher
dimensionality with fewer samples, since that is the regime these methods are
for.

**On the distance-ratio column.** A quantised index reports the codec's
*estimate* of a distance, not the distance. Feeding that straight into the ratio
conflates two errors and can push it below 1.0, which reads as "better than
optimal" and is nothing of the sort. Every ratio here is recomputed in `f32`
from the original vectors against the neighbours the index returned, so it
measures retrieval quality alone and is directly comparable to an unquantised
index's.

## Table of Contents

- [BF16 quantisation](#bf16-ivf-and-exhaustive)
- [SQ8 quantisation](#sq8-ivf-and-exhaustive)
- [HNSW on SQ8 codes](#hnsw-on-sq8-codes)
- [ZoomSQ8 for big-N, low-D data](#zoomsq8-ivf-and-hnsw)
- [Product quantisation](#product-quantisation-exhaustive-and-ivf)
- [Optimised product quantisation](#optimised-product-quantisation-exhaustive-and-ivf)
- [SOAR-PQ and SOAR-OPQ](#soar-pq-and-soar-opq)

### BF16 (IVF and exhaustive)

Storage drops to `bf16`, which keeps the exponent range of `f32` and throws
away mantissa bits from roughly the third digit on. Distances are still computed
in `f32`, so the only loss is the stored value. Memory nearly halves for `f32`
input. Cosine loses more precision than Euclidean.

**Tunable parameters:**

- *Number of lists (nl)*: Number of k-means clusters. `sqrt(n)` is the usual
  heuristic when the structure is unknown.
- *Number of probes (np)*: Clusters probed at query time, typically
  `sqrt(nlist)` or up to 5% of `nlist`.

<details>
<summary><b>BF16 quantisations - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.38       658.85       670.23       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.38     6_318.04     6_329.42       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   15.17     1_189.38     1_204.55       0.9828          1.0001            1.0000         9.16
Exhaustive-BF16 (self)                                    15.17    11_949.38    11_964.56       0.9798          1.0001            1.0000         9.16
IVF-BF16-nl273-np13 (query)                               82.61        87.82       170.43       0.9793          1.0003            1.0000         9.19
IVF-BF16-nl273-np16 (query)                               82.61       100.14       182.75       0.9827          1.0001            1.0000         9.19
IVF-BF16-nl273-np23 (query)                               82.61       134.14       216.75       0.9828          1.0001            1.0000         9.19
IVF-BF16-nl273 (self)                                     82.61     1_351.76     1_434.37       0.9798          1.0001            1.0000         9.19
IVF-BF16-nl387-np19 (query)                               96.74        89.46       186.20       0.9807          1.0002            1.0000         9.20
IVF-BF16-nl387-np27 (query)                               96.74       115.73       212.46       0.9828          1.0001            1.0000         9.20
IVF-BF16-nl387 (self)                                     96.74     1_188.75     1_285.49       0.9798          1.0001            1.0000         9.20
IVF-BF16-nl547-np23 (query)                              150.34        81.49       231.83       0.9768          1.0005            1.0000         9.22
IVF-BF16-nl547-np27 (query)                              150.34        90.18       240.51       0.9812          1.0002            1.0000         9.22
IVF-BF16-nl547-np33 (query)                              150.34       109.24       259.57       0.9827          1.0001            1.0000         9.22
IVF-BF16-nl547 (self)                                    150.34     1_069.67     1_220.01       0.9798          1.0001            1.0000         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.82       730.92       742.73       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         11.82     7_042.45     7_054.27       1.0000          1.0000            1.0000        18.88
Exhaustive-BF16 (query)                                   14.16     1_226.19     1_240.35       0.8870          1.0071            1.0019         9.44
Exhaustive-BF16 (self)                                    14.16    12_518.33    12_532.49       0.8852          1.0073            1.0020         9.44
IVF-BF16-nl273-np13 (query)                               89.92        94.15       184.08       0.8841          1.0075            1.0021         9.48
IVF-BF16-nl273-np16 (query)                               89.92       109.56       199.48       0.8867          1.0072            1.0019         9.48
IVF-BF16-nl273-np23 (query)                               89.92       146.83       236.76       0.8870          1.0071            1.0019         9.48
IVF-BF16-nl273 (self)                                     89.92     1_520.63     1_610.55       0.8852          1.0073            1.0020         9.48
IVF-BF16-nl387-np19 (query)                              106.62        94.70       201.33       0.8861          1.0073            1.0020         9.49
IVF-BF16-nl387-np27 (query)                              106.62       125.22       231.84       0.8870          1.0071            1.0019         9.49
IVF-BF16-nl387 (self)                                    106.62     1_285.39     1_392.01       0.8852          1.0073            1.0020         9.49
IVF-BF16-nl547-np23 (query)                              160.13        85.94       246.07       0.8841          1.0075            1.0021         9.51
IVF-BF16-nl547-np27 (query)                              160.13        96.28       256.41       0.8862          1.0072            1.0020         9.51
IVF-BF16-nl547-np33 (query)                              160.13       122.46       282.59       0.8871          1.0071            1.0019         9.51
IVF-BF16-nl547 (self)                                    160.13     1_160.62     1_320.75       0.8852          1.0073            1.0020         9.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.29       677.96       689.26       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.29     6_353.02     6_364.31       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   14.96     1_194.34     1_209.31       0.9344          1.0018            1.0011         9.16
Exhaustive-BF16 (self)                                    14.96    11_906.38    11_921.34       0.9184          1.0030            1.0021         9.16
IVF-BF16-nl273-np13 (query)                               82.10        85.94       168.04       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273-np16 (query)                               82.10        91.76       173.86       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273-np23 (query)                               82.10       116.62       198.72       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273 (self)                                     82.10     1_173.41     1_255.51       0.9184          1.0030            1.0021         9.19
IVF-BF16-nl387-np19 (query)                              100.11        86.76       186.87       0.9344          1.0018            1.0011         9.20
IVF-BF16-nl387-np27 (query)                              100.11       103.95       204.06       0.9344          1.0018            1.0011         9.20
IVF-BF16-nl387 (self)                                    100.11     1_021.38     1_121.49       0.9184          1.0030            1.0021         9.20
IVF-BF16-nl547-np23 (query)                              152.33        77.68       230.01       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547-np27 (query)                              152.33        89.64       241.97       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547-np33 (query)                              152.33        96.89       249.22       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547 (self)                                    152.33       965.01     1_117.34       0.9184          1.0030            1.0021         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.16       669.91       681.07       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.16     6_393.93     6_405.09       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   13.01     1_220.87     1_233.88       0.9541          1.0010            1.0003         9.16
Exhaustive-BF16 (self)                                    13.01    11_951.17    11_964.18       0.9429          1.0017            1.0009         9.16
IVF-BF16-nl273-np13 (query)                               83.95        77.87       161.82       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273-np16 (query)                               83.95        87.16       171.11       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273-np23 (query)                               83.95       115.54       199.49       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273 (self)                                     83.95     1_163.20     1_247.15       0.9429          1.0017            1.0009         9.19
IVF-BF16-nl387-np19 (query)                               99.50        84.42       183.92       0.9541          1.0010            1.0003         9.20
IVF-BF16-nl387-np27 (query)                               99.50       101.23       200.73       0.9541          1.0010            1.0003         9.20
IVF-BF16-nl387 (self)                                     99.50     1_018.52     1_118.02       0.9429          1.0017            1.0009         9.20
IVF-BF16-nl547-np23 (query)                              155.41        77.03       232.45       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547-np27 (query)                              155.41        82.65       238.06       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547-np33 (query)                              155.41        95.46       250.87       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547 (self)                                    155.41       956.35     1_111.76       0.9429          1.0017            1.0009         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (LowRank; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        50.79     1_237.53     1_288.32       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         50.79    11_972.56    12_023.34       1.0000          1.0000            1.0000        73.24
Exhaustive-BF16 (query)                                   59.79     5_234.48     5_294.27       0.9723          1.0002            1.0000        36.62
Exhaustive-BF16 (self)                                    59.79    52_893.53    52_953.31       0.9679          1.0005            1.0000        36.62
IVF-BF16-nl273-np13 (query)                              230.73       264.86       495.59       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273-np16 (query)                              230.73       308.42       539.15       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273-np23 (query)                              230.73       412.98       643.71       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273 (self)                                    230.73     4_165.40     4_396.12       0.9679          1.0005            1.0000        36.76
IVF-BF16-nl387-np19 (query)                              257.17       279.44       536.61       0.9723          1.0002            1.0000        36.81
IVF-BF16-nl387-np27 (query)                              257.17       358.13       615.30       0.9723          1.0002            1.0000        36.81
IVF-BF16-nl387 (self)                                    257.17     3_606.17     3_863.34       0.9679          1.0005            1.0000        36.81
IVF-BF16-nl547-np23 (query)                              379.45       261.15       640.60       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547-np27 (query)                              379.45       289.47       668.92       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547-np33 (query)                              379.45       332.15       711.61       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547 (self)                                    379.45     3_320.61     3_700.07       0.9679          1.0005            1.0000        36.89
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### SQ8 (IVF and exhaustive)

Uniform scalar quantisation to 8-bit codes: a per-dimension offset plus a
**single scale shared across every dimension**. That shared scale is the
load-bearing part. With `x_j = s * c_j + b_j`, a difference is
`x_j - y_j = s * (c_j - d_j)`, so the offsets cancel and the scale factors out.
The integer distance between two codes therefore preserves the exact ordering of
the float distance, which is what lets one kernel serve both index construction
and query. Per-dimension *scales* would break that; the offsets are free.

At 96 dimensions a vector goes from *96 x 32 bits = 384 bytes* to
*96 x 8 bits = 96 bytes*, a **4x reduction** plus the codebook. The codebook is
fixed overhead, so the realised saving is 3.5x at 32 dimensions and 3.9x at 128.

Whether the integer kernels also make the scan faster depends on the index
under them, and the tables below split. The **exhaustive** SQ8 scan is *slower*
than the `f32` one at 32 dimensions, by up to 1.5x, and only edges ahead at 128:
one byte per dimension does not buy enough per-element work to pay for the
widening when `dim` is small. Under **IVF** it wins everywhere, 1.15 to 1.5x on
every matched `nlist`/`nprobe` pairing, because the cell scan is the whole
cost there.

Ranking is exact whilst the code-space squared distance stays inside the float's
integer range: for `f32` that means `255^2 * dim <= 2^24`, so up to 258
dimensions. Past that, distances differing by one least-significant unit out of
millions can tie. `f64` covers any realistic dimensionality, and PCA or latent
spaces sit well inside the `f32` bound anyway.

**Tunable parameters:**

- *Drop ratio*: Fraction trimmed from **each** tail of every dimension before
  the range is fixed; values outside clamp to the end codes. With one shared
  scale the widest dimension sets the resolution for all of them, so a single
  heavy-tailed dimension would otherwise starve the rest. Exposed via
  `UniformQuantParams`.
- *Calibration sample rows*: Rows sampled to estimate the tails. Auto-picks,
  capped at the dataset size.
- *Number of lists (nl)*: IVF only. Number of k-means clusters, `sqrt(n)` as a
  default.
- *Number of probes (np)*: IVF only. Typically `sqrt(nlist)` or up to 5% of
  `nlist`.

#### With 32 dimensions

<details>
<summary><b>SQ8 quantisations - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.24       636.87       648.11       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.24     6_289.22     6_300.46       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    28.49     1_048.84     1_077.33       0.9256          1.0018            1.0009         5.15
Exhaustive-SQ8 (self)                                     28.49    10_058.64    10_087.13       0.9251          1.0018            1.0009         5.15
IVF-SQ8-nl273-np13 (query)                               100.97        64.85       165.82       0.9227          1.0021            1.0010         5.76
IVF-SQ8-nl273-np16 (query)                               100.97        71.22       172.19       0.9252          1.0018            1.0009         5.76
IVF-SQ8-nl273-np23 (query)                               100.97        91.84       192.81       0.9252          1.0018            1.0009         5.76
IVF-SQ8-nl273 (self)                                     100.97       923.87     1_024.84       0.9249          1.0018            1.0009         5.76
IVF-SQ8-nl387-np19 (query)                               104.62        65.26       169.87       0.9243          1.0020            1.0009         5.77
IVF-SQ8-nl387-np27 (query)                               104.62        81.42       186.04       0.9257          1.0018            1.0009         5.77
IVF-SQ8-nl387 (self)                                     104.62       818.23       922.85       0.9251          1.0018            1.0009         5.77
IVF-SQ8-nl547-np23 (query)                               146.59        57.42       204.01       0.9210          1.0023            1.0011         5.79
IVF-SQ8-nl547-np27 (query)                               146.59        64.55       211.15       0.9239          1.0020            1.0010         5.79
IVF-SQ8-nl547-np33 (query)                               146.59        74.94       221.54       0.9249          1.0018            1.0009         5.79
IVF-SQ8-nl547 (self)                                     146.59       742.13       888.72       0.9250          1.0018            1.0009         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.88       720.51       732.39       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         11.88     7_368.23     7_380.11       1.0000          1.0000            1.0000        18.88
Exhaustive-SQ8 (query)                                    20.71       919.64       940.35       0.7397          1.0354            1.0161         5.15
Exhaustive-SQ8 (self)                                     20.71    10_249.33    10_270.04       0.7390          1.0356            1.0159         5.15
IVF-SQ8-nl273-np13 (query)                               114.35        61.00       175.35       0.7379          1.0360            1.0158         5.76
IVF-SQ8-nl273-np16 (query)                               114.35        70.93       185.29       0.7387          1.0359            1.0157         5.76
IVF-SQ8-nl273-np23 (query)                               114.35        95.12       209.47       0.7385          1.0360            1.0157         5.76
IVF-SQ8-nl273 (self)                                     114.35       973.32     1_087.67       0.7376          1.0361            1.0155         5.76
IVF-SQ8-nl387-np19 (query)                               122.97        61.03       184.01       0.7370          1.0360            1.0159         5.77
IVF-SQ8-nl387-np27 (query)                               122.97        80.36       203.33       0.7373          1.0359            1.0158         5.77
IVF-SQ8-nl387 (self)                                     122.97       831.20       954.17       0.7360          1.0363            1.0158         5.77
IVF-SQ8-nl547-np23 (query)                               180.24        55.60       235.84       0.7386          1.0358            1.0161         5.79
IVF-SQ8-nl547-np27 (query)                               180.24        65.94       246.18       0.7395          1.0356            1.0156         5.79
IVF-SQ8-nl547-np33 (query)                               180.24        73.46       253.71       0.7397          1.0356            1.0155         5.79
IVF-SQ8-nl547 (self)                                     180.24       773.42       953.67       0.7379          1.0361            1.0154         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.30       635.68       646.99       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.30     6_353.33     6_364.64       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    20.50     1_013.27     1_033.76       0.8146          1.0165            1.0148         5.15
Exhaustive-SQ8 (self)                                     20.50    10_057.50    10_078.00       0.8119          1.0175            1.0155         5.15
IVF-SQ8-nl273-np13 (query)                               104.60        60.86       165.45       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273-np16 (query)                               104.60        65.52       170.12       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273-np23 (query)                               104.60        82.25       186.85       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273 (self)                                     104.60       813.74       918.34       0.8118          1.0175            1.0155         5.76
IVF-SQ8-nl387-np19 (query)                               183.88        62.48       246.36       0.8150          1.0165            1.0146         5.77
IVF-SQ8-nl387-np27 (query)                               183.88        78.94       262.82       0.8150          1.0165            1.0146         5.77
IVF-SQ8-nl387 (self)                                     183.88       723.98       907.86       0.8119          1.0175            1.0155         5.77
IVF-SQ8-nl547-np23 (query)                               167.59        58.48       226.07       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547-np27 (query)                               167.59        61.15       228.74       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547-np33 (query)                               167.59        74.54       242.13       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547 (self)                                     167.59       699.92       867.51       0.8120          1.0175            1.0155         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.20       655.34       666.54       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.20     6_252.78     6_263.98       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    20.05       994.76     1_014.81       0.7893          1.0266            1.0244         5.15
Exhaustive-SQ8 (self)                                     20.05     9_954.34     9_974.39       0.7897          1.0281            1.0258         5.15
IVF-SQ8-nl273-np13 (query)                               104.65        58.39       163.05       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273-np16 (query)                               104.65        63.87       168.53       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273-np23 (query)                               104.65        82.59       187.24       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273 (self)                                     104.65       808.23       912.88       0.7901          1.0280            1.0256         5.76
IVF-SQ8-nl387-np19 (query)                               116.12        58.44       174.56       0.7899          1.0264            1.0241         5.77
IVF-SQ8-nl387-np27 (query)                               116.12        72.57       188.69       0.7899          1.0264            1.0241         5.77
IVF-SQ8-nl387 (self)                                     116.12       708.77       824.89       0.7901          1.0281            1.0256         5.77
IVF-SQ8-nl547-np23 (query)                               178.78        56.22       235.01       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547-np27 (query)                               178.78        59.61       238.39       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547-np33 (query)                               178.78        67.21       245.99       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547 (self)                                     178.78       689.02       867.80       0.7903          1.0280            1.0256         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### More dimensions

<details>
<summary><b>SQ8 quantisations - Euclidean (LowRank - more dimensions)</b>:</summary>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        50.73     1_232.96     1_283.69       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         50.73    11_982.09    12_032.82       1.0000          1.0000            1.0000        73.24
Exhaustive-SQ8 (query)                                    85.50     1_212.66     1_298.16       0.8798          1.0062            1.0051        18.88
Exhaustive-SQ8 (self)                                     85.50    12_985.95    13_071.45       0.8868          1.0073            1.0059        18.88
IVF-SQ8-nl273-np13 (query)                               226.11        78.79       304.90       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273-np16 (query)                               226.11        84.46       310.57       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273-np23 (query)                               226.11       108.85       334.96       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273 (self)                                     226.11       898.93     1_125.04       0.8866          1.0073            1.0059        19.59
IVF-SQ8-nl387-np19 (query)                               330.25        84.63       414.88       0.8803          1.0061            1.0051        19.65
IVF-SQ8-nl387-np27 (query)                               330.25       100.97       431.22       0.8803          1.0061            1.0051        19.65
IVF-SQ8-nl387 (self)                                     330.25       786.63     1_116.89       0.8866          1.0073            1.0059        19.65
IVF-SQ8-nl547-np23 (query)                               641.30        88.49       729.79       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547-np27 (query)                               641.30        89.33       730.63       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547-np33 (query)                               641.30        99.88       741.18       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547 (self)                                     641.30       768.98     1_410.28       0.8867          1.0073            1.0059        19.73
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### HNSW on SQ8 codes

An HNSW built **and** searched entirely on the uniform 8-bit codes described
above, inspired by [pyglass](https://github.com/zilliztech/pyglass). Because the
shared scale makes the integer code distance order-preserving, one kernel serves
graph construction and query alike: the graph never sees a float. The build and
the query both get faster, since everything is integer arithmetic.

The *vector store* drops 4x, but the graph edges do not compress, so the index
as a whole lands at 0.44 to 0.80 of a plain HNSW depending on `M` and
dimensionality. The ratio is worst at 32 dimensions, where the edges dominate.

The grid runs the full-precision HNSW at matched `(M, ef_construction,
ef_search)` alongside it, plus an exhaustive scan over the same codec. The
exhaustive-SQ8 row is the ceiling the graph rows work against: whatever they
lose up to it is the codec, whatever they lose beyond it is the graph.

Read the recall columns before the memory ones. At matched `(M=16, ef=200,
s=200)` the codec costs about 0.07 recall on Euclidean and **0.26 to 0.33 on
cosine**, and the graph rows sit essentially on the exhaustive-SQ8 ceiling, so
that loss is all codec. Cosine is the case to check on your own data.

**Tunable parameters:**

- *M (m)*: Connections per node per layer.
- *EF construction (ef)*: Candidate budget while wiring the graph.
- *EF search (s)*: Candidate budget at query time.
- *Drop ratio*: Tail trim on the quantiser calibration, swept separately at a
  fixed `(M=16, ef=200)`. `0.0` is the pyglass default; the non-zero settings
  are what a shared scale wants when a handful of points sit far out in one
  dimension. Sweep runs `0.0`, `1e-3` and `1e-2`.

Self is queried with `s=100`.

<details>
<summary><b>HNSW-SQ8U - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.29       651.66       662.95       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.29     6_266.90     6_278.19       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    16.79     1_002.77     1_019.57       0.9256          1.0018            1.0009         5.15
HNSW-M16-ef100-s50 (query)                               797.95        48.78       846.74       0.9288          1.0198            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              797.95        86.53       884.49       0.9625          1.0108            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              797.95       160.69       958.65       0.9812          1.0069            1.0000        38.52
HNSW-M16-ef100 (self)                                    797.95       829.62     1_627.57       0.9630          1.0113            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_551.80        52.21     1_604.01       0.9567          1.0271            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_551.80        92.41     1_644.21       0.9815          1.0125            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_551.80       171.34     1_723.14       0.9918          1.0027            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_551.80       914.09     2_465.89       0.9824          1.0137            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_671.27        59.12     1_730.39       0.9689          1.0171            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_671.27       102.95     1_774.22       0.9877          1.0065            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_671.27       189.06     1_860.33       0.9953          1.0014            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_671.27       999.72     2_670.99       0.9880          1.0079            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_794.20        61.25     1_855.45       0.9732          1.0157            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_794.20       108.80     1_903.00       0.9894          1.0130            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_794.20       193.13     1_987.33       0.9960          1.0039            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_794.20     1_044.66     2_838.86       0.9901          1.0073            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          683.03        33.46       716.49       0.8768          1.0220            1.0032        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         683.03        61.12       744.15       0.9011          1.0126            1.0021        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         683.03       112.72       795.75       0.9138          1.0088            1.0015        26.32
HNSW-SQ8U-M16-ef100 (self)                               683.03       594.38     1_277.41       0.9009          1.0104            1.0020        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_298.07        35.13     1_333.19       0.8967          1.0675            1.0021        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_298.07        64.65     1_362.71       0.9137          1.0285            1.0014        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_298.07       119.28     1_417.34       0.9205          1.0049            1.0011        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_298.07       629.55     1_927.61       0.9139          1.0186            1.0014        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_399.42        39.13     1_438.56       0.9074          1.0060            1.0017        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_399.42        72.48     1_471.91       0.9187          1.0034            1.0012        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_399.42       131.32     1_530.75       0.9229          1.0030            1.0010        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_399.42       710.00     2_109.42       0.9183          1.0033            1.0012        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_437.53        42.22     1_479.75       0.9080          1.0144            1.0016        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_437.53        74.05     1_511.57       0.9187          1.0097            1.0012        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_437.53       135.90     1_573.43       0.9231          1.0059            1.0010        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_437.53       719.40     2_156.93       0.9185          1.0092            1.0012        44.63
HNSW-SQ8U-drop0 (query)                                1_289.94        65.66     1_355.60       0.8941          1.0148            1.0024        26.32
HNSW-SQ8U-drop0.001 (query)                            1_292.33        63.92     1_356.25       0.9152          1.0046            1.0014        26.32
HNSW-SQ8U-drop0.01 (query)                             1_300.38        64.28     1_364.66       0.8988          1.0080            1.0018        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.68       716.64       728.31       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         11.68     6_873.89     6_885.57       1.0000          1.0000            1.0000        18.88
Exhaustive-SQ8 (query)                                    31.11       924.47       955.58       0.7397          1.0354            1.0161         5.15
HNSW-M16-ef100-s50 (query)                               863.79        51.32       915.12       0.9354          1.0181            1.0000        39.09
HNSW-M16-ef100-s100 (query)                              863.79       100.22       964.01       0.9692          1.0099            1.0000        39.09
HNSW-M16-ef100-s200 (query)                              863.79       169.69     1_033.48       0.9875          1.0036            1.0000        39.09
HNSW-M16-ef100 (self)                                    863.79       892.42     1_756.21       0.9691          1.0082            1.0000        39.09
HNSW-M16-ef200-s50 (query)                             1_628.92        54.74     1_683.66       0.9645          1.0075            1.0000        39.09
HNSW-M16-ef200-s100 (query)                            1_628.92        97.20     1_726.12       0.9872          1.0046            1.0000        39.09
HNSW-M16-ef200-s200 (query)                            1_628.92       177.10     1_806.02       0.9950          1.0014            1.0000        39.09
HNSW-M16-ef200 (self)                                  1_628.92       976.66     2_605.58       0.9873          1.0041            1.0000        39.09
HNSW-M24-ef200-s50 (query)                             1_758.22        60.16     1_818.38       0.9738          1.0032            1.0000        48.23
HNSW-M24-ef200-s100 (query)                            1_758.22       115.82     1_874.04       0.9910          1.0014            1.0000        48.23
HNSW-M24-ef200-s200 (query)                            1_758.22       193.33     1_951.55       0.9969          1.0006            1.0000        48.23
HNSW-M24-ef200 (self)                                  1_758.22     1_052.63     2_810.85       0.9911          1.0022            1.0000        48.23
HNSW-M32-ef200-s50 (query)                             1_815.45        63.37     1_878.83       0.9759          1.0184            1.0000        57.37
HNSW-M32-ef200-s100 (query)                            1_815.45       112.42     1_927.87       0.9917          1.0009            1.0000        57.37
HNSW-M32-ef200-s200 (query)                            1_815.45       199.15     2_014.60       0.9973          1.0005            1.0000        57.37
HNSW-M32-ef200 (self)                                  1_815.45     1_089.30     2_904.76       0.9917          1.0021            1.0000        57.37
HNSW-SQ8U-M16-ef100-s50 (query)                          705.64        35.06       740.70       0.6838          1.0569            1.0291        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         705.64        63.31       768.95       0.7078          1.0503            1.0239        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         705.64       116.27       821.91       0.7222          1.0445            1.0207        26.32
HNSW-SQ8U-M16-ef100 (self)                               705.64       624.94     1_330.58       0.7076          1.0505            1.0240        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_336.76        36.84     1_373.60       0.7068          1.0624            1.0230        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_336.76        66.96     1_403.72       0.7236          1.0469            1.0199        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_336.76       124.43     1_461.19       0.7313          1.0391            1.0184        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_336.76       641.56     1_978.32       0.7232          1.0458            1.0198        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_434.93        40.90     1_475.83       0.7183          1.0416            1.0207        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_434.93        72.54     1_507.47       0.7305          1.0384            1.0183        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_434.93       135.41     1_570.34       0.7355          1.0371            1.0172        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_434.93       702.91     2_137.83       0.7300          1.0386            1.0180        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_484.86        41.94     1_526.80       0.7214          1.0422            1.0197        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_484.86        75.09     1_559.95       0.7326          1.0393            1.0177        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_484.86       135.68     1_620.54       0.7368          1.0363            1.0169        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_484.86       731.97     2_216.83       0.7317          1.0389            1.0175        44.63
HNSW-SQ8U-drop0 (query)                                1_319.95        64.91     1_384.86       0.6644          1.0619            1.0306        26.32
HNSW-SQ8U-drop0.001 (query)                            1_331.14        66.12     1_397.27       0.7238          1.0427            1.0201        26.32
HNSW-SQ8U-drop0.01 (query)                             1_316.80        65.76     1_382.57       0.6901          1.0520            1.0257        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.20       647.68       658.89       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.20     6_578.54     6_589.74       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    17.70     1_000.42     1_018.13       0.8146          1.0165            1.0148         5.15
HNSW-M16-ef100-s50 (query)                               802.86        51.08       853.94       0.9753          1.0159            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              802.86        86.13       888.99       0.9770          1.0109            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              802.86       153.47       956.32       0.9773          1.0060            1.0000        38.52
HNSW-M16-ef100 (self)                                    802.86       844.60     1_647.46       0.9773          1.0071            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_416.91        50.50     1_467.41       0.9863         23.5164            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_416.91        87.66     1_504.56       0.9954          8.9164            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_416.91       154.60     1_571.50       0.9999          1.0401            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_416.91       872.35     2_289.26       0.9951         10.1121            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_489.81        54.17     1_543.97       0.9992          1.0000            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_489.81        94.00     1_583.80       0.9999          1.0000            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_489.81       161.90     1_651.70       1.0000          1.0000            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_489.81       895.63     2_385.44       0.9999          1.0000            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_605.85        54.87     1_660.73       0.9994          1.0000            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_605.85        93.39     1_699.24       0.9999          1.0000            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_605.85       164.73     1_770.58       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_605.85       898.51     2_504.36       0.9999          1.0000            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          648.58        33.40       681.98       0.8135          1.3631            1.0149        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         648.58        55.88       704.47       0.8142          1.2149            1.0148        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         648.58       101.15       749.73       0.8143          1.2091            1.0148        26.32
HNSW-SQ8U-M16-ef100 (self)                               648.58       535.45     1_184.04       0.8114          1.2865            1.0156        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_156.89        34.71     1_191.60       0.8139          1.1588            1.0149        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_156.89        56.96     1_213.85       0.8144          1.0936            1.0148        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_156.89       101.92     1_258.81       0.8146          1.0165            1.0148        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_156.89       553.74     1_710.63       0.8119          1.0175            1.0155        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_207.90        37.32     1_245.21       0.8143          1.0165            1.0148        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_207.90        62.52     1_270.42       0.8146          1.0165            1.0148        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_207.90       112.91     1_320.80       0.8146          1.0165            1.0148        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_207.90       602.85     1_810.74       0.8119          1.0175            1.0155        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_236.51        36.41     1_272.93       0.8144          1.0165            1.0148        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_236.51        66.36     1_302.87       0.8145          1.0165            1.0148        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_236.51       109.13     1_345.64       0.8146          1.0165            1.0148        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_236.51       598.08     1_834.60       0.8119          1.0175            1.0155        44.63
HNSW-SQ8U-drop0 (query)                                1_193.46        63.18     1_256.64       0.8081          1.0176            1.0157        26.32
HNSW-SQ8U-drop0.001 (query)                            1_155.11        56.04     1_211.16       0.8145          1.0165            1.0148        26.32
HNSW-SQ8U-drop0.01 (query)                             1_259.29        65.31     1_324.60       0.8049          1.0195            1.0163        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.84       690.23       702.06       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.84     6_718.64     6_730.48       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    26.76     1_031.55     1_058.31       0.7893          1.0266            1.0244         5.15
HNSW-M16-ef100-s50 (query)                               906.61        63.24       969.84       0.9981          1.0001            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              906.61        94.75     1_001.36       0.9998          1.0000            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              906.61       180.89     1_087.50       1.0000          1.0000            1.0000        38.52
HNSW-M16-ef100 (self)                                    906.61       961.26     1_867.87       0.9998          1.0000            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_588.33        54.82     1_643.15       0.9985          1.0001            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_588.33       101.39     1_689.72       0.9999          1.0000            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_588.33       177.73     1_766.07       1.0000          1.0000            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_588.33       960.66     2_549.00       0.9999          1.0000            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_682.43        60.68     1_743.11       0.9993          1.0000            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_682.43       104.51     1_786.95       1.0000          1.0000            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_682.43       187.75     1_870.19       1.0000          1.0000            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_682.43     1_009.60     2_692.03       1.0000          1.0000            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_733.49        62.00     1_795.50       0.9996          1.0000            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_733.49       109.58     1_843.08       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_733.49       199.49     1_932.98       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_733.49     1_050.49     2_783.98       1.0000          1.0000            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          729.58        35.88       765.46       0.7889          1.0267            1.0245        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         729.58        62.98       792.56       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         729.58       115.30       844.88       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef100 (self)                               729.58       617.03     1_346.60       0.7896          1.0282            1.0258        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_342.48        34.83     1_377.31       0.7890          1.0267            1.0245        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_342.48        66.32     1_408.80       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_342.48       117.44     1_459.92       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_342.48       622.56     1_965.04       0.7897          1.0281            1.0258        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_378.08        41.56     1_419.64       0.7891          1.0266            1.0244        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_378.08        72.97     1_451.05       0.7893          1.0266            1.0244        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_378.08       131.36     1_509.44       0.7893          1.0266            1.0244        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_378.08       712.97     2_091.05       0.7897          1.0281            1.0258        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_401.37        41.91     1_443.28       0.7892          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_401.37        73.51     1_474.88       0.7893          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_401.37       133.14     1_534.52       0.7893          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_401.37       732.50     2_133.87       0.7897          1.0281            1.0258        44.63
HNSW-SQ8U-drop0 (query)                                1_301.45        64.69     1_366.14       0.7860          1.0279            1.0254        26.32
HNSW-SQ8U-drop0.001 (query)                            1_286.52        63.73     1_350.26       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-drop0.01 (query)                             1_301.45        63.60     1_365.05       0.7830          1.0294            1.0262        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (NN embeddings; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        51.19     1_248.93     1_300.13       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         51.19    13_013.12    13_064.31       1.0000          1.0000            1.0000        73.24
Exhaustive-SQ8 (query)                                    84.11     1_205.06     1_289.17       0.9341          1.0074            1.0036        18.88
HNSW-M16-ef100-s50 (query)                             1_381.29        82.09     1_463.38       0.9934          1.0327            1.0000        93.45
HNSW-M16-ef100-s100 (query)                            1_381.29       139.55     1_520.84       0.9959          1.0182            1.0000        93.45
HNSW-M16-ef100-s200 (query)                            1_381.29       247.73     1_629.02       0.9976          1.0065            1.0000        93.45
HNSW-M16-ef100 (self)                                  1_381.29     1_363.82     2_745.11       0.9963          1.0150            1.0000        93.45
HNSW-M16-ef200-s50 (query)                             2_486.94       103.11     2_590.04       0.9967          1.0189            1.0000        93.45
HNSW-M16-ef200-s100 (query)                            2_486.94       149.37     2_636.31       0.9981          1.0111            1.0000        93.45
HNSW-M16-ef200-s200 (query)                            2_486.94       284.36     2_771.30       0.9990          1.0060            1.0000        93.45
HNSW-M16-ef200 (self)                                  2_486.94     1_672.87     4_159.81       0.9977          1.0143            1.0000        93.45
HNSW-M24-ef200-s50 (query)                             2_670.89       110.86     2_781.75       0.9968          1.0208            1.0000       102.59
HNSW-M24-ef200-s100 (query)                            2_670.89       155.82     2_826.71       0.9982          1.0125            1.0000       102.59
HNSW-M24-ef200-s200 (query)                            2_670.89       277.54     2_948.43       0.9993          1.0039            1.0000       102.59
HNSW-M24-ef200 (self)                                  2_670.89     1_512.09     4_182.98       0.9984          1.0101            1.0000       102.59
HNSW-M32-ef200-s50 (query)                             2_736.64        91.39     2_828.03       0.9990          1.0055            1.0000       111.73
HNSW-M32-ef200-s100 (query)                            2_736.64       156.32     2_892.95       0.9995          1.0023            1.0000       111.73
HNSW-M32-ef200-s200 (query)                            2_736.64       273.30     3_009.94       0.9998          1.0007            1.0000       111.73
HNSW-M32-ef200 (self)                                  2_736.64     1_547.25     4_283.89       0.9994          1.0030            1.0000       111.73
HNSW-SQ8U-M16-ef100-s50 (query)                          739.21        31.21       770.41       0.9284          1.0353            1.0038        40.05
HNSW-SQ8U-M16-ef100-s100 (query)                         739.21        55.46       794.67       0.9303          1.0245            1.0038        40.05
HNSW-SQ8U-M16-ef100-s200 (query)                         739.21       100.12       839.33       0.9318          1.0163            1.0037        40.05
HNSW-SQ8U-M16-ef100 (self)                               739.21       511.58     1_250.79       0.9304          1.0232            1.0038        40.05
HNSW-SQ8U-M16-ef200-s50 (query)                        1_284.66        35.47     1_320.13       0.9318          1.0207            1.0037        40.05
HNSW-SQ8U-M16-ef200-s100 (query)                       1_284.66        55.68     1_340.34       0.9327          1.0147            1.0037        40.05
HNSW-SQ8U-M16-ef200-s200 (query)                       1_284.66       102.57     1_387.23       0.9333          1.0110            1.0036        40.05
HNSW-SQ8U-M16-ef200 (self)                             1_284.66       526.63     1_811.29       0.9323          1.0167            1.0037        40.05
HNSW-SQ8U-M24-ef200-s50 (query)                        1_481.39        35.11     1_516.50       0.9318          1.0204            1.0036        48.96
HNSW-SQ8U-M24-ef200-s100 (query)                       1_481.39        59.19     1_540.58       0.9327          1.0150            1.0036        48.96
HNSW-SQ8U-M24-ef200-s200 (query)                       1_481.39       107.72     1_589.11       0.9337          1.0084            1.0036        48.96
HNSW-SQ8U-M24-ef200 (self)                             1_481.39       566.07     2_047.46       0.9330          1.0123            1.0036        48.96
HNSW-SQ8U-M32-ef200-s50 (query)                        1_404.55        34.66     1_439.21       0.9330          1.0144            1.0036        58.36
HNSW-SQ8U-M32-ef200-s100 (query)                       1_404.55        59.67     1_464.22       0.9337          1.0096            1.0036        58.36
HNSW-SQ8U-M32-ef200-s200 (query)                       1_404.55       104.11     1_508.66       0.9340          1.0076            1.0036        58.36
HNSW-SQ8U-M32-ef200 (self)                             1_404.55       552.77     1_957.32       0.9333          1.0108            1.0036        58.36
HNSW-SQ8U-drop0 (query)                                1_284.43        56.17     1_340.59       0.8646          1.0405            1.0220        40.05
HNSW-SQ8U-drop0.001 (query)                            1_272.37        54.95     1_327.33       0.9321          1.0198            1.0037        40.05
HNSW-SQ8U-drop0.01 (query)                             1_268.19        54.97     1_323.16       0.9320          1.0417            1.0020        40.05
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Cosine (NN embeddings; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        53.79     1_318.40     1_372.18       1.0000          1.0000            1.0000        73.81
Exhaustive (self)                                         53.79    13_171.74    13_225.53       1.0000          1.0000            1.0000        73.81
Exhaustive-SQ8 (query)                                    83.91     1_236.94     1_320.85       0.6675          1.3471            1.1612        18.88
HNSW-M16-ef100-s50 (query)                             1_257.52        70.73     1_328.24       0.9919          1.1877            1.0000        94.02
HNSW-M16-ef100-s100 (query)                            1_257.52       126.87     1_384.39       0.9974          1.0346            1.0000        94.02
HNSW-M16-ef100-s200 (query)                            1_257.52       215.89     1_473.41       0.9987          1.0087            1.0000        94.02
HNSW-M16-ef100 (self)                                  1_257.52     1_171.81     2_429.33       0.9972          1.0386            1.0000        94.02
HNSW-M16-ef200-s50 (query)                             2_292.28        73.61     2_365.88       0.9954          1.0780            1.0000        94.02
HNSW-M16-ef200-s100 (query)                            2_292.28       125.60     2_417.88       0.9970          1.0450            1.0000        94.02
HNSW-M16-ef200-s200 (query)                            2_292.28       224.59     2_516.87       0.9980          1.0239            1.0000        94.02
HNSW-M16-ef200 (self)                                  2_292.28     1_214.96     3_507.24       0.9971          1.0435            1.0000        94.02
HNSW-M24-ef200-s50 (query)                             2_457.42        77.84     2_535.26       0.9983          1.0247            1.0000       103.16
HNSW-M24-ef200-s100 (query)                            2_457.42       133.19     2_590.62       0.9989          1.0156            1.0000       103.16
HNSW-M24-ef200-s200 (query)                            2_457.42       235.03     2_692.46       0.9997          1.0031            1.0000       103.16
HNSW-M24-ef200 (self)                                  2_457.42     1_275.94     3_733.36       0.9992          1.0121            1.0000       103.16
HNSW-M32-ef200-s50 (query)                             2_516.39        76.73     2_593.12       0.9975          1.0422            1.0000       112.31
HNSW-M32-ef200-s100 (query)                            2_516.39       134.29     2_650.68       0.9988          1.0208            1.0000       112.31
HNSW-M32-ef200-s200 (query)                            2_516.39       236.74     2_753.14       0.9995          1.0080            1.0000       112.31
HNSW-M32-ef200 (self)                                  2_516.39     1_274.16     3_790.55       0.9991          1.0149            1.0000       112.31
HNSW-SQ8U-M16-ef100-s50 (query)                          690.72        33.50       724.22       0.6632          1.4170            1.1645        40.05
HNSW-SQ8U-M16-ef100-s100 (query)                         690.72        51.44       742.16       0.6650          1.3816            1.1631        40.05
HNSW-SQ8U-M16-ef100-s200 (query)                         690.72        93.13       783.85       0.6662          1.3623            1.1621        40.05
HNSW-SQ8U-M16-ef100 (self)                               690.72       485.51     1_176.23       0.6648          1.3849            1.1634        40.05
HNSW-SQ8U-M16-ef200-s50 (query)                        1_246.46        30.94     1_277.40       0.6637          1.4439            1.1638        40.05
HNSW-SQ8U-M16-ef200-s100 (query)                       1_246.46        52.59     1_299.05       0.6655          1.4019            1.1624        40.05
HNSW-SQ8U-M16-ef200-s200 (query)                       1_246.46        96.70     1_343.15       0.6668          1.3626            1.1617        40.05
HNSW-SQ8U-M16-ef200 (self)                             1_246.46       500.25     1_746.71       0.6647          1.4019            1.1633        40.05
HNSW-SQ8U-M24-ef200-s50 (query)                        1_330.05        44.18     1_374.23       0.6665          1.3609            1.1617        48.96
HNSW-SQ8U-M24-ef200-s100 (query)                       1_330.05        58.99     1_389.05       0.6670          1.3537            1.1614        48.96
HNSW-SQ8U-M24-ef200-s200 (query)                       1_330.05       126.42     1_456.47       0.6672          1.3514            1.1614        48.96
HNSW-SQ8U-M24-ef200 (self)                             1_330.05       531.46     1_861.51       0.6666          1.3593            1.1619        48.96
HNSW-SQ8U-M32-ef200-s50 (query)                        1_341.71        34.04     1_375.75       0.6664          1.3709            1.1617        58.36
HNSW-SQ8U-M32-ef200-s100 (query)                       1_341.71        56.47     1_398.19       0.6671          1.3562            1.1614        58.36
HNSW-SQ8U-M32-ef200-s200 (query)                       1_341.71       101.76     1_443.47       0.6673          1.3511            1.1614        58.36
HNSW-SQ8U-M32-ef200 (self)                             1_341.71       542.56     1_884.27       0.6668          1.3593            1.1617        58.36
HNSW-SQ8U-drop0 (query)                                1_237.05        62.76     1_299.81       0.6178          1.5706            1.2385        40.05
HNSW-SQ8U-drop0.001 (query)                            1_255.44        53.47     1_308.91       0.6651          1.3952            1.1624        40.05
HNSW-SQ8U-drop0.01 (query)                             1_378.09        56.41     1_434.50       0.6796          1.3274            1.1498        40.05
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### ZoomSQ8 (IVF and HNSW)

Built for one job: **big-N, low-D**. Think a PCA or latent embedding of a few
million cells in 32 to 64 dimensions, where you need the kNN graph and memory
is what binds. Most of the quantisation literature targets 96 dimensions and
up, where 4 bits per dimension is already 48 bytes and a rerank from disk is
assumed. Down at 32 dimensions there's little to compress away, so every bit
has to count.

The SQ8 grid above spans the whole dataset, from one population to the next.
Neighbours in a single-cell embedding differ by a tiny fraction of that span,
so most of the byte goes on range nobody's local ranking ever uses. ZoomSQ8
zooms the grid in on each k-means cell instead: codes are the residual to the
cell's centroid, `u = round((x - mu_c) / s_c)`, with **one step size per
cell**, set from the cell's own residual spread. The cell id comes free with
the IVF layout. Vectors that don't fit their cell's grid are stored exactly as
escapes rather than clipped (about 0.3% of them on Tahoe). Residuals inside a
cell are close to white, so one step for every dimension is the right
allocation, and spending more bits on the top PCs buys nothing measurable.

Two indices wrap the codec. **IVF-ZoomSQ8** probes cells and scores the codes
directly; batched queries and the self-kNN widen each cell's codes to `f32` and
run them through one GEMM. **HNSW-ZoomSQ8** builds the graph on exact
distances and walks it on the codes, optionally with the query rounded to `i16`
(the `i16` rows). The grid runs each one next to its global-grid counterpart,
IVF-SQ8 and HNSW-SQ8U, over the same cells, probes and `ef_search`, so the
recall gap is the codec and nothing else.

The case for it gets stronger with N. A global grid's range is fixed by the
data, but cells shrink as `nlist` grows, so the zoomed step tracks the local
density. On Tahoe, at a fixed ~490 points per cell, ZoomSQ8's recall stayed
flat from 300k to 2.86M cells while global SQ8's fell; the gain grew from 1.9
to 2.7 effective bits per dimension. On the full 2.86M self-kNN, IVF-ZoomSQ8
reaches 0.969 recall against IVF-SQ8's 0.890 at nprobe 32, at 36 bytes per
vector against 48. The [single-cell benchmark](benchmarks_single_cell.md) puts
the ZoomSQ8 arms next to float IVF, HNSW and the GPU paths on the same data.

What it won't do:

- **Recall plateaus around 0.97** on Tahoe: nprobe 16 to 32 moves it by
  0.001. The likely culprit is a true neighbour in the next cell being scored
  on a different grid, which more probes don't fix. Need 0.99? Use float IVF.
- **Past 64 dimensions** it was neither designed nor tested. At 128 and up,
  RaBitQ and PQ are the compressors built for the job.
- **The HNSW variant pays a full HNSW build** plus k-means. On a single-cell
  self-kNN it's the IVF variant you want.

**Tunable parameters:**

- *Number of lists (nl)*: k-means cells, `sqrt(n)` as a default. More cells
  means a tighter zoom, at the usual IVF probe cost.
- *Number of probes (np)*: IVF only. As for IVF-SQ8.
- *ef_search*: HNSW only. As for HNSW-SQ8U.
- *i16 query*: HNSW only, set at build. Rounds the query into the cell's code
  units so the walk stays in integers. Same recall on Tahoe, faster walk.

#### With 32 dimensions

<details>
<summary><b>ZoomSQ8 - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                100.35        31.61       131.97       0.7586          1.0240            1.0122         5.77
IVF-ZoomSQ8-nl387-np5 (query)                             96.60        28.91       125.51       0.7835          1.0224            1.0104         5.23
IVF-SQ8-nl387-np10 (query)                               100.35        42.86       143.21       0.8858          1.0066            1.0022         5.77
IVF-ZoomSQ8-nl387-np10 (query)                            96.60        37.03       133.64       0.9270          1.0049            1.0001         5.23
IVF-SQ8-nl387-np20 (query)                               100.35        66.19       166.55       0.9248          1.0019            1.0009         5.77
IVF-ZoomSQ8-nl387-np20 (query)                            96.60        40.58       137.18       0.9773          1.0002            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               100.35       109.04       209.39       0.9257          1.0018            1.0009         5.77
IVF-ZoomSQ8-nl387-np38 (query)                            96.60        60.94       157.54       0.9787          1.0001            1.0000         5.23
IVF-SQ8-nl387 (self)                                     100.35       623.40       723.75       0.9237          1.0020            1.0009         5.77
IVF-ZoomSQ8-nl387 (self)                                  96.60       323.70       420.30       0.9729          1.0003            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_301.56        45.33     1_346.89       0.8989          1.0138            1.0021        26.32
HNSW-SQ8U-M16-s100 (query)                             1_301.56        66.63     1_368.20       0.9152          1.0062            1.0014        26.32
HNSW-SQ8U-M16-s200 (query)                             1_301.56       119.42     1_420.98       0.9210          1.0030            1.0011        26.32
HNSW-SQ8U-M16 (self)                                   1_301.56       636.58     1_938.14       0.9148          1.0050            1.0014        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_660.25        56.55     1_716.80       0.9439          1.0347            1.0001        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_660.25        98.68     1_758.93       0.9647          1.0107            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_660.25       178.55     1_838.80       0.9724          1.0017            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_660.25       963.20     2_623.45       0.9621          1.0072            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_708.45        43.10     1_751.55       0.9445          1.0168            1.0001        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_708.45        82.52     1_790.97       0.9648          1.0078            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_708.45       136.19     1_844.64       0.9726          1.0019            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_708.45       743.44     2_451.88       0.9615          1.0093            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                111.54        31.67       143.22       0.6379          1.0553            1.0393         5.77
IVF-ZoomSQ8-nl387-np5 (query)                            103.38        26.53       129.91       0.7940          1.0217            1.0105         5.23
IVF-SQ8-nl387-np10 (query)                               111.54        41.09       152.64       0.7163          1.0397            1.0212         5.77
IVF-ZoomSQ8-nl387-np10 (query)                           103.38        34.28       137.66       0.9301          1.0048            1.0001         5.23
IVF-SQ8-nl387-np20 (query)                               111.54        62.81       174.35       0.7371          1.0360            1.0158         5.77
IVF-ZoomSQ8-nl387-np20 (query)                           103.38        49.34       152.72       0.9785          1.0002            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               111.54       106.73       218.27       0.7373          1.0359            1.0158         5.77
IVF-ZoomSQ8-nl387-np38 (query)                           103.38        58.20       161.58       0.9798          1.0001            1.0000         5.23
IVF-SQ8-nl387 (self)                                     111.54       669.93       781.48       0.7357          1.0364            1.0159         5.77
IVF-ZoomSQ8-nl387 (self)                                 103.38       322.07       425.45       0.9745          1.0003            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_349.43        36.83     1_386.26       0.7067          1.0458            1.0235        26.32
HNSW-SQ8U-M16-s100 (query)                             1_349.43        65.40     1_414.83       0.7236          1.0406            1.0202        26.32
HNSW-SQ8U-M16-s200 (query)                             1_349.43       121.23     1_470.66       0.7312          1.0386            1.0186        26.32
HNSW-SQ8U-M16 (self)                                   1_349.43       643.93     1_993.36       0.7230          1.0409            1.0200        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_694.22        65.65     1_759.87       0.9502          1.0139            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_694.22        97.53     1_791.75       0.9690          1.0066            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_694.22       171.92     1_866.14       0.9754          1.0047            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_694.22       960.51     2_654.72       0.9662          1.0068            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_709.01        42.42     1_751.42       0.9508          1.0132            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_709.01        75.63     1_784.64       0.9697          1.0036            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_709.01       137.82     1_846.82       0.9761          1.0024            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_709.01       741.22     2_450.22       0.9668          1.0051            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                104.90        31.48       136.38       0.8131          1.0170            1.0150         5.77
IVF-ZoomSQ8-nl387-np5 (query)                            103.28        26.34       129.62       0.9788          1.0007            1.0000         5.23
IVF-SQ8-nl387-np10 (query)                               104.90        45.26       150.16       0.8149          1.0166            1.0147         5.77
IVF-ZoomSQ8-nl387-np10 (query)                           103.28        31.88       135.16       0.9837          1.0001            1.0000         5.23
IVF-SQ8-nl387-np20 (query)                               104.90        62.46       167.36       0.8150          1.0165            1.0146         5.77
IVF-ZoomSQ8-nl387-np20 (query)                           103.28        39.46       142.74       0.9839          1.0001            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               104.90        95.50       200.40       0.8150          1.0165            1.0146         5.77
IVF-ZoomSQ8-nl387-np38 (query)                           103.28        50.31       153.59       0.9839          1.0001            1.0000         5.23
IVF-SQ8-nl387 (self)                                     104.90       590.08       694.98       0.8119          1.0175            1.0155         5.77
IVF-ZoomSQ8-nl387 (self)                                 103.28       278.62       381.90       0.9797          1.0001            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_145.70        31.59     1_177.28       0.8139          1.2576            1.0148        26.32
HNSW-SQ8U-M16-s100 (query)                             1_145.70        56.05     1_201.74       0.8145          1.0165            1.0148        26.32
HNSW-SQ8U-M16-s200 (query)                             1_145.70       100.55     1_246.25       0.8146          1.0165            1.0148        26.32
HNSW-SQ8U-M16 (self)                                   1_145.70       554.06     1_699.75       0.8119          1.0216            1.0155        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_522.24        51.52     1_573.76       0.9823          1.2570            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_522.24        81.49     1_603.73       0.9837          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_522.24       148.26     1_670.50       0.9839          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_522.24       794.09     2_316.33       0.9795          1.0002            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_493.50        36.49     1_529.99       0.9813          2.8688            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_493.50        63.67     1_557.17       0.9837          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_493.50       110.08     1_603.59       0.9838          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_493.50       620.01     2_113.51       0.9795          1.0002            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                107.23        31.43       138.67       0.7686          1.0338            1.0302         5.77
IVF-ZoomSQ8-nl387-np5 (query)                            101.10        26.85       127.95       0.9310          1.0083            1.0003         5.23
IVF-SQ8-nl387-np10 (query)                               107.23        45.02       152.25       0.7894          1.0266            1.0242         5.77
IVF-ZoomSQ8-nl387-np10 (query)                           101.10        30.43       131.53       0.9858          1.0003            1.0000         5.23
IVF-SQ8-nl387-np20 (query)                               107.23        59.57       166.80       0.7899          1.0264            1.0241         5.77
IVF-ZoomSQ8-nl387-np20 (query)                           101.10        43.23       144.33       0.9876          1.0001            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               107.23        97.88       205.12       0.7899          1.0264            1.0241         5.77
IVF-ZoomSQ8-nl387-np38 (query)                           101.10        53.08       154.18       0.9876          1.0001            1.0000         5.23
IVF-SQ8-nl387 (self)                                     107.23       558.26       665.49       0.7901          1.0281            1.0256         5.77
IVF-ZoomSQ8-nl387 (self)                                 101.10       285.45       386.55       0.9845          1.0001            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_296.06        40.38     1_336.44       0.7890          1.0267            1.0245        26.32
HNSW-SQ8U-M16-s100 (query)                             1_296.06        63.80     1_359.85       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-s200 (query)                             1_296.06       119.36     1_415.41       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16 (self)                                   1_296.06       632.74     1_928.79       0.7897          1.0281            1.0258        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_657.50        54.88     1_712.38       0.9865          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_657.50        95.00     1_752.50       0.9875          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_657.50       171.89     1_829.38       0.9876          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_657.50       909.08     2_566.58       0.9844          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_651.51        39.70     1_691.22       0.9865          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_651.51        71.86     1_723.37       0.9875          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_651.51       127.26     1_778.77       0.9876          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_651.51       695.22     2_346.74       0.9844          1.0001            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Euclidean (NN embeddings)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                106.29        33.49       139.78       0.9034          1.0161            1.0081         5.77
IVF-ZoomSQ8-nl387-np5 (query)                            100.21        28.52       128.73       0.9614          1.0073            1.0000         5.23
IVF-SQ8-nl387-np10 (query)                               106.29        45.81       152.10       0.9179          1.0098            1.0055         5.77
IVF-ZoomSQ8-nl387-np10 (query)                           100.21        34.14       134.35       0.9828          1.0008            1.0000         5.23
IVF-SQ8-nl387-np20 (query)                               106.29        79.91       186.19       0.9195          1.0092            1.0052         5.77
IVF-ZoomSQ8-nl387-np20 (query)                           100.21        44.39       144.60       0.9852          1.0002            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               106.29       134.45       240.73       0.9196          1.0092            1.0051         5.77
IVF-ZoomSQ8-nl387-np38 (query)                           100.21        65.58       165.79       0.9854          1.0002            1.0000         5.23
IVF-SQ8-nl387 (self)                                     106.29       728.14       834.42       0.9195          1.0095            1.0053         5.77
IVF-ZoomSQ8-nl387 (self)                                 100.21       325.94       426.15       0.9804          1.0004            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_165.50        26.76     1_192.27       0.9197          1.0092            1.0053        26.32
HNSW-SQ8U-M16-s100 (query)                             1_165.50        48.70     1_214.21       0.9197          1.0092            1.0053        26.32
HNSW-SQ8U-M16-s200 (query)                             1_165.50        91.60     1_257.11       0.9197          1.0092            1.0053        26.32
HNSW-SQ8U-M16 (self)                                   1_165.50       476.68     1_642.18       0.9198          1.0094            1.0052        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_497.52        40.73     1_538.25       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_497.52        89.33     1_586.85       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_497.52       131.78     1_629.30       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_497.52       684.10     2_181.62       0.9806          1.0003            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_489.50        31.27     1_520.77       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_489.50        55.13     1_544.63       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_489.50       102.19     1_591.69       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_489.50       541.19     2_030.68       0.9806          1.0003            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### With 64 dimensions

<details>
<summary><b>ZoomSQ8 - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 64D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                170.54        29.42       199.96       0.7899          1.0143            1.0131        10.40
IVF-ZoomSQ8-nl387-np5 (query)                            181.50        37.38       218.88       0.9760          1.0008            1.0000         9.94
IVF-SQ8-nl387-np10 (query)                               170.54        40.47       211.01       0.7931          1.0137            1.0128        10.40
IVF-ZoomSQ8-nl387-np10 (query)                           181.50        49.42       230.92       0.9839          1.0001            1.0000         9.94
IVF-SQ8-nl387-np20 (query)                               170.54        51.49       222.02       0.7933          1.0137            1.0127        10.40
IVF-ZoomSQ8-nl387-np20 (query)                           181.50        59.66       241.16       0.9842          1.0001            1.0000         9.94
IVF-SQ8-nl387-np38 (query)                               170.54        71.75       242.29       0.7933          1.0137            1.0127        10.40
IVF-ZoomSQ8-nl387-np38 (query)                           181.50        80.19       261.69       0.9842          1.0001            1.0000         9.94
IVF-SQ8-nl387 (self)                                     170.54       491.52       662.06       0.7909          1.0142            1.0133        10.40
IVF-ZoomSQ8-nl387 (self)                                 181.50       420.24       601.74       0.9804          1.0001            1.0000         9.94
HNSW-SQ8U-M16-s50 (query)                              1_259.35        33.85     1_293.19       0.7911          1.0143            1.0129        30.90
HNSW-SQ8U-M16-s100 (query)                             1_259.35        59.35     1_318.70       0.7925          1.0139            1.0128        30.90
HNSW-SQ8U-M16-s200 (query)                             1_259.35       109.70     1_369.05       0.7928          1.0138            1.0127        30.90
HNSW-SQ8U-M16 (self)                                   1_259.35       574.40     1_833.75       0.7907          1.0144            1.0133        30.90
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_905.74        78.89     1_984.63       0.9802          1.0005            1.0000        32.29
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_905.74       123.32     2_029.07       0.9834          1.0002            1.0000        32.29
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_905.74       212.66     2_118.40       0.9840          1.0001            1.0000        32.29
HNSW-ZoomSQ8-f32-M16 (self)                            1_905.74     1_211.66     3_117.40       0.9798          1.0003            1.0000        32.29
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_894.55        41.81     1_936.36       0.9800          1.0023            1.0000        32.29
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_894.55        72.03     1_966.58       0.9835          1.0002            1.0000        32.29
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_894.55       124.57     2_019.12       0.9840          1.0001            1.0000        32.29
HNSW-ZoomSQ8-i16-M16 (self)                            1_894.55       688.34     2_582.89       0.9798          1.0002            1.0000        32.29
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Euclidean (NN embeddings)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 150k samples, 64D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                161.04        29.23       190.27       0.9180          1.0126            1.0062        10.40
IVF-ZoomSQ8-nl387-np5 (query)                            160.44        40.13       200.57       0.9691          1.0053            1.0000         9.96
IVF-SQ8-nl387-np10 (query)                               161.04        40.58       201.61       0.9289          1.0079            1.0042        10.40
IVF-ZoomSQ8-nl387-np10 (query)                           160.44        43.81       204.25       0.9848          1.0005            1.0000         9.96
IVF-SQ8-nl387-np20 (query)                               161.04        66.18       227.22       0.9298          1.0076            1.0040        10.40
IVF-ZoomSQ8-nl387-np20 (query)                           160.44        60.40       220.84       0.9860          1.0002            1.0000         9.96
IVF-SQ8-nl387-np38 (query)                               161.04       110.41       271.45       0.9299          1.0076            1.0040        10.40
IVF-ZoomSQ8-nl387-np38 (query)                           160.44       104.38       264.82       0.9862          1.0002            1.0000         9.96
IVF-SQ8-nl387 (self)                                     161.04       623.45       784.49       0.9303          1.0077            1.0040        10.40
IVF-ZoomSQ8-nl387 (self)                                 160.44       521.53       681.97       0.9822          1.0004            1.0000         9.96
HNSW-SQ8U-M16-s50 (query)                              1_176.97        27.97     1_204.93       0.9281          1.0111            1.0041        30.90
HNSW-SQ8U-M16-s100 (query)                             1_176.97        49.45     1_226.42       0.9287          1.0089            1.0041        30.90
HNSW-SQ8U-M16-s200 (query)                             1_176.97        92.23     1_269.20       0.9288          1.0080            1.0041        30.90
HNSW-SQ8U-M16 (self)                                   1_176.97       487.81     1_664.77       0.9285          1.0093            1.0042        30.90
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_826.86        58.61     1_885.47       0.9851          1.0044            1.0000        32.32
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_826.86        97.44     1_924.30       0.9856          1.0025            1.0000        32.32
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_826.86       171.54     1_998.41       0.9861          1.0009            1.0000        32.32
HNSW-ZoomSQ8-f32-M16 (self)                            1_826.86       966.73     2_793.59       0.9819          1.0023            1.0000        32.32
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_823.27        34.52     1_857.79       0.9846          1.0088            1.0000        32.32
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_823.27        60.53     1_883.80       0.9858          1.0022            1.0000        32.32
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_823.27       108.62     1_931.89       0.9862          1.0002            1.0000        32.32
HNSW-ZoomSQ8-i16-M16 (self)                            1_823.27       580.54     2_403.81       0.9818          1.0027            1.0000        32.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Product quantisations

PQ and OPQ compress far harder than BF16 or SQ8: each vector is split into
subvectors and every subvector is replaced by a codebook index. These runs use
256, 512 and 768 dimensions at 50k samples, the regime these methods exist for.
Three synthetic types of increasing difficulty:

- `"correlated"`: subspace-clustered activation patterns.
- `"lowrank"`: embedded from a lower-dimensional manifold.
- `"embedding"`: foundation-model cell embeddings, which combine a shared
  anisotropy cone, a few rogue high-variance axes and per-cell-type oriented
  subspaces. Between them those break sign binarisation, axis-aligned subvector
  splits and any single global rotation.

#### Product quantisation (Exhaustive and IVF)

Harsh compression. At 192 dimensions with `m = 32` a vector goes from
*192 x f32 = 768 bytes* to *32 x u8 = 32 bytes*, a **24x reduction** plus the
codebook. Worth it when good enough is good enough and memory is the binding
constraint.

**Tunable parameters:**

- *Number of subvectors (m)*: How many subvectors to split each vector into.
  The dimensionality must be divisible by `m`. Each subvector becomes one `u8`,
  so `m` sets the compressed size directly.
- *Number of lists (nl)*: IVF only. Number of k-means clusters, `sqrt(n)` as a
  default.
- *Number of probes (np)*: IVF only. Typically `sqrt(nlist)` or up to 5% of
  `nlist`. The self queries default to `sqrt(nlist)`.

The self queries run against the compressed vectors held in the index. If you
want a high-quality kNN graph out of one of these, re-supply the uncompressed
data, at the obvious memory cost.

#### Why the IVF variant beats the exhaustive one

PQ's error is driven by the **variance** of whatever it is asked to encode:
lower variance lets 256 centroids per subspace tile the space more densely.
IVF-PQ clusters first and encodes **residuals** against the cell centroid, which
are small and tightly distributed. Exhaustive-PQ encodes raw vectors, so the
whole dataset's diversity competes for the same 256 centroids per subspace.

Clustering creates locality, and locality is what PQ needs. Mean-centring or a
rotation (OPQ) does not: it moves the data without reducing its intrinsic
spread. The clustering step is not optional for high-recall PQ search.

##### Correlated data

Let's start with correlated data.

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        34.25       748.44       782.68       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         34.25     2_384.11     2_418.36       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                323.40       509.86       833.25       0.2581          1.1827            1.1592         1.26
Exhaustive-PQ-m16 (self)                                 323.40     1_672.68     1_996.07       0.2365          1.1998            1.1748         1.26
Exhaustive-PQ-m32 (query)                                374.81       899.34     1_274.14       0.2961          1.1446            1.1423         2.03
Exhaustive-PQ-m32 (self)                                 374.81     2_960.29     3_335.10       0.2627          1.1633            1.1601         2.03
Exhaustive-PQ-m64 (query)                                466.01     1_897.99     2_364.00       0.3611          1.1111            1.1080         3.55
Exhaustive-PQ-m64 (self)                                 466.01     6_626.79     7_092.80       0.3106          1.1303            1.1270         3.55
IVF-PQ-nl158-m16-np7 (query)                             505.10        56.13       561.22       0.3766          1.0939            1.0961         3.89
IVF-PQ-nl158-m16-np12 (query)                            505.10        65.61       570.70       0.3766          1.0939            1.0961         3.89
IVF-PQ-nl158-m16-np17 (query)                            505.10        76.90       582.00       0.3766          1.0939            1.0961         3.89
IVF-PQ-nl158-m16 (self)                                  505.10       214.16       719.26       0.3056          1.1267            1.1313         3.89
IVF-PQ-nl158-m32-np7 (query)                             575.00        77.43       652.43       0.4874          1.0591            1.0556         7.12
IVF-PQ-nl158-m32-np12 (query)                            575.00       101.06       676.06       0.4874          1.0591            1.0556         7.12
IVF-PQ-nl158-m32-np17 (query)                            575.00       115.90       690.91       0.4874          1.0591            1.0556         7.12
IVF-PQ-nl158-m32 (self)                                  575.00       342.09       917.09       0.4073          1.0805            1.0788         7.12
IVF-PQ-nl158-m64-np7 (query)                             649.62       131.31       780.93       0.6937          1.0202            1.0162        13.58
IVF-PQ-nl158-m64-np12 (query)                            649.62       173.46       823.08       0.6937          1.0202            1.0162        13.58
IVF-PQ-nl158-m64-np17 (query)                            649.62       214.41       864.03       0.6937          1.0202            1.0162        13.58
IVF-PQ-nl158-m64 (self)                                  649.62       661.44     1_311.06       0.6343          1.0278            1.0241        13.58
IVF-PQ-nl223-m16-np11 (query)                            470.73        61.47       532.20       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16-np14 (query)                            470.73        65.13       535.86       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16-np21 (query)                            470.73        82.31       553.03       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16 (self)                                  470.73       228.69       699.42       0.3120          1.1216            1.1261         4.97
IVF-PQ-nl223-m32-np11 (query)                            527.39        85.50       612.89       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32-np14 (query)                            527.39        94.23       621.62       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32-np21 (query)                            527.39       115.88       643.28       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32 (self)                                  527.39       354.82       882.21       0.4161          1.0769            1.0757         9.21
IVF-PQ-nl223-m64-np11 (query)                            599.10       155.46       754.57       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64-np14 (query)                            599.10       174.36       773.46       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64-np21 (query)                            599.10       230.53       829.63       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64 (self)                                  599.10       728.13     1_327.24       0.6428          1.0259            1.0230        17.71
IVF-PQ-nl316-m16-np15 (query)                            534.74        66.28       601.02       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16-np17 (query)                            534.74        68.76       603.49       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16-np25 (query)                            534.74        87.26       622.00       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16 (self)                                  534.74       235.46       770.20       0.3174          1.1174            1.1224         6.51
IVF-PQ-nl316-m32-np15 (query)                            541.12        99.03       640.15       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32-np17 (query)                            541.12       103.11       644.23       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32-np25 (query)                            541.12       123.69       664.81       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32 (self)                                  541.12       377.12       918.24       0.4252          1.0725            1.0727        12.21
IVF-PQ-nl316-m64-np15 (query)                            650.45       177.12       827.57       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64-np17 (query)                            650.45       191.11       841.56       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64-np25 (query)                            650.45       249.57       900.02       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64 (self)                                  650.45       799.27     1_449.72       0.6508          1.0241            1.0218        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.60     1_272.19     1_341.79       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.60     4_244.72     4_314.32       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                599.10       536.41     1_135.52       0.2443          1.1297            1.1195         1.76
Exhaustive-PQ-m16 (self)                                 599.10     1_699.13     2_298.24       0.2277          1.1396            1.1265         1.76
Exhaustive-PQ-m32 (query)                                628.38       907.42     1_535.79       0.2649          1.1130            1.1155         2.53
Exhaustive-PQ-m32 (self)                                 628.38     2_962.86     3_591.24       0.2433          1.1221            1.1232         2.53
Exhaustive-PQ-m64 (query)                                720.06     1_910.91     2_630.96       0.2958          1.0991            1.1029         4.05
Exhaustive-PQ-m64 (self)                                 720.06     6_270.30     6_990.35       0.2627          1.1103            1.1143         4.05
IVF-PQ-nl158-m16-np7 (query)                             918.93        76.62       995.56       0.3106          1.0852            1.0893         4.54
IVF-PQ-nl158-m16-np12 (query)                            918.93        86.21     1_005.14       0.3106          1.0852            1.0893         4.54
IVF-PQ-nl158-m16-np17 (query)                            918.93       105.18     1_024.11       0.3106          1.0852            1.0893         4.54
IVF-PQ-nl158-m16 (self)                                  918.93       250.72     1_169.65       0.2643          1.1069            1.1139         4.54
IVF-PQ-nl158-m32-np7 (query)                             958.75        98.57     1_057.31       0.3586          1.0691            1.0701         7.77
IVF-PQ-nl158-m32-np12 (query)                            958.75       123.37     1_082.11       0.3586          1.0691            1.0701         7.77
IVF-PQ-nl158-m32-np17 (query)                            958.75       140.74     1_099.49       0.3586          1.0691            1.0701         7.77
IVF-PQ-nl158-m32 (self)                                  958.75       386.82     1_345.56       0.2908          1.0912            1.0946         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_063.22       145.74     1_208.96       0.4663          1.0454            1.0409        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_063.22       183.17     1_246.39       0.4663          1.0454            1.0409        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_063.22       218.70     1_281.92       0.4663          1.0454            1.0409        14.24
IVF-PQ-nl158-m64 (self)                                1_063.22       646.49     1_709.71       0.3928          1.0582            1.0562        14.24
IVF-PQ-nl223-m16-np11 (query)                            805.20        86.51       891.71       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16-np14 (query)                            805.20        93.43       898.64       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16-np21 (query)                            805.20       106.83       912.04       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16 (self)                                  805.20       272.86     1_078.06       0.2682          1.1028            1.1098         5.68
IVF-PQ-nl223-m32-np11 (query)                            839.32       109.85       949.17       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32-np14 (query)                            839.32       125.69       965.01       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32-np21 (query)                            839.32       147.25       986.57       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32 (self)                                  839.32       415.09     1_254.41       0.2958          1.0879            1.0916         9.93
IVF-PQ-nl223-m64-np11 (query)                            937.13       167.70     1_104.83       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64-np14 (query)                            937.13       189.04     1_126.18       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64-np21 (query)                            937.13       255.54     1_192.67       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64 (self)                                  937.13       710.50     1_647.64       0.4000          1.0559            1.0544        18.43
IVF-PQ-nl316-m16-np15 (query)                            869.03        89.81       958.84       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16-np17 (query)                            869.03        94.98       964.01       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16-np25 (query)                            869.03       111.75       980.78       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16 (self)                                  869.03       280.05     1_149.08       0.2716          1.0994            1.1064         7.32
IVF-PQ-nl316-m32-np15 (query)                            940.09       125.02     1_065.11       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32-np17 (query)                            940.09       132.40     1_072.49       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32-np25 (query)                            940.09       152.56     1_092.65       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32 (self)                                  940.09       436.78     1_376.88       0.3010          1.0845            1.0888        13.02
IVF-PQ-nl316-m64-np15 (query)                          1_000.60       187.85     1_188.45       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64-np17 (query)                          1_000.60       205.20     1_205.79       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64-np25 (query)                          1_000.60       261.11     1_261.70       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64 (self)                                1_000.60       785.74     1_786.34       0.4089          1.0523            1.0526        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       103.01     1_886.20     1_989.21       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        103.01     6_319.74     6_422.75       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                905.09       556.36     1_461.45       0.2345          1.1095            1.1000         2.26
Exhaustive-PQ-m16 (self)                                 905.09     1_796.12     2_701.21       0.2206          1.1180            1.1048         2.26
Exhaustive-PQ-m32 (query)                                950.54       940.41     1_890.95       0.2567          1.0943            1.0974         3.03
Exhaustive-PQ-m32 (self)                                 950.54     3_053.79     4_004.33       0.2391          1.1012            1.1021         3.03
Exhaustive-PQ-m64 (query)                              1_039.95     2_002.74     3_042.68       0.2775          1.0855            1.0910         4.55
Exhaustive-PQ-m64 (self)                               1_039.95     6_367.40     7_407.34       0.2515          1.0934            1.0980         4.55
Exhaustive-PQ-m128 (query)                             1_202.94     3_664.07     4_867.01       0.3162          1.0712            1.0752         7.61
Exhaustive-PQ-m128 (self)                              1_202.94    12_290.03    13_492.98       0.2755          1.0817            1.0859         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_319.50        82.64     1_402.14       0.2891          1.0761            1.0819         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_319.50        92.66     1_412.16       0.2891          1.0761            1.0819         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_319.50       104.73     1_424.23       0.2891          1.0761            1.0819         5.20
IVF-PQ-nl158-m16 (self)                                1_319.50       236.00     1_555.50       0.2524          1.0921            1.0990         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_362.76       105.11     1_467.87       0.3189          1.0656            1.0692         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_362.76       120.30     1_483.07       0.3189          1.0656            1.0692         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_362.76       140.34     1_503.10       0.3189          1.0656            1.0692         8.43
IVF-PQ-nl158-m32 (self)                                1_362.76       367.49     1_730.25       0.2635          1.0846            1.0898         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_430.77       158.36     1_589.13       0.3786          1.0518            1.0497        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_430.77       193.75     1_624.52       0.3786          1.0518            1.0497        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_430.77       231.01     1_661.79       0.3786          1.0518            1.0497        14.89
IVF-PQ-nl158-m64 (self)                                1_430.77       659.21     2_089.99       0.3087          1.0667            1.0672        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_594.17       277.66     1_871.83       0.5374          1.0268            1.0226        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_594.17       348.03     1_942.20       0.5374          1.0268            1.0226        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_594.17       425.93     2_020.10       0.5374          1.0268            1.0226        27.82
IVF-PQ-nl158-m128 (self)                               1_594.17     1_311.73     2_905.90       0.4648          1.0341            1.0317        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_154.82        89.18     1_244.00       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_154.82        94.67     1_249.50       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_154.82       107.54     1_262.36       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16 (self)                                1_154.82       259.94     1_414.77       0.2560          1.0886            1.0956         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_245.89       116.82     1_362.72       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_245.89       124.67     1_370.56       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_245.89       145.92     1_391.81       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32 (self)                                1_245.89       402.29     1_648.18       0.2676          1.0816            1.0868        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_290.33       180.81     1_471.14       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_290.33       199.51     1_489.84       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_290.33       252.58     1_542.91       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64 (self)                                1_290.33       722.24     2_012.57       0.3162          1.0635            1.0652        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_457.40       321.91     1_779.31       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_457.40       368.21     1_825.61       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_457.40       492.75     1_950.15       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128 (self)                               1_457.40     1_500.46     2_957.87       0.4736          1.0318            1.0306        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_239.12        96.58     1_335.70       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_239.12        98.35     1_337.47       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_239.12       111.93     1_351.05       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16 (self)                                1_239.12       280.55     1_519.67       0.2586          1.0861            1.0927         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_289.95       128.27     1_418.22       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_289.95       135.72     1_425.67       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_289.95       155.47     1_445.41       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32 (self)                                1_289.95       422.46     1_712.41       0.2711          1.0790            1.0845        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_371.58       201.29     1_572.87       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_371.58       219.20     1_590.78       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_371.58       271.83     1_643.42       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64 (self)                                1_371.58       799.44     2_171.02       0.3237          1.0605            1.0632        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_542.35       377.86     1_920.21       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_542.35       414.41     1_956.77       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_542.35       568.30     2_110.66       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128 (self)                               1_542.35     1_758.45     3_300.80       0.4840          1.0301            1.0294        48.03
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Lowrank data

Data where the structure resides on a lower-dimensional manifold.

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.13       756.13       789.26       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.13     2_528.84     2_561.98       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                332.89       523.45       856.34       0.2932          1.2577            1.2510         1.26
Exhaustive-PQ-m16 (self)                                 332.89     1_723.98     2_056.87       0.2301          1.3863            1.3798         1.26
Exhaustive-PQ-m32 (query)                                379.52       924.91     1_304.44       0.4008          1.1658            1.1600         2.03
Exhaustive-PQ-m32 (self)                                 379.52     3_018.44     3_397.96       0.3180          1.2686            1.2616         2.03
Exhaustive-PQ-m64 (query)                                473.10     1_940.84     2_413.94       0.5384          1.0881            1.0842         3.55
Exhaustive-PQ-m64 (self)                                 473.10     6_410.58     6_883.68       0.4587          1.1480            1.1426         3.55
IVF-PQ-nl158-m16-np7 (query)                             530.33        54.49       584.82       0.5357          1.0880            1.0854         3.89
IVF-PQ-nl158-m16-np12 (query)                            530.33        66.19       596.53       0.5357          1.0880            1.0854         3.89
IVF-PQ-nl158-m16-np17 (query)                            530.33        86.18       616.51       0.5357          1.0880            1.0854         3.89
IVF-PQ-nl158-m16 (self)                                  530.33       229.82       760.15       0.4271          1.1656            1.1619         3.89
IVF-PQ-nl158-m32-np7 (query)                             547.76        78.49       626.25       0.6749          1.0396            1.0375         7.12
IVF-PQ-nl158-m32-np12 (query)                            547.76        94.14       641.90       0.6749          1.0396            1.0375         7.12
IVF-PQ-nl158-m32-np17 (query)                            547.76       120.32       668.08       0.6749          1.0396            1.0375         7.12
IVF-PQ-nl158-m32 (self)                                  547.76       357.91       905.67       0.6045          1.0697            1.0649         7.12
IVF-PQ-nl158-m64-np7 (query)                             683.86       126.76       810.63       0.8335          1.0094            1.0082        13.58
IVF-PQ-nl158-m64-np12 (query)                            683.86       172.08       855.95       0.8335          1.0094            1.0082        13.58
IVF-PQ-nl158-m64-np17 (query)                            683.86       225.46       909.32       0.8335          1.0094            1.0082        13.58
IVF-PQ-nl158-m64 (self)                                  683.86       711.10     1_394.96       0.7984          1.0163            1.0142        13.58
IVF-PQ-nl223-m16-np11 (query)                            462.55        57.35       519.90       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16-np14 (query)                            462.55        62.64       525.20       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16-np21 (query)                            462.55        87.19       549.74       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16 (self)                                  462.55       233.58       696.13       0.4228          1.1688            1.1643         4.97
IVF-PQ-nl223-m32-np11 (query)                            523.99        87.37       611.35       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32-np14 (query)                            523.99        96.51       620.50       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32-np21 (query)                            523.99       126.23       650.22       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32 (self)                                  523.99       387.59       911.58       0.6025          1.0704            1.0658         9.21
IVF-PQ-nl223-m64-np11 (query)                            613.84       148.51       762.36       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64-np14 (query)                            613.84       171.77       785.62       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64-np21 (query)                            613.84       247.74       861.59       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64 (self)                                  613.84       773.01     1_386.86       0.8009          1.0158            1.0139        17.71
IVF-PQ-nl316-m16-np15 (query)                            521.22        63.52       584.74       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16-np17 (query)                            521.22        67.25       588.47       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16-np25 (query)                            521.22        78.90       600.12       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16 (self)                                  521.22       237.81       759.03       0.4167          1.1731            1.1687         6.51
IVF-PQ-nl316-m32-np15 (query)                            538.94        93.54       632.48       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32-np17 (query)                            538.94        99.49       638.43       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32-np25 (query)                            538.94       126.55       665.50       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32 (self)                                  538.94       372.41       911.36       0.6014          1.0706            1.0662        12.21
IVF-PQ-nl316-m64-np15 (query)                            647.34       166.37       813.71       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64-np17 (query)                            647.34       184.86       832.20       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64-np25 (query)                            647.34       250.29       897.63       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64 (self)                                  647.34       788.26     1_435.60       0.8029          1.0154            1.0136        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.51     1_280.95     1_351.46       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         70.51     4_281.01     4_351.52       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                600.76       539.36     1_140.12       0.2128          1.2291            1.2259         1.76
Exhaustive-PQ-m16 (self)                                 600.76     1_723.90     2_324.66       0.1772          1.3099            1.3107         1.76
Exhaustive-PQ-m32 (query)                                650.64       931.67     1_582.31       0.2801          1.1736            1.1700         2.53
Exhaustive-PQ-m32 (self)                                 650.64     3_028.42     3_679.06       0.2228          1.2514            1.2496         2.53
Exhaustive-PQ-m64 (query)                                740.16     1_932.03     2_672.19       0.3752          1.1186            1.1154         4.05
Exhaustive-PQ-m64 (self)                                 740.16     6_470.74     7_210.90       0.2986          1.1838            1.1817         4.05
IVF-PQ-nl158-m16-np7 (query)                             975.44        69.95     1_045.39       0.3823          1.1170            1.1170         4.54
IVF-PQ-nl158-m16-np12 (query)                            975.44        79.24     1_054.68       0.3823          1.1170            1.1170         4.54
IVF-PQ-nl158-m16-np17 (query)                            975.44       100.70     1_076.14       0.3823          1.1170            1.1170         4.54
IVF-PQ-nl158-m16 (self)                                  975.44       219.52     1_194.96       0.2728          1.2080            1.2113         4.54
IVF-PQ-nl158-m32-np7 (query)                           1_005.26        95.65     1_100.91       0.4902          1.0727            1.0708         7.77
IVF-PQ-nl158-m32-np12 (query)                          1_005.26       112.25     1_117.51       0.4902          1.0727            1.0708         7.77
IVF-PQ-nl158-m32-np17 (query)                          1_005.26       143.75     1_149.01       0.4902          1.0727            1.0708         7.77
IVF-PQ-nl158-m32 (self)                                1_005.26       353.90     1_359.16       0.3902          1.1266            1.1249         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_065.69       141.59     1_207.28       0.6310          1.0349            1.0334        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_065.69       180.76     1_246.45       0.6310          1.0349            1.0334        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_065.69       220.34     1_286.04       0.6310          1.0349            1.0334        14.24
IVF-PQ-nl158-m64 (self)                                1_065.69       672.20     1_737.89       0.5735          1.0546            1.0504        14.24
IVF-PQ-nl223-m16-np11 (query)                            836.38        75.72       912.10       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16-np14 (query)                            836.38        80.01       916.39       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16-np21 (query)                            836.38        94.38       930.76       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16 (self)                                  836.38       247.32     1_083.70       0.2700          1.2105            1.2146         5.68
IVF-PQ-nl223-m32-np11 (query)                            872.33       101.52       973.85       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32-np14 (query)                            872.33       113.61       985.94       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32-np21 (query)                            872.33       133.82     1_006.15       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32 (self)                                  872.33       367.19     1_239.52       0.3857          1.1288            1.1269         9.93
IVF-PQ-nl223-m64-np11 (query)                            960.70       164.55     1_125.25       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64-np14 (query)                            960.70       184.43     1_145.14       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64-np21 (query)                            960.70       237.32     1_198.03       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64 (self)                                  960.70       719.91     1_680.61       0.5729          1.0547            1.0507        18.43
IVF-PQ-nl316-m16-np15 (query)                            892.52        82.52       975.04       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16-np17 (query)                            892.52        88.40       980.91       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16-np25 (query)                            892.52        95.96       988.48       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16 (self)                                  892.52       250.62     1_143.14       0.2616          1.2171            1.2216         7.32
IVF-PQ-nl316-m32-np15 (query)                            968.26       113.18     1_081.44       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32-np17 (query)                            968.26       124.90     1_093.16       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32-np25 (query)                            968.26       169.27     1_137.53       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32 (self)                                  968.26       393.85     1_362.11       0.3754          1.1341            1.1326        13.02
IVF-PQ-nl316-m64-np15 (query)                          1_121.81       191.42     1_313.23       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64-np17 (query)                          1_121.81       202.37     1_324.18       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64-np25 (query)                          1_121.81       271.55     1_393.36       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64 (self)                                1_121.81       795.21     1_917.02       0.5696          1.0555            1.0517        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       104.04     1_902.50     2_006.54       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        104.04     6_214.34     6_318.39       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                979.37       559.36     1_538.73       0.2070          1.2190            1.2147         2.26
Exhaustive-PQ-m16 (self)                                 979.37     1_782.43     2_761.80       0.1758          1.3086            1.3089         2.26
Exhaustive-PQ-m32 (query)                                933.26       938.36     1_871.62       0.2712          1.1686            1.1636         3.03
Exhaustive-PQ-m32 (self)                                 933.26     3_036.87     3_970.13       0.2191          1.2527            1.2506         3.03
Exhaustive-PQ-m64 (query)                              1_033.36     2_050.01     3_083.38       0.3546          1.1211            1.1168         4.55
Exhaustive-PQ-m64 (self)                               1_033.36     6_420.94     7_454.30       0.2870          1.1905            1.1878         4.55
Exhaustive-PQ-m128 (query)                             1_215.45     3_703.18     4_918.63       0.4597          1.0781            1.0752         7.61
Exhaustive-PQ-m128 (self)                              1_215.45    12_173.41    13_388.86       0.3908          1.1257            1.1234         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_340.30        83.52     1_423.82       0.3621          1.1174            1.1171         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_340.30        92.78     1_433.08       0.3621          1.1174            1.1171         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_340.30       105.78     1_446.08       0.3621          1.1174            1.1171         5.20
IVF-PQ-nl158-m16 (self)                                1_340.30       246.29     1_586.59       0.2567          1.2219            1.2266         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_377.19       105.41     1_482.60       0.4637          1.0762            1.0749         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_377.19       123.58     1_500.78       0.4637          1.0762            1.0749         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_377.19       146.68     1_523.88       0.4637          1.0762            1.0749         8.43
IVF-PQ-nl158-m32 (self)                                1_377.19       380.37     1_757.56       0.3618          1.1419            1.1414         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_438.61       152.32     1_590.93       0.5770          1.0439            1.0425        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_438.61       188.76     1_627.37       0.5770          1.0439            1.0425        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_438.61       233.56     1_672.17       0.5770          1.0439            1.0425        14.89
IVF-PQ-nl158-m64 (self)                                1_438.61       677.75     2_116.35       0.5142          1.0726            1.0686        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_624.53       265.62     1_890.15       0.7397          1.0157            1.0140        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_624.53       342.57     1_967.10       0.7397          1.0157            1.0140        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_624.53       454.23     2_078.77       0.7397          1.0157            1.0140        27.82
IVF-PQ-nl158-m128 (self)                               1_624.53     1_388.77     3_013.30       0.7142          1.0238            1.0195        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_165.54        88.01     1_253.56       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_165.54        96.17     1_261.71       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_165.54       108.34     1_273.88       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16 (self)                                1_165.54       263.00     1_428.54       0.2535          1.2252            1.2304         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_210.20       116.18     1_326.38       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_210.20       121.76     1_331.96       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_210.20       150.36     1_360.56       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32 (self)                                1_210.20       410.31     1_620.51       0.3520          1.1464            1.1458        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_298.28       176.60     1_474.87       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_298.28       200.61     1_498.89       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_298.28       249.78     1_548.06       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64 (self)                                1_298.28       729.93     2_028.21       0.5029          1.0763            1.0720        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_471.01       310.45     1_781.46       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_471.01       365.82     1_836.83       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_471.01       499.76     1_970.77       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128 (self)                               1_471.01     1_531.02     3_002.04       0.7120          1.0240            1.0200        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_256.51        97.28     1_353.79       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_256.51        97.67     1_354.18       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_256.51       119.48     1_375.99       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16 (self)                                1_256.51       278.90     1_535.41       0.2455          1.2315            1.2371         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_274.21       130.76     1_404.97       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_274.21       134.23     1_408.44       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_274.21       161.35     1_435.56       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32 (self)                                1_274.21       414.20     1_688.40       0.3334          1.1569            1.1576        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_390.94       199.02     1_589.96       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_390.94       213.26     1_604.20       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_390.94       272.60     1_663.54       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64 (self)                                1_390.94       829.55     2_220.48       0.4877          1.0813            1.0776        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_580.31       375.30     1_955.61       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_580.31       414.87     1_995.19       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_580.31       577.01     2_157.32       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128 (self)                               1_580.31     1_804.07     3_384.39       0.7100          1.0240            1.0206        48.03
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Cell embeddings

Synthetic data that resembles the embeddings generated by single cell models
such as GeneFormer, scGPT, etc.

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.28       734.54       767.82       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.28     2_380.11     2_413.39       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                318.44       511.48       829.92       0.7118          1.1576            1.1395         1.26
Exhaustive-PQ-m16 (self)                                 318.44     1_676.87     1_995.31       0.6210          1.2885            1.2506         1.26
Exhaustive-PQ-m32 (query)                                370.78       893.31     1_264.09       0.7717          1.0965            1.0836         2.03
Exhaustive-PQ-m32 (self)                                 370.78     2_948.87     3_319.65       0.6993          1.1778            1.1516         2.03
Exhaustive-PQ-m64 (query)                                466.02     1_895.70     2_361.72       0.8251          1.0574            1.0468         3.55
Exhaustive-PQ-m64 (self)                                 466.02     6_268.84     6_734.86       0.7675          1.1055            1.0855         3.55
IVF-PQ-nl158-m16-np7 (query)                             512.17        66.33       578.50       0.8305          1.0508            1.0429         3.89
IVF-PQ-nl158-m16-np12 (query)                            512.17        96.90       609.07       0.8312          1.0503            1.0425         3.89
IVF-PQ-nl158-m16-np17 (query)                            512.17       122.20       634.37       0.8312          1.0503            1.0425         3.89
IVF-PQ-nl158-m16 (self)                                  512.17       349.02       861.19       0.7709          1.0956            1.0803         3.89
IVF-PQ-nl158-m32-np7 (query)                             565.45        90.98       656.44       0.8763          1.0258            1.0214         7.12
IVF-PQ-nl158-m32-np12 (query)                            565.45       141.05       706.50       0.8772          1.0252            1.0211         7.12
IVF-PQ-nl158-m32-np17 (query)                            565.45       186.68       752.13       0.8773          1.0252            1.0211         7.12
IVF-PQ-nl158-m32 (self)                                  565.45       577.20     1_142.65       0.8315          1.0494            1.0404         7.12
IVF-PQ-nl158-m64-np7 (query)                             631.78       155.34       787.12       0.9051          1.0152            1.0115        13.58
IVF-PQ-nl158-m64-np12 (query)                            631.78       247.93       879.71       0.9061          1.0146            1.0113        13.58
IVF-PQ-nl158-m64-np17 (query)                            631.78       335.02       966.81       0.9062          1.0146            1.0113        13.58
IVF-PQ-nl158-m64 (self)                                  631.78     1_068.91     1_700.70       0.8723          1.0278            1.0215        13.58
IVF-PQ-nl223-m16-np11 (query)                            457.87        69.05       526.92       0.8437          1.0424            1.0363         4.97
IVF-PQ-nl223-m16-np14 (query)                            457.87        80.67       538.54       0.8438          1.0424            1.0363         4.97
IVF-PQ-nl223-m16-np21 (query)                            457.87       118.22       576.09       0.8438          1.0424            1.0363         4.97
IVF-PQ-nl223-m16 (self)                                  457.87       322.85       780.72       0.7859          1.0824            1.0687         4.97
IVF-PQ-nl223-m32-np11 (query)                            509.24       103.90       613.15       0.8841          1.0224            1.0184         9.21
IVF-PQ-nl223-m32-np14 (query)                            509.24       123.32       632.56       0.8842          1.0224            1.0183         9.21
IVF-PQ-nl223-m32-np21 (query)                            509.24       173.03       682.27       0.8842          1.0224            1.0183         9.21
IVF-PQ-nl223-m32 (self)                                  509.24       537.65     1_046.89       0.8399          1.0442            1.0358         9.21
IVF-PQ-nl223-m64-np11 (query)                            575.00       179.48       754.48       0.9100          1.0133            1.0101        17.71
IVF-PQ-nl223-m64-np14 (query)                            575.00       220.70       795.70       0.9102          1.0132            1.0101        17.71
IVF-PQ-nl223-m64-np21 (query)                            575.00       324.96       899.96       0.9102          1.0132            1.0101        17.71
IVF-PQ-nl223-m64 (self)                                  575.00     1_001.39     1_576.39       0.8764          1.0258            1.0201        17.71
IVF-PQ-nl316-m16-np15 (query)                            485.78        73.92       559.70       0.8515          1.0384            1.0325         6.51
IVF-PQ-nl316-m16-np17 (query)                            485.78        78.32       564.11       0.8516          1.0384            1.0325         6.51
IVF-PQ-nl316-m16-np25 (query)                            485.78       107.04       592.82       0.8516          1.0384            1.0324         6.51
IVF-PQ-nl316-m16 (self)                                  485.78       289.83       775.62       0.7932          1.0774            1.0628         6.51
IVF-PQ-nl316-m32-np15 (query)                            536.92       106.51       643.43       0.8886          1.0207            1.0168        12.21
IVF-PQ-nl316-m32-np17 (query)                            536.92       118.29       655.21       0.8886          1.0207            1.0168        12.21
IVF-PQ-nl316-m32-np25 (query)                            536.92       164.73       701.65       0.8887          1.0207            1.0168        12.21
IVF-PQ-nl316-m32 (self)                                  536.92       497.33     1_034.25       0.8445          1.0420            1.0330        12.21
IVF-PQ-nl316-m64-np15 (query)                            612.02       199.85       811.88       0.9133          1.0124            1.0096        23.61
IVF-PQ-nl316-m64-np17 (query)                            612.02       217.89       829.91       0.9133          1.0124            1.0096        23.61
IVF-PQ-nl316-m64-np25 (query)                            612.02       306.66       918.68       0.9134          1.0124            1.0096        23.61
IVF-PQ-nl316-m64 (self)                                  612.02       962.65     1_574.67       0.8800          1.0242            1.0186        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.82     1_324.04     1_393.87       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.82     4_411.89     4_481.71       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                620.09       541.87     1_161.96       0.6791          1.1977            1.1746         1.76
Exhaustive-PQ-m16 (self)                                 620.09     1_743.62     2_363.72       0.5853          1.3494            1.3061         1.76
Exhaustive-PQ-m32 (query)                                663.93       927.67     1_591.60       0.7374          1.1283            1.1129         2.53
Exhaustive-PQ-m32 (self)                                 663.93     3_028.80     3_692.73       0.6552          1.2348            1.2026         2.53
Exhaustive-PQ-m64 (query)                                746.11     1_941.20     2_687.31       0.7805          1.0879            1.0755         4.05
Exhaustive-PQ-m64 (self)                                 746.11     6_411.66     7_157.77       0.7136          1.1583            1.1336         4.05
IVF-PQ-nl158-m16-np7 (query)                             934.46        79.44     1_013.89       0.8415          1.0469            1.0377         4.54
IVF-PQ-nl158-m16-np12 (query)                            934.46       111.52     1_045.98       0.8418          1.0467            1.0375         4.54
IVF-PQ-nl158-m16-np17 (query)                            934.46       129.83     1_064.29       0.8418          1.0467            1.0375         4.54
IVF-PQ-nl158-m16 (self)                                  934.46       371.09     1_305.54       0.7803          1.0947            1.0676         4.54
IVF-PQ-nl158-m32-np7 (query)                           1_044.76       109.07     1_153.83       0.8688          1.0313            1.0244         7.77
IVF-PQ-nl158-m32-np12 (query)                          1_044.76       154.94     1_199.70       0.8692          1.0311            1.0243         7.77
IVF-PQ-nl158-m32-np17 (query)                          1_044.76       213.55     1_258.31       0.8692          1.0311            1.0243         7.77
IVF-PQ-nl158-m32 (self)                                1_044.76       587.89     1_632.65       0.8174          1.0636            1.0455         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_245.69       172.23     1_417.91       0.8922          1.0204            1.0155        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_245.69       255.25     1_500.94       0.8927          1.0202            1.0154        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_245.69       349.20     1_594.88       0.8927          1.0202            1.0154        14.24
IVF-PQ-nl158-m64 (self)                                1_245.69     1_086.36     2_332.05       0.8484          1.0422            1.0299        14.24
IVF-PQ-nl223-m16-np11 (query)                          1_187.95        85.86     1_273.81       0.8603          1.0367            1.0290         5.68
IVF-PQ-nl223-m16-np14 (query)                          1_187.95        98.93     1_286.88       0.8603          1.0367            1.0289         5.68
IVF-PQ-nl223-m16-np21 (query)                          1_187.95       150.92     1_338.87       0.8603          1.0367            1.0289         5.68
IVF-PQ-nl223-m16 (self)                                1_187.95       356.04     1_543.99       0.8010          1.0770            1.0539         5.68
IVF-PQ-nl223-m32-np11 (query)                            964.52       128.00     1_092.52       0.8835          1.0251            1.0189         9.93
IVF-PQ-nl223-m32-np14 (query)                            964.52       158.72     1_123.24       0.8836          1.0251            1.0188         9.93
IVF-PQ-nl223-m32-np21 (query)                            964.52       191.83     1_156.34       0.8836          1.0251            1.0188         9.93
IVF-PQ-nl223-m32 (self)                                  964.52       569.51     1_534.03       0.8325          1.0539            1.0361         9.93
IVF-PQ-nl223-m64-np11 (query)                          1_081.47       204.45     1_285.92       0.9025          1.0170            1.0127        18.43
IVF-PQ-nl223-m64-np14 (query)                          1_081.47       249.25     1_330.71       0.9026          1.0170            1.0126        18.43
IVF-PQ-nl223-m64-np21 (query)                          1_081.47       339.91     1_421.38       0.9026          1.0170            1.0126        18.43
IVF-PQ-nl223-m64 (self)                                1_081.47     1_026.55     2_108.01       0.8592          1.0367            1.0244        18.43
IVF-PQ-nl316-m16-np15 (query)                          1_096.75        92.57     1_189.32       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16-np17 (query)                          1_096.75       104.60     1_201.35       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16-np25 (query)                          1_096.75       118.01     1_214.76       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16 (self)                                1_096.75       329.44     1_426.19       0.8168          1.0640            1.0447         7.32
IVF-PQ-nl316-m32-np15 (query)                          1_063.47       129.51     1_192.99       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32-np17 (query)                          1_063.47       142.21     1_205.68       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32-np25 (query)                          1_063.47       193.96     1_257.43       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32 (self)                                1_063.47       529.12     1_592.59       0.8456          1.0448            1.0302        13.02
IVF-PQ-nl316-m64-np15 (query)                          1_173.39       222.13     1_395.52       0.9077          1.0150            1.0109        24.42
IVF-PQ-nl316-m64-np17 (query)                          1_173.39       238.34     1_411.73       0.9077          1.0150            1.0109        24.42
IVF-PQ-nl316-m64-np25 (query)                          1_173.39       330.92     1_504.31       0.9077          1.0150            1.0108        24.42
IVF-PQ-nl316-m64 (self)                                1_173.39     1_020.32     2_193.71       0.8670          1.0322            1.0213        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       103.80     1_869.34     1_973.14       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        103.80     6_337.39     6_441.19       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                905.26       557.01     1_462.27       0.6502          1.2419            1.2113         2.26
Exhaustive-PQ-m16 (self)                                 905.26     1_794.08     2_699.34       0.5522          1.4109            1.3575         2.26
Exhaustive-PQ-m32 (query)                                939.36       955.45     1_894.81       0.7657          1.0989            1.0852         3.03
Exhaustive-PQ-m32 (self)                                 939.36     3_084.79     4_024.15       0.6925          1.1782            1.1510         3.03
Exhaustive-PQ-m64 (query)                              1_048.10     1_980.23     3_028.33       0.8202          1.0558            1.0466         4.55
Exhaustive-PQ-m64 (self)                               1_048.10     6_417.31     7_465.41       0.7633          1.1010            1.0854         4.55
Exhaustive-PQ-m128 (query)                             1_209.58     3_700.84     4_910.41       0.8668          1.0289            1.0236         7.61
Exhaustive-PQ-m128 (self)                              1_209.58    12_175.19    13_384.77       0.8261          1.0515            1.0424         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_315.63        93.19     1_408.82       0.8560          1.0399            1.0308         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_315.63       118.75     1_434.38       0.8562          1.0399            1.0307         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_315.63       150.98     1_466.61       0.8561          1.0399            1.0307         5.20
IVF-PQ-nl158-m16 (self)                                1_315.63       378.67     1_694.30       0.7979          1.0768            1.0566         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_358.83       120.75     1_479.58       0.9037          1.0190            1.0117         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_358.83       169.79     1_528.62       0.9039          1.0190            1.0117         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_358.83       217.61     1_576.44       0.9039          1.0190            1.0117         8.43
IVF-PQ-nl158-m32 (self)                                1_358.83       636.12     1_994.95       0.8613          1.0392            1.0217         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_540.27       191.66     1_731.93       0.9233          1.0120            1.0064        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_540.27       285.11     1_825.38       0.9235          1.0119            1.0064        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_540.27       359.02     1_899.29       0.9235          1.0119            1.0064        14.89
IVF-PQ-nl158-m64 (self)                                1_540.27     1_060.43     2_600.70       0.8877          1.0258            1.0122        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_647.00       337.68     1_984.68       0.9405          1.0068            1.0029        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_647.00       519.32     2_166.32       0.9407          1.0067            1.0029        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_647.00       675.30     2_322.30       0.9407          1.0067            1.0029        27.82
IVF-PQ-nl158-m128 (self)                               1_647.00     2_089.05     3_736.06       0.9097          1.0162            1.0065        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_157.65       102.62     1_260.26       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_157.65       113.99     1_271.64       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_157.65       144.78     1_302.43       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16 (self)                                1_157.65       373.51     1_531.15       0.8071          1.0694            1.0515         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_215.15       137.54     1_352.68       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_215.15       158.31     1_373.46       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_215.15       210.69     1_425.83       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32 (self)                                1_215.15       577.18     1_792.33       0.8679          1.0350            1.0196        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_338.62       209.36     1_547.98       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_338.62       251.07     1_589.69       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_338.62       343.76     1_682.38       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64 (self)                                1_338.62     1_051.15     2_389.77       0.8928          1.0233            1.0110        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_451.82       378.73     1_830.55       0.9442          1.0059            1.0024        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_451.82       462.76     1_914.57       0.9443          1.0059            1.0024        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_451.82       659.28     2_111.09       0.9443          1.0059            1.0024        36.14
IVF-PQ-nl223-m128 (self)                               1_451.82     2_083.76     3_535.57       0.9138          1.0145            1.0057        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_285.17       105.19     1_390.37       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_285.17       113.65     1_398.82       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_285.17       141.08     1_426.25       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16 (self)                                1_285.17       355.09     1_640.26       0.8156          1.0629            1.0467         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_291.32       140.94     1_432.25       0.9116          1.0160            1.0097        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_291.32       156.79     1_448.11       0.9116          1.0160            1.0096        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_291.32       198.76     1_490.07       0.9116          1.0160            1.0096        13.83
IVF-PQ-nl316-m32 (self)                                1_291.32       572.07     1_863.39       0.8732          1.0323            1.0180        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_499.09       227.32     1_726.41       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_499.09       252.92     1_752.01       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_499.09       350.20     1_849.29       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64 (self)                                1_499.09     1_044.56     2_543.65       0.8978          1.0211            1.0099        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_877.72       441.51     2_319.23       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_877.72       521.82     2_399.54       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_877.72       693.84     2_571.56       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128 (self)                               1_877.72     2_192.98     4_070.71       0.9179          1.0132            1.0050        48.03
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Optimised product quantisation (Exhaustive and IVF)

PQ with a learned rotation applied first, so the subvector splits land on axes
that carry independent variance. Same compression ratio as PQ, substantially
longer build. Worth reaching for when the data has a correlation structure a
single global rotation can actually align.

**Tunable parameters:** identical to [PQ](#product-quantisation-exhaustive-and-ivf),
with the rotation learned during the build rather than exposed as a knob.

The [locality argument](#why-the-ivf-variant-beats-the-exhaustive-one) from PQ
applies unchanged. OPQ's rotation improves subspace independence but does not
create locality: it transforms the data without reducing its intrinsic spread,
so the clustering step is still not optional.

##### Correlated data

As for PQ, let's start with correlated data.

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.83       692.21       726.04       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.83     2_267.09     2_300.93       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_436.28       519.31     1_955.58       0.2858          1.1535            1.1327         1.51
Exhaustive-OPQ-m16 (self)                              1_436.28     1_680.81     3_117.09       0.2593          1.1721            1.1492         1.51
Exhaustive-OPQ-m32 (query)                             1_595.01       901.44     2_496.46       0.3254          1.1214            1.1169         2.28
Exhaustive-OPQ-m32 (self)                              1_595.01     2_952.78     4_547.79       0.2827          1.1442            1.1387         2.28
Exhaustive-OPQ-m64 (query)                             2_018.46     1_897.15     3_915.61       0.3791          1.0985            1.0952         3.80
Exhaustive-OPQ-m64 (self)                              2_018.46     6_311.35     8_329.81       0.3227          1.1203            1.1168         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_674.49        65.86     1_740.34       0.3900          1.0871            1.0887         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_674.49        85.25     1_759.74       0.3900          1.0871            1.0887         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_674.49        91.63     1_766.12       0.3900          1.0871            1.0887         4.39
IVF-OPQ-nl158-m16 (self)                               1_674.49       245.01     1_919.50       0.3177          1.1185            1.1226         4.39
IVF-OPQ-nl158-m32-np7 (query)                          1_884.75        83.62     1_968.37       0.4949          1.0553            1.0538         7.62
IVF-OPQ-nl158-m32-np12 (query)                         1_884.75       102.17     1_986.92       0.4949          1.0553            1.0538         7.62
IVF-OPQ-nl158-m32-np17 (query)                         1_884.75       120.86     2_005.61       0.4949          1.0553            1.0538         7.62
IVF-OPQ-nl158-m32 (self)                               1_884.75       381.28     2_266.03       0.4166          1.0763            1.0763         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_143.47       137.81     2_281.28       0.6959          1.0189            1.0159        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_143.47       173.48     2_316.95       0.6959          1.0189            1.0159        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_143.47       211.31     2_354.78       0.6959          1.0189            1.0159        14.08
IVF-OPQ-nl158-m64 (self)                               2_143.47       658.58     2_802.05       0.6384          1.0264            1.0236        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_599.45        69.71     1_669.16       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_599.45        77.36     1_676.82       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_599.45        90.08     1_689.53       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16 (self)                               1_599.45       254.87     1_854.32       0.3219          1.1154            1.1195         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_781.96        94.93     1_876.90       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_781.96       103.40     1_885.36       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_781.96       124.75     1_906.72       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32 (self)                               1_781.96       392.44     2_174.40       0.4258          1.0726            1.0728         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_163.54       157.99     2_321.53       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_163.54       175.74     2_339.28       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_163.54       230.74     2_394.28       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64 (self)                               2_163.54       723.93     2_887.47       0.6468          1.0247            1.0224        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_627.67        73.60     1_701.26       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_627.67        80.62     1_708.29       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_627.67        95.23     1_722.90       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16 (self)                               1_627.67       269.43     1_897.10       0.3273          1.1114            1.1168         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_803.84       100.65     1_904.49       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_803.84       105.16     1_909.01       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_803.84       135.84     1_939.69       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32 (self)                               1_803.84       428.35     2_232.20       0.4330          1.0696            1.0707        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_205.09       177.23     2_382.32       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_205.09       191.29     2_396.38       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_205.09       250.24     2_455.33       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64 (self)                               2_205.09       775.50     2_980.59       0.6548          1.0232            1.0214        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.37     1_292.07     1_361.44       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.37     4_208.69     4_278.06       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             2_956.61       575.87     3_532.48       0.2661          1.1132            1.1009         2.76
Exhaustive-OPQ-m16 (self)                              2_956.61     1_744.96     4_701.57       0.2457          1.1248            1.1094         2.76
Exhaustive-OPQ-m32 (query)                             3_087.74       953.95     4_041.69       0.2884          1.0947            1.0956         3.53
Exhaustive-OPQ-m32 (self)                              3_087.74     2_994.00     6_081.74       0.2623          1.1062            1.1056         3.53
Exhaustive-OPQ-m64 (query)                             3_544.49     1_959.97     5_504.46       0.3208          1.0819            1.0844         5.05
Exhaustive-OPQ-m64 (self)                              3_544.49     6_288.48     9_832.97       0.2785          1.0968            1.0989         5.05
Exhaustive-OPQ-m128 (query)                            4_223.21     3_650.73     7_873.94       0.3695          1.0682            1.0688         8.11
Exhaustive-OPQ-m128 (self)                             4_223.21    11_932.49    16_155.70       0.3153          1.0826            1.0834         8.11
IVF-OPQ-nl158-m16-np7 (query)                          3_052.88        90.08     3_142.96       0.3263          1.0775            1.0815         6.04
IVF-OPQ-nl158-m16-np12 (query)                         3_052.88        97.94     3_150.81       0.3263          1.0775            1.0815         6.04
IVF-OPQ-nl158-m16-np17 (query)                         3_052.88       111.65     3_164.53       0.3263          1.0775            1.0815         6.04
IVF-OPQ-nl158-m16 (self)                               3_052.88       249.46     3_302.34       0.2765          1.0975            1.1034         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_184.39       113.07     3_297.45       0.3695          1.0643            1.0658         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_184.39       132.47     3_316.85       0.3695          1.0643            1.0658         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_184.39       156.08     3_340.47       0.3695          1.0643            1.0658         9.27
IVF-OPQ-nl158-m32 (self)                               3_184.39       378.75     3_563.14       0.3017          1.0856            1.0895         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_871.29       159.85     4_031.14       0.4768          1.0414            1.0396        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_871.29       197.64     4_068.93       0.4768          1.0414            1.0396        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_871.29       243.31     4_114.60       0.4768          1.0414            1.0396        15.74
IVF-OPQ-nl158-m64 (self)                               3_871.29       650.51     4_521.80       0.4016          1.0548            1.0547        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_467.78       273.44     4_741.22       0.6830          1.0143            1.0118        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_467.78       355.60     4_823.38       0.6830          1.0143            1.0118        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_467.78       450.49     4_918.27       0.6830          1.0143            1.0118        28.67
IVF-OPQ-nl158-m128 (self)                              4_467.78     1_313.41     5_781.19       0.6263          1.0191            1.0170        28.67
IVF-OPQ-nl223-m16-np11 (query)                         3_358.88        99.17     3_458.05       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16-np14 (query)                         3_358.88       109.12     3_467.99       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16-np21 (query)                         3_358.88       134.98     3_493.86       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16 (self)                               3_358.88       274.33     3_633.20       0.2771          1.0966            1.1032         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_559.10       122.44     3_681.54       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_559.10       139.20     3_698.30       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_559.10       168.49     3_727.59       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32 (self)                               3_559.10       421.84     3_980.94       0.3046          1.0836            1.0876        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_651.07       178.92     3_830.00       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_651.07       201.69     3_852.76       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_651.07       253.55     3_904.62       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64 (self)                               3_651.07       710.61     4_361.68       0.4096          1.0526            1.0530        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_456.15       327.39     4_783.54       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_456.15       383.74     4_839.90       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_456.15       500.86     4_957.01       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128 (self)                              4_456.15     1_493.63     5_949.79       0.6353          1.0180            1.0161        36.92
IVF-OPQ-nl316-m16-np15 (query)                         3_231.45       104.25     3_335.70       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16-np17 (query)                         3_231.45       106.53     3_337.98       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16-np25 (query)                         3_231.45       119.12     3_350.57       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16 (self)                               3_231.45       277.09     3_508.54       0.2802          1.0943            1.1011         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_377.21       151.13     3_528.34       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_377.21       143.08     3_520.29       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_377.21       173.40     3_550.61       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32 (self)                               3_377.21       439.43     3_816.64       0.3099          1.0809            1.0857        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_772.87       204.24     3_977.11       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_772.87       215.45     3_988.32       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_772.87       272.20     4_045.06       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64 (self)                               3_772.87       790.17     4_563.04       0.4170          1.0500            1.0512        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_532.54       392.27     4_924.81       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_532.54       425.96     4_958.50       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_532.54       570.51     5_103.04       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128 (self)                              4_532.54     1_773.83     6_306.37       0.6420          1.0168            1.0155        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       102.49     1_897.77     2_000.25       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        102.49     6_417.32     6_519.81       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             5_164.22       676.63     5_840.85       0.2572          1.0953            1.0838         4.51
Exhaustive-OPQ-m16 (self)                              5_164.22     1_799.17     6_963.39       0.2411          1.1050            1.0895         4.51
Exhaustive-OPQ-m32 (query)                             5_181.95     1_047.03     6_228.98       0.2801          1.0776            1.0800         5.28
Exhaustive-OPQ-m32 (self)                              5_181.95     3_089.30     8_271.25       0.2567          1.0868            1.0870         5.28
Exhaustive-OPQ-m64 (query)                             5_346.45     2_014.20     7_360.65       0.2974          1.0722            1.0753         6.80
Exhaustive-OPQ-m64 (self)                              5_346.45     6_294.54    11_641.00       0.2647          1.0826            1.0853         6.80
Exhaustive-OPQ-m128 (query)                            5_842.65     3_703.39     9_546.05       0.3296          1.0636            1.0665         9.86
Exhaustive-OPQ-m128 (self)                             5_842.65    11_925.06    17_767.71       0.2830          1.0757            1.0788         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_697.45       117.22     4_814.67       0.3045          1.0684            1.0736         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_697.45       126.64     4_824.09       0.3045          1.0684            1.0736         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_697.45       136.80     4_834.25       0.3045          1.0684            1.0736         8.20
IVF-OPQ-nl158-m16 (self)                               4_697.45       262.37     4_959.82       0.2654          1.0828            1.0887         8.20
IVF-OPQ-nl158-m32-np7 (query)                          4_807.73       152.22     4_959.95       0.3322          1.0600            1.0631        11.43
IVF-OPQ-nl158-m32-np12 (query)                         4_807.73       159.92     4_967.66       0.3322          1.0600            1.0631        11.43
IVF-OPQ-nl158-m32-np17 (query)                         4_807.73       176.64     4_984.38       0.3322          1.0600            1.0631        11.43
IVF-OPQ-nl158-m32 (self)                               4_807.73       401.15     5_208.89       0.2747          1.0782            1.0828        11.43
IVF-OPQ-nl158-m64-np7 (query)                          5_173.82       182.44     5_356.27       0.3914          1.0472            1.0472        17.89
IVF-OPQ-nl158-m64-np12 (query)                         5_173.82       222.50     5_396.32       0.3914          1.0472            1.0472        17.89
IVF-OPQ-nl158-m64-np17 (query)                         5_173.82       257.45     5_431.27       0.3914          1.0472            1.0472        17.89
IVF-OPQ-nl158-m64 (self)                               5_173.82       659.61     5_833.43       0.3189          1.0629            1.0647        17.89
IVF-OPQ-nl158-m128-np7 (query)                         5_956.14       311.91     6_268.06       0.5442          1.0238            1.0221        30.82
IVF-OPQ-nl158-m128-np12 (query)                        5_956.14       393.51     6_349.65       0.5442          1.0238            1.0221        30.82
IVF-OPQ-nl158-m128-np17 (query)                        5_956.14       489.82     6_445.96       0.5442          1.0238            1.0221        30.82
IVF-OPQ-nl158-m128 (self)                              5_956.14     1_322.49     7_278.63       0.4727          1.0316            1.0308        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_786.41       122.32     4_908.73       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_786.41       132.60     4_919.00       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_786.41       152.36     4_938.76       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16 (self)                               4_786.41       283.75     5_070.16       0.2676          1.0815            1.0878         9.40
IVF-OPQ-nl223-m32-np11 (query)                         4_890.75       152.85     5_043.60       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32-np14 (query)                         4_890.75       166.86     5_057.61       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32-np21 (query)                         4_890.75       187.37     5_078.13       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32 (self)                               4_890.75       432.68     5_323.43       0.2769          1.0770            1.0821        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_348.74       212.24     5_560.98       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_348.74       232.41     5_581.15       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_348.74       274.90     5_623.64       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64 (self)                               5_348.74       735.28     6_084.02       0.3253          1.0604            1.0630        22.15
IVF-OPQ-nl223-m128-np11 (query)                        6_229.37       365.86     6_595.23       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128-np14 (query)                        6_229.37       407.70     6_637.07       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128-np21 (query)                        6_229.37       522.35     6_751.72       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128 (self)                              6_229.37     1_538.48     7_767.85       0.4809          1.0301            1.0299        39.14
IVF-OPQ-nl316-m16-np15 (query)                         5_083.24       128.90     5_212.14       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16-np17 (query)                         5_083.24       135.15     5_218.39       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16-np25 (query)                         5_083.24       149.95     5_233.19       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16 (self)                               5_083.24       333.01     5_416.25       0.2683          1.0802            1.0863        11.88
IVF-OPQ-nl316-m32-np15 (query)                         5_598.27       175.49     5_773.76       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32-np17 (query)                         5_598.27       171.08     5_769.35       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32-np25 (query)                         5_598.27       195.12     5_793.39       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32 (self)                               5_598.27       460.26     6_058.53       0.2785          1.0757            1.0812        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_796.14       237.97     6_034.11       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_796.14       243.68     6_039.83       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_796.14       302.59     6_098.74       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64 (self)                               5_796.14       852.52     6_648.67       0.3306          1.0583            1.0617        28.98
IVF-OPQ-nl316-m128-np15 (query)                        6_419.44       421.16     6_840.60       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128-np17 (query)                        6_419.44       461.40     6_880.84       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128-np25 (query)                        6_419.44       612.31     7_031.75       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128 (self)                              6_419.44     1_848.48     8_267.92       0.4890          1.0288            1.0288        51.78
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Lowrank data

Let's test the manifold data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.90       702.96       735.87       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.90     2_343.96     2_376.86       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_479.85       524.75     2_004.61       0.3003          1.2501            1.2435         1.51
Exhaustive-OPQ-m16 (self)                              1_479.85     1_683.57     3_163.43       0.2369          1.3780            1.3719         1.51
Exhaustive-OPQ-m32 (query)                             1_667.10       907.56     2_574.66       0.4212          1.1523            1.1471         2.28
Exhaustive-OPQ-m32 (self)                              1_667.10     2_976.85     4_643.95       0.3382          1.2478            1.2414         2.28
Exhaustive-OPQ-m64 (query)                             1_979.26     1_897.60     3_876.86       0.5666          1.0762            1.0730         3.80
Exhaustive-OPQ-m64 (self)                              1_979.26     6_250.71     8_229.97       0.4882          1.1282            1.1236         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_579.93        57.67     1_637.60       0.7011          1.0321            1.0305         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_579.93        67.04     1_646.97       0.7011          1.0321            1.0305         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_579.93        90.62     1_670.55       0.7011          1.0321            1.0305         4.39
IVF-OPQ-nl158-m16 (self)                               1_579.93       228.45     1_808.38       0.6228          1.0616            1.0590         4.39
IVF-OPQ-nl158-m32-np7 (query)                          1_757.69        78.77     1_836.45       0.8019          1.0135            1.0123         7.62
IVF-OPQ-nl158-m32-np12 (query)                         1_757.69        98.55     1_856.23       0.8019          1.0135            1.0123         7.62
IVF-OPQ-nl158-m32-np17 (query)                         1_757.69       123.85     1_881.53       0.8019          1.0135            1.0123         7.62
IVF-OPQ-nl158-m32 (self)                               1_757.69       368.91     2_126.59       0.7523          1.0251            1.0231         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_139.18       129.00     2_268.18       0.8620          1.0063            1.0053        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_139.18       174.99     2_314.17       0.8620          1.0063            1.0053        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_139.18       225.17     2_364.35       0.8620          1.0063            1.0053        14.08
IVF-OPQ-nl158-m64 (self)                               2_139.18       692.33     2_831.51       0.8324          1.0110            1.0095        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_566.34        64.22     1_630.55       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_566.34        69.31     1_635.64       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_566.34        88.13     1_654.46       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16 (self)                               1_566.34       249.03     1_815.37       0.6294          1.0591            1.0566         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_769.03        85.84     1_854.86       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_769.03        97.55     1_866.58       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_769.03       132.42     1_901.45       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32 (self)                               1_769.03       388.14     2_157.17       0.7555          1.0241            1.0224         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_133.62       151.49     2_285.10       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_133.62       175.05     2_308.67       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_133.62       241.01     2_374.63       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64 (self)                               2_133.62       748.91     2_882.52       0.8351          1.0105            1.0093        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_624.94        66.54     1_691.48       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_624.94        72.89     1_697.83       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_624.94        91.17     1_716.11       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16 (self)                               1_624.94       238.51     1_863.45       0.6361          1.0569            1.0546         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_786.72        94.34     1_881.05       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_786.72       101.73     1_888.45       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_786.72       131.87     1_918.59       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32 (self)                               1_786.72       375.08     2_161.80       0.7593          1.0233            1.0217        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_188.26       169.01     2_357.27       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_188.26       183.85     2_372.10       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_188.26       255.40     2_443.66       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64 (self)                               2_188.26       771.76     2_960.02       0.8374          1.0102            1.0089        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.70     1_320.71     1_391.42       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         70.70     4_393.22     4_463.92       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             3_119.64       590.53     3_710.17       0.2324          1.2133            1.2098         2.76
Exhaustive-OPQ-m16 (self)                              3_119.64     1_755.35     4_874.99       0.1872          1.2980            1.2978         2.76
Exhaustive-OPQ-m32 (query)                             3_339.28       982.34     4_321.62       0.3204          1.1503            1.1475         3.53
Exhaustive-OPQ-m32 (self)                              3_339.28     3_036.91     6_376.19       0.2587          1.2172            1.2150         3.53
Exhaustive-OPQ-m64 (query)                             3_687.07     1_984.28     5_671.35       0.4335          1.0938            1.0916         5.05
Exhaustive-OPQ-m64 (self)                              3_687.07     6_421.25    10_108.32       0.3626          1.1418            1.1394         5.05
Exhaustive-OPQ-m128 (query)                            4_313.48     3_673.43     7_986.92       0.5701          1.0489            1.0475         8.11
Exhaustive-OPQ-m128 (self)                             4_313.48    12_115.19    16_428.68       0.5007          1.0772            1.0753         8.11
IVF-OPQ-nl158-m16-np7 (query)                          2_994.69        87.47     3_082.16       0.5408          1.0561            1.0547         6.04
IVF-OPQ-nl158-m16-np12 (query)                         2_994.69        99.78     3_094.47       0.5408          1.0561            1.0547         6.04
IVF-OPQ-nl158-m16-np17 (query)                         2_994.69       114.35     3_109.04       0.5408          1.0561            1.0547         6.04
IVF-OPQ-nl158-m16 (self)                               2_994.69       254.97     3_249.66       0.4384          1.1011            1.0990         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_247.84       111.04     3_358.87       0.6850          1.0244            1.0233         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_247.84       126.72     3_374.56       0.6850          1.0244            1.0233         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_247.84       151.02     3_398.86       0.6850          1.0244            1.0233         9.27
IVF-OPQ-nl158-m32 (self)                               3_247.84       400.45     3_648.28       0.6101          1.0436            1.0415         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_524.54       153.79     3_678.33       0.7785          1.0115            1.0104        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_524.54       192.22     3_716.76       0.7785          1.0115            1.0104        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_524.54       233.32     3_757.86       0.7785          1.0115            1.0104        15.74
IVF-OPQ-nl158-m64 (self)                               3_524.54       648.48     4_173.02       0.7314          1.0197            1.0178        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_259.50       261.79     4_521.29       0.8391          1.0060            1.0050        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_259.50       348.31     4_607.81       0.8391          1.0060            1.0050        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_259.50       439.59     4_699.08       0.8391          1.0060            1.0050        28.67
IVF-OPQ-nl158-m128 (self)                              4_259.50     1_323.59     5_583.09       0.8113          1.0097            1.0079        28.67
IVF-OPQ-nl223-m16-np11 (query)                         3_059.06        93.58     3_152.64       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16-np14 (query)                         3_059.06       100.22     3_159.27       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16-np21 (query)                         3_059.06       117.82     3_176.87       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16 (self)                               3_059.06       274.29     3_333.34       0.4469          1.0974            1.0955         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_270.57       123.16     3_393.73       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_270.57       129.69     3_400.25       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_270.57       160.40     3_430.97       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32 (self)                               3_270.57       413.30     3_683.87       0.6182          1.0416            1.0399        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_590.82       177.61     3_768.43       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_590.82       198.21     3_789.03       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_590.82       251.23     3_842.05       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64 (self)                               3_590.82       700.90     4_291.72       0.7362          1.0189            1.0173        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_383.75       318.03     4_701.78       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_383.75       367.29     4_751.05       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_383.75       496.57     4_880.32       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128 (self)                              4_383.75     1_524.36     5_908.12       0.8131          1.0093            1.0080        36.92
IVF-OPQ-nl316-m16-np15 (query)                         3_145.15       100.59     3_245.75       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16-np17 (query)                         3_145.15       104.74     3_249.89       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16-np25 (query)                         3_145.15       127.35     3_272.50       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16 (self)                               3_145.15       278.71     3_423.87       0.4548          1.0943            1.0926         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_333.17       134.93     3_468.10       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_333.17       137.75     3_470.92       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_333.17       165.60     3_498.77       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32 (self)                               3_333.17       435.49     3_768.66       0.6243          1.0401            1.0384        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_719.57       199.94     3_919.51       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_719.57       215.98     3_935.54       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_719.57       272.77     3_992.34       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64 (self)                               3_719.57       794.11     4_513.68       0.7395          1.0183            1.0168        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_493.12       387.02     4_880.14       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_493.12       413.00     4_906.12       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_493.12       588.18     5_081.31       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128 (self)                              4_493.12     1_792.08     6_285.21       0.8145          1.0092            1.0078        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       102.55     1_941.26     2_043.81       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        102.55     6_427.19     6_529.74       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             4_738.69       663.56     5_402.25       0.2278          1.2029            1.1998         4.51
Exhaustive-OPQ-m16 (self)                              4_738.69     1_795.66     6_534.35       0.1860          1.2978            1.2978         4.51
Exhaustive-OPQ-m32 (query)                             4_939.87     1_049.52     5_989.39       0.3126          1.1446            1.1410         5.28
Exhaustive-OPQ-m32 (self)                              4_939.87     3_151.95     8_091.82       0.2577          1.2169            1.2141         5.28
Exhaustive-OPQ-m64 (query)                             5_207.34     2_035.67     7_243.01       0.4083          1.0976            1.0948         6.80
Exhaustive-OPQ-m64 (self)                              5_207.34     6_309.07    11_516.41       0.3475          1.1498            1.1473         6.80
Exhaustive-OPQ-m128 (query)                            5_785.13     3_718.04     9_503.17       0.5288          1.0566            1.0549         9.86
Exhaustive-OPQ-m128 (self)                             5_785.13    11_978.33    17_763.46       0.4657          1.0908            1.0889         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_892.54       116.30     5_008.84       0.5354          1.0536            1.0525         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_892.54       139.81     5_032.35       0.5354          1.0536            1.0525         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_892.54       143.59     5_036.14       0.5354          1.0536            1.0525         8.20
IVF-OPQ-nl158-m16 (self)                               4_892.54       277.49     5_170.03       0.4336          1.1027            1.1010         8.20
IVF-OPQ-nl158-m32-np7 (query)                          4_884.86       135.44     5_020.30       0.6793          1.0236            1.0224        11.43
IVF-OPQ-nl158-m32-np12 (query)                         4_884.86       159.52     5_044.38       0.6793          1.0236            1.0224        11.43
IVF-OPQ-nl158-m32-np17 (query)                         4_884.86       182.95     5_067.81       0.6793          1.0236            1.0224        11.43
IVF-OPQ-nl158-m32 (self)                               4_884.86       409.05     5_293.91       0.6051          1.0446            1.0425        11.43
IVF-OPQ-nl158-m64-np7 (query)                          5_156.27       180.27     5_336.54       0.7765          1.0111            1.0100        17.89
IVF-OPQ-nl158-m64-np12 (query)                         5_156.27       227.75     5_384.02       0.7765          1.0111            1.0100        17.89
IVF-OPQ-nl158-m64-np17 (query)                         5_156.27       262.63     5_418.90       0.7765          1.0111            1.0100        17.89
IVF-OPQ-nl158-m64 (self)                               5_156.27       674.73     5_831.00       0.7271          1.0202            1.0182        17.89
IVF-OPQ-nl158-m128-np7 (query)                         5_830.86       290.44     6_121.29       0.8336          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128-np12 (query)                        5_830.86       375.08     6_205.94       0.8336          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128-np17 (query)                        5_830.86       467.16     6_298.01       0.8336          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128 (self)                              5_830.86     1_368.57     7_199.43       0.8051          1.0103            1.0084        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_724.31       121.62     4_845.93       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_724.31       128.52     4_852.83       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_724.31       149.56     4_873.88       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16 (self)                               4_724.31       290.80     5_015.11       0.4416          1.0993            1.0976         9.40
IVF-OPQ-nl223-m32-np11 (query)                         5_085.56       157.90     5_243.46       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32-np14 (query)                         5_085.56       166.76     5_252.32       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32-np21 (query)                         5_085.56       188.92     5_274.48       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32 (self)                               5_085.56       429.81     5_515.36       0.6076          1.0439            1.0421        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_554.08       209.53     5_763.60       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_554.08       234.38     5_788.46       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_554.08       281.07     5_835.15       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64 (self)                               5_554.08       738.09     6_292.17       0.7310          1.0196            1.0179        22.15
IVF-OPQ-nl223-m128-np11 (query)                        6_118.68       355.23     6_473.91       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128-np14 (query)                        6_118.68       399.42     6_518.11       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128-np21 (query)                        6_118.68       531.41     6_650.09       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128 (self)                              6_118.68     1_564.71     7_683.39       0.8079          1.0099            1.0083        39.14
IVF-OPQ-nl316-m16-np15 (query)                         5_046.20       138.19     5_184.39       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16-np17 (query)                         5_046.20       141.37     5_187.57       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16-np25 (query)                         5_046.20       154.32     5_200.52       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16 (self)                               5_046.20       319.23     5_365.43       0.4474          1.0969            1.0954        11.88
IVF-OPQ-nl316-m32-np15 (query)                         5_426.24       182.97     5_609.21       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32-np17 (query)                         5_426.24       173.71     5_599.95       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32-np25 (query)                         5_426.24       205.61     5_631.85       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32 (self)                               5_426.24       465.48     5_891.71       0.6111          1.0430            1.0413        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_833.38       232.73     6_066.11       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_833.38       244.98     6_078.36       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_833.38       305.67     6_139.05       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64 (self)                               5_833.38       840.10     6_673.48       0.7344          1.0190            1.0175        28.98
IVF-OPQ-nl316-m128-np15 (query)                        6_782.62       438.10     7_220.72       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128-np17 (query)                        6_782.62       444.50     7_227.12       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128-np25 (query)                        6_782.62       622.12     7_404.74       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128 (self)                              6_782.62     1_874.59     8_657.21       0.8096          1.0096            1.0082        51.78
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Cell embeddings

Lastly, also here the synthetic data that resembles the embeddings generated by
single cell models.

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.15       698.70       731.85       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.15     2_276.87     2_310.01       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_455.65       520.52     1_976.17       0.7915          1.0818            1.0683         1.51
Exhaustive-OPQ-m16 (self)                              1_455.65     1_670.42     3_126.08       0.7235          1.1500            1.1252         1.51
Exhaustive-OPQ-m32 (query)                             1_635.08       897.88     2_532.96       0.8299          1.0537            1.0423         2.28
Exhaustive-OPQ-m32 (self)                              1_635.08     2_919.32     4_554.40       0.7758          1.0978            1.0769         2.28
Exhaustive-OPQ-m64 (query)                             2_041.57     1_902.87     3_944.44       0.8560          1.0398            1.0294         3.80
Exhaustive-OPQ-m64 (self)                              2_041.57     6_253.10     8_294.67       0.8090          1.0724            1.0538         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_553.20        83.44     1_636.64       0.8911          1.0206            1.0158         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_553.20       105.74     1_658.94       0.8920          1.0201            1.0156         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_553.20       133.07     1_686.27       0.8920          1.0200            1.0156         4.39
IVF-OPQ-nl158-m16 (self)                               1_553.20       410.29     1_963.50       0.8499          1.0393            1.0311         4.39
IVF-OPQ-nl158-m32-np7 (query)                          1_798.28       101.44     1_899.72       0.9117          1.0132            1.0097         7.62
IVF-OPQ-nl158-m32-np12 (query)                         1_798.28       152.06     1_950.34       0.9128          1.0127            1.0094         7.62
IVF-OPQ-nl158-m32-np17 (query)                         1_798.28       203.49     2_001.77       0.9128          1.0126            1.0094         7.62
IVF-OPQ-nl158-m32 (self)                               1_798.28       640.63     2_438.91       0.8783          1.0253            1.0190         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_128.07       159.16     2_287.22       0.9248          1.0100            1.0064        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_128.07       249.92     2_377.99       0.9259          1.0095            1.0062        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_128.07       341.61     2_469.68       0.9259          1.0094            1.0062        14.08
IVF-OPQ-nl158-m64 (self)                               2_128.07     1_060.49     3_188.56       0.8977          1.0182            1.0127        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_553.74        82.48     1_636.21       0.8969          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_553.74        94.76     1_648.50       0.8970          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_553.74       136.97     1_690.70       0.8970          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16 (self)                               1_553.74       390.88     1_944.62       0.8574          1.0356            1.0273         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_799.73       109.60     1_909.33       0.9154          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_799.73       129.90     1_929.63       0.9155          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_799.73       187.05     1_986.78       0.9156          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32 (self)                               1_799.73       587.00     2_386.73       0.8825          1.0234            1.0176         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_106.94       181.55     2_288.49       0.9266          1.0091            1.0060        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_106.94       227.41     2_334.35       0.9268          1.0090            1.0060        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_106.94       321.58     2_428.52       0.9268          1.0090            1.0060        18.21
IVF-OPQ-nl223-m64 (self)                               2_106.94       996.02     3_102.97       0.8988          1.0176            1.0123        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_618.18        85.23     1_703.41       0.9020          1.0163            1.0125         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_618.18        90.70     1_708.88       0.9021          1.0163            1.0124         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_618.18       128.37     1_746.55       0.9021          1.0163            1.0124         7.26
IVF-OPQ-nl316-m16 (self)                               1_618.18       352.81     1_970.99       0.8638          1.0327            1.0243         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_827.45       118.93     1_946.38       0.9182          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_827.45       128.36     1_955.81       0.9182          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_827.45       181.13     2_008.58       0.9183          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32 (self)                               1_827.45       550.50     2_377.95       0.8852          1.0224            1.0166        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_192.79       200.09     2_392.88       0.9288          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_192.79       220.24     2_413.03       0.9289          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_192.79       315.36     2_508.14       0.9289          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64 (self)                               2_192.79       968.48     3_161.26       0.9011          1.0166            1.0116        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.89     1_309.66     1_379.55       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.89     4_421.44     4_491.34       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             2_996.19       585.26     3_581.45       0.7548          1.1139            1.0983         2.76
Exhaustive-OPQ-m16 (self)                              2_996.19     1_750.73     4_746.92       0.6783          1.2043            1.1743         2.76
Exhaustive-OPQ-m32 (query)                             3_193.19       972.58     4_165.77       0.8059          1.0693            1.0573         3.53
Exhaustive-OPQ-m32 (self)                              3_193.19     3_038.58     6_231.77       0.7451          1.1246            1.1019         3.53
Exhaustive-OPQ-m64 (query)                             3_517.50     1_967.03     5_484.52       0.8410          1.0458            1.0366         5.05
Exhaustive-OPQ-m64 (self)                              3_517.50     6_326.38     9_843.88       0.7916          1.0819            1.0657         5.05
Exhaustive-OPQ-m128 (query)                            4_163.00     3_684.31     7_847.31       0.9200          1.0107            1.0070         8.11
Exhaustive-OPQ-m128 (self)                             4_163.00    11_935.54    16_098.54       0.8931          1.0194            1.0139         8.11
IVF-OPQ-nl158-m16-np7 (query)                          3_017.95        97.48     3_115.43       0.8896          1.0221            1.0167         6.04
IVF-OPQ-nl158-m16-np12 (query)                         3_017.95       132.04     3_149.99       0.8900          1.0219            1.0166         6.04
IVF-OPQ-nl158-m16-np17 (query)                         3_017.95       160.25     3_178.20       0.8900          1.0219            1.0166         6.04
IVF-OPQ-nl158-m16 (self)                               3_017.95       421.34     3_439.29       0.8455          1.0452            1.0316         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_186.29       126.80     3_313.10       0.9010          1.0174            1.0128         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_186.29       180.35     3_366.64       0.9015          1.0172            1.0126         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_186.29       233.50     3_419.79       0.9015          1.0171            1.0126         9.27
IVF-OPQ-nl158-m32 (self)                               3_186.29       634.46     3_820.75       0.8625          1.0350            1.0243         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_496.45       181.86     3_678.31       0.9110          1.0140            1.0098        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_496.45       275.81     3_772.26       0.9115          1.0137            1.0097        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_496.45       364.58     3_861.02       0.9115          1.0137            1.0097        15.74
IVF-OPQ-nl158-m64 (self)                               3_496.45     1_039.81     4_536.26       0.8769          1.0274            1.0192        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_232.98       330.77     4_563.74       0.9609          1.0028            1.0001        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_232.98       494.80     4_727.78       0.9616          1.0026            1.0000        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_232.98       685.29     4_918.27       0.9616          1.0026            1.0000        28.67
IVF-OPQ-nl158-m128 (self)                              4_232.98     2_085.34     6_318.31       0.9449          1.0056            1.0015        28.67
IVF-OPQ-nl223-m16-np11 (query)                         3_076.12       111.78     3_187.89       0.9001          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16-np14 (query)                         3_076.12       122.61     3_198.72       0.9002          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16-np21 (query)                         3_076.12       163.04     3_239.16       0.9002          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16 (self)                               3_076.12       415.96     3_492.08       0.8566          1.0385            1.0263         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_248.14       145.24     3_393.38       0.9080          1.0153            1.0109        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_248.14       168.39     3_416.53       0.9081          1.0152            1.0109        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_248.14       225.68     3_473.82       0.9081          1.0152            1.0109        11.43
IVF-OPQ-nl223-m32 (self)                               3_248.14       600.41     3_848.55       0.8697          1.0314            1.0212        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_670.78       210.18     3_880.96       0.9179          1.0117            1.0080        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_670.78       254.10     3_924.88       0.9180          1.0116            1.0080        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_670.78       353.00     4_023.78       0.9180          1.0116            1.0080        19.93
IVF-OPQ-nl223-m64 (self)                               3_670.78     1_014.98     4_685.76       0.8844          1.0239            1.0161        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_352.73       384.67     4_737.40       0.9664          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_352.73       469.50     4_822.23       0.9666          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_352.73       678.11     5_030.84       0.9666          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128 (self)                              4_352.73     2_084.05     6_436.79       0.9487          1.0052            1.0008        36.92
IVF-OPQ-nl316-m16-np15 (query)                         3_166.74       113.49     3_280.24       0.9059          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16-np17 (query)                         3_166.74       120.78     3_287.52       0.9060          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16-np25 (query)                         3_166.74       160.13     3_326.87       0.9060          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16 (self)                               3_166.74       383.83     3_550.57       0.8666          1.0330            1.0223         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_388.73       153.22     3_541.95       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_388.73       163.52     3_552.26       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_388.73       217.91     3_606.65       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32 (self)                               3_388.73       586.22     3_974.95       0.8798          1.0262            1.0176        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_744.46       233.48     3_977.94       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_744.46       253.11     3_997.58       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_744.46       356.43     4_100.90       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64 (self)                               3_744.46     1_015.46     4_759.92       0.8895          1.0216            1.0145        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_604.69       440.06     5_044.75       0.9684          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_604.69       487.97     5_092.66       0.9685          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_604.69       710.71     5_315.40       0.9685          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128 (self)                              4_604.69     2_187.36     6_792.05       0.9511          1.0049            1.0005        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       102.46     1_938.61     2_041.07       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        102.46     6_460.95     6_563.42       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             4_985.64       668.36     5_654.01       0.7383          1.1310            1.1123         4.51
Exhaustive-OPQ-m16 (self)                              4_985.64     1_810.71     6_796.35       0.6589          1.2299            1.1973         4.51
Exhaustive-OPQ-m32 (query)                             4_933.35     1_050.53     5_983.88       0.8490          1.0412            1.0319         5.28
Exhaustive-OPQ-m32 (self)                              4_933.35     3_059.49     7_992.84       0.8007          1.0713            1.0579         5.28
Exhaustive-OPQ-m64 (query)                             5_665.11     2_031.91     7_697.02       0.8797          1.0255            1.0187         6.80
Exhaustive-OPQ-m64 (self)                              5_665.11     6_375.76    12_040.87       0.8412          1.0441            1.0343         6.80
Exhaustive-OPQ-m128 (query)                            6_033.26     3_752.83     9_786.09       0.9050          1.0147            1.0105         9.86
Exhaustive-OPQ-m128 (self)                             6_033.26    11_931.00    17_964.26       0.8745          1.0261            1.0199         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_975.85       145.28     5_121.13       0.8940          1.0213            1.0153         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_975.85       167.55     5_143.40       0.8941          1.0212            1.0153         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_975.85       191.75     5_167.60       0.8941          1.0212            1.0153         8.20
IVF-OPQ-nl158-m16 (self)                               4_975.85       426.40     5_402.25       0.8504          1.0416            1.0289         8.20
IVF-OPQ-nl158-m32-np7 (query)                          5_000.65       158.44     5_159.09       0.9385          1.0080            1.0032        11.43
IVF-OPQ-nl158-m32-np12 (query)                         5_000.65       205.11     5_205.76       0.9387          1.0079            1.0032        11.43
IVF-OPQ-nl158-m32-np17 (query)                         5_000.65       257.02     5_257.67       0.9387          1.0079            1.0032        11.43
IVF-OPQ-nl158-m32 (self)                               5_000.65       671.70     5_672.35       0.9109          1.0168            1.0067        11.43
IVF-OPQ-nl158-m64-np7 (query)                          5_123.38       214.00     5_337.38       0.9532          1.0047            1.0009        17.89
IVF-OPQ-nl158-m64-np12 (query)                         5_123.38       299.21     5_422.58       0.9534          1.0046            1.0009        17.89
IVF-OPQ-nl158-m64-np17 (query)                         5_123.38       384.73     5_508.11       0.9534          1.0046            1.0009        17.89
IVF-OPQ-nl158-m64 (self)                               5_123.38     1_059.16     6_182.54       0.9305          1.0107            1.0029        17.89
IVF-OPQ-nl158-m128-np7 (query)                         5_839.71       355.19     6_194.90       0.9617          1.0032            1.0000        30.82
IVF-OPQ-nl158-m128-np12 (query)                        5_839.71       527.99     6_367.70       0.9620          1.0031            1.0000        30.82
IVF-OPQ-nl158-m128-np17 (query)                        5_839.71       721.00     6_560.72       0.9620          1.0031            1.0000        30.82
IVF-OPQ-nl158-m128 (self)                              5_839.71     2_100.28     7_940.00       0.9405          1.0077            1.0015        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_860.78       134.88     4_995.65       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_860.78       151.38     5_012.15       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_860.78       183.39     5_044.17       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16 (self)                               4_860.78       429.55     5_290.33       0.8589          1.0368            1.0255         9.40
IVF-OPQ-nl223-m32-np11 (query)                         4_924.46       171.77     5_096.23       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32-np14 (query)                         4_924.46       196.24     5_120.70       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32-np21 (query)                         4_924.46       248.77     5_173.23       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32 (self)                               4_924.46       628.09     5_552.55       0.9147          1.0151            1.0061        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_368.24       236.49     5_604.73       0.9547          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_368.24       278.92     5_647.16       0.9547          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_368.24       376.80     5_745.04       0.9548          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64 (self)                               5_368.24     1_044.77     6_413.01       0.9334          1.0097            1.0026        22.15
IVF-OPQ-nl223-m128-np11 (query)                        6_146.30       420.52     6_566.83       0.9641          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128-np14 (query)                        6_146.30       507.78     6_654.08       0.9642          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128-np21 (query)                        6_146.30       716.22     6_862.52       0.9642          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128 (self)                              6_146.30     2_147.86     8_294.17       0.9436          1.0066            1.0011        39.14
IVF-OPQ-nl316-m16-np15 (query)                         5_073.74       143.06     5_216.80       0.9043          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16-np17 (query)                         5_073.74       152.66     5_226.40       0.9044          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16-np25 (query)                         5_073.74       182.56     5_256.30       0.9044          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16 (self)                               5_073.74       397.84     5_471.59       0.8654          1.0330            1.0227        11.88
IVF-OPQ-nl316-m32-np15 (query)                         5_240.41       179.26     5_419.66       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32-np17 (query)                         5_240.41       188.92     5_429.33       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32-np25 (query)                         5_240.41       254.83     5_495.24       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32 (self)                               5_240.41       614.36     5_854.76       0.9189          1.0138            1.0053        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_727.73       265.57     5_993.30       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_727.73       282.22     6_009.95       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_727.73       376.64     6_104.38       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64 (self)                               5_727.73     1_078.07     6_805.80       0.9358          1.0090            1.0023        28.98
IVF-OPQ-nl316-m128-np15 (query)                        6_462.95       476.00     6_938.95       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128-np17 (query)                        6_462.95       522.52     6_985.47       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128-np25 (query)                        6_462.95       743.28     7_206.22       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128 (self)                              6_462.95     2_220.42     8_683.36       0.9466          1.0060            1.0008        51.78
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### SOAR-PQ and SOAR-OPQ

[SOAR](benchmarks_standard.md#soar) spilling on top of IVF-PQ and IVF-OPQ. On
exact full-vector search spilling loses, because probing one more cell there
costs nothing fixed. PQ changes the arithmetic a little: codes are residuals
against a cell centroid, so the ADC table differs per cell. The query part of
that table is built once per query (by GEMM over a block of queries in
`query_batch`), and the per-cell part is precomputed at build time (up to a
256 MiB budget, see `set_cell_terms_budget`), so each probed cell still pays `m * 256` additions before it scores a candidate. At
50k points and a few hundred cells that is the same order as scanning the cell
itself. Pulling the spilled candidates out of cells that are probed anyway is
the bet; whether it pays against simply probing more cells is what the tables
answer.

Spilling costs `2 * n * m` code bytes instead of `n * m`. The comparison that
matters is therefore against an IVF-PQ index with **twice the subspaces**, which
is the third column in sweep A. Beating IVF-PQ at the same `m` whilst using
twice the memory would prove nothing.

OPQ adds a learned rotation on top: codes are `PQ(R * r)`, and the lookup table
is built from the *rotated* query residual. `R` is orthogonal, so distances hold
only when both sides are rotated.

**Tunable parameters:**

- *Subvector width*: Fixed at 16 here, so `m = dim / 16` and the equal-memory
  column runs `2 * m`, which stays a divisor of `dim` for any `dim` that is a
  multiple of 16.
- *Number of lists (nl)*: Skewed lower than the exact-search SOAR sweep, since
  every probed cell carries the fixed `m * 256` table cost on top of its scan.
- *Number of probes (np)*: As SOAR, skewed low. Read recall against query time,
  not against `nprobe`.
- *Rule*: The three secondary-assignment rules from
  [SOAR](benchmarks_standard.md#soar), swept in the second table.

Default target is 50k cell embeddings at 512 dimensions, the foundation-model
regime where PQ earns its place.

#### SOAR-PQ

<details>
<summary><b>SOAR-PQ - Euclidean (Correlated, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.19     1_353.24     1_421.44       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      832.44        68.18       900.62       0.3450          1.0763            1.0750         6.21
IVFPQ-m64-nl111-np1                                      934.01        90.23     1_024.24       0.4472          1.0523            1.0446        11.21
SOARPQ-shift0.5-m32-nl111-np1                            946.82        77.95     1_024.77       0.3331          1.1249            1.0779         8.70
IVFPQ-m32-nl111-np2                                      832.44        86.54       918.98       0.3476          1.0754            1.0744         6.21
IVFPQ-m64-nl111-np2                                      934.01       111.18     1_045.20       0.4530          1.0507            1.0437        11.21
SOARPQ-shift0.5-m32-nl111-np2                            946.82        84.14     1_030.96       0.3464          1.0763            1.0748         8.70
IVFPQ-m32-nl111-np4                                      832.44        91.56       924.00       0.3477          1.0754            1.0743         6.21
IVFPQ-m64-nl111-np4                                      934.01       129.05     1_063.06       0.4535          1.0506            1.0436        11.21
SOARPQ-shift0.5-m32-nl111-np4                            946.82        97.18     1_043.99       0.3477          1.0754            1.0743         8.70
IVFPQ-m32-nl111-np5                                      832.44        97.64       930.08       0.3477          1.0754            1.0743         6.21
IVFPQ-m64-nl111-np5                                      934.01       137.33     1_071.34       0.4535          1.0506            1.0436        11.21
SOARPQ-shift0.5-m32-nl111-np5                            946.82       101.42     1_048.24       0.3477          1.0754            1.0743         8.70
IVFPQ-m32-nl111-np8                                      832.44       114.90       947.34       0.3477          1.0754            1.0743         6.21
IVFPQ-m64-nl111-np8                                      934.01       164.08     1_098.09       0.4535          1.0506            1.0436        11.21
SOARPQ-shift0.5-m32-nl111-np8                            946.82       121.47     1_068.29       0.3477          1.0754            1.0743         8.70
IVFPQ-m32-nl111-np10                                     832.44       117.20       949.64       0.3477          1.0754            1.0743         6.21
IVFPQ-m64-nl111-np10                                     934.01       181.50     1_115.51       0.4535          1.0506            1.0436        11.21
SOARPQ-shift0.5-m32-nl111-np10                           946.82       130.19     1_077.00       0.3477          1.0754            1.0743         8.70
IVFPQ-m32-nl158-np1                                      994.86        61.50     1_056.37       0.3513          1.0716            1.0718         7.77
IVFPQ-m64-nl158-np1                                    1_049.74        80.70     1_130.44       0.4507          1.0491            1.0433        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_108.99        72.05     1_181.04       0.3257          1.1404            1.0777        10.26
IVFPQ-m32-nl158-np2                                      994.86        76.03     1_070.90       0.3582          1.0692            1.0703         7.77
IVFPQ-m64-nl158-np2                                    1_049.74       102.41     1_152.14       0.4651          1.0456            1.0411        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_108.99        80.94     1_189.93       0.3562          1.0723            1.0709        10.26
IVFPQ-m32-nl158-np4                                      994.86        88.92     1_083.79       0.3585          1.0691            1.0701         7.77
IVFPQ-m64-nl158-np4                                    1_049.74       127.74     1_177.48       0.4663          1.0454            1.0409        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_108.99        91.41     1_200.40       0.3582          1.0695            1.0702        10.26
IVFPQ-m32-nl158-np7                                      994.86       100.71     1_095.58       0.3586          1.0691            1.0701         7.77
IVFPQ-m64-nl158-np7                                    1_049.74       145.99     1_195.73       0.4663          1.0454            1.0409        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_108.99       107.73     1_216.72       0.3586          1.0691            1.0701        10.26
IVFPQ-m32-nl158-np8                                      994.86       106.39     1_101.26       0.3586          1.0691            1.0701         7.77
IVFPQ-m64-nl158-np8                                    1_049.74       151.93     1_201.67       0.4663          1.0454            1.0409        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_108.99       116.48     1_225.47       0.3586          1.0691            1.0701        10.26
IVFPQ-m32-nl158-np12                                     994.86       122.16     1_117.02       0.3586          1.0691            1.0701         7.77
IVFPQ-m64-nl158-np12                                   1_049.74       182.90     1_232.64       0.4663          1.0454            1.0409        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_108.99       133.58     1_242.57       0.3586          1.0691            1.0701        10.26
IVFPQ-m32-nl223-np1                                      860.06        52.34       912.40       0.3569          1.0686            1.0684         9.93
IVFPQ-m64-nl223-np1                                      960.94        65.56     1_026.51       0.4444          1.0490            1.0434        18.43
SOARPQ-shift0.5-m32-nl223-np1                          1_020.79        61.68     1_082.48       0.3265          1.1330            1.0759        12.42
IVFPQ-m32-nl223-np2                                      860.06        64.53       924.59       0.3710          1.0638            1.0651         9.93
IVFPQ-m64-nl223-np2                                      960.94        82.61     1_043.55       0.4763          1.0424            1.0384        18.43
SOARPQ-shift0.5-m32-nl223-np2                          1_020.79        72.71     1_093.51       0.3662          1.0680            1.0675        12.42
IVFPQ-m32-nl223-np4                                      860.06        81.71       941.77       0.3732          1.0633            1.0645         9.93
IVFPQ-m64-nl223-np4                                      960.94       110.38     1_071.32       0.4831          1.0413            1.0373        18.43
SOARPQ-shift0.5-m32-nl223-np4                          1_020.79        85.60     1_106.39       0.3720          1.0645            1.0650        12.42
IVFPQ-m32-nl223-np8                                      860.06       102.36       962.42       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np8                                      960.94       146.79     1_107.73       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np8                          1_020.79       106.08     1_126.87       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl223-np11                                     860.06       115.54       975.60       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np11                                     960.94       168.35     1_129.29       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np11                         1_020.79       117.70     1_138.49       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl223-np14                                     860.06       127.29       987.34       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np14                                     960.94       189.94     1_150.89       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np14                         1_020.79       127.87     1_148.66       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl316-np1                                      909.20        50.30       959.50       0.3578          1.0669            1.0670        13.02
IVFPQ-m64-nl316-np1                                    1_016.78        60.38     1_077.16       0.4395          1.0477            1.0440        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_096.20        57.42     1_153.62       0.3237          1.1327            1.0722        15.52
IVFPQ-m32-nl316-np2                                      909.20        59.47       968.66       0.3780          1.0605            1.0626        13.02
IVFPQ-m64-nl316-np2                                    1_016.78        73.87     1_090.65       0.4801          1.0392            1.0376        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_096.20        68.37     1_164.57       0.3720          1.0646            1.0653        15.52
IVFPQ-m32-nl316-np4                                      909.20        75.68       984.88       0.3827          1.0595            1.0615        13.02
IVFPQ-m64-nl316-np4                                    1_016.78        99.52     1_116.30       0.4932          1.0373            1.0358        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_096.20        83.72     1_179.93       0.3789          1.0620            1.0627        15.52
IVFPQ-m32-nl316-np8                                      909.20        97.45     1_006.65       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np8                                    1_016.78       141.06     1_157.84       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_096.20       100.71     1_196.91       0.3830          1.0597            1.0615        15.52
IVFPQ-m32-nl316-np15                                     909.20       124.50     1_033.70       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np15                                   1_016.78       188.53     1_205.32       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_096.20       124.91     1_221.11       0.3833          1.0594            1.0614        15.52
IVFPQ-m32-nl316-np17                                     909.20       142.72     1_051.92       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np17                                   1_016.78       201.90     1_218.68       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_096.20       132.08     1_228.29       0.3833          1.0594            1.0614        15.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
-----------------------------
Sweep B: rule comparison at nlist=158
-----------------------------
Building SOAR-PQ (rule=near, nlist=158)...
  Querying rule=near, nprobe=1...
  Querying rule=near, nprobe=2...
  Querying rule=near, nprobe=4...
  Querying rule=near, nprobe=7...
  Querying rule=near, nprobe=8...
  Querying rule=near, nprobe=12...
Building SOAR-PQ (rule=shift0.3, nlist=158)...
  Querying rule=shift0.3, nprobe=1...
  Querying rule=shift0.3, nprobe=2...
  Querying rule=shift0.3, nprobe=4...
  Querying rule=shift0.3, nprobe=7...
  Querying rule=shift0.3, nprobe=8...
  Querying rule=shift0.3, nprobe=12...
Building SOAR-PQ (rule=shift0.7, nlist=158)...
  Querying rule=shift0.7, nprobe=1...
  Querying rule=shift0.7, nprobe=2...
  Querying rule=shift0.7, nprobe=4...
  Querying rule=shift0.7, nprobe=7...
  Querying rule=shift0.7, nprobe=8...
  Querying rule=shift0.7, nprobe=12...
Building SOAR-PQ (rule=orth1, nlist=158)...
  Querying rule=orth1, nprobe=1...
  Querying rule=orth1, nprobe=2...
  Querying rule=orth1, nprobe=4...
  Querying rule=orth1, nprobe=7...
  Querying rule=orth1, nprobe=8...
  Querying rule=orth1, nprobe=12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.19     1_353.24     1_421.44       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_108.83        75.13     1_183.96       0.3269          1.1388            1.0776        10.26
SOARPQ-near-np2                                        1_108.83        80.51     1_189.34       0.3565          1.0721            1.0708        10.26
SOARPQ-near-np4                                        1_108.83        98.66     1_207.50       0.3583          1.0694            1.0702        10.26
SOARPQ-near-np7                                        1_108.83       107.54     1_216.38       0.3586          1.0691            1.0701        10.26
SOARPQ-near-np8                                        1_108.83       108.95     1_217.78       0.3586          1.0691            1.0701        10.26
SOARPQ-near-np12                                       1_108.83       127.57     1_236.40       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.3-np1                                    1_107.71        73.73     1_181.43       0.3262          1.1396            1.0777        10.26
SOARPQ-shift0.3-np2                                    1_107.71        82.14     1_189.85       0.3563          1.0722            1.0709        10.26
SOARPQ-shift0.3-np4                                    1_107.71        89.18     1_196.88       0.3582          1.0694            1.0702        10.26
SOARPQ-shift0.3-np7                                    1_107.71       105.01     1_212.72       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.3-np8                                    1_107.71       110.99     1_218.70       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.3-np12                                   1_107.71       130.03     1_237.73       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.7-np1                                    1_134.77        74.22     1_208.99       0.3255          1.1411            1.0777        10.26
SOARPQ-shift0.7-np2                                    1_134.77        80.95     1_215.73       0.3562          1.0723            1.0709        10.26
SOARPQ-shift0.7-np4                                    1_134.77        92.13     1_226.91       0.3582          1.0695            1.0702        10.26
SOARPQ-shift0.7-np7                                    1_134.77       109.31     1_244.08       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.7-np8                                    1_134.77       111.48     1_246.25       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.7-np12                                   1_134.77       128.72     1_263.50       0.3586          1.0691            1.0701        10.26
SOARPQ-orth1-np1                                       1_121.58        71.04     1_192.62       0.3266          1.1399            1.0776        10.26
SOARPQ-orth1-np2                                       1_121.58        81.09     1_202.66       0.3565          1.0721            1.0708        10.26
SOARPQ-orth1-np4                                       1_121.58        89.96     1_211.54       0.3583          1.0694            1.0702        10.26
SOARPQ-orth1-np7                                       1_121.58       107.90     1_229.48       0.3586          1.0691            1.0701        10.26
SOARPQ-orth1-np8                                       1_121.58       111.41     1_232.99       0.3586          1.0691            1.0701        10.26
SOARPQ-orth1-np12                                      1_121.58       126.82     1_248.39       0.3586          1.0691            1.0701        10.26
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Euclidean (LowRank, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.26     1_300.13     1_368.39       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      809.90        69.57       879.48       0.4796          1.0770            1.0730         6.21
IVFPQ-m64-nl111-np1                                      909.01        94.16     1_003.17       0.6136          1.0402            1.0354        11.21
SOARPQ-shift0.5-m32-nl111-np1                            948.67        73.83     1_022.50       0.4717          1.0889            1.0754         8.70
IVFPQ-m32-nl111-np2                                      809.90        76.79       886.69       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np2                                      909.01       102.81     1_011.82       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np2                            948.67        83.34     1_032.01       0.4866          1.0752            1.0720         8.70
IVFPQ-m32-nl111-np4                                      809.90        87.76       897.66       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np4                                      909.01       120.40     1_029.41       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np4                            948.67        89.63     1_038.30       0.4876          1.0738            1.0717         8.70
IVFPQ-m32-nl111-np5                                      809.90        91.32       901.22       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np5                                      909.01       131.17     1_040.18       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np5                            948.67        99.81     1_048.48       0.4876          1.0738            1.0717         8.70
IVFPQ-m32-nl111-np8                                      809.90       111.45       921.35       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np8                                      909.01       156.76     1_065.77       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np8                            948.67       124.35     1_073.02       0.4876          1.0738            1.0717         8.70
IVFPQ-m32-nl111-np10                                     809.90       116.98       926.88       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np10                                     909.01       177.21     1_086.22       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np10                           948.67       143.27     1_091.94       0.4876          1.0738            1.0717         8.70
IVFPQ-m32-nl158-np1                                      989.39        63.92     1_053.31       0.4506          1.0868            1.0811         7.77
IVFPQ-m64-nl158-np1                                    1_071.48        81.60     1_153.09       0.5626          1.0523            1.0430        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_181.48        72.40     1_253.88       0.4773          1.0794            1.0759        10.26
IVFPQ-m32-nl158-np2                                      989.39        73.53     1_062.91       0.4848          1.0742            1.0725         7.77
IVFPQ-m64-nl158-np2                                    1_071.48        98.27     1_169.75       0.6213          1.0369            1.0349        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_181.48        78.01     1_259.48       0.4887          1.0735            1.0718        10.26
IVFPQ-m32-nl158-np4                                      989.39        83.78     1_073.17       0.4900          1.0727            1.0709         7.77
IVFPQ-m64-nl158-np4                                    1_071.48       115.84     1_187.33       0.6307          1.0350            1.0335        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_181.48        86.37     1_267.85       0.4902          1.0727            1.0709        10.26
IVFPQ-m32-nl158-np7                                      989.39        96.80     1_086.18       0.4902          1.0727            1.0708         7.77
IVFPQ-m64-nl158-np7                                    1_071.48       142.04     1_213.53       0.6310          1.0349            1.0334        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_181.48       101.97     1_283.45       0.4902          1.0727            1.0708        10.26
IVFPQ-m32-nl158-np8                                      989.39       106.34     1_095.72       0.4902          1.0727            1.0708         7.77
IVFPQ-m64-nl158-np8                                    1_071.48       149.30     1_220.79       0.6310          1.0349            1.0334        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_181.48       103.93     1_285.40       0.4902          1.0727            1.0708        10.26
IVFPQ-m32-nl158-np12                                     989.39       118.45     1_107.83       0.4902          1.0727            1.0708         7.77
IVFPQ-m64-nl158-np12                                   1_071.48       179.14     1_250.63       0.6310          1.0349            1.0334        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_181.48       125.63     1_307.10       0.4902          1.0727            1.0708        10.26
IVFPQ-m32-nl223-np1                                      889.50        57.73       947.24       0.4063          1.1015            1.0960         9.93
IVFPQ-m64-nl223-np1                                      959.20        70.46     1_029.66       0.4889          1.0698            1.0619        18.43
SOARPQ-shift0.5-m32-nl223-np1                          1_032.38        66.08     1_098.45       0.4647          1.0813            1.0790        12.42
IVFPQ-m32-nl223-np2                                      889.50        68.23       957.74       0.4684          1.0788            1.0771         9.93
IVFPQ-m64-nl223-np2                                      959.20        87.80     1_047.00       0.5916          1.0430            1.0398        18.43
SOARPQ-shift0.5-m32-nl223-np2                          1_032.38        74.03     1_106.41       0.4845          1.0744            1.0728        12.42
IVFPQ-m32-nl223-np4                                      889.50        81.13       970.63       0.4891          1.0725            1.0711         9.93
IVFPQ-m64-nl223-np4                                      959.20       110.51     1_069.71       0.6300          1.0350            1.0334        18.43
SOARPQ-shift0.5-m32-nl223-np4                          1_032.38        84.43     1_116.81       0.4906          1.0722            1.0705        12.42
IVFPQ-m32-nl223-np8                                      889.50        98.96       988.46       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np8                                      959.20       142.08     1_101.28       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np8                          1_032.38        99.57     1_131.95       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl223-np11                                     889.50       108.91       998.41       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np11                                     959.20       163.33     1_122.53       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np11                         1_032.38       111.74     1_144.12       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl223-np14                                     889.50       116.20     1_005.71       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np14                                     959.20       186.21     1_145.41       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np14                         1_032.38       122.69     1_155.07       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl316-np1                                      950.28        50.80     1_001.08       0.3503          1.1213            1.1184        13.02
IVFPQ-m64-nl316-np1                                    1_036.34        60.43     1_096.77       0.3990          1.0925            1.0871        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_111.79        58.58     1_170.37       0.4261          1.0933            1.0924        15.52
IVFPQ-m32-nl316-np2                                      950.28        59.09     1_009.37       0.4261          1.0917            1.0908        13.02
IVFPQ-m64-nl316-np2                                    1_036.34        74.21     1_110.55       0.5212          1.0577            1.0551        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_111.79        68.59     1_180.38       0.4658          1.0802            1.0791        15.52
IVFPQ-m32-nl316-np4                                      950.28        79.79     1_030.07       0.4735          1.0772            1.0760        13.02
IVFPQ-m64-nl316-np4                                    1_036.34       100.59     1_136.93       0.6051          1.0398            1.0378        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_111.79        81.25     1_193.04       0.4837          1.0745            1.0734        15.52
IVFPQ-m32-nl316-np8                                      950.28        94.22     1_044.50       0.4869          1.0734            1.0722        13.02
IVFPQ-m64-nl316-np8                                    1_036.34       137.68     1_174.02       0.6333          1.0342            1.0327        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_111.79        97.80     1_209.59       0.4871          1.0733            1.0721        15.52
IVFPQ-m32-nl316-np15                                     950.28       118.54     1_068.82       0.4874          1.0732            1.0720        13.02
IVFPQ-m64-nl316-np15                                   1_036.34       185.51     1_221.84       0.6347          1.0339            1.0324        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_111.79       121.10     1_232.89       0.4874          1.0732            1.0720        15.52
IVFPQ-m32-nl316-np17                                     950.28       125.60     1_075.88       0.4874          1.0732            1.0720        13.02
IVFPQ-m64-nl316-np17                                   1_036.34       199.66     1_235.99       0.6347          1.0339            1.0324        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_111.79       129.81     1_241.60       0.4874          1.0732            1.0720        15.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
-----------------------------
Sweep B: rule comparison at nlist=158
-----------------------------
Building SOAR-PQ (rule=near, nlist=158)...
  Querying rule=near, nprobe=1...
  Querying rule=near, nprobe=2...
  Querying rule=near, nprobe=4...
  Querying rule=near, nprobe=7...
  Querying rule=near, nprobe=8...
  Querying rule=near, nprobe=12...
Building SOAR-PQ (rule=shift0.3, nlist=158)...
  Querying rule=shift0.3, nprobe=1...
  Querying rule=shift0.3, nprobe=2...
  Querying rule=shift0.3, nprobe=4...
  Querying rule=shift0.3, nprobe=7...
  Querying rule=shift0.3, nprobe=8...
  Querying rule=shift0.3, nprobe=12...
Building SOAR-PQ (rule=shift0.7, nlist=158)...
  Querying rule=shift0.7, nprobe=1...
  Querying rule=shift0.7, nprobe=2...
  Querying rule=shift0.7, nprobe=4...
  Querying rule=shift0.7, nprobe=7...
  Querying rule=shift0.7, nprobe=8...
  Querying rule=shift0.7, nprobe=12...
Building SOAR-PQ (rule=orth1, nlist=158)...
  Querying rule=orth1, nprobe=1...
  Querying rule=orth1, nprobe=2...
  Querying rule=orth1, nprobe=4...
  Querying rule=orth1, nprobe=7...
  Querying rule=orth1, nprobe=8...
  Querying rule=orth1, nprobe=12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.26     1_300.13     1_368.39       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_114.33        73.37     1_187.70       0.4766          1.0798            1.0760        10.26
SOARPQ-near-np2                                        1_114.33        77.73     1_192.05       0.4888          1.0735            1.0718        10.26
SOARPQ-near-np4                                        1_114.33        87.33     1_201.66       0.4902          1.0727            1.0709        10.26
SOARPQ-near-np7                                        1_114.33        98.89     1_213.21       0.4902          1.0727            1.0708        10.26
SOARPQ-near-np8                                        1_114.33       102.31     1_216.63       0.4902          1.0727            1.0708        10.26
SOARPQ-near-np12                                       1_114.33       131.86     1_246.19       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.3-np1                                    1_125.17        70.02     1_195.20       0.4772          1.0795            1.0759        10.26
SOARPQ-shift0.3-np2                                    1_125.17        78.66     1_203.83       0.4888          1.0735            1.0718        10.26
SOARPQ-shift0.3-np4                                    1_125.17        89.56     1_214.74       0.4902          1.0727            1.0709        10.26
SOARPQ-shift0.3-np7                                    1_125.17       100.29     1_225.47       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.3-np8                                    1_125.17       104.38     1_229.55       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.3-np12                                   1_125.17       126.95     1_252.13       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.7-np1                                    1_148.93        73.56     1_222.49       0.4772          1.0794            1.0759        10.26
SOARPQ-shift0.7-np2                                    1_148.93        77.68     1_226.61       0.4887          1.0735            1.0718        10.26
SOARPQ-shift0.7-np4                                    1_148.93        88.16     1_237.08       0.4902          1.0727            1.0709        10.26
SOARPQ-shift0.7-np7                                    1_148.93       102.78     1_251.70       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.7-np8                                    1_148.93       104.15     1_253.07       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.7-np12                                   1_148.93       128.16     1_277.09       0.4902          1.0727            1.0708        10.26
SOARPQ-orth1-np1                                       1_120.01        70.82     1_190.83       0.4770          1.0795            1.0760        10.26
SOARPQ-orth1-np2                                       1_120.01        77.61     1_197.62       0.4887          1.0735            1.0718        10.26
SOARPQ-orth1-np4                                       1_120.01        88.88     1_208.89       0.4902          1.0727            1.0709        10.26
SOARPQ-orth1-np7                                       1_120.01       100.53     1_220.54       0.4902          1.0727            1.0708        10.26
SOARPQ-orth1-np8                                       1_120.01       104.28     1_224.29       0.4902          1.0727            1.0708        10.26
SOARPQ-orth1-np12                                      1_120.01       145.33     1_265.34       0.4902          1.0727            1.0708        10.26
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Euclidean (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.93     1_360.29     1_429.22       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      864.72        55.04       919.76       0.6957          1.1946            1.1094         6.21
IVFPQ-m64-nl111-np1                                      939.27        67.86     1_007.13       0.7084          1.1834            1.0985        11.21
SOARPQ-shift0.5-m32-nl111-np1                            956.90        65.37     1_022.26       0.8094          1.0790            1.0499         8.71
IVFPQ-m32-nl111-np2                                      864.72        68.40       933.12       0.8166          1.0678            1.0432         6.21
IVFPQ-m64-nl111-np2                                      939.27        91.92     1_031.19       0.8398          1.0553            1.0292        11.21
SOARPQ-shift0.5-m32-nl111-np2                            956.90        91.51     1_048.40       0.8469          1.0463            1.0348         8.71
IVFPQ-m32-nl111-np4                                      864.72        98.69       963.41       0.8524          1.0396            1.0315         6.21
IVFPQ-m64-nl111-np4                                      939.27       142.78     1_082.05       0.8810          1.0262            1.0192        11.21
SOARPQ-shift0.5-m32-nl111-np4                            956.90       135.23     1_092.13       0.8546          1.0397            1.0314         8.71
IVFPQ-m32-nl111-np5                                      864.72       112.64       977.37       0.8548          1.0382            1.0308         6.21
IVFPQ-m64-nl111-np5                                      939.27       166.56     1_105.83       0.8834          1.0248            1.0185        11.21
SOARPQ-shift0.5-m32-nl111-np5                            956.90       153.02     1_109.92       0.8552          1.0389            1.0310         8.71
IVFPQ-m32-nl111-np8                                      864.72       156.44     1_021.16       0.8559          1.0375            1.0303         6.21
IVFPQ-m64-nl111-np8                                      939.27       239.95     1_179.22       0.8847          1.0241            1.0182        11.21
SOARPQ-shift0.5-m32-nl111-np8                            956.90       196.12     1_153.01       0.8559          1.0378            1.0304         8.71
IVFPQ-m32-nl111-np10                                     864.72       187.60     1_052.32       0.8560          1.0375            1.0303         6.21
IVFPQ-m64-nl111-np10                                     939.27       288.37     1_227.64       0.8848          1.0240            1.0182        11.21
SOARPQ-shift0.5-m32-nl111-np10                           956.90       223.92     1_180.82       0.8559          1.0376            1.0303         8.71
IVFPQ-m32-nl158-np1                                      985.24        49.09     1_034.33       0.6948          1.1931            1.1102         7.77
IVFPQ-m64-nl158-np1                                    1_076.50        60.01     1_136.51       0.7041          1.1842            1.1019        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_127.23        58.49     1_185.72       0.8148          1.0760            1.0451        10.29
IVFPQ-m32-nl158-np2                                      985.24        60.84     1_046.08       0.8250          1.0626            1.0379         7.77
IVFPQ-m64-nl158-np2                                    1_076.50        78.90     1_155.40       0.8439          1.0526            1.0271        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_127.23        75.17     1_202.40       0.8575          1.0419            1.0289        10.29
IVFPQ-m32-nl158-np4                                      985.24        80.27     1_065.51       0.8648          1.0337            1.0256         7.77
IVFPQ-m64-nl158-np4                                    1_076.50       115.30     1_191.80       0.8875          1.0231            1.0166        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_127.23       107.69     1_234.91       0.8669          1.0346            1.0257        10.29
IVFPQ-m32-nl158-np7                                      985.24       116.26     1_101.50       0.8688          1.0313            1.0244         7.77
IVFPQ-m64-nl158-np7                                    1_076.50       171.22     1_247.73       0.8922          1.0204            1.0155        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_127.23       147.57     1_274.80       0.8685          1.0323            1.0248        10.29
IVFPQ-m32-nl158-np8                                      985.24       127.00     1_112.24       0.8690          1.0312            1.0243         7.77
IVFPQ-m64-nl158-np8                                    1_076.50       189.61     1_266.11       0.8925          1.0203            1.0155        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_127.23       161.52     1_288.74       0.8688          1.0319            1.0245        10.29
IVFPQ-m32-nl158-np12                                     985.24       168.46     1_153.71       0.8692          1.0311            1.0243         7.77
IVFPQ-m64-nl158-np12                                   1_076.50       258.70     1_335.20       0.8927          1.0202            1.0154        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_127.23       213.10     1_340.32       0.8691          1.0313            1.0243        10.29
IVFPQ-m32-nl223-np1                                      891.07        48.04       939.11       0.6921          1.1905            1.1182         9.93
IVFPQ-m64-nl223-np1                                      974.80        56.58     1_031.38       0.6987          1.1833            1.1111        18.43
SOARPQ-shift0.5-m32-nl223-np1                          1_041.82        56.56     1_098.39       0.8163          1.0795            1.0457        12.44
IVFPQ-m32-nl223-np2                                      891.07        57.18       948.25       0.8302          1.0608            1.0354         9.93
IVFPQ-m64-nl223-np2                                      974.80        72.01     1_046.81       0.8444          1.0531            1.0266        18.43
SOARPQ-shift0.5-m32-nl223-np2                          1_041.82        68.70     1_110.53       0.8673          1.0408            1.0255        12.44
IVFPQ-m32-nl223-np4                                      891.07        74.36       965.44       0.8770          1.0286            1.0206         9.93
IVFPQ-m64-nl223-np4                                      974.80        99.44     1_074.24       0.8951          1.0206            1.0142        18.43
SOARPQ-shift0.5-m32-nl223-np4                          1_041.82        92.73     1_134.55       0.8788          1.0317            1.0210        12.44
IVFPQ-m32-nl223-np8                                      891.07       109.85     1_000.93       0.8831          1.0253            1.0190         9.93
IVFPQ-m64-nl223-np8                                      974.80       157.15     1_131.95       0.9021          1.0172            1.0128        18.43
SOARPQ-shift0.5-m32-nl223-np8                          1_041.82       136.80     1_178.62       0.8825          1.0270            1.0194        12.44
IVFPQ-m32-nl223-np11                                     891.07       130.23     1_021.31       0.8835          1.0251            1.0189         9.93
IVFPQ-m64-nl223-np11                                     974.80       200.60     1_175.40       0.9025          1.0170            1.0127        18.43
SOARPQ-shift0.5-m32-nl223-np11                         1_041.82       169.25     1_211.07       0.8832          1.0259            1.0191        12.44
IVFPQ-m32-nl223-np14                                     891.07       157.60     1_048.67       0.8836          1.0251            1.0188         9.93
IVFPQ-m64-nl223-np14                                     974.80       243.95     1_218.75       0.9026          1.0170            1.0126        18.43
SOARPQ-shift0.5-m32-nl223-np14                         1_041.82       200.19     1_242.02       0.8835          1.0254            1.0189        12.44
IVFPQ-m32-nl316-np1                                      952.41        48.30     1_000.71       0.6743          1.2059            1.1402        13.02
IVFPQ-m64-nl316-np1                                    1_035.89        56.57     1_092.46       0.6787          1.2003            1.1353        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_127.60        53.47     1_181.07       0.8095          1.0848            1.0492        15.56
IVFPQ-m32-nl316-np2                                      952.41        57.18     1_009.59       0.8249          1.0652            1.0373        13.02
IVFPQ-m64-nl316-np2                                    1_035.89        69.28     1_105.17       0.8350          1.0594            1.0302        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_127.60        63.68     1_191.28       0.8720          1.0397            1.0237        15.56
IVFPQ-m32-nl316-np4                                      952.41        85.50     1_037.91       0.8833          1.0261            1.0182        13.02
IVFPQ-m64-nl316-np4                                    1_035.89        91.74     1_127.64       0.8979          1.0200            1.0129        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_127.60        95.29     1_222.89       0.8862          1.0293            1.0184        15.56
IVFPQ-m32-nl316-np8                                      952.41        93.74     1_046.15       0.8918          1.0216            1.0159        13.02
IVFPQ-m64-nl316-np8                                    1_035.89       137.99     1_173.88       0.9071          1.0153            1.0110        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_127.60       157.90     1_285.49       0.8908          1.0239            1.0166        15.56
IVFPQ-m32-nl316-np15                                     952.41       137.60     1_090.01       0.8924          1.0213            1.0158        13.02
IVFPQ-m64-nl316-np15                                   1_035.89       217.00     1_252.89       0.9077          1.0150            1.0109        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_127.60       173.59     1_301.19       0.8921          1.0217            1.0159        15.56
IVFPQ-m32-nl316-np17                                     952.41       156.37     1_108.79       0.8924          1.0213            1.0158        13.02
IVFPQ-m64-nl316-np17                                   1_035.89       252.57     1_288.47       0.9077          1.0150            1.0109        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_127.60       197.28     1_324.88       0.8922          1.0215            1.0158        15.56
-----------------------------------------------------------------------------------------------------------------------------------------------------
-----------------------------
Sweep B: rule comparison at nlist=158
-----------------------------
Building SOAR-PQ (rule=near, nlist=158)...
  Querying rule=near, nprobe=1...
  Querying rule=near, nprobe=2...
  Querying rule=near, nprobe=4...
  Querying rule=near, nprobe=7...
  Querying rule=near, nprobe=8...
  Querying rule=near, nprobe=12...
Building SOAR-PQ (rule=shift0.3, nlist=158)...
  Querying rule=shift0.3, nprobe=1...
  Querying rule=shift0.3, nprobe=2...
  Querying rule=shift0.3, nprobe=4...
  Querying rule=shift0.3, nprobe=7...
  Querying rule=shift0.3, nprobe=8...
  Querying rule=shift0.3, nprobe=12...
Building SOAR-PQ (rule=shift0.7, nlist=158)...
  Querying rule=shift0.7, nprobe=1...
  Querying rule=shift0.7, nprobe=2...
  Querying rule=shift0.7, nprobe=4...
  Querying rule=shift0.7, nprobe=7...
  Querying rule=shift0.7, nprobe=8...
  Querying rule=shift0.7, nprobe=12...
Building SOAR-PQ (rule=orth1, nlist=158)...
  Querying rule=orth1, nprobe=1...
  Querying rule=orth1, nprobe=2...
  Querying rule=orth1, nprobe=4...
  Querying rule=orth1, nprobe=7...
  Querying rule=orth1, nprobe=8...
  Querying rule=orth1, nprobe=12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.93     1_360.29     1_429.22       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_240.13        59.66     1_299.79       0.8136          1.0778            1.0433        10.29
SOARPQ-near-np2                                        1_240.13        75.28     1_315.41       0.8589          1.0401            1.0281        10.29
SOARPQ-near-np4                                        1_240.13       106.44     1_346.56       0.8676          1.0332            1.0251        10.29
SOARPQ-near-np7                                        1_240.13       169.72     1_409.84       0.8688          1.0317            1.0245        10.29
SOARPQ-near-np8                                        1_240.13       174.16     1_414.28       0.8690          1.0315            1.0244        10.29
SOARPQ-near-np12                                       1_240.13       215.44     1_455.56       0.8692          1.0312            1.0243        10.29
SOARPQ-shift0.3-np1                                    1_230.40        58.63     1_289.02       0.8171          1.0739            1.0436        10.29
SOARPQ-shift0.3-np2                                    1_230.40        78.32     1_308.72       0.8588          1.0406            1.0283        10.29
SOARPQ-shift0.3-np4                                    1_230.40       107.32     1_337.72       0.8672          1.0340            1.0255        10.29
SOARPQ-shift0.3-np7                                    1_230.40       164.55     1_394.95       0.8686          1.0321            1.0247        10.29
SOARPQ-shift0.3-np8                                    1_230.40       173.08     1_403.48       0.8689          1.0317            1.0244        10.29
SOARPQ-shift0.3-np12                                   1_230.40       211.93     1_442.33       0.8691          1.0312            1.0243        10.29
SOARPQ-shift0.7-np1                                    1_529.36        58.17     1_587.54       0.8120          1.0789            1.0467        10.29
SOARPQ-shift0.7-np2                                    1_529.36        79.52     1_608.88       0.8562          1.0433            1.0295        10.29
SOARPQ-shift0.7-np4                                    1_529.36       107.81     1_637.18       0.8666          1.0352            1.0259        10.29
SOARPQ-shift0.7-np7                                    1_529.36       148.75     1_678.12       0.8684          1.0326            1.0249        10.29
SOARPQ-shift0.7-np8                                    1_529.36       159.94     1_689.31       0.8688          1.0321            1.0246        10.29
SOARPQ-shift0.7-np12                                   1_529.36       210.01     1_739.38       0.8691          1.0313            1.0243        10.29
SOARPQ-orth1-np1                                       1_152.52        57.32     1_209.84       0.8140          1.0778            1.0441        10.29
SOARPQ-orth1-np2                                       1_152.52        77.02     1_229.54       0.8584          1.0413            1.0285        10.29
SOARPQ-orth1-np4                                       1_152.52       107.90     1_260.42       0.8672          1.0342            1.0254        10.29
SOARPQ-orth1-np7                                       1_152.52       156.43     1_308.95       0.8686          1.0322            1.0247        10.29
SOARPQ-orth1-np8                                       1_152.52       167.15     1_319.67       0.8689          1.0318            1.0244        10.29
SOARPQ-orth1-np12                                      1_152.52       208.26     1_360.78       0.8691          1.0312            1.0243        10.29
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Cosine (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        74.27     1_345.53     1_419.80       1.0000          1.0000            1.0000        97.85
IVFPQ-m32-nl111-np1                                      878.48        52.34       930.82       0.7656          1.1464            1.0636         6.21
IVFPQ-m64-nl111-np1                                      998.61        65.74     1_064.35       0.7732          1.1390            1.0537        11.21
SOARPQ-orth1-m32-nl111-np1                             1_028.95        61.99     1_090.94       0.8458          1.0693            1.0366         8.71
IVFPQ-m32-nl111-np2                                      878.48        63.78       942.27       0.8632          1.0458            1.0276         6.21
IVFPQ-m64-nl111-np2                                      998.61        98.18     1_096.80       0.8766          1.0377            1.0203        11.21
SOARPQ-orth1-m32-nl111-np2                             1_028.95        80.88     1_109.83       0.8754          1.0407            1.0261         8.71
IVFPQ-m32-nl111-np4                                      878.48        89.06       967.55       0.8824          1.0311            1.0231         6.21
IVFPQ-m64-nl111-np4                                      998.61       126.79     1_125.40       0.8976          1.0229            1.0164        11.21
SOARPQ-orth1-m32-nl111-np4                             1_028.95       116.79     1_145.73       0.8822          1.0330            1.0235         8.71
IVFPQ-m32-nl111-np5                                      878.48       104.64       983.12       0.8833          1.0306            1.0228         6.21
IVFPQ-m64-nl111-np5                                      998.61       147.04     1_145.65       0.8985          1.0224            1.0161        11.21
SOARPQ-orth1-m32-nl111-np5                             1_028.95       132.43     1_161.38       0.8829          1.0320            1.0232         8.71
IVFPQ-m32-nl111-np8                                      878.48       140.40     1_018.88       0.8837          1.0304            1.0227         6.21
IVFPQ-m64-nl111-np8                                      998.61       210.14     1_208.75       0.8991          1.0221            1.0160        11.21
SOARPQ-orth1-m32-nl111-np8                             1_028.95       185.76     1_214.71       0.8836          1.0308            1.0228         8.71
IVFPQ-m32-nl111-np10                                     878.48       170.50     1_048.98       0.8838          1.0304            1.0227         6.21
IVFPQ-m64-nl111-np10                                     998.61       255.68     1_254.29       0.8992          1.0221            1.0160        11.21
SOARPQ-orth1-m32-nl111-np10                            1_028.95       210.21     1_239.16       0.8838          1.0306            1.0227         8.71
IVFPQ-m32-nl158-np1                                    1_031.74        50.45     1_082.19       0.7548          1.1545            1.0732         7.77
IVFPQ-m64-nl158-np1                                    1_101.86        62.64     1_164.50       0.7599          1.1495            1.0669        14.24
SOARPQ-orth1-m32-nl158-np1                             1_227.06        58.14     1_285.20       0.8459          1.0754            1.0343        10.29
IVFPQ-m32-nl158-np2                                    1_031.74        59.69     1_091.43       0.8655          1.0455            1.0254         7.77
IVFPQ-m64-nl158-np2                                    1_101.86        78.47     1_180.33       0.8747          1.0401            1.0200        14.24
SOARPQ-orth1-m32-nl158-np2                             1_227.06        75.15     1_302.21       0.8830          1.0403            1.0229        10.29
IVFPQ-m32-nl158-np4                                    1_031.74        81.59     1_113.34       0.8931          1.0254            1.0186         7.77
IVFPQ-m64-nl158-np4                                    1_101.86       114.05     1_215.91       0.9032          1.0200            1.0142        14.24
SOARPQ-orth1-m32-nl158-np4                             1_227.06        99.33     1_326.39       0.8929          1.0294            1.0192        10.29
IVFPQ-m32-nl158-np7                                    1_031.74       109.88     1_141.62       0.8955          1.0241            1.0180         7.77
IVFPQ-m64-nl158-np7                                    1_101.86       166.44     1_268.30       0.9057          1.0188            1.0135        14.24
SOARPQ-orth1-m32-nl158-np7                             1_227.06       140.53     1_367.59       0.8951          1.0255            1.0182        10.29
IVFPQ-m32-nl158-np8                                    1_031.74       118.97     1_150.71       0.8956          1.0241            1.0180         7.77
IVFPQ-m64-nl158-np8                                    1_101.86       182.05     1_283.91       0.9059          1.0187            1.0134        14.24
SOARPQ-orth1-m32-nl158-np8                             1_227.06       154.13     1_381.20       0.8953          1.0250            1.0181        10.29
IVFPQ-m32-nl158-np12                                   1_031.74       159.06     1_190.80       0.8957          1.0241            1.0179         7.77
IVFPQ-m64-nl158-np12                                   1_101.86       260.83     1_362.69       0.9059          1.0187            1.0134        14.24
SOARPQ-orth1-m32-nl158-np12                            1_227.06       198.43     1_425.49       0.8956          1.0243            1.0180        10.29
IVFPQ-m32-nl223-np1                                      924.94        57.78       982.72       0.7294          1.1793            1.1017         9.93
IVFPQ-m64-nl223-np1                                      996.44        59.16     1_055.59       0.7345          1.1745            1.0950        18.43
SOARPQ-orth1-m32-nl223-np1                             1_185.77        53.87     1_239.64       0.8375          1.0792            1.0390        12.44
IVFPQ-m32-nl223-np2                                      924.94        57.26       982.20       0.8598          1.0505            1.0273         9.93
IVFPQ-m64-nl223-np2                                      996.44        69.45     1_065.89       0.8698          1.0453            1.0215        18.43
SOARPQ-orth1-m32-nl223-np2                             1_185.77        62.82     1_248.59       0.8844          1.0391            1.0216        12.44
IVFPQ-m32-nl223-np4                                      924.94        68.91       993.85       0.8955          1.0240            1.0173         9.93
IVFPQ-m64-nl223-np4                                      996.44        95.87     1_092.30       0.9083          1.0185            1.0126        18.43
SOARPQ-orth1-m32-nl223-np4                             1_185.77        81.55     1_267.32       0.8948          1.0289            1.0180        12.44
IVFPQ-m32-nl223-np8                                      924.94        96.56     1_021.51       0.8984          1.0224            1.0166         9.93
IVFPQ-m64-nl223-np8                                      996.44       143.20     1_139.64       0.9116          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np8                             1_185.77       120.41     1_306.18       0.8980          1.0237            1.0169        12.44
IVFPQ-m32-nl223-np11                                     924.94       119.58     1_044.53       0.8986          1.0223            1.0166         9.93
IVFPQ-m64-nl223-np11                                     996.44       177.79     1_174.23       0.9118          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np11                            1_185.77       148.13     1_333.90       0.8984          1.0228            1.0167        12.44
IVFPQ-m32-nl223-np14                                     924.94       147.65     1_072.59       0.8986          1.0223            1.0166         9.93
IVFPQ-m64-nl223-np14                                     996.44       218.72     1_215.16       0.9118          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np14                            1_185.77       183.22     1_368.99       0.8986          1.0225            1.0166        12.44
IVFPQ-m32-nl316-np1                                      997.78        51.50     1_049.28       0.7028          1.2100            1.1294        13.02
IVFPQ-m64-nl316-np1                                    1_074.47        55.57     1_130.04       0.7064          1.2057            1.1253        24.42
SOARPQ-orth1-m32-nl316-np1                             1_240.03        51.37     1_291.40       0.8276          1.0861            1.0428        15.56
IVFPQ-m32-nl316-np2                                      997.78        54.13     1_051.90       0.8497          1.0588            1.0299        13.02
IVFPQ-m64-nl316-np2                                    1_074.47        68.28     1_142.75       0.8576          1.0543            1.0245        24.42
SOARPQ-orth1-m32-nl316-np2                             1_240.03        61.24     1_301.26       0.8875          1.0362            1.0203        15.56
IVFPQ-m32-nl316-np4                                      997.78        65.80     1_063.58       0.8998          1.0219            1.0153        13.02
IVFPQ-m64-nl316-np4                                    1_074.47        94.97     1_169.44       0.9104          1.0175            1.0115        24.42
SOARPQ-orth1-m32-nl316-np4                             1_240.03        77.92     1_317.94       0.9009          1.0258            1.0159        15.56
IVFPQ-m32-nl316-np8                                      997.78        92.00     1_089.78       0.9045          1.0193            1.0143        13.02
IVFPQ-m64-nl316-np8                                    1_074.47       128.63     1_203.09       0.9154          1.0150            1.0105        24.42
SOARPQ-orth1-m32-nl316-np8                             1_240.03       108.17     1_348.20       0.9040          1.0211            1.0146        15.56
IVFPQ-m32-nl316-np15                                     997.78       134.38     1_132.15       0.9047          1.0192            1.0143        13.02
IVFPQ-m64-nl316-np15                                   1_074.47       199.20     1_273.67       0.9156          1.0149            1.0105        24.42
SOARPQ-orth1-m32-nl316-np15                            1_240.03       156.35     1_396.37       0.9046          1.0195            1.0143        15.56
IVFPQ-m32-nl316-np17                                     997.78       137.31     1_135.09       0.9047          1.0192            1.0143        13.02
IVFPQ-m64-nl316-np17                                   1_074.47       219.80     1_294.27       0.9156          1.0149            1.0105        24.42
SOARPQ-orth1-m32-nl316-np17                            1_240.03       173.85     1_413.88       0.9047          1.0193            1.0143        15.56
-----------------------------------------------------------------------------------------------------------------------------------------------------
-----------------------------
Sweep B: rule comparison at nlist=158
-----------------------------
Building SOAR-PQ (rule=near, nlist=158)...
  Querying rule=near, nprobe=1...
  Querying rule=near, nprobe=2...
  Querying rule=near, nprobe=4...
  Querying rule=near, nprobe=7...
  Querying rule=near, nprobe=8...
  Querying rule=near, nprobe=12...
Building SOAR-PQ (rule=shift0.3, nlist=158)...
  Querying rule=shift0.3, nprobe=1...
  Querying rule=shift0.3, nprobe=2...
  Querying rule=shift0.3, nprobe=4...
  Querying rule=shift0.3, nprobe=7...
  Querying rule=shift0.3, nprobe=8...
  Querying rule=shift0.3, nprobe=12...
Building SOAR-PQ (rule=shift0.7, nlist=158)...
  Querying rule=shift0.7, nprobe=1...
  Querying rule=shift0.7, nprobe=2...
  Querying rule=shift0.7, nprobe=4...
  Querying rule=shift0.7, nprobe=7...
  Querying rule=shift0.7, nprobe=8...
  Querying rule=shift0.7, nprobe=12...
Building SOAR-PQ (rule=orth1, nlist=158)...
  Querying rule=orth1, nprobe=1...
  Querying rule=orth1, nprobe=2...
  Querying rule=orth1, nprobe=4...
  Querying rule=orth1, nprobe=7...
  Querying rule=orth1, nprobe=8...
  Querying rule=orth1, nprobe=12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        74.27     1_345.53     1_419.80       1.0000          1.0000            1.0000        97.85
SOARPQ-near-np1                                        1_168.69        58.12     1_226.82       0.8522          1.0645            1.0324        10.27
SOARPQ-near-np2                                        1_168.69        72.18     1_240.88       0.8856          1.0347            1.0219        10.27
SOARPQ-near-np4                                        1_168.69        97.54     1_266.24       0.8939          1.0269            1.0187        10.27
SOARPQ-near-np7                                        1_168.69       143.75     1_312.45       0.8955          1.0245            1.0181        10.27
SOARPQ-near-np8                                        1_168.69       155.10     1_323.80       0.8955          1.0243            1.0180        10.27
SOARPQ-near-np12                                       1_168.69       197.73     1_366.42       0.8957          1.0241            1.0179        10.27
SOARPQ-shift0.3-np1                                    1_155.31        57.38     1_212.70       0.8504          1.0685            1.0339        10.29
SOARPQ-shift0.3-np2                                    1_155.31        72.32     1_227.64       0.8839          1.0381            1.0227        10.29
SOARPQ-shift0.3-np4                                    1_155.31        99.12     1_254.43       0.8928          1.0287            1.0192        10.29
SOARPQ-shift0.3-np7                                    1_155.31       143.15     1_298.46       0.8951          1.0251            1.0182        10.29
SOARPQ-shift0.3-np8                                    1_155.31       152.17     1_307.48       0.8953          1.0247            1.0181        10.29
SOARPQ-shift0.3-np12                                   1_155.31       199.81     1_355.13       0.8956          1.0242            1.0180        10.29
SOARPQ-shift0.7-np1                                    1_156.89        57.04     1_213.93       0.8449          1.0770            1.0360        10.29
SOARPQ-shift0.7-np2                                    1_156.89        72.41     1_229.30       0.8806          1.0438            1.0238        10.29
SOARPQ-shift0.7-np4                                    1_156.89       100.40     1_257.29       0.8912          1.0318            1.0198        10.29
SOARPQ-shift0.7-np7                                    1_156.89       141.70     1_298.59       0.8946          1.0263            1.0184        10.29
SOARPQ-shift0.7-np8                                    1_156.89       158.87     1_315.76       0.8949          1.0256            1.0183        10.29
SOARPQ-shift0.7-np12                                   1_156.89       204.30     1_361.19       0.8956          1.0244            1.0180        10.29
SOARPQ-orth1-np1                                       1_189.45        57.66     1_247.11       0.8459          1.0754            1.0343        10.29
SOARPQ-orth1-np2                                       1_189.45        73.54     1_262.99       0.8830          1.0403            1.0229        10.29
SOARPQ-orth1-np4                                       1_189.45       102.14     1_291.59       0.8929          1.0294            1.0192        10.29
SOARPQ-orth1-np7                                       1_189.45       142.92     1_332.37       0.8951          1.0255            1.0182        10.29
SOARPQ-orth1-np8                                       1_189.45       157.21     1_346.66       0.8953          1.0250            1.0181        10.29
SOARPQ-orth1-np12                                      1_189.45       205.07     1_394.52       0.8956          1.0243            1.0180        10.29
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### SOAR-OPQ

<details>
<summary><b>SOAR-OPQ - Euclidean (Correlated, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.51     1_320.58     1_389.09       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   2_987.23        80.69     3_067.92       0.3599          1.0700            1.0689         7.46
IVFOPQ-m64-nl111-np1                                   3_245.48       105.36     3_350.84       0.4579          1.0469            1.0429        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         3_159.60        87.20     3_246.80       0.3494          1.1073            1.0710         9.95
IVFOPQ-m32-nl111-np2                                   2_987.23        92.25     3_079.48       0.3628          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np2                                   3_245.48       117.71     3_363.19       0.4645          1.0449            1.0419        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         3_159.60        98.50     3_258.10       0.3618          1.0698            1.0685         9.95
IVFOPQ-m32-nl111-np4                                   2_987.23       101.77     3_089.00       0.3630          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np4                                   3_245.48       138.96     3_384.44       0.4649          1.0448            1.0418        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         3_159.60       107.33     3_266.94       0.3630          1.0687            1.0682         9.95
IVFOPQ-m32-nl111-np5                                   2_987.23       108.29     3_095.52       0.3630          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np5                                   3_245.48       148.68     3_394.15       0.4649          1.0448            1.0418        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         3_159.60       111.88     3_271.48       0.3630          1.0687            1.0682         9.95
IVFOPQ-m32-nl111-np8                                   2_987.23       121.47     3_108.70       0.3630          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np8                                   3_245.48       174.10     3_419.58       0.4649          1.0448            1.0418        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         3_159.60       131.86     3_291.46       0.3630          1.0687            1.0682         9.95
IVFOPQ-m32-nl111-np10                                  2_987.23       134.57     3_121.79       0.3630          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np10                                  3_245.48       189.02     3_434.50       0.4649          1.0448            1.0418        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        3_159.60       143.29     3_302.89       0.3630          1.0687            1.0682         9.95
IVFOPQ-m32-nl158-np1                                   3_307.40        74.92     3_382.32       0.3622          1.0670            1.0676         9.27
IVFOPQ-m64-nl158-np1                                   3_731.65        96.40     3_828.05       0.4613          1.0452            1.0420        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_543.57        87.85     3_631.42       0.3388          1.1233            1.0713        11.76
IVFOPQ-m32-nl158-np2                                   3_307.40        90.85     3_398.25       0.3690          1.0645            1.0659         9.27
IVFOPQ-m64-nl158-np2                                   3_731.65       114.82     3_846.47       0.4755          1.0416            1.0398        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_543.57        93.27     3_636.84       0.3675          1.0672            1.0664        11.76
IVFOPQ-m32-nl158-np4                                   3_307.40        99.99     3_407.39       0.3695          1.0643            1.0658         9.27
IVFOPQ-m64-nl158-np4                                   3_731.65       132.38     3_864.03       0.4767          1.0414            1.0396        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_543.57       102.17     3_645.74       0.3694          1.0645            1.0659        11.76
IVFOPQ-m32-nl158-np7                                   3_307.40       112.67     3_420.07       0.3695          1.0643            1.0658         9.27
IVFOPQ-m64-nl158-np7                                   3_731.65       157.95     3_889.60       0.4768          1.0414            1.0396        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_543.57       117.80     3_661.37       0.3695          1.0643            1.0658        11.76
IVFOPQ-m32-nl158-np8                                   3_307.40       116.79     3_424.19       0.3695          1.0643            1.0658         9.27
IVFOPQ-m64-nl158-np8                                   3_731.65       165.97     3_897.61       0.4768          1.0414            1.0396        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_543.57       120.38     3_663.95       0.3695          1.0643            1.0658        11.76
IVFOPQ-m32-nl158-np12                                  3_307.40       135.21     3_442.60       0.3695          1.0643            1.0658         9.27
IVFOPQ-m64-nl158-np12                                  3_731.65       198.08     3_929.73       0.4768          1.0414            1.0396        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_543.57       138.19     3_681.76       0.3695          1.0643            1.0658        11.76
IVFOPQ-m32-nl223-np1                                   3_457.43        66.46     3_523.90       0.3636          1.0657            1.0659        11.43
IVFOPQ-m64-nl223-np1                                   3_852.77        75.36     3_928.13       0.4527          1.0457            1.0425        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_674.34        74.67     3_749.01       0.3388          1.1083            1.0710        13.92
IVFOPQ-m32-nl223-np2                                   3_457.43        76.98     3_534.41       0.3792          1.0607            1.0625        11.43
IVFOPQ-m64-nl223-np2                                   3_852.77        96.85     3_949.62       0.4857          1.0388            1.0376        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_674.34        86.66     3_761.00       0.3752          1.0635            1.0642        13.92
IVFOPQ-m32-nl223-np4                                   3_457.43        92.43     3_549.86       0.3813          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np4                                   3_852.77       121.90     3_974.67       0.4923          1.0378            1.0366        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_674.34       100.01     3_774.35       0.3804          1.0609            1.0622        13.92
IVFOPQ-m32-nl223-np8                                   3_457.43       116.20     3_573.63       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np8                                   3_852.77       158.67     4_011.45       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_674.34       113.93     3_788.27       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl223-np11                                  3_457.43       121.87     3_579.30       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np11                                  3_852.77       180.30     4_033.08       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_674.34       124.58     3_798.92       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl223-np14                                  3_457.43       138.52     3_595.95       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np14                                  3_852.77       206.12     4_058.89       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_674.34       138.50     3_812.84       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl316-np1                                   3_495.98        64.71     3_560.69       0.3641          1.0647            1.0652        15.02
IVFOPQ-m64-nl316-np1                                   3_954.79        74.59     4_029.39       0.4454          1.0455            1.0429        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         3_781.60        72.63     3_854.23       0.3369          1.1127            1.0691        17.52
IVFOPQ-m32-nl316-np2                                   3_495.98        72.20     3_568.18       0.3854          1.0581            1.0608        15.02
IVFOPQ-m64-nl316-np2                                   3_954.79        88.31     4_043.10       0.4876          1.0369            1.0368        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         3_781.60        81.30     3_862.90       0.3812          1.0609            1.0626        17.52
IVFOPQ-m32-nl316-np4                                   3_495.98        88.16     3_584.14       0.3905          1.0570            1.0595        15.02
IVFOPQ-m64-nl316-np4                                   3_954.79       111.22     4_066.01       0.5014          1.0349            1.0349        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         3_781.60        93.96     3_875.56       0.3874          1.0588            1.0605        17.52
IVFOPQ-m32-nl316-np8                                   3_495.98       109.76     3_605.74       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np8                                   3_954.79       151.54     4_106.33       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         3_781.60       113.77     3_895.37       0.3908          1.0571            1.0595        17.52
IVFOPQ-m32-nl316-np15                                  3_495.98       137.77     3_633.75       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np15                                  3_954.79       200.19     4_154.98       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        3_781.60       134.33     3_915.93       0.3910          1.0568            1.0594        17.52
IVFOPQ-m32-nl316-np17                                  3_495.98       145.08     3_641.07       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np17                                  3_954.79       219.19     4_173.98       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        3_781.60       145.57     3_927.17       0.3910          1.0568            1.0594        17.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
-----------------------------
Sweep B: rule comparison at nlist=158
-----------------------------
Building SOAR-OPQ (rule=near, nlist=158)...
  Querying rule=near, nprobe=1...
  Querying rule=near, nprobe=2...
  Querying rule=near, nprobe=4...
  Querying rule=near, nprobe=7...
  Querying rule=near, nprobe=8...
  Querying rule=near, nprobe=12...
Building SOAR-OPQ (rule=shift0.3, nlist=158)...
  Querying rule=shift0.3, nprobe=1...
  Querying rule=shift0.3, nprobe=2...
  Querying rule=shift0.3, nprobe=4...
  Querying rule=shift0.3, nprobe=7...
  Querying rule=shift0.3, nprobe=8...
  Querying rule=shift0.3, nprobe=12...
Building SOAR-OPQ (rule=shift0.7, nlist=158)...
  Querying rule=shift0.7, nprobe=1...
  Querying rule=shift0.7, nprobe=2...
  Querying rule=shift0.7, nprobe=4...
  Querying rule=shift0.7, nprobe=7...
  Querying rule=shift0.7, nprobe=8...
  Querying rule=shift0.7, nprobe=12...
Building SOAR-OPQ (rule=orth1, nlist=158)...
  Querying rule=orth1, nprobe=1...
  Querying rule=orth1, nprobe=2...
  Querying rule=orth1, nprobe=4...
  Querying rule=orth1, nprobe=7...
  Querying rule=orth1, nprobe=8...
  Querying rule=orth1, nprobe=12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.51     1_320.58     1_389.09       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_564.05        87.25     3_651.30       0.3401          1.1216            1.0712        11.76
SOAROPQ-near-np2                                       3_564.05        91.53     3_655.58       0.3679          1.0668            1.0663        11.76
SOAROPQ-near-np4                                       3_564.05       102.07     3_666.11       0.3694          1.0645            1.0659        11.76
SOAROPQ-near-np7                                       3_564.05       116.42     3_680.46       0.3695          1.0643            1.0658        11.76
SOAROPQ-near-np8                                       3_564.05       121.35     3_685.40       0.3695          1.0643            1.0658        11.76
SOAROPQ-near-np12                                      3_564.05       144.24     3_708.28       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.3-np1                                   3_622.87        87.07     3_709.95       0.3393          1.1227            1.0712        11.76
SOAROPQ-shift0.3-np2                                   3_622.87        92.06     3_714.93       0.3676          1.0671            1.0664        11.76
SOAROPQ-shift0.3-np4                                   3_622.87       102.97     3_725.84       0.3694          1.0645            1.0659        11.76
SOAROPQ-shift0.3-np7                                   3_622.87       119.43     3_742.30       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.3-np8                                   3_622.87       123.99     3_746.87       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.3-np12                                  3_622.87       142.13     3_765.00       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.7-np1                                   3_607.00        89.42     3_696.42       0.3386          1.1236            1.0714        11.76
SOAROPQ-shift0.7-np2                                   3_607.00        92.88     3_699.88       0.3674          1.0672            1.0664        11.76
SOAROPQ-shift0.7-np4                                   3_607.00       102.64     3_709.64       0.3694          1.0645            1.0659        11.76
SOAROPQ-shift0.7-np7                                   3_607.00       118.43     3_725.43       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.7-np8                                   3_607.00       124.57     3_731.57       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.7-np12                                  3_607.00       142.06     3_749.06       0.3695          1.0643            1.0658        11.76
SOAROPQ-orth1-np1                                      3_742.69        93.53     3_836.22       0.3397          1.1228            1.0712        11.76
SOAROPQ-orth1-np2                                      3_742.69        93.94     3_836.63       0.3677          1.0670            1.0663        11.76
SOAROPQ-orth1-np4                                      3_742.69       105.31     3_848.00       0.3694          1.0645            1.0659        11.76
SOAROPQ-orth1-np7                                      3_742.69       116.63     3_859.32       0.3695          1.0643            1.0658        11.76
SOAROPQ-orth1-np8                                      3_742.69       120.53     3_863.22       0.3695          1.0643            1.0658        11.76
SOAROPQ-orth1-np12                                     3_742.69       140.94     3_883.63       0.3695          1.0643            1.0658        11.76
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Euclidean (LowRank, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.53     1_387.85     1_456.38       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   3_103.58        85.06     3_188.65       0.6633          1.0306            1.0248         7.46
IVFOPQ-m64-nl111-np1                                   3_441.57       105.17     3_546.74       0.7519          1.0179            1.0115        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         3_270.62        87.30     3_357.92       0.6701          1.0307            1.0246         9.95
IVFOPQ-m32-nl111-np2                                   3_103.58        88.33     3_191.91       0.6816          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np2                                   3_441.57       113.97     3_555.53       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         3_270.62        94.69     3_365.31       0.6813          1.0253            1.0238         9.95
IVFOPQ-m32-nl111-np4                                   3_103.58       100.67     3_204.25       0.6817          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np4                                   3_441.57       134.33     3_575.90       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         3_270.62       105.18     3_375.80       0.6817          1.0251            1.0237         9.95
IVFOPQ-m32-nl111-np5                                   3_103.58       103.39     3_206.97       0.6817          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np5                                   3_441.57       143.01     3_584.58       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         3_270.62       113.14     3_383.76       0.6817          1.0251            1.0237         9.95
IVFOPQ-m32-nl111-np8                                   3_103.58       121.59     3_225.17       0.6817          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np8                                   3_441.57       167.77     3_609.34       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         3_270.62       135.21     3_405.83       0.6817          1.0251            1.0237         9.95
IVFOPQ-m32-nl111-np10                                  3_103.58       132.39     3_235.97       0.6817          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np10                                  3_441.57       190.87     3_632.44       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        3_270.62       169.02     3_439.64       0.6817          1.0251            1.0237         9.95
IVFOPQ-m32-nl158-np1                                   3_396.80        75.99     3_472.79       0.6009          1.0434            1.0325         9.27
IVFOPQ-m64-nl158-np1                                   3_837.23        94.34     3_931.56       0.6720          1.0313            1.0180        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_650.44        82.95     3_733.39       0.6626          1.0298            1.0258        11.76
IVFOPQ-m32-nl158-np2                                   3_396.80        84.69     3_481.50       0.6732          1.0265            1.0245         9.27
IVFOPQ-m64-nl158-np2                                   3_837.23       111.22     3_948.45       0.7628          1.0137            1.0113        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_650.44        91.69     3_742.13       0.6827          1.0249            1.0236        11.76
IVFOPQ-m32-nl158-np4                                   3_396.80        94.18     3_490.98       0.6846          1.0244            1.0233         9.27
IVFOPQ-m64-nl158-np4                                   3_837.23       128.10     3_965.32       0.7779          1.0116            1.0105        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_650.44        97.85     3_748.30       0.6851          1.0244            1.0233        11.76
IVFOPQ-m32-nl158-np7                                   3_396.80       109.42     3_506.23       0.6850          1.0244            1.0233         9.27
IVFOPQ-m64-nl158-np7                                   3_837.23       152.63     3_989.86       0.7785          1.0115            1.0104        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_650.44       113.75     3_764.20       0.6850          1.0244            1.0233        11.76
IVFOPQ-m32-nl158-np8                                   3_396.80       112.41     3_509.21       0.6850          1.0244            1.0233         9.27
IVFOPQ-m64-nl158-np8                                   3_837.23       162.43     3_999.66       0.7785          1.0115            1.0104        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_650.44       120.29     3_770.74       0.6850          1.0244            1.0233        11.76
IVFOPQ-m32-nl158-np12                                  3_396.80       130.67     3_527.48       0.6850          1.0244            1.0233         9.27
IVFOPQ-m64-nl158-np12                                  3_837.23       195.26     4_032.49       0.7785          1.0115            1.0104        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_650.44       143.11     3_793.56       0.6850          1.0244            1.0233        11.76
IVFOPQ-m32-nl223-np1                                   3_461.19        70.10     3_531.28       0.5148          1.0613            1.0521        11.43
IVFOPQ-m64-nl223-np1                                   3_896.15        84.22     3_980.36       0.5596          1.0502            1.0411        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_700.41        84.20     3_784.61       0.6279          1.0356            1.0312        13.92
IVFOPQ-m32-nl223-np2                                   3_461.19        80.96     3_542.14       0.6390          1.0326            1.0291        11.43
IVFOPQ-m64-nl223-np2                                   3_896.15       101.09     3_997.23       0.7154          1.0207            1.0158        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_700.41        87.36     3_787.77       0.6773          1.0259            1.0245        13.92
IVFOPQ-m32-nl223-np4                                   3_461.19        93.79     3_554.97       0.6861          1.0242            1.0230        11.43
IVFOPQ-m64-nl223-np4                                   3_896.15       122.99     4_019.14       0.7776          1.0119            1.0108        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_700.41       102.33     3_802.74       0.6903          1.0235            1.0224        13.92
IVFOPQ-m32-nl223-np8                                   3_461.19       111.44     3_572.63       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np8                                   3_896.15       156.97     4_053.11       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_700.41       112.44     3_812.84       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl223-np11                                  3_461.19       122.14     3_583.32       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np11                                  3_896.15       177.54     4_073.68       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_700.41       125.65     3_826.06       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl223-np14                                  3_461.19       133.17     3_594.35       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np14                                  3_896.15       201.06     4_097.21       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_700.41       138.14     3_838.54       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl316-np1                                   3_481.00        63.64     3_544.64       0.4112          1.0845            1.0784        15.02
IVFOPQ-m64-nl316-np1                                   3_981.25        70.56     4_051.81       0.4292          1.0746            1.0679        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         3_808.88        69.74     3_878.62       0.5461          1.0506            1.0474        17.52
IVFOPQ-m32-nl316-np2                                   3_481.00        72.44     3_553.43       0.5566          1.0475            1.0444        15.02
IVFOPQ-m64-nl316-np2                                   3_981.25        84.98     4_066.23       0.6052          1.0365            1.0329        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         3_808.88        81.02     3_889.90       0.6412          1.0320            1.0298        17.52
IVFOPQ-m32-nl316-np4                                   3_481.00        89.22     3_570.22       0.6579          1.0290            1.0271        15.02
IVFOPQ-m64-nl316-np4                                   3_981.25       111.95     4_093.20       0.7360          1.0174            1.0147        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         3_808.88        93.35     3_902.23       0.6857          1.0243            1.0229        17.52
IVFOPQ-m32-nl316-np8                                   3_481.00       107.83     3_588.82       0.6929          1.0231            1.0217        15.02
IVFOPQ-m64-nl316-np8                                   3_981.25       148.10     4_129.34       0.7821          1.0112            1.0102        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         3_808.88       113.54     3_922.42       0.6945          1.0228            1.0215        17.52
IVFOPQ-m32-nl316-np15                                  3_481.00       135.58     3_616.58       0.6949          1.0228            1.0215        15.02
IVFOPQ-m64-nl316-np15                                  3_981.25       196.72     4_177.96       0.7844          1.0109            1.0100        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        3_808.88       134.04     3_942.92       0.6949          1.0228            1.0215        17.52
IVFOPQ-m32-nl316-np17                                  3_481.00       141.41     3_622.41       0.6949          1.0228            1.0215        15.02
IVFOPQ-m64-nl316-np17                                  3_981.25       213.22     4_194.47       0.7844          1.0109            1.0100        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        3_808.88       140.30     3_949.18       0.6949          1.0228            1.0215        17.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
-----------------------------
Sweep B: rule comparison at nlist=158
-----------------------------
Building SOAR-OPQ (rule=near, nlist=158)...
  Querying rule=near, nprobe=1...
  Querying rule=near, nprobe=2...
  Querying rule=near, nprobe=4...
  Querying rule=near, nprobe=7...
  Querying rule=near, nprobe=8...
  Querying rule=near, nprobe=12...
Building SOAR-OPQ (rule=shift0.3, nlist=158)...
  Querying rule=shift0.3, nprobe=1...
  Querying rule=shift0.3, nprobe=2...
  Querying rule=shift0.3, nprobe=4...
  Querying rule=shift0.3, nprobe=7...
  Querying rule=shift0.3, nprobe=8...
  Querying rule=shift0.3, nprobe=12...
Building SOAR-OPQ (rule=shift0.7, nlist=158)...
  Querying rule=shift0.7, nprobe=1...
  Querying rule=shift0.7, nprobe=2...
  Querying rule=shift0.7, nprobe=4...
  Querying rule=shift0.7, nprobe=7...
  Querying rule=shift0.7, nprobe=8...
  Querying rule=shift0.7, nprobe=12...
Building SOAR-OPQ (rule=orth1, nlist=158)...
  Querying rule=orth1, nprobe=1...
  Querying rule=orth1, nprobe=2...
  Querying rule=orth1, nprobe=4...
  Querying rule=orth1, nprobe=7...
  Querying rule=orth1, nprobe=8...
  Querying rule=orth1, nprobe=12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.53     1_387.85     1_456.38       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_540.39        86.22     3_626.61       0.6614          1.0303            1.0259        11.76
SOAROPQ-near-np2                                       3_540.39        90.63     3_631.01       0.6828          1.0249            1.0236        11.76
SOAROPQ-near-np4                                       3_540.39        98.48     3_638.87       0.6851          1.0244            1.0233        11.76
SOAROPQ-near-np7                                       3_540.39       112.26     3_652.64       0.6850          1.0244            1.0233        11.76
SOAROPQ-near-np8                                       3_540.39       127.98     3_668.36       0.6850          1.0244            1.0233        11.76
SOAROPQ-near-np12                                      3_540.39       141.34     3_681.73       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.3-np1                                   3_573.52        84.23     3_657.75       0.6624          1.0299            1.0258        11.76
SOAROPQ-shift0.3-np2                                   3_573.52        90.34     3_663.86       0.6827          1.0249            1.0236        11.76
SOAROPQ-shift0.3-np4                                   3_573.52       100.44     3_673.96       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.3-np7                                   3_573.52       113.26     3_686.78       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.3-np8                                   3_573.52       118.22     3_691.74       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.3-np12                                  3_573.52       137.54     3_711.06       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.7-np1                                   3_579.95        86.50     3_666.45       0.6625          1.0298            1.0259        11.76
SOAROPQ-shift0.7-np2                                   3_579.95        94.55     3_674.50       0.6827          1.0249            1.0236        11.76
SOAROPQ-shift0.7-np4                                   3_579.95        99.00     3_678.95       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.7-np7                                   3_579.95       114.87     3_694.82       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.7-np8                                   3_579.95       116.25     3_696.20       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.7-np12                                  3_579.95       142.52     3_722.47       0.6850          1.0244            1.0233        11.76
SOAROPQ-orth1-np1                                      3_623.86        89.73     3_713.60       0.6621          1.0299            1.0260        11.76
SOAROPQ-orth1-np2                                      3_623.86        89.94     3_713.80       0.6826          1.0249            1.0236        11.76
SOAROPQ-orth1-np4                                      3_623.86        99.63     3_723.49       0.6850          1.0244            1.0233        11.76
SOAROPQ-orth1-np7                                      3_623.86       112.70     3_736.56       0.6850          1.0244            1.0233        11.76
SOAROPQ-orth1-np8                                      3_623.86       116.56     3_740.43       0.6850          1.0244            1.0233        11.76
SOAROPQ-orth1-np12                                     3_623.86       142.87     3_766.74       0.6850          1.0244            1.0233        11.76
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Euclidean (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.07     1_371.21     1_439.28       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   3_067.61        66.48     3_134.08       0.7108          1.1808            1.0958         7.46
IVFOPQ-m64-nl111-np1                                   3_433.10        77.39     3_510.49       0.7147          1.1780            1.0933        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         3_255.15        77.09     3_332.25       0.8389          1.0602            1.0300         9.96
IVFOPQ-m32-nl111-np2                                   3_067.61        81.38     3_148.98       0.8467          1.0518            1.0256         7.46
IVFOPQ-m64-nl111-np2                                   3_433.10       102.59     3_535.68       0.8548          1.0486            1.0219        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         3_255.15        99.61     3_354.77       0.8841          1.0270            1.0175         9.96
IVFOPQ-m32-nl111-np4                                   3_067.61       105.97     3_173.58       0.8894          1.0225            1.0159         7.46
IVFOPQ-m64-nl111-np4                                   3_433.10       153.05     3_586.15       0.9004          1.0190            1.0125        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         3_255.15       142.79     3_397.94       0.8922          1.0214            1.0154         9.96
IVFOPQ-m32-nl111-np5                                   3_067.61       125.14     3_192.75       0.8921          1.0210            1.0154         7.46
IVFOPQ-m64-nl111-np5                                   3_433.10       180.53     3_613.63       0.9033          1.0175            1.0120        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         3_255.15       161.89     3_417.04       0.8928          1.0208            1.0153         9.96
IVFOPQ-m32-nl111-np8                                   3_067.61       164.09     3_231.70       0.8934          1.0202            1.0151         7.46
IVFOPQ-m64-nl111-np8                                   3_433.10       252.32     3_685.42       0.9049          1.0167            1.0117        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         3_255.15       211.88     3_467.04       0.8934          1.0203            1.0151         9.96
IVFOPQ-m32-nl111-np10                                  3_067.61       195.78     3_263.39       0.8935          1.0202            1.0150         7.46
IVFOPQ-m64-nl111-np10                                  3_433.10       300.41     3_733.51       0.9050          1.0167            1.0116        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        3_255.15       242.19     3_497.34       0.8935          1.0202            1.0150         9.96
IVFOPQ-m32-nl158-np1                                   3_394.92        65.22     3_460.14       0.7063          1.1823            1.1002         9.27
IVFOPQ-m64-nl158-np1                                   3_792.29        73.37     3_865.67       0.7095          1.1793            1.0982        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_603.03        70.05     3_673.08       0.8383          1.0603            1.0294        11.79
IVFOPQ-m32-nl158-np2                                   3_394.92        72.71     3_467.62       0.8499          1.0500            1.0244         9.27
IVFOPQ-m64-nl158-np2                                   3_792.29        91.73     3_884.03       0.8570          1.0470            1.0204        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_603.03        88.40     3_691.43       0.8896          1.0251            1.0157        11.79
IVFOPQ-m32-nl158-np4                                   3_394.92        93.04     3_487.95       0.8960          1.0201            1.0139         9.27
IVFOPQ-m64-nl158-np4                                   3_792.29       126.34     3_918.64       0.9055          1.0167            1.0109        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_603.03       118.91     3_721.94       0.8998          1.0188            1.0132        11.79
IVFOPQ-m32-nl158-np7                                   3_394.92       124.96     3_519.88       0.9010          1.0174            1.0128         9.27
IVFOPQ-m64-nl158-np7                                   3_792.29       182.14     3_974.43       0.9110          1.0140            1.0098        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_603.03       160.47     3_763.50       0.9011          1.0177            1.0128        11.79
IVFOPQ-m32-nl158-np8                                   3_394.92       140.90     3_535.81       0.9013          1.0173            1.0127         9.27
IVFOPQ-m64-nl158-np8                                   3_792.29       200.84     3_993.13       0.9112          1.0138            1.0098        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_603.03       175.15     3_778.18       0.9013          1.0175            1.0128        11.79
IVFOPQ-m32-nl158-np12                                  3_394.92       181.96     3_576.87       0.9015          1.0172            1.0126         9.27
IVFOPQ-m64-nl158-np12                                  3_792.29       271.15     4_063.44       0.9115          1.0137            1.0097        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_603.03       217.23     3_820.26       0.9015          1.0172            1.0127        11.79
IVFOPQ-m32-nl223-np1                                   3_478.33        61.67     3_540.00       0.6999          1.1824            1.1101        11.43
IVFOPQ-m64-nl223-np1                                   3_888.41        70.01     3_958.43       0.7028          1.1792            1.1075        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_687.00        66.60     3_753.60       0.8355          1.0643            1.0322        13.94
IVFOPQ-m32-nl223-np2                                   3_478.33        68.70     3_547.03       0.8479          1.0517            1.0252        11.43
IVFOPQ-m64-nl223-np2                                   3_888.41        84.03     3_972.44       0.8547          1.0483            1.0209        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_687.00        79.72     3_766.72       0.8928          1.0254            1.0149        13.94
IVFOPQ-m32-nl223-np4                                   3_478.33        84.49     3_562.81       0.9003          1.0190            1.0125        11.43
IVFOPQ-m64-nl223-np4                                   3_888.41       111.09     3_999.50       0.9096          1.0155            1.0096        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_687.00       104.28     3_791.28       0.9049          1.0181            1.0119        13.94
IVFOPQ-m32-nl223-np8                                   3_478.33       118.28     3_596.61       0.9076          1.0155            1.0110        11.43
IVFOPQ-m64-nl223-np8                                   3_888.41       166.28     4_054.70       0.9174          1.0119            1.0081        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_687.00       147.81     3_834.81       0.9075          1.0160            1.0111        13.94
IVFOPQ-m32-nl223-np11                                  3_478.33       142.06     3_620.39       0.9080          1.0153            1.0109        11.43
IVFOPQ-m64-nl223-np11                                  3_888.41       209.38     4_097.80       0.9179          1.0117            1.0080        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_687.00       178.33     3_865.33       0.9079          1.0156            1.0110        13.94
IVFOPQ-m32-nl223-np14                                  3_478.33       166.35     3_644.67       0.9081          1.0152            1.0109        11.43
IVFOPQ-m64-nl223-np14                                  3_888.41       252.87     4_141.29       0.9180          1.0116            1.0080        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_687.00       210.01     3_897.01       0.9081          1.0154            1.0109        13.94
IVFOPQ-m32-nl316-np1                                   3_557.42        65.24     3_622.65       0.6802          1.1986            1.1335        15.02
IVFOPQ-m64-nl316-np1                                   4_000.96        78.71     4_079.67       0.6816          1.1968            1.1316        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         4_038.56        72.98     4_111.54       0.8253          1.0714            1.0362        17.57
IVFOPQ-m32-nl316-np2                                   3_557.42        68.22     3_625.63       0.8395          1.0575            1.0274        15.02
IVFOPQ-m64-nl316-np2                                   4_000.96        82.64     4_083.60       0.8437          1.0555            1.0255        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         4_038.56        79.52     4_118.08       0.8947          1.0260            1.0140        17.57
IVFOPQ-m32-nl316-np4                                   3_557.42        92.20     3_649.62       0.9044          1.0178            1.0110        15.02
IVFOPQ-m64-nl316-np4                                   4_000.96       105.08     4_106.04       0.9109          1.0157            1.0090        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         4_038.56        94.10     4_132.66       0.9104          1.0168            1.0101        17.57
IVFOPQ-m32-nl316-np8                                   3_557.42       147.94     3_705.35       0.9143          1.0131            1.0090        15.02
IVFOPQ-m64-nl316-np8                                   4_000.96       153.66     4_154.61       0.9211          1.0108            1.0073        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         4_038.56       132.60     4_171.16       0.9140          1.0139            1.0092        17.57
IVFOPQ-m32-nl316-np15                                  3_557.42       166.44     3_723.86       0.9150          1.0128            1.0089        15.02
IVFOPQ-m64-nl316-np15                                  4_000.96       234.24     4_235.20       0.9219          1.0105            1.0071        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        4_038.56       209.55     4_248.11       0.9149          1.0129            1.0089        17.57
IVFOPQ-m32-nl316-np17                                  3_557.42       168.07     3_725.49       0.9150          1.0128            1.0089        15.02
IVFOPQ-m64-nl316-np17                                  4_000.96       259.87     4_260.83       0.9219          1.0105            1.0071        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        4_038.56       201.17     4_239.73       0.9150          1.0129            1.0089        17.57
-----------------------------------------------------------------------------------------------------------------------------------------------------
-----------------------------
Sweep B: rule comparison at nlist=158
-----------------------------
Building SOAR-OPQ (rule=near, nlist=158)...
  Querying rule=near, nprobe=1...
  Querying rule=near, nprobe=2...
  Querying rule=near, nprobe=4...
  Querying rule=near, nprobe=7...
  Querying rule=near, nprobe=8...
  Querying rule=near, nprobe=12...
Building SOAR-OPQ (rule=shift0.3, nlist=158)...
  Querying rule=shift0.3, nprobe=1...
  Querying rule=shift0.3, nprobe=2...
  Querying rule=shift0.3, nprobe=4...
  Querying rule=shift0.3, nprobe=7...
  Querying rule=shift0.3, nprobe=8...
  Querying rule=shift0.3, nprobe=12...
Building SOAR-OPQ (rule=shift0.7, nlist=158)...
  Querying rule=shift0.7, nprobe=1...
  Querying rule=shift0.7, nprobe=2...
  Querying rule=shift0.7, nprobe=4...
  Querying rule=shift0.7, nprobe=7...
  Querying rule=shift0.7, nprobe=8...
  Querying rule=shift0.7, nprobe=12...
Building SOAR-OPQ (rule=orth1, nlist=158)...
  Querying rule=orth1, nprobe=1...
  Querying rule=orth1, nprobe=2...
  Querying rule=orth1, nprobe=4...
  Querying rule=orth1, nprobe=7...
  Querying rule=orth1, nprobe=8...
  Querying rule=orth1, nprobe=12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.07     1_371.21     1_439.28       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_762.20        71.14     3_833.34       0.8364          1.0630            1.0279        11.79
SOAROPQ-near-np2                                       3_762.20        89.14     3_851.34       0.8905          1.0243            1.0153        11.79
SOAROPQ-near-np4                                       3_762.20       118.46     3_880.66       0.9004          1.0182            1.0131        11.79
SOAROPQ-near-np7                                       3_762.20       162.99     3_925.19       0.9013          1.0174            1.0128        11.79
SOAROPQ-near-np8                                       3_762.20       171.42     3_933.62       0.9014          1.0173            1.0127        11.79
SOAROPQ-near-np12                                      3_762.20       227.33     3_989.53       0.9015          1.0172            1.0127        11.79
SOAROPQ-shift0.3-np1                                   3_564.65        71.92     3_636.57       0.8406          1.0586            1.0282        11.79
SOAROPQ-shift0.3-np2                                   3_564.65        86.77     3_651.41       0.8906          1.0243            1.0154        11.79
SOAROPQ-shift0.3-np4                                   3_564.65       120.25     3_684.90       0.9000          1.0185            1.0132        11.79
SOAROPQ-shift0.3-np7                                   3_564.65       162.67     3_727.31       0.9012          1.0175            1.0128        11.79
SOAROPQ-shift0.3-np8                                   3_564.65       173.99     3_738.64       0.9013          1.0174            1.0127        11.79
SOAROPQ-shift0.3-np12                                  3_564.65       219.48     3_784.12       0.9015          1.0172            1.0127        11.79
SOAROPQ-shift0.7-np1                                   3_618.03        71.14     3_689.17       0.8354          1.0629            1.0307        11.79
SOAROPQ-shift0.7-np2                                   3_618.03        89.35     3_707.38       0.8886          1.0260            1.0160        11.79
SOAROPQ-shift0.7-np4                                   3_618.03       121.39     3_739.42       0.8995          1.0191            1.0133        11.79
SOAROPQ-shift0.7-np7                                   3_618.03       161.54     3_779.57       0.9010          1.0178            1.0129        11.79
SOAROPQ-shift0.7-np8                                   3_618.03       171.38     3_789.41       0.9012          1.0176            1.0128        11.79
SOAROPQ-shift0.7-np12                                  3_618.03       221.62     3_839.65       0.9015          1.0172            1.0127        11.79
SOAROPQ-orth1-np1                                      3_639.53        73.56     3_713.09       0.8374          1.0621            1.0285        11.79
SOAROPQ-orth1-np2                                      3_639.53        88.27     3_727.80       0.8900          1.0248            1.0154        11.79
SOAROPQ-orth1-np4                                      3_639.53       120.39     3_759.92       0.9000          1.0186            1.0131        11.79
SOAROPQ-orth1-np7                                      3_639.53       165.53     3_805.07       0.9012          1.0176            1.0128        11.79
SOAROPQ-orth1-np8                                      3_639.53       170.23     3_809.76       0.9013          1.0175            1.0128        11.79
SOAROPQ-orth1-np12                                     3_639.53       219.57     3_859.10       0.9015          1.0172            1.0127        11.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Cosine (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        72.61     1_362.03     1_434.64       1.0000          1.0000            1.0000        97.85
IVFOPQ-m32-nl111-np1                                   3_069.29        64.81     3_134.10       0.7747          1.1390            1.0539         7.46
IVFOPQ-m64-nl111-np1                                   3_436.96        74.80     3_511.76       0.7778          1.1357            1.0498        12.46
SOAROPQ-orth1-m32-nl111-np1                            3_287.10        73.29     3_360.39       0.8622          1.0564            1.0265         9.96
IVFOPQ-m32-nl111-np2                                   3_069.29        76.62     3_145.91       0.8792          1.0372            1.0196         7.46
IVFOPQ-m64-nl111-np2                                   3_436.96       100.66     3_537.62       0.8848          1.0339            1.0168        12.46
SOAROPQ-orth1-m32-nl111-np2                            3_287.10        93.69     3_380.79       0.8943          1.0287            1.0173         9.96
IVFOPQ-m32-nl111-np4                                   3_069.29       102.54     3_171.84       0.9006          1.0223            1.0155         7.46
IVFOPQ-m64-nl111-np4                                   3_436.96       145.63     3_582.59       0.9071          1.0189            1.0130        12.46
SOAROPQ-orth1-m32-nl111-np4                            3_287.10       127.44     3_414.53       0.9008          1.0232            1.0156         9.96
IVFOPQ-m32-nl111-np5                                   3_069.29       114.84     3_184.13       0.9015          1.0218            1.0153         7.46
IVFOPQ-m64-nl111-np5                                   3_436.96       159.00     3_595.96       0.9081          1.0184            1.0127        12.46
SOAROPQ-orth1-m32-nl111-np5                            3_287.10       144.10     3_431.20       0.9014          1.0226            1.0154         9.96
IVFOPQ-m32-nl111-np8                                   3_069.29       150.30     3_219.59       0.9020          1.0216            1.0151         7.46
IVFOPQ-m64-nl111-np8                                   3_436.96       226.19     3_663.15       0.9088          1.0181            1.0125        12.46
SOAROPQ-orth1-m32-nl111-np8                            3_287.10       195.76     3_482.86       0.9019          1.0218            1.0151         9.96
IVFOPQ-m32-nl111-np10                                  3_069.29       177.38     3_246.68       0.9021          1.0216            1.0151         7.46
IVFOPQ-m64-nl111-np10                                  3_436.96       273.90     3_710.86       0.9089          1.0181            1.0125        12.46
SOAROPQ-orth1-m32-nl111-np10                           3_287.10       220.68     3_507.78       0.9020          1.0217            1.0151         9.96
IVFOPQ-m32-nl158-np1                                   3_424.64        62.58     3_487.21       0.7615          1.1488            1.0665         9.27
IVFOPQ-m64-nl158-np1                                   3_823.66        71.71     3_895.37       0.7638          1.1465            1.0637        15.74
SOAROPQ-orth1-m32-nl158-np1                            3_637.12        69.58     3_706.70       0.8579          1.0630            1.0259        11.79
IVFOPQ-m32-nl158-np2                                   3_424.64        72.10     3_496.73       0.8775          1.0392            1.0188         9.27
IVFOPQ-m64-nl158-np2                                   3_823.66        91.97     3_915.63       0.8819          1.0371            1.0168        15.74
SOAROPQ-orth1-m32-nl158-np2                            3_637.12        86.44     3_723.56       0.8982          1.0286            1.0155        11.79
IVFOPQ-m32-nl158-np4                                   3_424.64        93.19     3_517.82       0.9071          1.0189            1.0130         9.27
IVFOPQ-m64-nl158-np4                                   3_823.66       129.88     3_953.54       0.9119          1.0171            1.0115        15.74
SOAROPQ-orth1-m32-nl158-np4                            3_637.12       121.35     3_758.46       0.9077          1.0205            1.0131        11.79
IVFOPQ-m32-nl158-np7                                   3_424.64       126.86     3_551.49       0.9096          1.0176            1.0124         9.27
IVFOPQ-m64-nl158-np7                                   3_823.66       179.35     4_003.02       0.9145          1.0158            1.0109        15.74
SOAROPQ-orth1-m32-nl158-np7                            3_637.12       156.42     3_793.53       0.9094          1.0183            1.0125        11.79
IVFOPQ-m32-nl158-np8                                   3_424.64       133.50     3_558.14       0.9098          1.0175            1.0124         9.27
IVFOPQ-m64-nl158-np8                                   3_823.66       197.04     4_020.70       0.9147          1.0157            1.0108        15.74
SOAROPQ-orth1-m32-nl158-np8                            3_637.12       166.26     3_803.37       0.9095          1.0181            1.0125        11.79
IVFOPQ-m32-nl158-np12                                  3_424.64       179.22     3_603.86       0.9098          1.0175            1.0124         9.27
IVFOPQ-m64-nl158-np12                                  3_823.66       268.49     4_092.15       0.9147          1.0157            1.0108        15.74
SOAROPQ-orth1-m32-nl158-np12                           3_637.12       214.15     3_851.27       0.9098          1.0176            1.0124        11.79
IVFOPQ-m32-nl223-np1                                   3_506.91        62.54     3_569.45       0.7350          1.1743            1.0954        11.43
IVFOPQ-m64-nl223-np1                                   3_923.27        74.23     3_997.50       0.7371          1.1717            1.0929        19.93
SOAROPQ-orth1-m32-nl223-np1                            3_820.68        64.83     3_885.51       0.8488          1.0698            1.0308        13.94
IVFOPQ-m32-nl223-np2                                   3_506.91        67.72     3_574.63       0.8710          1.0451            1.0209        11.43
IVFOPQ-m64-nl223-np2                                   3_923.27        81.99     4_005.26       0.8752          1.0426            1.0184        19.93
SOAROPQ-orth1-m32-nl223-np2                            3_820.68        76.92     3_897.60       0.8987          1.0296            1.0151        13.94
IVFOPQ-m32-nl223-np4                                   3_506.91        81.72     3_588.63       0.9096          1.0183            1.0120        11.43
IVFOPQ-m64-nl223-np4                                   3_923.27       105.09     4_028.37       0.9156          1.0157            1.0102        19.93
SOAROPQ-orth1-m32-nl223-np4                            3_820.68        95.62     3_916.30       0.9099          1.0206            1.0123        13.94
IVFOPQ-m32-nl223-np8                                   3_506.91       110.03     3_616.94       0.9129          1.0166            1.0113        11.43
IVFOPQ-m64-nl223-np8                                   3_923.27       155.40     4_078.67       0.9193          1.0140            1.0094        19.93
SOAROPQ-orth1-m32-nl223-np8                            3_820.68       128.88     3_949.56       0.9126          1.0174            1.0115        13.94
IVFOPQ-m32-nl223-np11                                  3_506.91       134.29     3_641.20       0.9131          1.0165            1.0113        11.43
IVFOPQ-m64-nl223-np11                                  3_923.27       195.25     4_118.52       0.9194          1.0140            1.0093        19.93
SOAROPQ-orth1-m32-nl223-np11                           3_820.68       158.18     3_978.86       0.9130          1.0168            1.0113        13.94
IVFOPQ-m32-nl223-np14                                  3_506.91       160.22     3_667.13       0.9131          1.0165            1.0113        11.43
IVFOPQ-m64-nl223-np14                                  3_923.27       233.34     4_156.61       0.9194          1.0140            1.0093        19.93
SOAROPQ-orth1-m32-nl223-np14                           3_820.68       188.38     4_009.06       0.9131          1.0166            1.0113        13.94
IVFOPQ-m32-nl316-np1                                   3_487.82        62.08     3_549.90       0.7069          1.2052            1.1249        15.02
IVFOPQ-m64-nl316-np1                                   4_284.95        68.68     4_353.64       0.7085          1.2033            1.1226        26.42
SOAROPQ-orth1-m32-nl316-np1                            3_978.19        65.54     4_043.73       0.8365          1.0789            1.0355        17.57
IVFOPQ-m32-nl316-np2                                   3_487.82        66.93     3_554.75       0.8592          1.0540            1.0239        15.02
IVFOPQ-m64-nl316-np2                                   4_284.95        79.06     4_364.01       0.8628          1.0520            1.0215        26.42
SOAROPQ-orth1-m32-nl316-np2                            3_978.19        73.68     4_051.87       0.9007          1.0281            1.0144        17.57
IVFOPQ-m32-nl316-np4                                   3_487.82        77.06     3_564.87       0.9127          1.0170            1.0107        15.02
IVFOPQ-m64-nl316-np4                                   4_284.95       100.34     4_385.30       0.9183          1.0150            1.0089        26.42
SOAROPQ-orth1-m32-nl316-np4                            3_978.19        88.79     4_066.98       0.9147          1.0182            1.0106        17.57
IVFOPQ-m32-nl316-np8                                   3_487.82       101.61     3_589.42       0.9177          1.0143            1.0097        15.02
IVFOPQ-m64-nl316-np8                                   4_284.95       143.40     4_428.35       0.9240          1.0122            1.0078        26.42
SOAROPQ-orth1-m32-nl316-np8                            3_978.19       116.11     4_094.30       0.9175          1.0151            1.0099        17.57
IVFOPQ-m32-nl316-np15                                  3_487.82       139.50     3_627.32       0.9181          1.0142            1.0096        15.02
IVFOPQ-m64-nl316-np15                                  4_284.95       214.98     4_499.93       0.9244          1.0121            1.0077        26.42
SOAROPQ-orth1-m32-nl316-np15                           3_978.19       169.28     4_147.46       0.9180          1.0142            1.0097        17.57
IVFOPQ-m32-nl316-np17                                  3_487.82       150.01     3_637.82       0.9181          1.0141            1.0096        15.02
IVFOPQ-m64-nl316-np17                                  4_284.95       234.08     4_519.03       0.9244          1.0121            1.0077        26.42
SOAROPQ-orth1-m32-nl316-np17                           3_978.19       187.79     4_165.98       0.9180          1.0142            1.0096        17.57
-----------------------------------------------------------------------------------------------------------------------------------------------------
-----------------------------
Sweep B: rule comparison at nlist=158
-----------------------------
Building SOAR-OPQ (rule=near, nlist=158)...
  Querying rule=near, nprobe=1...
  Querying rule=near, nprobe=2...
  Querying rule=near, nprobe=4...
  Querying rule=near, nprobe=7...
  Querying rule=near, nprobe=8...
  Querying rule=near, nprobe=12...
Building SOAR-OPQ (rule=shift0.3, nlist=158)...
  Querying rule=shift0.3, nprobe=1...
  Querying rule=shift0.3, nprobe=2...
  Querying rule=shift0.3, nprobe=4...
  Querying rule=shift0.3, nprobe=7...
  Querying rule=shift0.3, nprobe=8...
  Querying rule=shift0.3, nprobe=12...
Building SOAR-OPQ (rule=shift0.7, nlist=158)...
  Querying rule=shift0.7, nprobe=1...
  Querying rule=shift0.7, nprobe=2...
  Querying rule=shift0.7, nprobe=4...
  Querying rule=shift0.7, nprobe=7...
  Querying rule=shift0.7, nprobe=8...
  Querying rule=shift0.7, nprobe=12...
Building SOAR-OPQ (rule=orth1, nlist=158)...
  Querying rule=orth1, nprobe=1...
  Querying rule=orth1, nprobe=2...
  Querying rule=orth1, nprobe=4...
  Querying rule=orth1, nprobe=7...
  Querying rule=orth1, nprobe=8...
  Querying rule=orth1, nprobe=12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        72.61     1_362.03     1_434.64       1.0000          1.0000            1.0000        97.85
SOAROPQ-near-np1                                       3_572.27        70.38     3_642.65       0.8640          1.0547            1.0244        11.77
SOAROPQ-near-np2                                       3_572.27        84.68     3_656.95       0.9004          1.0253            1.0151        11.77
SOAROPQ-near-np4                                       3_572.27       111.63     3_683.90       0.9084          1.0190            1.0128        11.77
SOAROPQ-near-np7                                       3_572.27       155.00     3_727.27       0.9096          1.0177            1.0124        11.77
SOAROPQ-near-np8                                       3_572.27       167.36     3_739.63       0.9097          1.0176            1.0124        11.77
SOAROPQ-near-np12                                      3_572.27       206.50     3_778.76       0.9098          1.0175            1.0124        11.77
SOAROPQ-shift0.3-np1                                   3_583.42        70.46     3_653.88       0.8627          1.0570            1.0257        11.79
SOAROPQ-shift0.3-np2                                   3_583.42        83.90     3_667.31       0.8989          1.0272            1.0155        11.79
SOAROPQ-shift0.3-np4                                   3_583.42       113.16     3_696.57       0.9075          1.0202            1.0131        11.79
SOAROPQ-shift0.3-np7                                   3_583.42       154.10     3_737.51       0.9094          1.0181            1.0125        11.79
SOAROPQ-shift0.3-np8                                   3_583.42       168.83     3_752.25       0.9095          1.0179            1.0125        11.79
SOAROPQ-shift0.3-np12                                  3_583.42       210.23     3_793.64       0.9098          1.0176            1.0124        11.79
SOAROPQ-shift0.7-np1                                   3_652.75        70.07     3_722.82       0.8573          1.0641            1.0271        11.79
SOAROPQ-shift0.7-np2                                   3_652.75        85.20     3_737.95       0.8958          1.0315            1.0162        11.79
SOAROPQ-shift0.7-np4                                   3_652.75       113.23     3_765.98       0.9060          1.0224            1.0135        11.79
SOAROPQ-shift0.7-np7                                   3_652.75       157.64     3_810.39       0.9089          1.0192            1.0127        11.79
SOAROPQ-shift0.7-np8                                   3_652.75       175.13     3_827.87       0.9092          1.0187            1.0126        11.79
SOAROPQ-shift0.7-np12                                  3_652.75       213.64     3_866.39       0.9097          1.0177            1.0124        11.79
SOAROPQ-orth1-np1                                      3_647.50        70.35     3_717.85       0.8579          1.0630            1.0259        11.79
SOAROPQ-orth1-np2                                      3_647.50        89.08     3_736.58       0.8982          1.0286            1.0155        11.79
SOAROPQ-orth1-np4                                      3_647.50       114.57     3_762.07       0.9077          1.0205            1.0131        11.79
SOAROPQ-orth1-np7                                      3_647.50       155.89     3_803.39       0.9094          1.0183            1.0125        11.79
SOAROPQ-orth1-np8                                      3_647.50       169.68     3_817.18       0.9095          1.0181            1.0125        11.79
SOAROPQ-orth1-np12                                     3_647.50       214.79     3_862.29       0.9098          1.0176            1.0124        11.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
