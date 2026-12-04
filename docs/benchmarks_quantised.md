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
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.36       656.69       668.05       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.36     6_309.69     6_321.06       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   14.74     1_192.87     1_207.61       0.9828          1.0001            1.0000         9.16
Exhaustive-BF16 (self)                                    14.74    11_776.41    11_791.14       0.9798          1.0001            1.0000         9.16
IVF-BF16-nl273-np13 (query)                               84.48        87.66       172.14       0.9793          1.0003            1.0000         9.19
IVF-BF16-nl273-np16 (query)                               84.48       102.97       187.45       0.9827          1.0001            1.0000         9.19
IVF-BF16-nl273-np23 (query)                               84.48       129.10       213.58       0.9828          1.0001            1.0000         9.19
IVF-BF16-nl273 (self)                                     84.48     1_314.56     1_399.04       0.9798          1.0001            1.0000         9.19
IVF-BF16-nl387-np19 (query)                               98.43        88.99       187.42       0.9807          1.0002            1.0000         9.20
IVF-BF16-nl387-np27 (query)                               98.43       115.03       213.47       0.9828          1.0001            1.0000         9.20
IVF-BF16-nl387 (self)                                     98.43     1_155.29     1_253.73       0.9798          1.0001            1.0000         9.20
IVF-BF16-nl547-np23 (query)                              145.74        80.98       226.71       0.9768          1.0005            1.0000         9.22
IVF-BF16-nl547-np27 (query)                              145.74        89.66       235.39       0.9812          1.0002            1.0000         9.22
IVF-BF16-nl547-np33 (query)                              145.74       106.52       252.25       0.9827          1.0001            1.0000         9.22
IVF-BF16-nl547 (self)                                    145.74     1_051.32     1_197.06       0.9798          1.0001            1.0000         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        12.32       702.48       714.80       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         12.32     6_822.85     6_835.17       1.0000          1.0000            1.0000        18.88
Exhaustive-BF16 (query)                                   16.13     1_209.02     1_225.15       0.8870          1.0071            1.0019         9.44
Exhaustive-BF16 (self)                                    16.13    12_267.54    12_283.67       0.8852          1.0073            1.0020         9.44
IVF-BF16-nl273-np13 (query)                              102.28        93.54       195.82       0.8841          1.0075            1.0021         9.48
IVF-BF16-nl273-np16 (query)                              102.28       108.85       211.13       0.8867          1.0072            1.0019         9.48
IVF-BF16-nl273-np23 (query)                              102.28       152.20       254.49       0.8870          1.0071            1.0019         9.48
IVF-BF16-nl273 (self)                                    102.28     1_486.26     1_588.54       0.8852          1.0073            1.0020         9.48
IVF-BF16-nl387-np19 (query)                              107.31        95.15       202.46       0.8861          1.0073            1.0020         9.49
IVF-BF16-nl387-np27 (query)                              107.31       124.23       231.54       0.8870          1.0071            1.0019         9.49
IVF-BF16-nl387 (self)                                    107.31     1_274.01     1_381.33       0.8852          1.0073            1.0020         9.49
IVF-BF16-nl547-np23 (query)                              156.74        85.88       242.63       0.8841          1.0075            1.0021         9.51
IVF-BF16-nl547-np27 (query)                              156.74        95.38       252.12       0.8862          1.0072            1.0020         9.51
IVF-BF16-nl547-np33 (query)                              156.74       114.60       271.34       0.8871          1.0071            1.0019         9.51
IVF-BF16-nl547 (self)                                    156.74     1_133.40     1_290.14       0.8852          1.0073            1.0020         9.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.73       645.91       657.64       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.73     6_166.32     6_178.05       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   13.61     1_171.21     1_184.82       0.9344          1.0018            1.0011         9.16
Exhaustive-BF16 (self)                                    13.61    11_844.46    11_858.07       0.9184          1.0030            1.0021         9.16
IVF-BF16-nl273-np13 (query)                               84.59        82.88       167.46       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273-np16 (query)                               84.59        90.71       175.29       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273-np23 (query)                               84.59       119.85       204.44       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273 (self)                                     84.59     1_166.04     1_250.63       0.9184          1.0030            1.0021         9.19
IVF-BF16-nl387-np19 (query)                              109.16        84.76       193.91       0.9344          1.0018            1.0011         9.20
IVF-BF16-nl387-np27 (query)                              109.16       104.03       213.19       0.9344          1.0018            1.0011         9.20
IVF-BF16-nl387 (self)                                    109.16     1_011.48     1_120.64       0.9184          1.0030            1.0021         9.20
IVF-BF16-nl547-np23 (query)                              148.13        77.12       225.25       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547-np27 (query)                              148.13        83.93       232.06       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547-np33 (query)                              148.13        97.66       245.80       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547 (self)                                    148.13       959.79     1_107.92       0.9184          1.0030            1.0021         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        12.10       638.90       651.00       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         12.10     6_301.59     6_313.69       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   15.49     1_186.04     1_201.53       0.9541          1.0010            1.0003         9.16
Exhaustive-BF16 (self)                                    15.49    11_830.95    11_846.43       0.9429          1.0017            1.0009         9.16
IVF-BF16-nl273-np13 (query)                              197.15        80.02       277.17       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273-np16 (query)                              197.15        87.18       284.33       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273-np23 (query)                              197.15       115.03       312.18       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273 (self)                                    197.15     1_178.74     1_375.89       0.9429          1.0017            1.0009         9.19
IVF-BF16-nl387-np19 (query)                               97.76        80.10       177.87       0.9541          1.0010            1.0003         9.20
IVF-BF16-nl387-np27 (query)                               97.76       100.69       198.45       0.9541          1.0010            1.0003         9.20
IVF-BF16-nl387 (self)                                     97.76     1_006.82     1_104.59       0.9429          1.0017            1.0009         9.20
IVF-BF16-nl547-np23 (query)                              145.95        77.25       223.20       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547-np27 (query)                              145.95        82.72       228.67       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547-np33 (query)                              145.95        99.31       245.26       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547 (self)                                    145.95       938.86     1_084.81       0.9429          1.0017            1.0009         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (LowRank; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        51.37     1_229.88     1_281.25       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         51.37    11_930.52    11_981.89       1.0000          1.0000            1.0000        73.24
Exhaustive-BF16 (query)                                   57.80     5_120.74     5_178.55       0.9723          1.0002            1.0000        36.62
Exhaustive-BF16 (self)                                    57.80    52_505.44    52_563.24       0.9679          1.0005            1.0000        36.62
IVF-BF16-nl273-np13 (query)                              185.01       263.60       448.61       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273-np16 (query)                              185.01       300.83       485.84       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273-np23 (query)                              185.01       405.58       590.59       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273 (self)                                    185.01     4_133.67     4_318.68       0.9679          1.0005            1.0000        36.76
IVF-BF16-nl387-np19 (query)                              236.02       271.00       507.02       0.9723          1.0002            1.0000        36.81
IVF-BF16-nl387-np27 (query)                              236.02       352.89       588.91       0.9723          1.0002            1.0000        36.81
IVF-BF16-nl387 (self)                                    236.02     3_567.58     3_803.60       0.9679          1.0005            1.0000        36.81
IVF-BF16-nl547-np23 (query)                              349.41       260.00       609.41       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547-np27 (query)                              349.41       284.69       634.11       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547-np33 (query)                              349.41       336.66       686.08       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547 (self)                                    349.41     3_308.18     3_657.60       0.9679          1.0005            1.0000        36.89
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
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.24       648.69       659.93       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.24     6_216.96     6_228.20       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    19.99       984.01     1_004.00       0.9256          1.0018            1.0009         5.15
Exhaustive-SQ8 (self)                                     19.99     9_859.16     9_879.15       0.9251          1.0018            1.0009         5.15
IVF-SQ8-nl273-np13 (query)                                87.42        62.03       149.45       0.9227          1.0021            1.0010         5.76
IVF-SQ8-nl273-np16 (query)                                87.42        70.31       157.73       0.9252          1.0018            1.0009         5.76
IVF-SQ8-nl273-np23 (query)                                87.42        93.51       180.92       0.9252          1.0018            1.0009         5.76
IVF-SQ8-nl273 (self)                                      87.42       898.20       985.62       0.9249          1.0018            1.0009         5.76
IVF-SQ8-nl387-np19 (query)                               104.05        65.65       169.71       0.9243          1.0020            1.0009         5.77
IVF-SQ8-nl387-np27 (query)                               104.05        84.82       188.88       0.9257          1.0018            1.0009         5.77
IVF-SQ8-nl387 (self)                                     104.05       805.87       909.93       0.9251          1.0018            1.0009         5.77
IVF-SQ8-nl547-np23 (query)                               151.24        57.17       208.40       0.9210          1.0023            1.0011         5.79
IVF-SQ8-nl547-np27 (query)                               151.24        64.20       215.44       0.9239          1.0020            1.0010         5.79
IVF-SQ8-nl547-np33 (query)                               151.24        74.58       225.81       0.9249          1.0018            1.0009         5.79
IVF-SQ8-nl547 (self)                                     151.24       732.99       884.23       0.9250          1.0018            1.0009         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        12.25       704.48       716.72       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         12.25     6_865.26     6_877.51       1.0000          1.0000            1.0000        18.88
Exhaustive-SQ8 (query)                                    20.38       908.79       929.17       0.7397          1.0354            1.0161         5.15
Exhaustive-SQ8 (self)                                     20.38    10_106.57    10_126.95       0.7390          1.0356            1.0159         5.15
IVF-SQ8-nl273-np13 (query)                               111.69        60.31       172.01       0.7379          1.0360            1.0158         5.76
IVF-SQ8-nl273-np16 (query)                               111.69        69.64       181.34       0.7387          1.0359            1.0157         5.76
IVF-SQ8-nl273-np23 (query)                               111.69        90.56       202.26       0.7385          1.0360            1.0157         5.76
IVF-SQ8-nl273 (self)                                     111.69       959.58     1_071.27       0.7376          1.0361            1.0155         5.76
IVF-SQ8-nl387-np19 (query)                               111.91        60.53       172.44       0.7370          1.0360            1.0159         5.77
IVF-SQ8-nl387-np27 (query)                               111.91        77.66       189.57       0.7373          1.0359            1.0158         5.77
IVF-SQ8-nl387 (self)                                     111.91       821.17       933.08       0.7360          1.0363            1.0158         5.77
IVF-SQ8-nl547-np23 (query)                               161.47        55.58       217.04       0.7386          1.0358            1.0161         5.79
IVF-SQ8-nl547-np27 (query)                               161.47        61.00       222.47       0.7395          1.0356            1.0156         5.79
IVF-SQ8-nl547-np33 (query)                               161.47        72.07       233.54       0.7397          1.0356            1.0155         5.79
IVF-SQ8-nl547 (self)                                     161.47       771.33       932.79       0.7379          1.0361            1.0154         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.42       652.20       663.62       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.42     6_282.85     6_294.27       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    19.95       980.24     1_000.19       0.8146          1.0165            1.0148         5.15
Exhaustive-SQ8 (self)                                     19.95    10_281.31    10_301.26       0.8119          1.0175            1.0155         5.15
IVF-SQ8-nl273-np13 (query)                                93.47        60.19       153.65       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273-np16 (query)                                93.47        64.42       157.89       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273-np23 (query)                                93.47        80.88       174.34       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273 (self)                                      93.47       812.46       905.92       0.8118          1.0175            1.0155         5.76
IVF-SQ8-nl387-np19 (query)                               105.80        61.10       166.90       0.8150          1.0165            1.0146         5.77
IVF-SQ8-nl387-np27 (query)                               105.80        75.59       181.39       0.8150          1.0165            1.0146         5.77
IVF-SQ8-nl387 (self)                                     105.80       700.76       806.56       0.8119          1.0175            1.0155         5.77
IVF-SQ8-nl547-np23 (query)                               156.31        57.18       213.49       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547-np27 (query)                               156.31        62.85       219.16       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547-np33 (query)                               156.31        67.44       223.75       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547 (self)                                     156.31       673.76       830.07       0.8120          1.0175            1.0155         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.66       639.15       650.80       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.66     6_200.17     6_211.83       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    20.00     1_037.68     1_057.68       0.7893          1.0266            1.0244         5.15
Exhaustive-SQ8 (self)                                     20.00     9_862.98     9_882.98       0.7897          1.0281            1.0258         5.15
IVF-SQ8-nl273-np13 (query)                                99.01        56.88       155.89       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273-np16 (query)                                99.01        62.81       161.82       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273-np23 (query)                                99.01        81.10       180.11       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273 (self)                                      99.01       796.27       895.28       0.7901          1.0280            1.0256         5.76
IVF-SQ8-nl387-np19 (query)                               104.85        56.84       161.69       0.7899          1.0264            1.0241         5.77
IVF-SQ8-nl387-np27 (query)                               104.85        71.26       176.11       0.7899          1.0264            1.0241         5.77
IVF-SQ8-nl387 (self)                                     104.85       702.48       807.33       0.7901          1.0281            1.0256         5.77
IVF-SQ8-nl547-np23 (query)                               156.59        54.91       211.50       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547-np27 (query)                               156.59        59.24       215.83       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547-np33 (query)                               156.59        66.87       223.46       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547 (self)                                     156.59       659.78       816.37       0.7903          1.0280            1.0256         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### More dimensions

<details>
<summary><b>SQ8 quantisations - Euclidean (LowRank - more dimensions)</b>:</summary>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        51.77     1_220.00     1_271.77       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         51.77    11_930.23    11_982.00       1.0000          1.0000            1.0000        73.24
Exhaustive-SQ8 (query)                                    85.54     1_219.46     1_305.00       0.8798          1.0062            1.0051        18.88
Exhaustive-SQ8 (self)                                     85.54    12_004.65    12_090.19       0.8868          1.0073            1.0059        18.88
IVF-SQ8-nl273-np13 (query)                               217.58        79.28       296.86       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273-np16 (query)                               217.58        84.07       301.65       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273-np23 (query)                               217.58       107.54       325.12       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273 (self)                                     217.58       871.11     1_088.69       0.8866          1.0073            1.0059        19.59
IVF-SQ8-nl387-np19 (query)                               280.68        82.91       363.59       0.8803          1.0061            1.0051        19.65
IVF-SQ8-nl387-np27 (query)                               280.68        99.53       380.22       0.8803          1.0061            1.0051        19.65
IVF-SQ8-nl387 (self)                                     280.68       784.13     1_064.82       0.8866          1.0073            1.0059        19.65
IVF-SQ8-nl547-np23 (query)                               385.50        83.56       469.06       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547-np27 (query)                               385.50        90.50       476.00       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547-np33 (query)                               385.50       100.29       485.78       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547 (self)                                     385.50       768.55     1_154.05       0.8867          1.0073            1.0059        19.73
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
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.57       645.89       657.46       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.57     6_202.55     6_214.12       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    18.23       982.76     1_000.99       0.9256          1.0018            1.0009         5.15
HNSW-M16-ef100-s50 (query)                               783.66        50.45       834.11       0.9312          1.0150            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              783.66        94.98       878.64       0.9650          1.0084            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              783.66       170.85       954.50       0.9829          1.0060            1.0000        38.52
HNSW-M16-ef100 (self)                                    783.66       846.10     1_629.75       0.9651          1.0097            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_566.77        61.41     1_628.18       0.9591          1.0080            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_566.77        92.25     1_659.02       0.9827          1.0040            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_566.77       174.47     1_741.24       0.9922          1.0023            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_566.77       893.03     2_459.80       0.9833          1.0042            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_653.18        56.69     1_709.87       0.9699          1.0120            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_653.18       100.99     1_754.17       0.9884          1.0046            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_653.18       182.74     1_835.92       0.9955          1.0010            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_653.18       990.40     2_643.58       0.9888          1.0038            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_710.69        61.44     1_772.13       0.9731          1.0075            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_710.69       105.91     1_816.61       0.9897          1.0032            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_710.69       216.24     1_926.93       0.9962          1.0007            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_710.69     1_069.46     2_780.15       0.9899          1.0031            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          707.67        35.12       742.80       0.8759          1.0446            1.0032        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         707.67        65.07       772.75       0.9008          1.0266            1.0020        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         707.67       123.39       831.06       0.9145          1.0076            1.0014        26.32
HNSW-SQ8U-M16-ef100 (self)                               707.67       616.34     1_324.01       0.9005          1.0225            1.0020        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_383.23        37.80     1_421.02       0.8992          1.0193            1.0021        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_383.23        70.28     1_453.50       0.9151          1.0074            1.0014        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_383.23       128.36     1_511.59       0.9208          1.0036            1.0011        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_383.23       654.22     2_037.44       0.9147          1.0060            1.0014        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_489.26        40.40     1_529.67       0.9059          1.0131            1.0017        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_489.26        73.33     1_562.59       0.9178          1.0086            1.0012        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_489.26       140.41     1_629.68       0.9225          1.0036            1.0010        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_489.26       701.89     2_191.16       0.9179          1.0067            1.0012        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_595.06        44.67     1_639.73       0.9088          1.0055            1.0016        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_595.06        79.31     1_674.37       0.9195          1.0041            1.0012        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_595.06       140.92     1_735.98       0.9234          1.0029            1.0010        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_595.06       735.01     2_330.08       0.9192          1.0035            1.0012        44.63
HNSW-SQ8U-drop0 (query)                                1_382.59        67.55     1_450.14       0.8945          1.0146            1.0024        26.32
HNSW-SQ8U-drop0.001 (query)                            1_366.54        67.69     1_434.23       0.9147          1.0081            1.0014        26.32
HNSW-SQ8U-drop0.01 (query)                             1_365.44        67.46     1_432.89       0.8988          1.0074            1.0018        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        12.26       694.80       707.06       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         12.26     6_845.31     6_857.57       1.0000          1.0000            1.0000        18.88
Exhaustive-SQ8 (query)                                    20.85       904.41       925.26       0.7397          1.0354            1.0161         5.15
HNSW-M16-ef100-s50 (query)                               824.94        50.10       875.04       0.9350          1.0189            1.0000        39.09
HNSW-M16-ef100-s100 (query)                              824.94        90.75       915.70       0.9692          1.0105            1.0000        39.09
HNSW-M16-ef100-s200 (query)                              824.94       163.56       988.51       0.9875          1.0052            1.0000        39.09
HNSW-M16-ef100 (self)                                    824.94       866.00     1_690.95       0.9693          1.0077            1.0000        39.09
HNSW-M16-ef200-s50 (query)                             1_589.79        53.66     1_643.44       0.9641          1.0081            1.0000        39.09
HNSW-M16-ef200-s100 (query)                            1_589.79        97.09     1_686.88       0.9871          1.0031            1.0000        39.09
HNSW-M16-ef200-s200 (query)                            1_589.79       173.70     1_763.49       0.9952          1.0011            1.0000        39.09
HNSW-M16-ef200 (self)                                  1_589.79       963.29     2_553.08       0.9871          1.0041            1.0000        39.09
HNSW-M24-ef200-s50 (query)                             1_707.38        59.06     1_766.44       0.9738          1.0035            1.0000        48.23
HNSW-M24-ef200-s100 (query)                            1_707.38       107.21     1_814.59       0.9910          1.0014            1.0000        48.23
HNSW-M24-ef200-s200 (query)                            1_707.38       189.82     1_897.20       0.9970          1.0006            1.0000        48.23
HNSW-M24-ef200 (self)                                  1_707.38     1_054.47     2_761.85       0.9910          1.0016            1.0000        48.23
HNSW-M32-ef200-s50 (query)                             1_858.20        64.48     1_922.67       0.9760          1.0062            1.0000        57.37
HNSW-M32-ef200-s100 (query)                            1_858.20       112.82     1_971.02       0.9918          1.0025            1.0000        57.37
HNSW-M32-ef200-s200 (query)                            1_858.20       196.57     2_054.77       0.9974          1.0010            1.0000        57.37
HNSW-M32-ef200 (self)                                  1_858.20     1_072.81     2_931.01       0.9917          1.0014            1.0000        57.37
HNSW-SQ8U-M16-ef100-s50 (query)                          776.66        38.09       814.75       0.6836          1.0687            1.0294        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         776.66        65.98       842.64       0.7082          1.0527            1.0241        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         776.66       122.25       898.92       0.7224          1.0428            1.0208        26.32
HNSW-SQ8U-M16-ef100 (self)                               776.66       621.23     1_397.90       0.7075          1.0515            1.0241        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_400.28        37.63     1_437.91       0.7066          1.0502            1.0233        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_400.28        70.70     1_470.98       0.7238          1.0426            1.0201        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_400.28       128.97     1_529.25       0.7314          1.0392            1.0184        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_400.28       696.52     2_096.80       0.7234          1.0432            1.0198        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_526.27        40.61     1_566.88       0.7178          1.0439            1.0208        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_526.27        75.06     1_601.33       0.7304          1.0389            1.0184        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_526.27       137.05     1_663.32       0.7354          1.0372            1.0174        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_526.27       717.89     2_244.16       0.7296          1.0392            1.0181        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_606.96        44.59     1_651.55       0.7213          1.0666            1.0195        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_606.96        83.97     1_690.93       0.7326          1.0391            1.0176        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_606.96       143.16     1_750.12       0.7367          1.0371            1.0168        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_606.96       763.79     2_370.75       0.7320          1.0405            1.0174        44.63
HNSW-SQ8U-drop0 (query)                                1_382.96        67.17     1_450.14       0.6653          1.0615            1.0303        26.32
HNSW-SQ8U-drop0.001 (query)                            1_393.86        67.31     1_461.16       0.7244          1.0426            1.0198        26.32
HNSW-SQ8U-drop0.01 (query)                             1_389.39        70.10     1_459.49       0.6902          1.0521            1.0257        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.80       635.42       647.22       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.80     6_339.41     6_351.22       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    18.99       992.28     1_011.27       0.8146          1.0165            1.0148         5.15
HNSW-M16-ef100-s50 (query)                               798.80        49.66       848.46       0.9580          2.7350            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              798.80        81.20       880.00       0.9605          1.0484            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              798.80       143.29       942.09       0.9608          1.0484            1.0000        38.52
HNSW-M16-ef100 (self)                                    798.80       783.64     1_582.45       0.9611          1.0634            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_390.45        54.68     1_445.13       0.9980          1.3190            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_390.45        87.25     1_477.70       0.9998          1.0000            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_390.45       152.58     1_543.03       0.9999          1.0000            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_390.45       839.77     2_230.22       0.9998          1.0000            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_465.69        51.89     1_517.58       0.9992          1.0001            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_465.69        88.60     1_554.29       0.9998          1.0000            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_465.69       157.50     1_623.19       1.0000          1.0000            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_465.69       872.90     2_338.59       0.9999          1.0000            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_503.19        54.32     1_557.52       0.9993          1.0000            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_503.19        92.15     1_595.35       0.9999          1.0000            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_503.19       159.46     1_662.65       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_503.19       871.31     2_374.50       0.9999          1.0000            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          736.81        45.07       781.88       0.8129          2.9187            1.0149        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         736.81        64.19       801.00       0.8145          1.0165            1.0148        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         736.81       118.24       855.06       0.8145          1.0165            1.0148        26.32
HNSW-SQ8U-M16-ef100 (self)                               736.81       599.76     1_336.57       0.8118          1.0264            1.0156        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_283.88        35.96     1_319.84       0.8142          1.0166            1.0148        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_283.88        64.95     1_348.83       0.8145          1.0165            1.0148        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_283.88       117.98     1_401.86       0.8146          1.0165            1.0148        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_283.88       604.73     1_888.61       0.8119          1.0175            1.0155        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_366.39        39.83     1_406.21       0.8143          1.0166            1.0148        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_366.39        68.31     1_434.70       0.8145          1.0165            1.0148        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_366.39       124.85     1_491.24       0.8146          1.0165            1.0148        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_366.39       643.47     2_009.85       0.8119          1.0175            1.0155        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_468.61        40.78     1_509.39       0.8117          8.3378            1.0148        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_468.61        71.55     1_540.16       0.8145          1.0165            1.0148        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_468.61       129.66     1_598.27       0.8146          1.0165            1.0148        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_468.61       684.28     2_152.89       0.8119          1.0175            1.0155        44.63
HNSW-SQ8U-drop0 (query)                                1_295.65        66.58     1_362.24       0.8081          1.0176            1.0157        26.32
HNSW-SQ8U-drop0.001 (query)                            1_282.68        63.27     1_345.96       0.8145          1.0165            1.0148        26.32
HNSW-SQ8U-drop0.01 (query)                             1_289.61        63.66     1_353.26       0.8048          1.0699            1.0163        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.83       657.25       669.07       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.83     6_441.95     6_453.78       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    18.60     1_013.45     1_032.05       0.7893          1.0266            1.0244         5.15
HNSW-M16-ef100-s50 (query)                               873.25        52.27       925.53       0.9981          1.0001            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              873.25        94.03       967.29       0.9999          1.0000            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              873.25       168.81     1_042.07       1.0000          1.0000            1.0000        38.52
HNSW-M16-ef100 (self)                                    873.25       943.47     1_816.73       0.9998          1.0000            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_586.94        53.29     1_640.23       0.9986          1.0001            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_586.94        96.07     1_683.01       0.9999          1.0000            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_586.94       182.20     1_769.14       1.0000          1.0000            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_586.94       944.38     2_531.32       0.9999          1.0000            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_650.37        68.66     1_719.03       0.9992          1.0001            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_650.37       103.82     1_754.19       0.9999          1.0000            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_650.37       186.30     1_836.67       1.0000          1.0000            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_650.37     1_014.17     2_664.55       1.0000          1.0000            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_722.62        60.83     1_783.45       0.9995          1.0000            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_722.62       127.51     1_850.13       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_722.62       189.69     1_912.31       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_722.62     1_047.47     2_770.09       1.0000          1.0000            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          775.57        36.83       812.40       0.7888          1.0267            1.0245        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         775.57        70.25       845.82       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         775.57       129.64       905.21       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef100 (self)                               775.57       667.20     1_442.77       0.7896          1.0282            1.0258        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_412.44        38.30     1_450.74       0.7890          1.0267            1.0244        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_412.44        73.83     1_486.27       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_412.44       134.83     1_547.27       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_412.44       684.77     2_097.20       0.7897          1.0281            1.0258        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_540.01        53.94     1_593.96       0.7891          1.0266            1.0244        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_540.01        82.57     1_622.58       0.7893          1.0266            1.0244        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_540.01       145.98     1_685.99       0.7893          1.0266            1.0244        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_540.01       732.23     2_272.25       0.7897          1.0281            1.0258        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_627.75        47.07     1_674.82       0.7892          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_627.75        80.21     1_707.96       0.7893          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_627.75       145.07     1_772.82       0.7893          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_627.75       782.76     2_410.51       0.7897          1.0281            1.0258        44.63
HNSW-SQ8U-drop0 (query)                                1_443.25        71.93     1_515.18       0.7860          1.0279            1.0254        26.32
HNSW-SQ8U-drop0.001 (query)                            1_440.60        80.66     1_521.26       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-drop0.01 (query)                             1_417.93        81.22     1_499.15       0.7830          1.0294            1.0262        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (NN embeddings; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        55.31     1_239.73     1_295.03       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         55.31    12_508.92    12_564.23       1.0000          1.0000            1.0000        73.24
Exhaustive-SQ8 (query)                                    84.02     1_220.26     1_304.27       0.9341          1.0074            1.0036        18.88
HNSW-M16-ef100-s50 (query)                             1_377.56        80.39     1_457.95       0.9928          1.0332            1.0000        93.45
HNSW-M16-ef100-s100 (query)                            1_377.56       150.50     1_528.06       0.9958          1.0164            1.0000        93.45
HNSW-M16-ef100-s200 (query)                            1_377.56       244.33     1_621.89       0.9976          1.0074            1.0000        93.45
HNSW-M16-ef100 (self)                                  1_377.56     1_342.84     2_720.40       0.9958          1.0178            1.0000        93.45
HNSW-M16-ef200-s50 (query)                             2_469.96        84.63     2_554.59       0.9970          1.0170            1.0000        93.45
HNSW-M16-ef200-s100 (query)                            2_469.96       144.63     2_614.60       0.9986          1.0067            1.0000        93.45
HNSW-M16-ef200-s200 (query)                            2_469.96       284.10     2_754.07       0.9992          1.0027            1.0000        93.45
HNSW-M16-ef200 (self)                                  2_469.96     1_413.31     3_883.28       0.9980          1.0115            1.0000        93.45
HNSW-M24-ef200-s50 (query)                             2_612.68        98.73     2_711.41       0.9981          1.0132            1.0000       102.59
HNSW-M24-ef200-s100 (query)                            2_612.68       163.71     2_776.39       0.9992          1.0038            1.0000       102.59
HNSW-M24-ef200-s200 (query)                            2_612.68       268.17     2_880.84       0.9997          1.0006            1.0000       102.59
HNSW-M24-ef200 (self)                                  2_612.68     1_521.81     4_134.49       0.9993          1.0036            1.0000       102.59
HNSW-M32-ef200-s50 (query)                             2_712.70        99.86     2_812.55       0.9991          1.0050            1.0000       111.73
HNSW-M32-ef200-s100 (query)                            2_712.70       153.54     2_866.24       0.9994          1.0028            1.0000       111.73
HNSW-M32-ef200-s200 (query)                            2_712.70       280.45     2_993.15       0.9997          1.0010            1.0000       111.73
HNSW-M32-ef200 (self)                                  2_712.70     1_500.88     4_213.58       0.9994          1.0029            1.0000       111.73
HNSW-SQ8U-M16-ef100-s50 (query)                          876.23        60.68       936.91       0.9275          1.0435            1.0038        40.05
HNSW-SQ8U-M16-ef100-s100 (query)                         876.23        69.27       945.50       0.9302          1.0246            1.0038        40.05
HNSW-SQ8U-M16-ef100-s200 (query)                         876.23       126.91     1_003.14       0.9318          1.0149            1.0037        40.05
HNSW-SQ8U-M16-ef100 (self)                               876.23       661.74     1_537.96       0.9304          1.0241            1.0038        40.05
HNSW-SQ8U-M16-ef200-s50 (query)                        1_533.07        41.33     1_574.40       0.9301          1.0364            1.0037        40.05
HNSW-SQ8U-M16-ef200-s100 (query)                       1_533.07        74.21     1_607.28       0.9314          1.0251            1.0037        40.05
HNSW-SQ8U-M16-ef200-s200 (query)                       1_533.07       132.83     1_665.90       0.9329          1.0134            1.0036        40.05
HNSW-SQ8U-M16-ef200 (self)                             1_533.07       712.37     2_245.45       0.9315          1.0236            1.0037        40.05
HNSW-SQ8U-M24-ef200-s50 (query)                        1_656.55        43.64     1_700.18       0.9322          1.0207            1.0036        48.96
HNSW-SQ8U-M24-ef200-s100 (query)                       1_656.55        78.02     1_734.56       0.9331          1.0142            1.0036        48.96
HNSW-SQ8U-M24-ef200-s200 (query)                       1_656.55       141.41     1_797.96       0.9338          1.0088            1.0036        48.96
HNSW-SQ8U-M24-ef200 (self)                             1_656.55       745.09     2_401.64       0.9332          1.0111            1.0036        48.96
HNSW-SQ8U-M32-ef200-s50 (query)                        1_732.13        45.77     1_777.90       0.9333          1.0125            1.0036        58.36
HNSW-SQ8U-M32-ef200-s100 (query)                       1_732.13        81.29     1_813.43       0.9338          1.0097            1.0036        58.36
HNSW-SQ8U-M32-ef200-s200 (query)                       1_732.13       134.98     1_867.12       0.9340          1.0083            1.0036        58.36
HNSW-SQ8U-M32-ef200 (self)                             1_732.13       761.61     2_493.74       0.9336          1.0096            1.0036        58.36
HNSW-SQ8U-drop0 (query)                                1_648.33        72.54     1_720.87       0.8635          1.0509            1.0221        40.05
HNSW-SQ8U-drop0.001 (query)                            1_536.23        72.55     1_608.78       0.9326          1.0159            1.0036        40.05
HNSW-SQ8U-drop0.01 (query)                             1_503.41        68.95     1_572.36       0.9316          1.0444            1.0020        40.05
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Cosine (NN embeddings; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        58.17     1_320.92     1_379.09       1.0000          1.0000            1.0000        73.81
Exhaustive (self)                                         58.17    13_118.60    13_176.77       1.0000          1.0000            1.0000        73.81
Exhaustive-SQ8 (query)                                   104.34     1_235.71     1_340.05       0.6675          1.3471            1.1612        18.88
HNSW-M16-ef100-s50 (query)                             1_240.13        69.82     1_309.95       0.9923          1.1081            1.0000        94.02
HNSW-M16-ef100-s100 (query)                            1_240.13       118.06     1_358.18       0.9956          1.0464            1.0000        94.02
HNSW-M16-ef100-s200 (query)                            1_240.13       210.78     1_450.91       0.9977          1.0152            1.0000        94.02
HNSW-M16-ef100 (self)                                  1_240.13     1_144.67     2_384.80       0.9959          1.0368            1.0000        94.02
HNSW-M16-ef200-s50 (query)                             2_299.50        80.51     2_380.01       0.9932          1.1598            1.0000        94.02
HNSW-M16-ef200-s100 (query)                            2_299.50       129.36     2_428.85       0.9962          1.0719            1.0000        94.02
HNSW-M16-ef200-s200 (query)                            2_299.50       223.94     2_523.43       0.9984          1.0240            1.0000        94.02
HNSW-M16-ef200 (self)                                  2_299.50     1_207.99     3_507.49       0.9964          1.0693            1.0000        94.02
HNSW-M24-ef200-s50 (query)                             2_426.02        91.71     2_517.73       0.9984          1.0221            1.0000       103.16
HNSW-M24-ef200-s100 (query)                            2_426.02       128.86     2_554.87       0.9990          1.0116            1.0000       103.16
HNSW-M24-ef200-s200 (query)                            2_426.02       229.94     2_655.96       0.9996          1.0036            1.0000       103.16
HNSW-M24-ef200 (self)                                  2_426.02     1_252.79     3_678.81       0.9992          1.0111            1.0000       103.16
HNSW-M32-ef200-s50 (query)                             2_516.95        86.54     2_603.48       0.9984          1.0357            1.0000       112.31
HNSW-M32-ef200-s100 (query)                            2_516.95       130.41     2_647.36       0.9993          1.0109            1.0000       112.31
HNSW-M32-ef200-s200 (query)                            2_516.95       237.40     2_754.35       0.9998          1.0010            1.0000       112.31
HNSW-M32-ef200 (self)                                  2_516.95     1_260.47     3_777.42       0.9993          1.0159            1.0000       112.31
HNSW-SQ8U-M16-ef100-s50 (query)                          816.67        37.38       854.05       0.6636          1.4144            1.1642        40.05
HNSW-SQ8U-M16-ef100-s100 (query)                         816.67        63.40       880.07       0.6653          1.3781            1.1630        40.05
HNSW-SQ8U-M16-ef100-s200 (query)                         816.67       116.13       932.80       0.6664          1.3577            1.1622        40.05
HNSW-SQ8U-M16-ef100 (self)                               816.67       605.44     1_422.11       0.6648          1.3810            1.1637        40.05
HNSW-SQ8U-M16-ef200-s50 (query)                        1_471.84        39.29     1_511.13       0.6639          1.4162            1.1635        40.05
HNSW-SQ8U-M16-ef200-s100 (query)                       1_471.84        67.71     1_539.55       0.6652          1.3855            1.1624        40.05
HNSW-SQ8U-M16-ef200-s200 (query)                       1_471.84       124.43     1_596.27       0.6661          1.3688            1.1619        40.05
HNSW-SQ8U-M16-ef200 (self)                             1_471.84       640.94     2_112.78       0.6649          1.3955            1.1631        40.05
HNSW-SQ8U-M24-ef200-s50 (query)                        1_574.95        43.81     1_618.76       0.6668          1.3589            1.1617        48.96
HNSW-SQ8U-M24-ef200-s100 (query)                       1_574.95        71.98     1_646.93       0.6673          1.3500            1.1614        48.96
HNSW-SQ8U-M24-ef200-s200 (query)                       1_574.95       131.05     1_706.00       0.6674          1.3480            1.1614        48.96
HNSW-SQ8U-M24-ef200 (self)                             1_574.95       691.03     2_265.98       0.6667          1.3583            1.1618        48.96
HNSW-SQ8U-M32-ef200-s50 (query)                        1_661.41        44.62     1_706.03       0.6672          1.3513            1.1614        58.36
HNSW-SQ8U-M32-ef200-s100 (query)                       1_661.41        70.14     1_731.55       0.6673          1.3501            1.1614        58.36
HNSW-SQ8U-M32-ef200-s200 (query)                       1_661.41       126.35     1_787.77       0.6675          1.3471            1.1613        58.36
HNSW-SQ8U-M32-ef200 (self)                             1_661.41       671.55     2_332.96       0.6670          1.3540            1.1616        58.36
HNSW-SQ8U-drop0 (query)                                1_492.53        68.12     1_560.65       0.6201          1.5063            1.2355        40.05
HNSW-SQ8U-drop0.001 (query)                            1_456.84        67.16     1_524.00       0.6652          1.3836            1.1627        40.05
HNSW-SQ8U-drop0.01 (query)                             1_469.96        66.18     1_536.13       0.6784          1.3534            1.1507        40.05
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
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        34.83       710.46       745.29       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         34.83     2_286.88     2_321.71       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                326.41       507.24       833.65       0.2581          1.1827            1.1592         1.26
Exhaustive-PQ-m16 (self)                                 326.41     1_661.06     1_987.48       0.2365          1.1998            1.1748         1.26
Exhaustive-PQ-m32 (query)                                373.81       890.69     1_264.51       0.2961          1.1446            1.1423         2.03
Exhaustive-PQ-m32 (self)                                 373.81     2_940.74     3_314.56       0.2627          1.1633            1.1601         2.03
Exhaustive-PQ-m64 (query)                                449.02     1_861.98     2_311.00       0.3611          1.1111            1.1080         3.55
Exhaustive-PQ-m64 (self)                                 449.02     6_253.13     6_702.15       0.3106          1.1303            1.1270         3.55
IVF-PQ-nl158-m16-np7 (query)                             509.41        59.33       568.74       0.3766          1.0939            1.0961         3.89
IVF-PQ-nl158-m16-np12 (query)                            509.41        71.66       581.07       0.3766          1.0939            1.0961         3.89
IVF-PQ-nl158-m16-np17 (query)                            509.41        83.68       593.08       0.3766          1.0939            1.0961         3.89
IVF-PQ-nl158-m16 (self)                                  509.41       238.44       747.85       0.3056          1.1267            1.1313         3.89
IVF-PQ-nl158-m32-np7 (query)                             550.42        88.53       638.96       0.4874          1.0591            1.0556         7.12
IVF-PQ-nl158-m32-np12 (query)                            550.42       107.34       657.76       0.4874          1.0591            1.0556         7.12
IVF-PQ-nl158-m32-np17 (query)                            550.42       124.94       675.37       0.4874          1.0591            1.0556         7.12
IVF-PQ-nl158-m32 (self)                                  550.42       382.59       933.01       0.4073          1.0805            1.0788         7.12
IVF-PQ-nl158-m64-np7 (query)                             656.27       130.68       786.95       0.6937          1.0202            1.0162        13.58
IVF-PQ-nl158-m64-np12 (query)                            656.27       170.34       826.61       0.6937          1.0202            1.0162        13.58
IVF-PQ-nl158-m64-np17 (query)                            656.27       211.73       868.00       0.6937          1.0202            1.0162        13.58
IVF-PQ-nl158-m64 (self)                                  656.27       652.19     1_308.46       0.6343          1.0278            1.0241        13.58
IVF-PQ-nl223-m16-np11 (query)                            460.76        58.73       519.50       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16-np14 (query)                            460.76        63.67       524.43       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16-np21 (query)                            460.76        78.74       539.51       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16 (self)                                  460.76       214.89       675.65       0.3120          1.1216            1.1261         4.97
IVF-PQ-nl223-m32-np11 (query)                            493.62        88.00       581.62       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32-np14 (query)                            493.62        98.41       592.03       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32-np21 (query)                            493.62       120.68       614.30       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32 (self)                                  493.62       363.84       857.46       0.4161          1.0769            1.0757         9.21
IVF-PQ-nl223-m64-np11 (query)                            621.78       165.91       787.70       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64-np14 (query)                            621.78       177.55       799.34       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64-np21 (query)                            621.78       227.35       849.14       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64 (self)                                  621.78       715.59     1_337.37       0.6428          1.0259            1.0230        17.71
IVF-PQ-nl316-m16-np15 (query)                            514.82        63.79       578.61       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16-np17 (query)                            514.82        66.56       581.38       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16-np25 (query)                            514.82        82.52       597.33       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16 (self)                                  514.82       228.46       743.27       0.3174          1.1174            1.1224         6.51
IVF-PQ-nl316-m32-np15 (query)                            535.83        94.29       630.13       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32-np17 (query)                            535.83        99.67       635.50       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32-np25 (query)                            535.83       126.42       662.25       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32 (self)                                  535.83       373.18       909.01       0.4252          1.0725            1.0727        12.21
IVF-PQ-nl316-m64-np15 (query)                            624.32       178.02       802.34       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64-np17 (query)                            624.32       186.05       810.37       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64-np25 (query)                            624.32       248.54       872.87       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64 (self)                                  624.32       778.87     1_403.19       0.6508          1.0241            1.0218        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.18     1_275.13     1_345.31       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         70.18     4_257.15     4_327.33       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                603.74       533.21     1_136.95       0.2443          1.1297            1.1195         1.76
Exhaustive-PQ-m16 (self)                                 603.74     1_702.66     2_306.41       0.2277          1.1396            1.1265         1.76
Exhaustive-PQ-m32 (query)                                650.84       911.19     1_562.03       0.2649          1.1130            1.1155         2.53
Exhaustive-PQ-m32 (self)                                 650.84     2_983.63     3_634.47       0.2433          1.1221            1.1232         2.53
Exhaustive-PQ-m64 (query)                                729.29     1_907.87     2_637.16       0.2958          1.0991            1.1029         4.05
Exhaustive-PQ-m64 (self)                                 729.29     6_305.94     7_035.23       0.2627          1.1103            1.1143         4.05
IVF-PQ-nl158-m16-np7 (query)                             920.52        79.92     1_000.45       0.3106          1.0852            1.0893         4.54
IVF-PQ-nl158-m16-np12 (query)                            920.52        88.22     1_008.75       0.3106          1.0852            1.0893         4.54
IVF-PQ-nl158-m16-np17 (query)                            920.52        99.86     1_020.38       0.3106          1.0852            1.0893         4.54
IVF-PQ-nl158-m16 (self)                                  920.52       243.18     1_163.71       0.2643          1.1069            1.1139         4.54
IVF-PQ-nl158-m32-np7 (query)                             959.85       100.66     1_060.51       0.3586          1.0691            1.0701         7.77
IVF-PQ-nl158-m32-np12 (query)                            959.85       119.68     1_079.53       0.3586          1.0691            1.0701         7.77
IVF-PQ-nl158-m32-np17 (query)                            959.85       144.94     1_104.80       0.3586          1.0691            1.0701         7.77
IVF-PQ-nl158-m32 (self)                                  959.85       394.20     1_354.05       0.2908          1.0912            1.0946         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_056.44       142.84     1_199.28       0.4663          1.0454            1.0409        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_056.44       181.13     1_237.57       0.4663          1.0454            1.0409        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_056.44       218.16     1_274.59       0.4663          1.0454            1.0409        14.24
IVF-PQ-nl158-m64 (self)                                1_056.44       644.62     1_701.06       0.3928          1.0582            1.0562        14.24
IVF-PQ-nl223-m16-np11 (query)                            817.71        86.44       904.15       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16-np14 (query)                            817.71        93.59       911.30       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16-np21 (query)                            817.71       112.07       929.78       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16 (self)                                  817.71       266.66     1_084.37       0.2682          1.1028            1.1098         5.68
IVF-PQ-nl223-m32-np11 (query)                            879.32       139.96     1_019.29       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32-np14 (query)                            879.32       124.88     1_004.20       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32-np21 (query)                            879.32       148.95     1_028.27       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32 (self)                                  879.32       419.31     1_298.63       0.2958          1.0879            1.0916         9.93
IVF-PQ-nl223-m64-np11 (query)                            942.96       168.35     1_111.32       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64-np14 (query)                            942.96       187.82     1_130.78       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64-np21 (query)                            942.96       242.67     1_185.63       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64 (self)                                  942.96       707.43     1_650.39       0.4000          1.0559            1.0544        18.43
IVF-PQ-nl316-m16-np15 (query)                            862.96        92.31       955.27       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16-np17 (query)                            862.96        96.35       959.31       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16-np25 (query)                            862.96       108.00       970.96       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16 (self)                                  862.96       272.77     1_135.73       0.2716          1.0994            1.1064         7.32
IVF-PQ-nl316-m32-np15 (query)                            901.89       127.52     1_029.42       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32-np17 (query)                            901.89       129.66     1_031.55       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32-np25 (query)                            901.89       159.16     1_061.05       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32 (self)                                  901.89       435.54     1_337.43       0.3010          1.0845            1.0888        13.02
IVF-PQ-nl316-m64-np15 (query)                          1_016.49       190.38     1_206.88       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64-np17 (query)                          1_016.49       202.94     1_219.43       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64-np25 (query)                          1_016.49       260.37     1_276.86       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64 (self)                                1_016.49       777.21     1_793.70       0.4089          1.0523            1.0526        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       102.27     1_844.43     1_946.70       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        102.27     6_185.98     6_288.25       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                908.65       552.65     1_461.29       0.2345          1.1095            1.1000         2.26
Exhaustive-PQ-m16 (self)                                 908.65     1_758.01     2_666.66       0.2206          1.1180            1.1048         2.26
Exhaustive-PQ-m32 (query)                                962.10       938.82     1_900.92       0.2567          1.0943            1.0974         3.03
Exhaustive-PQ-m32 (self)                                 962.10     3_042.54     4_004.64       0.2391          1.1012            1.1021         3.03
Exhaustive-PQ-m64 (query)                              1_042.51     1_936.71     2_979.22       0.2775          1.0855            1.0910         4.55
Exhaustive-PQ-m64 (self)                               1_042.51     6_357.39     7_399.91       0.2515          1.0934            1.0980         4.55
Exhaustive-PQ-m128 (query)                             1_210.88     3_670.08     4_880.96       0.3162          1.0712            1.0752         7.61
Exhaustive-PQ-m128 (self)                              1_210.88    12_100.08    13_310.96       0.2755          1.0817            1.0859         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_389.93        89.62     1_479.55       0.2891          1.0761            1.0819         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_389.93       105.48     1_495.40       0.2891          1.0761            1.0819         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_389.93       111.19     1_501.11       0.2891          1.0761            1.0819         5.20
IVF-PQ-nl158-m16 (self)                                1_389.93       263.51     1_653.44       0.2524          1.0921            1.0990         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_373.25       116.95     1_490.20       0.3189          1.0656            1.0692         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_373.25       130.02     1_503.26       0.3189          1.0656            1.0692         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_373.25       154.61     1_527.86       0.3189          1.0656            1.0692         8.43
IVF-PQ-nl158-m32 (self)                                1_373.25       401.90     1_775.15       0.2635          1.0846            1.0898         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_403.74       193.36     1_597.10       0.3786          1.0518            1.0497        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_403.74       193.58     1_597.32       0.3786          1.0518            1.0497        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_403.74       234.98     1_638.72       0.3786          1.0518            1.0497        14.89
IVF-PQ-nl158-m64 (self)                                1_403.74       655.54     2_059.28       0.3087          1.0667            1.0672        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_598.54       275.38     1_873.92       0.5374          1.0268            1.0226        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_598.54       348.89     1_947.43       0.5374          1.0268            1.0226        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_598.54       435.05     2_033.60       0.5374          1.0268            1.0226        27.82
IVF-PQ-nl158-m128 (self)                               1_598.54     1_344.64     2_943.18       0.4648          1.0341            1.0317        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_172.91       103.61     1_276.51       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_172.91       102.98     1_275.89       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_172.91       118.45     1_291.36       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16 (self)                                1_172.91       292.94     1_465.85       0.2560          1.0886            1.0956         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_401.16       124.43     1_525.59       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_401.16       138.31     1_539.47       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_401.16       166.16     1_567.31       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32 (self)                                1_401.16       461.00     1_862.16       0.2676          1.0816            1.0868        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_447.57       185.63     1_633.20       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_447.57       211.95     1_659.52       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_447.57       262.49     1_710.06       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64 (self)                                1_447.57       724.34     2_171.91       0.3162          1.0635            1.0652        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_515.14       321.14     1_836.27       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_515.14       374.46     1_889.60       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_515.14       490.47     2_005.61       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128 (self)                               1_515.14     1_501.59     3_016.73       0.4736          1.0318            1.0306        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_340.11       107.22     1_447.33       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_340.11       108.91     1_449.03       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_340.11       120.73     1_460.85       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16 (self)                                1_340.11       297.34     1_637.45       0.2586          1.0861            1.0927         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_257.30       136.15     1_393.45       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_257.30       143.41     1_400.71       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_257.30       171.80     1_429.10       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32 (self)                                1_257.30       455.20     1_712.50       0.2711          1.0790            1.0845        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_410.86       205.22     1_616.08       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_410.86       215.80     1_626.65       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_410.86       276.90     1_687.75       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64 (self)                                1_410.86       805.12     2_215.97       0.3237          1.0605            1.0632        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_935.00       379.91     2_314.91       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_935.00       407.10     2_342.10       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_935.00       560.95     2_495.95       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128 (self)                               1_935.00     1_755.09     3_690.09       0.4840          1.0301            1.0294        48.03
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Lowrank data

Data where the structure resides on a lower-dimensional manifold.

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        35.23       738.50       773.74       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         35.23     2_394.79     2_430.02       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                335.33       517.25       852.57       0.2932          1.2577            1.2510         1.26
Exhaustive-PQ-m16 (self)                                 335.33     1_700.37     2_035.70       0.2301          1.3863            1.3798         1.26
Exhaustive-PQ-m32 (query)                                385.39       904.68     1_290.07       0.4008          1.1658            1.1600         2.03
Exhaustive-PQ-m32 (self)                                 385.39     2_988.63     3_374.01       0.3180          1.2686            1.2616         2.03
Exhaustive-PQ-m64 (query)                                468.74     1_912.99     2_381.73       0.5384          1.0881            1.0842         3.55
Exhaustive-PQ-m64 (self)                                 468.74     6_327.32     6_796.06       0.4587          1.1480            1.1426         3.55
IVF-PQ-nl158-m16-np7 (query)                             513.62        61.70       575.31       0.5357          1.0880            1.0854         3.89
IVF-PQ-nl158-m16-np12 (query)                            513.62        75.64       589.26       0.5357          1.0880            1.0854         3.89
IVF-PQ-nl158-m16-np17 (query)                            513.62        98.89       612.51       0.5357          1.0880            1.0854         3.89
IVF-PQ-nl158-m16 (self)                                  513.62       264.85       778.46       0.4271          1.1656            1.1619         3.89
IVF-PQ-nl158-m32-np7 (query)                             553.53        81.90       635.42       0.6749          1.0396            1.0375         7.12
IVF-PQ-nl158-m32-np12 (query)                            553.53       106.41       659.93       0.6749          1.0396            1.0375         7.12
IVF-PQ-nl158-m32-np17 (query)                            553.53       139.34       692.87       0.6749          1.0396            1.0375         7.12
IVF-PQ-nl158-m32 (self)                                  553.53       395.49       949.02       0.6045          1.0697            1.0649         7.12
IVF-PQ-nl158-m64-np7 (query)                             655.09       125.93       781.02       0.8335          1.0094            1.0082        13.58
IVF-PQ-nl158-m64-np12 (query)                            655.09       169.10       824.19       0.8335          1.0094            1.0082        13.58
IVF-PQ-nl158-m64-np17 (query)                            655.09       229.72       884.81       0.8335          1.0094            1.0082        13.58
IVF-PQ-nl158-m64 (self)                                  655.09       699.97     1_355.06       0.7984          1.0163            1.0142        13.58
IVF-PQ-nl223-m16-np11 (query)                            502.64        56.48       559.12       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16-np14 (query)                            502.64        64.03       566.68       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16-np21 (query)                            502.64        87.48       590.12       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16 (self)                                  502.64       226.74       729.38       0.4228          1.1688            1.1643         4.97
IVF-PQ-nl223-m32-np11 (query)                            622.26        92.03       714.29       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32-np14 (query)                            622.26        92.30       714.56       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32-np21 (query)                            622.26       147.28       769.54       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32 (self)                                  622.26       375.04       997.30       0.6025          1.0704            1.0658         9.21
IVF-PQ-nl223-m64-np11 (query)                            626.11       148.75       774.86       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64-np14 (query)                            626.11       167.12       793.23       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64-np21 (query)                            626.11       242.12       868.23       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64 (self)                                  626.11       759.12     1_385.22       0.8009          1.0158            1.0139        17.71
IVF-PQ-nl316-m16-np15 (query)                            523.17        66.30       589.47       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16-np17 (query)                            523.17        65.60       588.77       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16-np25 (query)                            523.17        86.90       610.07       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16 (self)                                  523.17       233.46       756.63       0.4167          1.1731            1.1687         6.51
IVF-PQ-nl316-m32-np15 (query)                            543.87        90.27       634.14       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32-np17 (query)                            543.87       101.79       645.66       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32-np25 (query)                            543.87       128.84       672.71       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32 (self)                                  543.87       377.96       921.83       0.6014          1.0706            1.0662        12.21
IVF-PQ-nl316-m64-np15 (query)                            628.94       166.66       795.60       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64-np17 (query)                            628.94       180.42       809.36       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64-np25 (query)                            628.94       254.38       883.33       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64 (self)                                  628.94       786.91     1_415.85       0.8029          1.0154            1.0136        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        73.60     1_311.98     1_385.58       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         73.60     4_266.71     4_340.31       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                610.81       530.27     1_141.07       0.2128          1.2291            1.2259         1.76
Exhaustive-PQ-m16 (self)                                 610.81     1_712.04     2_322.84       0.1772          1.3099            1.3107         1.76
Exhaustive-PQ-m32 (query)                                640.68       914.35     1_555.03       0.2801          1.1736            1.1700         2.53
Exhaustive-PQ-m32 (self)                                 640.68     2_978.74     3_619.42       0.2228          1.2514            1.2496         2.53
Exhaustive-PQ-m64 (query)                                740.98     1_915.98     2_656.95       0.3752          1.1186            1.1154         4.05
Exhaustive-PQ-m64 (self)                                 740.98     6_460.16     7_201.14       0.2986          1.1838            1.1817         4.05
IVF-PQ-nl158-m16-np7 (query)                             927.34        76.16     1_003.50       0.3823          1.1170            1.1170         4.54
IVF-PQ-nl158-m16-np12 (query)                            927.34        87.19     1_014.53       0.3823          1.1170            1.1170         4.54
IVF-PQ-nl158-m16-np17 (query)                            927.34       100.50     1_027.84       0.3823          1.1170            1.1170         4.54
IVF-PQ-nl158-m16 (self)                                  927.34       256.94     1_184.27       0.2728          1.2080            1.2113         4.54
IVF-PQ-nl158-m32-np7 (query)                             974.44        93.20     1_067.65       0.4902          1.0727            1.0708         7.77
IVF-PQ-nl158-m32-np12 (query)                            974.44       109.19     1_083.64       0.4902          1.0727            1.0708         7.77
IVF-PQ-nl158-m32-np17 (query)                            974.44       134.43     1_108.87       0.4902          1.0727            1.0708         7.77
IVF-PQ-nl158-m32 (self)                                  974.44       357.35     1_331.79       0.3902          1.1266            1.1249         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_060.66       153.79     1_214.45       0.6310          1.0349            1.0334        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_060.66       180.21     1_240.87       0.6310          1.0349            1.0334        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_060.66       221.83     1_282.48       0.6310          1.0349            1.0334        14.24
IVF-PQ-nl158-m64 (self)                                1_060.66       661.27     1_721.92       0.5735          1.0546            1.0504        14.24
IVF-PQ-nl223-m16-np11 (query)                            822.74        75.54       898.28       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16-np14 (query)                            822.74        79.95       902.69       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16-np21 (query)                            822.74        95.74       918.48       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16 (self)                                  822.74       228.43     1_051.17       0.2700          1.2105            1.2146         5.68
IVF-PQ-nl223-m32-np11 (query)                            863.35       101.85       965.20       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32-np14 (query)                            863.35       109.94       973.29       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32-np21 (query)                            863.35       133.50       996.85       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32 (self)                                  863.35       371.28     1_234.63       0.3857          1.1288            1.1269         9.93
IVF-PQ-nl223-m64-np11 (query)                            968.28       161.87     1_130.16       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64-np14 (query)                            968.28       187.08     1_155.36       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64-np21 (query)                            968.28       237.39     1_205.67       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64 (self)                                  968.28       712.73     1_681.01       0.5729          1.0547            1.0507        18.43
IVF-PQ-nl316-m16-np15 (query)                            902.19        80.50       982.69       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16-np17 (query)                            902.19        87.32       989.51       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16-np25 (query)                            902.19       103.10     1_005.29       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16 (self)                                  902.19       240.06     1_142.25       0.2616          1.2171            1.2216         7.32
IVF-PQ-nl316-m32-np15 (query)                            926.21       114.10     1_040.30       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32-np17 (query)                            926.21       117.46     1_043.66       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32-np25 (query)                            926.21       147.22     1_073.43       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32 (self)                                  926.21       404.54     1_330.74       0.3754          1.1341            1.1326        13.02
IVF-PQ-nl316-m64-np15 (query)                          1_120.74       239.24     1_359.98       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64-np17 (query)                          1_120.74       208.57     1_329.30       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64-np25 (query)                          1_120.74       263.82     1_384.56       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64 (self)                                1_120.74       794.78     1_915.52       0.5696          1.0555            1.0517        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       111.21     1_874.85     1_986.07       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        111.21     6_182.41     6_293.62       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                912.14       559.72     1_471.87       0.2070          1.2190            1.2147         2.26
Exhaustive-PQ-m16 (self)                                 912.14     1_775.43     2_687.58       0.1758          1.3086            1.3089         2.26
Exhaustive-PQ-m32 (query)                                919.19       937.30     1_856.49       0.2712          1.1686            1.1636         3.03
Exhaustive-PQ-m32 (self)                                 919.19     3_037.08     3_956.26       0.2191          1.2527            1.2506         3.03
Exhaustive-PQ-m64 (query)                              1_026.52     1_953.32     2_979.83       0.3546          1.1211            1.1168         4.55
Exhaustive-PQ-m64 (self)                               1_026.52     6_433.96     7_460.48       0.2870          1.1905            1.1878         4.55
Exhaustive-PQ-m128 (query)                             1_216.72     3_674.88     4_891.61       0.4597          1.0781            1.0752         7.61
Exhaustive-PQ-m128 (self)                              1_216.72    12_224.08    13_440.80       0.3908          1.1257            1.1234         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_377.78        88.42     1_466.19       0.3621          1.1174            1.1171         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_377.78       100.22     1_478.00       0.3621          1.1174            1.1171         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_377.78       111.10     1_488.88       0.3621          1.1174            1.1171         5.20
IVF-PQ-nl158-m16 (self)                                1_377.78       268.03     1_645.81       0.2567          1.2219            1.2266         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_359.60       107.65     1_467.24       0.4637          1.0762            1.0749         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_359.60       132.53     1_492.13       0.4637          1.0762            1.0749         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_359.60       151.70     1_511.30       0.4637          1.0762            1.0749         8.43
IVF-PQ-nl158-m32 (self)                                1_359.60       414.60     1_774.20       0.3618          1.1419            1.1414         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_430.04       151.86     1_581.90       0.5770          1.0439            1.0425        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_430.04       192.44     1_622.49       0.5770          1.0439            1.0425        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_430.04       234.28     1_664.32       0.5770          1.0439            1.0425        14.89
IVF-PQ-nl158-m64 (self)                                1_430.04       665.19     2_095.24       0.5142          1.0726            1.0686        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_603.29       259.51     1_862.80       0.7397          1.0157            1.0140        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_603.29       345.31     1_948.60       0.7397          1.0157            1.0140        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_603.29       439.86     2_043.15       0.7397          1.0157            1.0140        27.82
IVF-PQ-nl158-m128 (self)                               1_603.29     1_360.36     2_963.66       0.7142          1.0238            1.0195        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_141.81        95.20     1_237.01       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_141.81       100.13     1_241.94       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_141.81       118.02     1_259.83       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16 (self)                                1_141.81       283.51     1_425.32       0.2535          1.2252            1.2304         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_192.95       120.53     1_313.48       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_192.95       133.72     1_326.66       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_192.95       163.18     1_356.13       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32 (self)                                1_192.95       444.01     1_636.96       0.3520          1.1464            1.1458        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_272.95       182.01     1_454.95       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_272.95       199.66     1_472.61       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_272.95       248.69     1_521.64       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64 (self)                                1_272.95       722.05     1_994.99       0.5029          1.0763            1.0720        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_440.68       310.32     1_751.00       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_440.68       371.92     1_812.60       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_440.68       501.50     1_942.18       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128 (self)                               1_440.68     1_521.45     2_962.12       0.7120          1.0240            1.0200        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_251.64       101.51     1_353.16       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_251.64       106.14     1_357.78       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_251.64       122.24     1_373.88       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16 (self)                                1_251.64       302.38     1_554.03       0.2455          1.2315            1.2371         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_252.94       134.79     1_387.73       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_252.94       140.46     1_393.39       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_252.94       171.68     1_424.61       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32 (self)                                1_252.94       452.79     1_705.73       0.3334          1.1569            1.1576        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_384.99       199.70     1_584.69       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_384.99       217.29     1_602.28       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_384.99       273.88     1_658.87       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64 (self)                                1_384.99       813.68     2_198.67       0.4877          1.0813            1.0776        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_539.86       370.35     1_910.21       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_539.86       408.49     1_948.34       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_539.86       566.72     2_106.58       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128 (self)                               1_539.86     1_764.65     3_304.51       0.7100          1.0240            1.0206        48.03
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
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.79       739.46       773.25       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.79     2_398.82     2_432.61       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                324.32       512.77       837.09       0.7118          1.1576            1.1395         1.26
Exhaustive-PQ-m16 (self)                                 324.32     1_680.71     2_005.03       0.6210          1.2885            1.2506         1.26
Exhaustive-PQ-m32 (query)                                374.78       891.34     1_266.12       0.7717          1.0965            1.0836         2.03
Exhaustive-PQ-m32 (self)                                 374.78     2_954.28     3_329.06       0.6993          1.1778            1.1516         2.03
Exhaustive-PQ-m64 (query)                                463.62     1_888.62     2_352.24       0.8251          1.0574            1.0468         3.55
Exhaustive-PQ-m64 (self)                                 463.62     6_483.86     6_947.48       0.7675          1.1055            1.0855         3.55
IVF-PQ-nl158-m16-np7 (query)                             498.93        70.72       569.65       0.8305          1.0508            1.0429         3.89
IVF-PQ-nl158-m16-np12 (query)                            498.93        99.34       598.28       0.8312          1.0503            1.0425         3.89
IVF-PQ-nl158-m16-np17 (query)                            498.93       139.71       638.64       0.8312          1.0503            1.0425         3.89
IVF-PQ-nl158-m16 (self)                                  498.93       415.05       913.98       0.7709          1.0956            1.0803         3.89
IVF-PQ-nl158-m32-np7 (query)                             544.33       101.77       646.11       0.8763          1.0258            1.0214         7.12
IVF-PQ-nl158-m32-np12 (query)                            544.33       156.73       701.06       0.8772          1.0252            1.0211         7.12
IVF-PQ-nl158-m32-np17 (query)                            544.33       209.77       754.10       0.8773          1.0252            1.0211         7.12
IVF-PQ-nl158-m32 (self)                                  544.33       645.73     1_190.06       0.8315          1.0494            1.0404         7.12
IVF-PQ-nl158-m64-np7 (query)                             635.93       159.91       795.84       0.9051          1.0152            1.0115        13.58
IVF-PQ-nl158-m64-np12 (query)                            635.93       245.57       881.50       0.9061          1.0146            1.0113        13.58
IVF-PQ-nl158-m64-np17 (query)                            635.93       336.23       972.16       0.9062          1.0146            1.0113        13.58
IVF-PQ-nl158-m64 (self)                                  635.93     1_050.85     1_686.79       0.8723          1.0278            1.0215        13.58
IVF-PQ-nl223-m16-np11 (query)                            450.74        78.13       528.87       0.8437          1.0424            1.0363         4.97
IVF-PQ-nl223-m16-np14 (query)                            450.74        94.97       545.71       0.8438          1.0424            1.0363         4.97
IVF-PQ-nl223-m16-np21 (query)                            450.74       123.54       574.28       0.8438          1.0424            1.0363         4.97
IVF-PQ-nl223-m16 (self)                                  450.74       366.59       817.33       0.7859          1.0824            1.0687         4.97
IVF-PQ-nl223-m32-np11 (query)                            505.26       115.48       620.74       0.8841          1.0224            1.0184         9.21
IVF-PQ-nl223-m32-np14 (query)                            505.26       137.36       642.62       0.8842          1.0224            1.0183         9.21
IVF-PQ-nl223-m32-np21 (query)                            505.26       196.49       701.75       0.8842          1.0224            1.0183         9.21
IVF-PQ-nl223-m32 (self)                                  505.26       596.80     1_102.06       0.8399          1.0442            1.0358         9.21
IVF-PQ-nl223-m64-np11 (query)                            602.33       178.40       780.73       0.9100          1.0133            1.0101        17.71
IVF-PQ-nl223-m64-np14 (query)                            602.33       217.92       820.25       0.9102          1.0132            1.0101        17.71
IVF-PQ-nl223-m64-np21 (query)                            602.33       322.02       924.35       0.9102          1.0132            1.0101        17.71
IVF-PQ-nl223-m64 (self)                                  602.33       994.52     1_596.85       0.8764          1.0258            1.0201        17.71
IVF-PQ-nl316-m16-np15 (query)                            459.32        82.27       541.58       0.8515          1.0384            1.0325         6.51
IVF-PQ-nl316-m16-np17 (query)                            459.32        88.52       547.84       0.8516          1.0384            1.0325         6.51
IVF-PQ-nl316-m16-np25 (query)                            459.32       114.13       573.45       0.8516          1.0384            1.0324         6.51
IVF-PQ-nl316-m16 (self)                                  459.32       351.96       811.27       0.7932          1.0774            1.0628         6.51
IVF-PQ-nl316-m32-np15 (query)                            567.56       118.81       686.37       0.8886          1.0207            1.0168        12.21
IVF-PQ-nl316-m32-np17 (query)                            567.56       134.29       701.85       0.8886          1.0207            1.0168        12.21
IVF-PQ-nl316-m32-np25 (query)                            567.56       180.72       748.28       0.8887          1.0207            1.0168        12.21
IVF-PQ-nl316-m32 (self)                                  567.56       560.52     1_128.08       0.8445          1.0420            1.0330        12.21
IVF-PQ-nl316-m64-np15 (query)                            627.09       196.80       823.89       0.9133          1.0124            1.0096        23.61
IVF-PQ-nl316-m64-np17 (query)                            627.09       220.92       848.02       0.9133          1.0124            1.0096        23.61
IVF-PQ-nl316-m64-np25 (query)                            627.09       308.34       935.44       0.9134          1.0124            1.0096        23.61
IVF-PQ-nl316-m64 (self)                                  627.09       963.84     1_590.93       0.8800          1.0242            1.0186        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.07     1_336.98     1_407.05       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         70.07     4_370.79     4_440.86       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                649.37       539.70     1_189.06       0.6791          1.1977            1.1746         1.76
Exhaustive-PQ-m16 (self)                                 649.37     1_743.41     2_392.78       0.5853          1.3494            1.3061         1.76
Exhaustive-PQ-m32 (query)                                686.38       920.15     1_606.53       0.7374          1.1283            1.1129         2.53
Exhaustive-PQ-m32 (self)                                 686.38     3_055.57     3_741.95       0.6552          1.2348            1.2026         2.53
Exhaustive-PQ-m64 (query)                                755.71     1_938.02     2_693.74       0.7805          1.0879            1.0755         4.05
Exhaustive-PQ-m64 (self)                                 755.71     6_426.19     7_181.91       0.7136          1.1583            1.1336         4.05
IVF-PQ-nl158-m16-np7 (query)                             993.33        88.04     1_081.37       0.8415          1.0469            1.0377         4.54
IVF-PQ-nl158-m16-np12 (query)                            993.33       128.77     1_122.09       0.8418          1.0467            1.0375         4.54
IVF-PQ-nl158-m16-np17 (query)                            993.33       161.18     1_154.51       0.8418          1.0467            1.0375         4.54
IVF-PQ-nl158-m16 (self)                                  993.33       414.20     1_407.53       0.7803          1.0947            1.0676         4.54
IVF-PQ-nl158-m32-np7 (query)                             969.95       114.60     1_084.54       0.8688          1.0313            1.0244         7.77
IVF-PQ-nl158-m32-np12 (query)                            969.95       166.21     1_136.16       0.8692          1.0311            1.0243         7.77
IVF-PQ-nl158-m32-np17 (query)                            969.95       217.95     1_187.90       0.8692          1.0311            1.0243         7.77
IVF-PQ-nl158-m32 (self)                                  969.95       630.23     1_600.17       0.8174          1.0636            1.0455         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_056.67       170.50     1_227.17       0.8922          1.0204            1.0155        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_056.67       255.92     1_312.58       0.8927          1.0202            1.0154        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_056.67       345.76     1_402.43       0.8927          1.0202            1.0154        14.24
IVF-PQ-nl158-m64 (self)                                1_056.67     1_065.30     2_121.97       0.8484          1.0422            1.0299        14.24
IVF-PQ-nl223-m16-np11 (query)                            802.69        95.56       898.25       0.8603          1.0367            1.0290         5.68
IVF-PQ-nl223-m16-np14 (query)                            802.69       112.71       915.40       0.8603          1.0367            1.0289         5.68
IVF-PQ-nl223-m16-np21 (query)                            802.69       142.11       944.80       0.8603          1.0367            1.0289         5.68
IVF-PQ-nl223-m16 (self)                                  802.69       393.08     1_195.77       0.8010          1.0770            1.0539         5.68
IVF-PQ-nl223-m32-np11 (query)                            849.51       129.65       979.16       0.8835          1.0251            1.0189         9.93
IVF-PQ-nl223-m32-np14 (query)                            849.51       159.00     1_008.50       0.8836          1.0251            1.0188         9.93
IVF-PQ-nl223-m32-np21 (query)                            849.51       213.11     1_062.62       0.8836          1.0251            1.0188         9.93
IVF-PQ-nl223-m32 (self)                                  849.51       614.98     1_464.49       0.8325          1.0539            1.0361         9.93
IVF-PQ-nl223-m64-np11 (query)                            948.00       196.33     1_144.33       0.9025          1.0170            1.0127        18.43
IVF-PQ-nl223-m64-np14 (query)                            948.00       237.41     1_185.41       0.9026          1.0170            1.0126        18.43
IVF-PQ-nl223-m64-np21 (query)                            948.00       339.13     1_287.12       0.9026          1.0170            1.0126        18.43
IVF-PQ-nl223-m64 (self)                                  948.00     1_014.09     1_962.09       0.8592          1.0367            1.0244        18.43
IVF-PQ-nl316-m16-np15 (query)                            850.70        96.69       947.39       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16-np17 (query)                            850.70       118.18       968.88       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16-np25 (query)                            850.70       136.22       986.92       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16 (self)                                  850.70       369.65     1_220.35       0.8168          1.0640            1.0447         7.32
IVF-PQ-nl316-m32-np15 (query)                            922.26       142.71     1_064.97       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32-np17 (query)                            922.26       150.27     1_072.53       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32-np25 (query)                            922.26       203.41     1_125.67       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32 (self)                                  922.26       599.53     1_521.80       0.8456          1.0448            1.0302        13.02
IVF-PQ-nl316-m64-np15 (query)                          1_003.74       223.64     1_227.38       0.9077          1.0150            1.0109        24.42
IVF-PQ-nl316-m64-np17 (query)                          1_003.74       235.09     1_238.82       0.9077          1.0150            1.0109        24.42
IVF-PQ-nl316-m64-np25 (query)                          1_003.74       331.16     1_334.90       0.9077          1.0150            1.0108        24.42
IVF-PQ-nl316-m64 (self)                                1_003.74     1_001.17     2_004.90       0.8670          1.0322            1.0213        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       102.06     1_841.97     1_944.03       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        102.06     6_199.02     6_301.08       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                888.71       551.88     1_440.59       0.6502          1.2419            1.2113         2.26
Exhaustive-PQ-m16 (self)                                 888.71     1_765.27     2_653.98       0.5522          1.4109            1.3575         2.26
Exhaustive-PQ-m32 (query)                                919.67       935.18     1_854.85       0.7657          1.0989            1.0852         3.03
Exhaustive-PQ-m32 (self)                                 919.67     3_028.56     3_948.22       0.6925          1.1782            1.1510         3.03
Exhaustive-PQ-m64 (query)                              1_014.46     1_936.57     2_951.03       0.8202          1.0558            1.0466         4.55
Exhaustive-PQ-m64 (self)                               1_014.46     6_359.26     7_373.72       0.7633          1.1010            1.0854         4.55
Exhaustive-PQ-m128 (query)                             1_177.34     3_651.21     4_828.55       0.8668          1.0289            1.0236         7.61
Exhaustive-PQ-m128 (self)                              1_177.34    11_985.55    13_162.88       0.8261          1.0515            1.0424         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_305.22       100.16     1_405.38       0.8560          1.0399            1.0308         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_305.22       128.63     1_433.85       0.8562          1.0399            1.0307         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_305.22       165.06     1_470.28       0.8561          1.0399            1.0307         5.20
IVF-PQ-nl158-m16 (self)                                1_305.22       421.57     1_726.79       0.7979          1.0768            1.0566         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_354.34       132.13     1_486.47       0.9037          1.0190            1.0117         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_354.34       180.95     1_535.29       0.9039          1.0190            1.0117         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_354.34       230.40     1_584.74       0.9039          1.0190            1.0117         8.43
IVF-PQ-nl158-m32 (self)                                1_354.34       663.78     2_018.12       0.8613          1.0392            1.0217         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_422.74       186.11     1_608.86       0.9233          1.0120            1.0064        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_422.74       267.32     1_690.06       0.9235          1.0119            1.0064        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_422.74       361.42     1_784.17       0.9235          1.0119            1.0064        14.89
IVF-PQ-nl158-m64 (self)                                1_422.74     1_059.13     2_481.87       0.8877          1.0258            1.0122        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_650.67       322.66     1_973.32       0.9405          1.0068            1.0029        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_650.67       495.55     2_146.22       0.9407          1.0067            1.0029        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_650.67       684.58     2_335.25       0.9407          1.0067            1.0029        27.82
IVF-PQ-nl158-m128 (self)                               1_650.67     2_089.03     3_739.70       0.9097          1.0162            1.0065        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_310.92       111.47     1_422.40       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_310.92       136.17     1_447.09       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_310.92       157.26     1_468.18       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16 (self)                                1_310.92       409.09     1_720.01       0.8071          1.0694            1.0515         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_485.26       142.73     1_627.99       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_485.26       174.51     1_659.77       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_485.26       232.95     1_718.21       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32 (self)                                1_485.26       625.80     2_111.06       0.8679          1.0350            1.0196        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_264.98       208.45     1_473.43       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_264.98       245.41     1_510.38       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_264.98       344.47     1_609.44       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64 (self)                                1_264.98     1_015.40     2_280.37       0.8928          1.0233            1.0110        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_445.36       374.61     1_819.97       0.9442          1.0059            1.0024        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_445.36       454.70     1_900.06       0.9443          1.0059            1.0024        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_445.36       687.16     2_132.51       0.9443          1.0059            1.0024        36.14
IVF-PQ-nl223-m128 (self)                               1_445.36     2_075.08     3_520.44       0.9138          1.0145            1.0057        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_224.07       115.52     1_339.59       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_224.07       128.10     1_352.18       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_224.07       152.36     1_376.43       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16 (self)                                1_224.07       399.54     1_623.61       0.8156          1.0629            1.0467         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_265.27       150.79     1_416.06       0.9116          1.0160            1.0097        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_265.27       165.30     1_430.58       0.9116          1.0160            1.0096        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_265.27       214.46     1_479.73       0.9116          1.0160            1.0096        13.83
IVF-PQ-nl316-m32 (self)                                1_265.27       615.93     1_881.21       0.8732          1.0323            1.0180        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_349.64       223.61     1_573.25       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_349.64       247.72     1_597.36       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_349.64       354.02     1_703.66       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64 (self)                                1_349.64     1_012.74     2_362.38       0.8978          1.0211            1.0099        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_525.50       421.04     1_946.54       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_525.50       473.31     1_998.81       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_525.50       683.23     2_208.73       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128 (self)                               1_525.50     2_151.51     3_677.01       0.9179          1.0132            1.0050        48.03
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
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.64       714.53       748.17       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.64     2_209.15     2_242.79       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_405.12       517.72     1_922.83       0.2858          1.1535            1.1327         1.51
Exhaustive-OPQ-m16 (self)                              1_405.12     1_674.28     3_079.40       0.2593          1.1721            1.1492         1.51
Exhaustive-OPQ-m32 (query)                             1_610.58       890.17     2_500.75       0.3254          1.1214            1.1169         2.28
Exhaustive-OPQ-m32 (self)                              1_610.58     2_897.96     4_508.54       0.2827          1.1442            1.1387         2.28
Exhaustive-OPQ-m64 (query)                             1_964.51     1_872.35     3_836.86       0.3791          1.0985            1.0952         3.80
Exhaustive-OPQ-m64 (self)                              1_964.51     6_218.17     8_182.68       0.3227          1.1203            1.1168         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_550.35        65.03     1_615.38       0.3900          1.0871            1.0887         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_550.35        75.81     1_626.16       0.3900          1.0871            1.0887         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_550.35        88.45     1_638.80       0.3900          1.0871            1.0887         4.39
IVF-OPQ-nl158-m16 (self)                               1_550.35       237.79     1_788.14       0.3177          1.1185            1.1226         4.39
IVF-OPQ-nl158-m32-np7 (query)                          1_761.57        88.33     1_849.90       0.4949          1.0553            1.0538         7.62
IVF-OPQ-nl158-m32-np12 (query)                         1_761.57       109.64     1_871.21       0.4949          1.0553            1.0538         7.62
IVF-OPQ-nl158-m32-np17 (query)                         1_761.57       137.89     1_899.46       0.4949          1.0553            1.0538         7.62
IVF-OPQ-nl158-m32 (self)                               1_761.57       382.05     2_143.61       0.4166          1.0763            1.0763         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_128.07       133.21     2_261.28       0.6959          1.0189            1.0159        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_128.07       171.29     2_299.35       0.6959          1.0189            1.0159        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_128.07       211.49     2_339.56       0.6959          1.0189            1.0159        14.08
IVF-OPQ-nl158-m64 (self)                               2_128.07       652.20     2_780.27       0.6384          1.0264            1.0236        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_567.26        71.33     1_638.59       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_567.26        79.75     1_647.00       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_567.26        91.35     1_658.61       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16 (self)                               1_567.26       254.88     1_822.14       0.3219          1.1154            1.1195         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_788.68       104.17     1_892.84       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_788.68       114.22     1_902.89       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_788.68       161.39     1_950.06       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32 (self)                               1_788.68       406.87     2_195.54       0.4258          1.0726            1.0728         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_119.87       154.49     2_274.36       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_119.87       179.39     2_299.25       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_119.87       231.78     2_351.65       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64 (self)                               2_119.87       709.34     2_829.21       0.6468          1.0247            1.0224        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_596.80        75.49     1_672.28       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_596.80        81.15     1_677.94       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_596.80       104.25     1_701.04       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16 (self)                               1_596.80       259.91     1_856.71       0.3273          1.1114            1.1168         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_809.89       112.31     1_922.20       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_809.89       122.12     1_932.01       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_809.89       148.88     1_958.77       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32 (self)                               1_809.89       434.48     2_244.37       0.4330          1.0696            1.0707        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_147.38       174.97     2_322.36       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_147.38       188.47     2_335.86       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_147.38       248.57     2_395.95       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64 (self)                               2_147.38       773.01     2_920.39       0.6548          1.0232            1.0214        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.81     1_252.55     1_323.36       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         70.81     4_154.76     4_225.57       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             2_867.01       570.37     3_437.38       0.2661          1.1132            1.1009         2.76
Exhaustive-OPQ-m16 (self)                              2_867.01     1_708.37     4_575.37       0.2457          1.1248            1.1094         2.76
Exhaustive-OPQ-m32 (query)                             3_051.54       996.61     4_048.15       0.2884          1.0947            1.0956         3.53
Exhaustive-OPQ-m32 (self)                              3_051.54     2_964.02     6_015.57       0.2623          1.1062            1.1056         3.53
Exhaustive-OPQ-m64 (query)                             3_425.46     1_931.91     5_357.36       0.3208          1.0819            1.0844         5.05
Exhaustive-OPQ-m64 (self)                              3_425.46     6_611.03    10_036.49       0.2785          1.0968            1.0989         5.05
Exhaustive-OPQ-m128 (query)                            4_211.34     3_575.99     7_787.33       0.3695          1.0682            1.0688         8.11
Exhaustive-OPQ-m128 (self)                             4_211.34    11_709.29    15_920.63       0.3153          1.0826            1.0834         8.11
IVF-OPQ-nl158-m16-np7 (query)                          2_989.86        88.16     3_078.02       0.3263          1.0775            1.0815         6.04
IVF-OPQ-nl158-m16-np12 (query)                         2_989.86        96.46     3_086.32       0.3263          1.0775            1.0815         6.04
IVF-OPQ-nl158-m16-np17 (query)                         2_989.86       110.68     3_100.54       0.3263          1.0775            1.0815         6.04
IVF-OPQ-nl158-m16 (self)                               2_989.86       244.08     3_233.94       0.2765          1.0975            1.1034         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_142.64       110.45     3_253.09       0.3695          1.0643            1.0658         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_142.64       134.45     3_277.09       0.3695          1.0643            1.0658         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_142.64       155.29     3_297.93       0.3695          1.0643            1.0658         9.27
IVF-OPQ-nl158-m32 (self)                               3_142.64       386.84     3_529.48       0.3017          1.0856            1.0895         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_455.33       157.77     3_613.10       0.4768          1.0414            1.0396        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_455.33       192.47     3_647.80       0.4768          1.0414            1.0396        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_455.33       234.87     3_690.20       0.4768          1.0414            1.0396        15.74
IVF-OPQ-nl158-m64 (self)                               3_455.33       641.61     4_096.94       0.4016          1.0548            1.0547        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_232.01       276.69     4_508.70       0.6830          1.0143            1.0118        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_232.01       360.68     4_592.69       0.6830          1.0143            1.0118        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_232.01       442.98     4_674.99       0.6830          1.0143            1.0118        28.67
IVF-OPQ-nl158-m128 (self)                              4_232.01     1_306.76     5_538.77       0.6263          1.0191            1.0170        28.67
IVF-OPQ-nl223-m16-np11 (query)                         3_056.65        97.65     3_154.29       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16-np14 (query)                         3_056.65       106.31     3_162.96       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16-np21 (query)                         3_056.65       126.21     3_182.86       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16 (self)                               3_056.65       268.59     3_325.24       0.2771          1.0966            1.1032         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_644.30       126.65     3_770.95       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_644.30       143.75     3_788.04       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_644.30       161.64     3_805.94       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32 (self)                               3_644.30       421.22     4_065.51       0.3046          1.0836            1.0876        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_961.06       180.11     4_141.17       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_961.06       225.62     4_186.68       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_961.06       255.67     4_216.73       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64 (self)                               3_961.06       721.23     4_682.29       0.4096          1.0526            1.0530        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_458.47       328.41     4_786.87       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_458.47       379.31     4_837.77       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_458.47       500.67     4_959.14       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128 (self)                              4_458.47     1_512.51     5_970.97       0.6353          1.0180            1.0161        36.92
IVF-OPQ-nl316-m16-np15 (query)                         3_213.01       104.81     3_317.82       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16-np17 (query)                         3_213.01       109.56     3_322.58       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16-np25 (query)                         3_213.01       127.79     3_340.80       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16 (self)                               3_213.01       283.69     3_496.70       0.2802          1.0943            1.1011         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_289.27       137.92     3_427.19       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_289.27       141.49     3_430.76       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_289.27       177.93     3_467.21       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32 (self)                               3_289.27       439.50     3_728.77       0.3099          1.0809            1.0857        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_682.33       201.81     3_884.14       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_682.33       213.43     3_895.75       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_682.33       268.73     3_951.06       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64 (self)                               3_682.33       777.72     4_460.04       0.4170          1.0500            1.0512        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_456.37       376.91     4_833.28       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_456.37       413.09     4_869.46       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_456.37       570.07     5_026.44       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128 (self)                              4_456.37     1_723.17     6_179.53       0.6420          1.0168            1.0155        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       103.31     1_857.04     1_960.35       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        103.31     6_230.51     6_333.81       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             4_763.94       697.69     5_461.64       0.2572          1.0953            1.0838         4.51
Exhaustive-OPQ-m16 (self)                              4_763.94     1_760.21     6_524.15       0.2411          1.1050            1.0895         4.51
Exhaustive-OPQ-m32 (query)                             4_757.43     1_027.32     5_784.74       0.2801          1.0776            1.0800         5.28
Exhaustive-OPQ-m32 (self)                              4_757.43     3_006.55     7_763.98       0.2567          1.0868            1.0870         5.28
Exhaustive-OPQ-m64 (query)                             5_051.11     1_992.96     7_044.07       0.2974          1.0722            1.0753         6.80
Exhaustive-OPQ-m64 (self)                              5_051.11     6_261.96    11_313.08       0.2647          1.0826            1.0853         6.80
Exhaustive-OPQ-m128 (query)                            5_697.75     3_664.21     9_361.96       0.3296          1.0636            1.0665         9.86
Exhaustive-OPQ-m128 (self)                             5_697.75    11_714.66    17_412.41       0.2830          1.0757            1.0788         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_548.59       116.78     4_665.37       0.3045          1.0684            1.0736         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_548.59       126.37     4_674.95       0.3045          1.0684            1.0736         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_548.59       134.74     4_683.33       0.3045          1.0684            1.0736         8.20
IVF-OPQ-nl158-m16 (self)                               4_548.59       264.37     4_812.96       0.2654          1.0828            1.0887         8.20
IVF-OPQ-nl158-m32-np7 (query)                          4_656.43       139.35     4_795.78       0.3322          1.0600            1.0631        11.43
IVF-OPQ-nl158-m32-np12 (query)                         4_656.43       157.94     4_814.37       0.3322          1.0600            1.0631        11.43
IVF-OPQ-nl158-m32-np17 (query)                         4_656.43       181.98     4_838.41       0.3322          1.0600            1.0631        11.43
IVF-OPQ-nl158-m32 (self)                               4_656.43       397.94     5_054.37       0.2747          1.0782            1.0828        11.43
IVF-OPQ-nl158-m64-np7 (query)                          4_963.17       182.38     5_145.55       0.3914          1.0472            1.0472        17.89
IVF-OPQ-nl158-m64-np12 (query)                         4_963.17       219.11     5_182.28       0.3914          1.0472            1.0472        17.89
IVF-OPQ-nl158-m64-np17 (query)                         4_963.17       259.46     5_222.63       0.3914          1.0472            1.0472        17.89
IVF-OPQ-nl158-m64 (self)                               4_963.17       651.09     5_614.26       0.3189          1.0629            1.0647        17.89
IVF-OPQ-nl158-m128-np7 (query)                         5_664.59       298.77     5_963.35       0.5442          1.0238            1.0221        30.82
IVF-OPQ-nl158-m128-np12 (query)                        5_664.59       376.41     6_040.99       0.5442          1.0238            1.0221        30.82
IVF-OPQ-nl158-m128-np17 (query)                        5_664.59       459.98     6_124.57       0.5442          1.0238            1.0221        30.82
IVF-OPQ-nl158-m128 (self)                              5_664.59     1_316.74     6_981.33       0.4727          1.0316            1.0308        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_632.66       125.74     4_758.39       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_632.66       141.13     4_773.79       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_632.66       142.71     4_775.37       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16 (self)                               4_632.66       279.92     4_912.58       0.2676          1.0815            1.0878         9.40
IVF-OPQ-nl223-m32-np11 (query)                         4_860.88       161.53     5_022.41       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32-np14 (query)                         4_860.88       162.24     5_023.12       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32-np21 (query)                         4_860.88       190.12     5_050.99       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32 (self)                               4_860.88       429.59     5_290.47       0.2769          1.0770            1.0821        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_175.76       204.98     5_380.74       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_175.76       225.66     5_401.42       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_175.76       277.83     5_453.59       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64 (self)                               5_175.76       718.27     5_894.03       0.3253          1.0604            1.0630        22.15
IVF-OPQ-nl223-m128-np11 (query)                        6_226.88       344.79     6_571.67       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128-np14 (query)                        6_226.88       402.92     6_629.80       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128-np21 (query)                        6_226.88       528.56     6_755.44       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128 (self)                              6_226.88     1_506.78     7_733.66       0.4809          1.0301            1.0299        39.14
IVF-OPQ-nl316-m16-np15 (query)                         4_883.99       130.04     5_014.02       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16-np17 (query)                         4_883.99       134.08     5_018.06       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16-np25 (query)                         4_883.99       153.92     5_037.91       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16 (self)                               4_883.99       302.66     5_186.64       0.2683          1.0802            1.0863        11.88
IVF-OPQ-nl316-m32-np15 (query)                         5_126.83       164.51     5_291.34       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32-np17 (query)                         5_126.83       171.51     5_298.34       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32-np25 (query)                         5_126.83       197.00     5_323.83       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32 (self)                               5_126.83       459.81     5_586.64       0.2785          1.0757            1.0812        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_511.71       230.23     5_741.94       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_511.71       244.03     5_755.75       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_511.71       307.28     5_818.99       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64 (self)                               5_511.71       817.62     6_329.34       0.3306          1.0583            1.0617        28.98
IVF-OPQ-nl316-m128-np15 (query)                        6_732.59       419.09     7_151.69       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128-np17 (query)                        6_732.59       474.70     7_207.29       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128-np25 (query)                        6_732.59       624.31     7_356.90       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128 (self)                              6_732.59     1_808.61     8_541.20       0.4890          1.0288            1.0288        51.78
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Lowrank data

Let's test the manifold data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.56       695.76       729.32       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.56     2_322.37     2_355.92       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_488.99       522.41     2_011.40       0.3003          1.2501            1.2435         1.51
Exhaustive-OPQ-m16 (self)                              1_488.99     1_681.12     3_170.11       0.2369          1.3780            1.3719         1.51
Exhaustive-OPQ-m32 (query)                             1_659.22       915.95     2_575.18       0.4212          1.1523            1.1471         2.28
Exhaustive-OPQ-m32 (self)                              1_659.22     2_939.04     4_598.26       0.3382          1.2478            1.2414         2.28
Exhaustive-OPQ-m64 (query)                             1_963.26     1_888.92     3_852.18       0.5666          1.0762            1.0730         3.80
Exhaustive-OPQ-m64 (self)                              1_963.26     6_208.28     8_171.54       0.4882          1.1282            1.1236         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_544.43        63.67     1_608.10       0.7011          1.0321            1.0305         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_544.43        74.42     1_618.84       0.7011          1.0321            1.0305         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_544.43        90.69     1_635.12       0.7011          1.0321            1.0305         4.39
IVF-OPQ-nl158-m16 (self)                               1_544.43       257.90     1_802.32       0.6228          1.0616            1.0590         4.39
IVF-OPQ-nl158-m32-np7 (query)                          1_769.50        83.35     1_852.85       0.8019          1.0135            1.0123         7.62
IVF-OPQ-nl158-m32-np12 (query)                         1_769.50       112.23     1_881.73       0.8019          1.0135            1.0123         7.62
IVF-OPQ-nl158-m32-np17 (query)                         1_769.50       143.64     1_913.14       0.8019          1.0135            1.0123         7.62
IVF-OPQ-nl158-m32 (self)                               1_769.50       397.58     2_167.08       0.7523          1.0251            1.0231         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_128.00       129.56     2_257.56       0.8620          1.0063            1.0053        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_128.00       173.63     2_301.63       0.8620          1.0063            1.0053        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_128.00       224.01     2_352.01       0.8620          1.0063            1.0053        14.08
IVF-OPQ-nl158-m64 (self)                               2_128.00       692.84     2_820.84       0.8324          1.0110            1.0095        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_557.70        60.52     1_618.23       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_557.70        65.12     1_622.82       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_557.70        87.11     1_644.81       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16 (self)                               1_557.70       239.84     1_797.55       0.6294          1.0591            1.0566         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_756.10        88.76     1_844.86       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_756.10        95.41     1_851.51       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_756.10       132.14     1_888.24       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32 (self)                               1_756.10       370.58     2_126.69       0.7555          1.0241            1.0224         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_110.43       151.22     2_261.65       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_110.43       171.59     2_282.01       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_110.43       244.77     2_355.19       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64 (self)                               2_110.43       735.75     2_846.18       0.8351          1.0105            1.0093        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_551.73        66.60     1_618.33       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_551.73        68.20     1_619.93       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_551.73        87.73     1_639.46       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16 (self)                               1_551.73       229.22     1_780.95       0.6361          1.0569            1.0546         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_733.02        94.60     1_827.62       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_733.02       103.72     1_836.74       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_733.02       130.82     1_863.84       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32 (self)                               1_733.02       380.98     2_114.00       0.7593          1.0233            1.0217        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_103.71       168.98     2_272.70       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_103.71       183.95     2_287.66       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_103.71       257.62     2_361.34       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64 (self)                               2_103.71       769.58     2_873.30       0.8374          1.0102            1.0089        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.72     1_280.25     1_349.97       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.72     4_298.16     4_367.88       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             2_936.77       579.06     3_515.83       0.2324          1.2133            1.2098         2.76
Exhaustive-OPQ-m16 (self)                              2_936.77     1_724.42     4_661.19       0.1872          1.2980            1.2978         2.76
Exhaustive-OPQ-m32 (query)                             3_133.77       969.94     4_103.71       0.3204          1.1503            1.1475         3.53
Exhaustive-OPQ-m32 (self)                              3_133.77     2_978.46     6_112.23       0.2587          1.2172            1.2150         3.53
Exhaustive-OPQ-m64 (query)                             3_431.77     1_935.56     5_367.33       0.4335          1.0938            1.0916         5.05
Exhaustive-OPQ-m64 (self)                              3_431.77     6_230.95     9_662.71       0.3626          1.1418            1.1394         5.05
Exhaustive-OPQ-m128 (query)                            4_075.74     3_595.09     7_670.83       0.5701          1.0489            1.0475         8.11
Exhaustive-OPQ-m128 (self)                             4_075.74    11_692.18    15_767.92       0.5007          1.0772            1.0753         8.11
IVF-OPQ-nl158-m16-np7 (query)                          2_975.91        89.83     3_065.74       0.5408          1.0561            1.0547         6.04
IVF-OPQ-nl158-m16-np12 (query)                         2_975.91        99.27     3_075.19       0.5408          1.0561            1.0547         6.04
IVF-OPQ-nl158-m16-np17 (query)                         2_975.91       114.42     3_090.33       0.5408          1.0561            1.0547         6.04
IVF-OPQ-nl158-m16 (self)                               2_975.91       250.25     3_226.16       0.4384          1.1011            1.0990         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_124.30       104.38     3_228.67       0.6850          1.0244            1.0233         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_124.30       121.62     3_245.92       0.6850          1.0244            1.0233         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_124.30       141.42     3_265.72       0.6850          1.0244            1.0233         9.27
IVF-OPQ-nl158-m32 (self)                               3_124.30       355.82     3_480.11       0.6101          1.0436            1.0415         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_521.99       153.28     3_675.27       0.7785          1.0115            1.0104        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_521.99       195.13     3_717.12       0.7785          1.0115            1.0104        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_521.99       236.33     3_758.32       0.7785          1.0115            1.0104        15.74
IVF-OPQ-nl158-m64 (self)                               3_521.99       638.37     4_160.36       0.7314          1.0197            1.0178        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_195.41       262.00     4_457.41       0.8391          1.0060            1.0050        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_195.41       344.89     4_540.29       0.8391          1.0060            1.0050        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_195.41       443.24     4_638.65       0.8391          1.0060            1.0050        28.67
IVF-OPQ-nl158-m128 (self)                              4_195.41     1_305.84     5_501.24       0.8113          1.0097            1.0079        28.67
IVF-OPQ-nl223-m16-np11 (query)                         2_982.52        87.70     3_070.23       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16-np14 (query)                         2_982.52        93.74     3_076.26       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16-np21 (query)                         2_982.52       107.20     3_089.72       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16 (self)                               2_982.52       228.70     3_211.22       0.4469          1.0974            1.0955         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_174.89       116.18     3_291.07       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_174.89       125.78     3_300.68       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_174.89       150.57     3_325.46       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32 (self)                               3_174.89       377.14     3_552.04       0.6182          1.0416            1.0399        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_524.19       173.58     3_697.77       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_524.19       196.94     3_721.13       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_524.19       251.54     3_775.73       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64 (self)                               3_524.19       693.34     4_217.53       0.7362          1.0189            1.0173        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_292.36       317.80     4_610.16       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_292.36       362.30     4_654.66       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_292.36       488.80     4_781.16       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128 (self)                              4_292.36     1_504.08     5_796.44       0.8131          1.0093            1.0080        36.92
IVF-OPQ-nl316-m16-np15 (query)                         3_165.42        94.31     3_259.73       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16-np17 (query)                         3_165.42        97.13     3_262.54       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16-np25 (query)                         3_165.42       109.17     3_274.58       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16 (self)                               3_165.42       255.04     3_420.46       0.4548          1.0943            1.0926         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_265.41       126.06     3_391.47       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_265.41       134.49     3_399.90       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_265.41       154.75     3_420.16       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32 (self)                               3_265.41       393.50     3_658.91       0.6243          1.0401            1.0384        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_683.06       204.33     3_887.39       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_683.06       207.38     3_890.44       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_683.06       271.71     3_954.77       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64 (self)                               3_683.06       767.48     4_450.54       0.7395          1.0183            1.0168        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_428.45       370.44     4_798.89       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_428.45       406.41     4_834.86       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_428.45       575.46     5_003.91       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128 (self)                              4_428.45     1_745.60     6_174.06       0.8145          1.0092            1.0078        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       105.41     1_879.25     1_984.66       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        105.41     6_326.90     6_432.32       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             4_832.37       663.46     5_495.83       0.2278          1.2029            1.1998         4.51
Exhaustive-OPQ-m16 (self)                              4_832.37     1_778.42     6_610.79       0.1860          1.2978            1.2978         4.51
Exhaustive-OPQ-m32 (query)                             4_877.31     1_023.86     5_901.17       0.3126          1.1446            1.1410         5.28
Exhaustive-OPQ-m32 (self)                              4_877.31     3_015.99     7_893.30       0.2577          1.2169            1.2141         5.28
Exhaustive-OPQ-m64 (query)                             5_087.78     1_999.10     7_086.88       0.4083          1.0976            1.0948         6.80
Exhaustive-OPQ-m64 (self)                              5_087.78     6_286.14    11_373.93       0.3475          1.1498            1.1473         6.80
Exhaustive-OPQ-m128 (query)                            5_711.09     3_634.96     9_346.04       0.5288          1.0566            1.0549         9.86
Exhaustive-OPQ-m128 (self)                             5_711.09    11_701.06    17_412.15       0.4657          1.0908            1.0889         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_523.48       114.84     4_638.32       0.5354          1.0536            1.0525         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_523.48       126.94     4_650.42       0.5354          1.0536            1.0525         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_523.48       139.73     4_663.21       0.5354          1.0536            1.0525         8.20
IVF-OPQ-nl158-m16 (self)                               4_523.48       271.64     4_795.12       0.4336          1.1027            1.1010         8.20
IVF-OPQ-nl158-m32-np7 (query)                          4_657.78       139.40     4_797.18       0.6793          1.0236            1.0224        11.43
IVF-OPQ-nl158-m32-np12 (query)                         4_657.78       157.53     4_815.32       0.6793          1.0236            1.0224        11.43
IVF-OPQ-nl158-m32-np17 (query)                         4_657.78       206.65     4_864.43       0.6793          1.0236            1.0224        11.43
IVF-OPQ-nl158-m32 (self)                               4_657.78       404.56     5_062.34       0.6051          1.0446            1.0425        11.43
IVF-OPQ-nl158-m64-np7 (query)                          5_022.77       179.53     5_202.30       0.7765          1.0111            1.0100        17.89
IVF-OPQ-nl158-m64-np12 (query)                         5_022.77       216.88     5_239.65       0.7765          1.0111            1.0100        17.89
IVF-OPQ-nl158-m64-np17 (query)                         5_022.77       262.11     5_284.88       0.7765          1.0111            1.0100        17.89
IVF-OPQ-nl158-m64 (self)                               5_022.77       763.51     5_786.28       0.7271          1.0202            1.0182        17.89
IVF-OPQ-nl158-m128-np7 (query)                         6_406.95       296.59     6_703.55       0.8336          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128-np12 (query)                        6_406.95       403.46     6_810.41       0.8336          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128-np17 (query)                        6_406.95       500.45     6_907.40       0.8336          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128 (self)                              6_406.95     1_379.26     7_786.21       0.8051          1.0103            1.0084        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_629.39       126.52     4_755.91       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_629.39       127.28     4_756.67       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_629.39       141.03     4_770.42       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16 (self)                               4_629.39       284.48     4_913.87       0.4416          1.0993            1.0976         9.40
IVF-OPQ-nl223-m32-np11 (query)                         4_749.76       149.17     4_898.94       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32-np14 (query)                         4_749.76       160.98     4_910.74       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32-np21 (query)                         4_749.76       186.03     4_935.79       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32 (self)                               4_749.76       425.50     5_175.27       0.6076          1.0439            1.0421        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_179.86       204.66     5_384.52       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_179.86       228.24     5_408.10       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_179.86       276.53     5_456.39       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64 (self)                               5_179.86       716.78     5_896.64       0.7310          1.0196            1.0179        22.15
IVF-OPQ-nl223-m128-np11 (query)                        5_903.10       343.81     6_246.92       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128-np14 (query)                        5_903.10       390.65     6_293.75       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128-np21 (query)                        5_903.10       522.69     6_425.80       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128 (self)                              5_903.10     1_517.26     7_420.36       0.8079          1.0099            1.0083        39.14
IVF-OPQ-nl316-m16-np15 (query)                         4_884.53       135.77     5_020.31       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16-np17 (query)                         4_884.53       133.36     5_017.89       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16-np25 (query)                         4_884.53       149.45     5_033.98       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16 (self)                               4_884.53       307.96     5_192.49       0.4474          1.0969            1.0954        11.88
IVF-OPQ-nl316-m32-np15 (query)                         4_975.70       161.05     5_136.76       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32-np17 (query)                         4_975.70       168.20     5_143.90       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32-np25 (query)                         4_975.70       200.12     5_175.83       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32 (self)                               4_975.70       455.21     5_430.91       0.6111          1.0430            1.0413        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_375.58       227.95     5_603.52       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_375.58       239.42     5_614.99       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_375.58       299.27     5_674.85       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64 (self)                               5_375.58       807.57     6_183.15       0.7344          1.0190            1.0175        28.98
IVF-OPQ-nl316-m128-np15 (query)                        6_109.95       403.44     6_513.39       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128-np17 (query)                        6_109.95       436.27     6_546.22       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128-np25 (query)                        6_109.95       607.33     6_717.28       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128 (self)                              6_109.95     1_784.04     7_893.99       0.8096          1.0096            1.0082        51.78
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
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.69       686.49       720.18       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.69     2_247.34     2_281.03       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_425.94       515.91     1_941.85       0.7915          1.0818            1.0683         1.51
Exhaustive-OPQ-m16 (self)                              1_425.94     1_671.44     3_097.37       0.7235          1.1500            1.1252         1.51
Exhaustive-OPQ-m32 (query)                             1_618.69       890.79     2_509.49       0.8299          1.0537            1.0423         2.28
Exhaustive-OPQ-m32 (self)                              1_618.69     2_902.36     4_521.06       0.7758          1.0978            1.0769         2.28
Exhaustive-OPQ-m64 (query)                             1_980.91     1_875.15     3_856.05       0.8560          1.0398            1.0294         3.80
Exhaustive-OPQ-m64 (self)                              1_980.91     6_191.47     8_172.38       0.8090          1.0724            1.0538         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_518.45        74.54     1_592.99       0.8911          1.0206            1.0158         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_518.45       108.00     1_626.45       0.8920          1.0201            1.0156         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_518.45       139.92     1_658.37       0.8920          1.0200            1.0156         4.39
IVF-OPQ-nl158-m16 (self)                               1_518.45       403.75     1_922.20       0.8499          1.0393            1.0311         4.39
IVF-OPQ-nl158-m32-np7 (query)                          1_715.34       107.98     1_823.32       0.9117          1.0132            1.0097         7.62
IVF-OPQ-nl158-m32-np12 (query)                         1_715.34       157.37     1_872.71       0.9128          1.0127            1.0094         7.62
IVF-OPQ-nl158-m32-np17 (query)                         1_715.34       210.70     1_926.04       0.9128          1.0126            1.0094         7.62
IVF-OPQ-nl158-m32 (self)                               1_715.34       649.65     2_364.99       0.8783          1.0253            1.0190         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_047.14       157.33     2_204.47       0.9248          1.0100            1.0064        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_047.14       252.23     2_299.36       0.9259          1.0095            1.0062        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_047.14       336.40     2_383.54       0.9259          1.0094            1.0062        14.08
IVF-OPQ-nl158-m64 (self)                               2_047.14     1_033.13     3_080.27       0.8977          1.0182            1.0127        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_524.72        82.25     1_606.97       0.8969          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_524.72        95.95     1_620.67       0.8970          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_524.72       130.09     1_654.81       0.8970          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16 (self)                               1_524.72       387.02     1_911.75       0.8574          1.0356            1.0273         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_774.95       118.17     1_893.12       0.9154          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_774.95       143.41     1_918.36       0.9155          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_774.95       203.25     1_978.20       0.9156          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32 (self)                               1_774.95       613.70     2_388.65       0.8825          1.0234            1.0176         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_122.89       182.15     2_305.04       0.9266          1.0091            1.0060        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_122.89       220.16     2_343.05       0.9268          1.0090            1.0060        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_122.89       324.92     2_447.81       0.9268          1.0090            1.0060        18.21
IVF-OPQ-nl223-m64 (self)                               2_122.89       977.22     3_100.12       0.8988          1.0176            1.0123        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_516.78        81.83     1_598.61       0.9020          1.0163            1.0125         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_516.78        96.40     1_613.19       0.9021          1.0163            1.0124         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_516.78       115.29     1_632.07       0.9021          1.0163            1.0124         7.26
IVF-OPQ-nl316-m16 (self)                               1_516.78       350.34     1_867.12       0.8638          1.0327            1.0243         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_788.74       124.23     1_912.98       0.9182          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_788.74       133.59     1_922.34       0.9182          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_788.74       182.06     1_970.80       0.9183          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32 (self)                               1_788.74       556.94     2_345.68       0.8852          1.0224            1.0166        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_119.47       196.27     2_315.74       0.9288          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_119.47       222.28     2_341.75       0.9289          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_119.47       307.46     2_426.93       0.9289          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64 (self)                               2_119.47       953.22     3_072.69       0.9011          1.0166            1.0116        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.32     1_287.39     1_356.71       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.32     4_310.60     4_379.92       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             2_948.08       575.72     3_523.79       0.7548          1.1139            1.0983         2.76
Exhaustive-OPQ-m16 (self)                              2_948.08     1_728.35     4_676.43       0.6783          1.2043            1.1743         2.76
Exhaustive-OPQ-m32 (query)                             3_107.56       957.87     4_065.42       0.8059          1.0693            1.0573         3.53
Exhaustive-OPQ-m32 (self)                              3_107.56     2_988.48     6_096.03       0.7451          1.1246            1.1019         3.53
Exhaustive-OPQ-m64 (query)                             3_478.74     1_944.05     5_422.79       0.8410          1.0458            1.0366         5.05
Exhaustive-OPQ-m64 (self)                              3_478.74     6_240.42     9_719.17       0.7916          1.0819            1.0657         5.05
Exhaustive-OPQ-m128 (query)                            4_098.88     3_683.19     7_782.07       0.9200          1.0107            1.0070         8.11
Exhaustive-OPQ-m128 (self)                             4_098.88    11_897.57    15_996.45       0.8931          1.0194            1.0139         8.11
IVF-OPQ-nl158-m16-np7 (query)                          2_966.96       102.29     3_069.25       0.8896          1.0221            1.0167         6.04
IVF-OPQ-nl158-m16-np12 (query)                         2_966.96       126.83     3_093.79       0.8900          1.0219            1.0166         6.04
IVF-OPQ-nl158-m16-np17 (query)                         2_966.96       172.15     3_139.11       0.8900          1.0219            1.0166         6.04
IVF-OPQ-nl158-m16 (self)                               2_966.96       415.37     3_382.33       0.8455          1.0452            1.0316         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_136.61       122.74     3_259.35       0.9010          1.0174            1.0128         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_136.61       170.03     3_306.64       0.9015          1.0172            1.0126         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_136.61       214.96     3_351.56       0.9015          1.0171            1.0126         9.27
IVF-OPQ-nl158-m32 (self)                               3_136.61       588.62     3_725.22       0.8625          1.0350            1.0243         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_530.13       181.84     3_711.97       0.9110          1.0140            1.0098        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_530.13       269.61     3_799.73       0.9115          1.0137            1.0097        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_530.13       349.19     3_879.32       0.9115          1.0137            1.0097        15.74
IVF-OPQ-nl158-m64 (self)                               3_530.13     1_041.78     4_571.91       0.8769          1.0274            1.0192        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_147.95       325.83     4_473.78       0.9609          1.0028            1.0001        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_147.95       498.29     4_646.24       0.9616          1.0026            1.0000        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_147.95       687.82     4_835.77       0.9616          1.0026            1.0000        28.67
IVF-OPQ-nl158-m128 (self)                              4_147.95     2_078.78     6_226.73       0.9449          1.0056            1.0015        28.67
IVF-OPQ-nl223-m16-np11 (query)                         3_005.69        97.30     3_102.99       0.9001          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16-np14 (query)                         3_005.69       109.84     3_115.54       0.9002          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16-np21 (query)                         3_005.69       139.69     3_145.38       0.9002          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16 (self)                               3_005.69       337.28     3_342.97       0.8566          1.0385            1.0263         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_189.17       134.97     3_324.14       0.9080          1.0153            1.0109        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_189.17       160.19     3_349.36       0.9081          1.0152            1.0109        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_189.17       202.54     3_391.70       0.9081          1.0152            1.0109        11.43
IVF-OPQ-nl223-m32 (self)                               3_189.17       557.43     3_746.60       0.8697          1.0314            1.0212        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_531.93       210.06     3_741.99       0.9179          1.0117            1.0080        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_531.93       253.08     3_785.01       0.9180          1.0116            1.0080        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_531.93       341.87     3_873.79       0.9180          1.0116            1.0080        19.93
IVF-OPQ-nl223-m64 (self)                               3_531.93       999.71     4_531.63       0.8844          1.0239            1.0161        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_303.38       395.42     4_698.79       0.9664          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_303.38       479.17     4_782.55       0.9666          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_303.38       667.29     4_970.67       0.9666          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128 (self)                              4_303.38     2_047.62     6_351.00       0.9487          1.0052            1.0008        36.92
IVF-OPQ-nl316-m16-np15 (query)                         3_080.34       101.36     3_181.70       0.9059          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16-np17 (query)                         3_080.34       110.32     3_190.66       0.9060          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16-np25 (query)                         3_080.34       131.15     3_211.49       0.9060          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16 (self)                               3_080.34       332.72     3_413.06       0.8666          1.0330            1.0223         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_284.90       140.83     3_425.73       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_284.90       154.34     3_439.24       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_284.90       199.23     3_484.13       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32 (self)                               3_284.90       534.23     3_819.13       0.8798          1.0262            1.0176        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_685.03       223.86     3_908.89       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_685.03       250.93     3_935.96       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_685.03       338.19     4_023.22       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64 (self)                               3_685.03       992.20     4_677.23       0.8895          1.0216            1.0145        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_401.95       432.98     4_834.93       0.9684          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_401.95       476.75     4_878.70       0.9685          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_401.95       698.02     5_099.97       0.9685          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128 (self)                              4_401.95     2_132.82     6_534.77       0.9511          1.0049            1.0005        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       103.50     1_846.50     1_950.00       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        103.50     6_167.33     6_270.83       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             4_557.80       644.89     5_202.70       0.7383          1.1310            1.1123         4.51
Exhaustive-OPQ-m16 (self)                              4_557.80     1_755.73     6_313.54       0.6589          1.2299            1.1973         4.51
Exhaustive-OPQ-m32 (query)                             4_656.95     1_023.95     5_680.90       0.8490          1.0412            1.0319         5.28
Exhaustive-OPQ-m32 (self)                              4_656.95     3_208.19     7_865.15       0.8007          1.0713            1.0579         5.28
Exhaustive-OPQ-m64 (query)                             4_954.51     1_978.25     6_932.76       0.8797          1.0255            1.0187         6.80
Exhaustive-OPQ-m64 (self)                              4_954.51     6_199.91    11_154.42       0.8412          1.0441            1.0343         6.80
Exhaustive-OPQ-m128 (query)                            5_552.19     3_640.67     9_192.86       0.9050          1.0147            1.0105         9.86
Exhaustive-OPQ-m128 (self)                             5_552.19    11_850.12    17_402.31       0.8745          1.0261            1.0199         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_413.82       124.81     4_538.63       0.8940          1.0213            1.0153         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_413.82       165.37     4_579.20       0.8941          1.0212            1.0153         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_413.82       183.59     4_597.41       0.8941          1.0212            1.0153         8.20
IVF-OPQ-nl158-m16 (self)                               4_413.82       417.07     4_830.89       0.8504          1.0416            1.0289         8.20
IVF-OPQ-nl158-m32-np7 (query)                          4_575.95       157.46     4_733.41       0.9385          1.0080            1.0032        11.43
IVF-OPQ-nl158-m32-np12 (query)                         4_575.95       227.88     4_803.83       0.9387          1.0079            1.0032        11.43
IVF-OPQ-nl158-m32-np17 (query)                         4_575.95       257.19     4_833.13       0.9387          1.0079            1.0032        11.43
IVF-OPQ-nl158-m32 (self)                               4_575.95       673.62     5_249.57       0.9109          1.0168            1.0067        11.43
IVF-OPQ-nl158-m64-np7 (query)                          4_887.15       207.89     5_095.04       0.9532          1.0047            1.0009        17.89
IVF-OPQ-nl158-m64-np12 (query)                         4_887.15       300.37     5_187.51       0.9534          1.0046            1.0009        17.89
IVF-OPQ-nl158-m64-np17 (query)                         4_887.15       382.96     5_270.11       0.9534          1.0046            1.0009        17.89
IVF-OPQ-nl158-m64 (self)                               4_887.15     1_038.89     5_926.04       0.9305          1.0107            1.0029        17.89
IVF-OPQ-nl158-m128-np7 (query)                         5_595.29       348.86     5_944.15       0.9617          1.0032            1.0000        30.82
IVF-OPQ-nl158-m128-np12 (query)                        5_595.29       514.50     6_109.79       0.9620          1.0031            1.0000        30.82
IVF-OPQ-nl158-m128-np17 (query)                        5_595.29       708.95     6_304.24       0.9620          1.0031            1.0000        30.82
IVF-OPQ-nl158-m128 (self)                              5_595.29     2_051.72     7_647.01       0.9405          1.0077            1.0015        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_561.63       134.75     4_696.38       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_561.63       145.15     4_706.78       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_561.63       182.78     4_744.41       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16 (self)                               4_561.63       418.61     4_980.24       0.8589          1.0368            1.0255         9.40
IVF-OPQ-nl223-m32-np11 (query)                         4_767.07       172.28     4_939.35       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32-np14 (query)                         4_767.07       196.45     4_963.51       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32-np21 (query)                         4_767.07       255.59     5_022.65       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32 (self)                               4_767.07       651.90     5_418.97       0.9147          1.0151            1.0061        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_151.32       231.91     5_383.23       0.9547          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_151.32       276.77     5_428.09       0.9547          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_151.32       363.48     5_514.80       0.9548          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64 (self)                               5_151.32     1_005.10     6_156.42       0.9334          1.0097            1.0026        22.15
IVF-OPQ-nl223-m128-np11 (query)                        5_832.23       424.86     6_257.09       0.9641          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128-np14 (query)                        5_832.23       490.47     6_322.70       0.9642          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128-np21 (query)                        5_832.23       689.15     6_521.38       0.9642          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128 (self)                              5_832.23     2_073.02     7_905.25       0.9436          1.0066            1.0011        39.14
IVF-OPQ-nl316-m16-np15 (query)                         4_808.01       137.85     4_945.85       0.9043          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16-np17 (query)                         4_808.01       144.98     4_952.98       0.9044          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16-np25 (query)                         4_808.01       177.61     4_985.62       0.9044          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16 (self)                               4_808.01       397.12     5_205.13       0.8654          1.0330            1.0227        11.88
IVF-OPQ-nl316-m32-np15 (query)                         4_962.77       184.48     5_147.25       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32-np17 (query)                         4_962.77       200.25     5_163.02       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32-np25 (query)                         4_962.77       251.23     5_214.00       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32 (self)                               4_962.77       617.34     5_580.10       0.9189          1.0138            1.0053        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_416.29       250.95     5_667.24       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_416.29       275.41     5_691.70       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_416.29       382.53     5_798.82       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64 (self)                               5_416.29     1_016.95     6_433.24       0.9358          1.0090            1.0023        28.98
IVF-OPQ-nl316-m128-np15 (query)                        6_114.81       461.99     6_576.79       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128-np17 (query)                        6_114.81       498.56     6_613.36       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128-np25 (query)                        6_114.81       722.92     6_837.73       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128 (self)                              6_114.81     2_158.77     8_273.57       0.9466          1.0060            1.0008        51.78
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
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.97     1_230.88     1_299.85       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      771.47        69.70       841.16       0.3450          1.0763            1.0750         6.21
IVFPQ-m64-nl111-np1                                      849.98        90.48       940.46       0.4472          1.0523            1.0446        11.21
SOARPQ-shift0.5-m32-nl111-np1                            874.34        73.51       947.85       0.3331          1.1249            1.0779         8.70
IVFPQ-m32-nl111-np2                                      771.47        75.29       846.76       0.3476          1.0754            1.0744         6.21
IVFPQ-m64-nl111-np2                                      849.98       102.94       952.93       0.4530          1.0507            1.0437        11.21
SOARPQ-shift0.5-m32-nl111-np2                            874.34        83.63       957.97       0.3464          1.0763            1.0748         8.70
IVFPQ-m32-nl111-np4                                      771.47        87.06       858.53       0.3477          1.0754            1.0743         6.21
IVFPQ-m64-nl111-np4                                      849.98       122.90       972.88       0.4535          1.0506            1.0436        11.21
SOARPQ-shift0.5-m32-nl111-np4                            874.34        93.98       968.32       0.3477          1.0754            1.0743         8.70
IVFPQ-m32-nl111-np5                                      771.47        95.73       867.20       0.3477          1.0754            1.0743         6.21
IVFPQ-m64-nl111-np5                                      849.98       133.86       983.84       0.4535          1.0506            1.0436        11.21
SOARPQ-shift0.5-m32-nl111-np5                            874.34        98.81       973.15       0.3477          1.0754            1.0743         8.70
IVFPQ-m32-nl111-np8                                      771.47       107.26       878.73       0.3477          1.0754            1.0743         6.21
IVFPQ-m64-nl111-np8                                      849.98       162.09     1_012.07       0.4535          1.0506            1.0436        11.21
SOARPQ-shift0.5-m32-nl111-np8                            874.34       118.33       992.68       0.3477          1.0754            1.0743         8.70
IVFPQ-m32-nl111-np10                                     771.47       117.76       889.23       0.3477          1.0754            1.0743         6.21
IVFPQ-m64-nl111-np10                                     849.98       176.83     1_026.82       0.4535          1.0506            1.0436        11.21
SOARPQ-shift0.5-m32-nl111-np10                           874.34       128.56     1_002.90       0.3477          1.0754            1.0743         8.70
IVFPQ-m32-nl158-np1                                      915.12        60.86       975.98       0.3513          1.0716            1.0718         7.77
IVFPQ-m64-nl158-np1                                      998.03        83.78     1_081.81       0.4507          1.0491            1.0433        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_050.35        71.73     1_122.09       0.3257          1.1404            1.0777        10.26
IVFPQ-m32-nl158-np2                                      915.12        73.87       989.00       0.3582          1.0692            1.0703         7.77
IVFPQ-m64-nl158-np2                                      998.03       100.17     1_098.20       0.4651          1.0456            1.0411        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_050.35        76.46     1_126.81       0.3562          1.0723            1.0709        10.26
IVFPQ-m32-nl158-np4                                      915.12        85.12     1_000.24       0.3585          1.0691            1.0701         7.77
IVFPQ-m64-nl158-np4                                      998.03       122.00     1_120.03       0.4663          1.0454            1.0409        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_050.35        89.24     1_139.60       0.3582          1.0695            1.0702        10.26
IVFPQ-m32-nl158-np7                                      915.12        97.45     1_012.57       0.3586          1.0691            1.0701         7.77
IVFPQ-m64-nl158-np7                                      998.03       141.82     1_139.85       0.4663          1.0454            1.0409        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_050.35       103.32     1_153.67       0.3586          1.0691            1.0701        10.26
IVFPQ-m32-nl158-np8                                      915.12       120.48     1_035.60       0.3586          1.0691            1.0701         7.77
IVFPQ-m64-nl158-np8                                      998.03       150.15     1_148.19       0.4663          1.0454            1.0409        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_050.35       110.67     1_161.02       0.3586          1.0691            1.0701        10.26
IVFPQ-m32-nl158-np12                                     915.12       129.07     1_044.19       0.3586          1.0691            1.0701         7.77
IVFPQ-m64-nl158-np12                                     998.03       180.89     1_178.92       0.4663          1.0454            1.0409        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_050.35       125.10     1_175.46       0.3586          1.0691            1.0701        10.26
IVFPQ-m32-nl223-np1                                      817.29        51.46       868.75       0.3569          1.0686            1.0684         9.93
IVFPQ-m64-nl223-np1                                      912.96        62.52       975.47       0.4444          1.0490            1.0434        18.43
SOARPQ-shift0.5-m32-nl223-np1                            958.58        60.41     1_018.98       0.3265          1.1330            1.0759        12.42
IVFPQ-m32-nl223-np2                                      817.29        63.22       880.51       0.3710          1.0638            1.0651         9.93
IVFPQ-m64-nl223-np2                                      912.96        82.80       995.75       0.4763          1.0424            1.0384        18.43
SOARPQ-shift0.5-m32-nl223-np2                            958.58        71.18     1_029.76       0.3662          1.0680            1.0675        12.42
IVFPQ-m32-nl223-np4                                      817.29        77.90       895.19       0.3732          1.0633            1.0645         9.93
IVFPQ-m64-nl223-np4                                      912.96       109.61     1_022.57       0.4831          1.0413            1.0373        18.43
SOARPQ-shift0.5-m32-nl223-np4                            958.58        83.02     1_041.60       0.3720          1.0645            1.0650        12.42
IVFPQ-m32-nl223-np8                                      817.29       101.92       919.21       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np8                                      912.96       144.80     1_057.76       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np8                            958.58       102.82     1_061.40       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl223-np11                                     817.29       109.76       927.05       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np11                                     912.96       167.79     1_080.75       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np11                           958.58       114.02     1_072.60       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl223-np14                                     817.29       119.15       936.44       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np14                                     912.96       197.44     1_110.40       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np14                           958.58       126.22     1_084.80       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl316-np1                                      874.18        49.25       923.44       0.3578          1.0669            1.0670        13.02
IVFPQ-m64-nl316-np1                                      971.82        59.71     1_031.53       0.4395          1.0477            1.0440        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_040.40        56.26     1_096.66       0.3237          1.1327            1.0722        15.52
IVFPQ-m32-nl316-np2                                      874.18        58.28       932.46       0.3780          1.0605            1.0626        13.02
IVFPQ-m64-nl316-np2                                      971.82        72.93     1_044.75       0.4801          1.0392            1.0376        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_040.40        65.38     1_105.78       0.3720          1.0646            1.0653        15.52
IVFPQ-m32-nl316-np4                                      874.18        74.28       948.46       0.3827          1.0595            1.0615        13.02
IVFPQ-m64-nl316-np4                                      971.82        98.23     1_070.05       0.4932          1.0373            1.0358        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_040.40        79.55     1_119.95       0.3789          1.0620            1.0627        15.52
IVFPQ-m32-nl316-np8                                      874.18        96.19       970.37       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np8                                      971.82       138.05     1_109.88       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_040.40        93.90     1_134.30       0.3830          1.0597            1.0615        15.52
IVFPQ-m32-nl316-np15                                     874.18       120.00       994.18       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np15                                     971.82       187.82     1_159.64       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_040.40       123.17     1_163.57       0.3833          1.0594            1.0614        15.52
IVFPQ-m32-nl316-np17                                     874.18       128.02     1_002.20       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np17                                     971.82       198.42     1_170.24       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_040.40       132.84     1_173.24       0.3833          1.0594            1.0614        15.52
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
Exhaustive (query)                                        68.97     1_230.88     1_299.85       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_049.17        72.26     1_121.42       0.3269          1.1388            1.0776        10.26
SOARPQ-near-np2                                        1_049.17        76.53     1_125.70       0.3565          1.0721            1.0708        10.26
SOARPQ-near-np4                                        1_049.17        87.68     1_136.84       0.3583          1.0694            1.0702        10.26
SOARPQ-near-np7                                        1_049.17       102.33     1_151.50       0.3586          1.0691            1.0701        10.26
SOARPQ-near-np8                                        1_049.17       107.42     1_156.58       0.3586          1.0691            1.0701        10.26
SOARPQ-near-np12                                       1_049.17       125.06     1_174.22       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.3-np1                                    1_054.70        73.03     1_127.73       0.3262          1.1396            1.0777        10.26
SOARPQ-shift0.3-np2                                    1_054.70        78.69     1_133.38       0.3563          1.0722            1.0709        10.26
SOARPQ-shift0.3-np4                                    1_054.70        90.60     1_145.30       0.3582          1.0694            1.0702        10.26
SOARPQ-shift0.3-np7                                    1_054.70       104.24     1_158.94       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.3-np8                                    1_054.70       109.22     1_163.91       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.3-np12                                   1_054.70       127.32     1_182.02       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.7-np1                                    1_072.11        72.60     1_144.71       0.3255          1.1411            1.0777        10.26
SOARPQ-shift0.7-np2                                    1_072.11        78.28     1_150.39       0.3562          1.0723            1.0709        10.26
SOARPQ-shift0.7-np4                                    1_072.11        88.20     1_160.31       0.3582          1.0695            1.0702        10.26
SOARPQ-shift0.7-np7                                    1_072.11       104.24     1_176.35       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.7-np8                                    1_072.11       106.68     1_178.80       0.3586          1.0691            1.0701        10.26
SOARPQ-shift0.7-np12                                   1_072.11       138.56     1_210.67       0.3586          1.0691            1.0701        10.26
SOARPQ-orth1-np1                                       1_166.72        71.58     1_238.30       0.3266          1.1399            1.0776        10.26
SOARPQ-orth1-np2                                       1_166.72        79.02     1_245.74       0.3565          1.0721            1.0708        10.26
SOARPQ-orth1-np4                                       1_166.72        86.22     1_252.94       0.3583          1.0694            1.0702        10.26
SOARPQ-orth1-np7                                       1_166.72       102.99     1_269.71       0.3586          1.0691            1.0701        10.26
SOARPQ-orth1-np8                                       1_166.72       106.94     1_273.66       0.3586          1.0691            1.0701        10.26
SOARPQ-orth1-np12                                      1_166.72       126.06     1_292.78       0.3586          1.0691            1.0701        10.26
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Euclidean (LowRank, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.10     1_268.68     1_337.78       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      792.50        68.85       861.35       0.4796          1.0770            1.0730         6.21
IVFPQ-m64-nl111-np1                                      870.78        90.68       961.46       0.6136          1.0402            1.0354        11.21
SOARPQ-shift0.5-m32-nl111-np1                            901.83        72.44       974.27       0.4717          1.0889            1.0754         8.70
IVFPQ-m32-nl111-np2                                      792.50        73.98       866.49       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np2                                      870.78       102.69       973.48       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np2                            901.83        80.63       982.46       0.4866          1.0752            1.0720         8.70
IVFPQ-m32-nl111-np4                                      792.50        88.04       880.54       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np4                                      870.78       119.82       990.61       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np4                            901.83        89.53       991.36       0.4876          1.0738            1.0717         8.70
IVFPQ-m32-nl111-np5                                      792.50        92.80       885.30       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np5                                      870.78       134.01     1_004.79       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np5                            901.83        99.00     1_000.83       0.4876          1.0738            1.0717         8.70
IVFPQ-m32-nl111-np8                                      792.50       112.25       904.75       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np8                                      870.78       160.00     1_030.78       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np8                            901.83       123.75     1_025.58       0.4876          1.0738            1.0717         8.70
IVFPQ-m32-nl111-np10                                     792.50       122.09       914.59       0.4876          1.0738            1.0717         6.21
IVFPQ-m64-nl111-np10                                     870.78       178.42     1_049.20       0.6272          1.0359            1.0340        11.21
SOARPQ-shift0.5-m32-nl111-np10                           901.83       139.18     1_041.01       0.4876          1.0738            1.0717         8.70
IVFPQ-m32-nl158-np1                                      935.78        61.35       997.13       0.4506          1.0868            1.0811         7.77
IVFPQ-m64-nl158-np1                                    1_017.07        79.59     1_096.66       0.5626          1.0523            1.0430        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_063.60        70.57     1_134.18       0.4773          1.0794            1.0759        10.26
IVFPQ-m32-nl158-np2                                      935.78        73.65     1_009.43       0.4848          1.0742            1.0725         7.77
IVFPQ-m64-nl158-np2                                    1_017.07        96.66     1_113.73       0.6213          1.0369            1.0349        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_063.60        81.92     1_145.53       0.4887          1.0735            1.0718        10.26
IVFPQ-m32-nl158-np4                                      935.78        81.98     1_017.77       0.4900          1.0727            1.0709         7.77
IVFPQ-m64-nl158-np4                                    1_017.07       113.82     1_130.89       0.6307          1.0350            1.0335        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_063.60        86.30     1_149.90       0.4902          1.0727            1.0709        10.26
IVFPQ-m32-nl158-np7                                      935.78        98.96     1_034.74       0.4902          1.0727            1.0708         7.77
IVFPQ-m64-nl158-np7                                    1_017.07       137.68     1_154.74       0.6310          1.0349            1.0334        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_063.60        99.39     1_162.99       0.4902          1.0727            1.0708        10.26
IVFPQ-m32-nl158-np8                                      935.78       101.94     1_037.72       0.4902          1.0727            1.0708         7.77
IVFPQ-m64-nl158-np8                                    1_017.07       149.04     1_166.11       0.6310          1.0349            1.0334        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_063.60       101.53     1_165.13       0.4902          1.0727            1.0708        10.26
IVFPQ-m32-nl158-np12                                     935.78       119.82     1_055.60       0.4902          1.0727            1.0708         7.77
IVFPQ-m64-nl158-np12                                   1_017.07       179.33     1_196.40       0.6310          1.0349            1.0334        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_063.60       126.27     1_189.87       0.4902          1.0727            1.0708        10.26
IVFPQ-m32-nl223-np1                                      842.49        55.86       898.35       0.4063          1.1015            1.0960         9.93
IVFPQ-m64-nl223-np1                                      902.18        70.48       972.66       0.4889          1.0698            1.0619        18.43
SOARPQ-shift0.5-m32-nl223-np1                            990.63        64.71     1_055.34       0.4647          1.0813            1.0790        12.42
IVFPQ-m32-nl223-np2                                      842.49        67.35       909.84       0.4684          1.0788            1.0771         9.93
IVFPQ-m64-nl223-np2                                      902.18        87.81       989.99       0.5916          1.0430            1.0398        18.43
SOARPQ-shift0.5-m32-nl223-np2                            990.63        72.97     1_063.60       0.4845          1.0744            1.0728        12.42
IVFPQ-m32-nl223-np4                                      842.49        79.31       921.80       0.4891          1.0725            1.0711         9.93
IVFPQ-m64-nl223-np4                                      902.18       109.48     1_011.66       0.6300          1.0350            1.0334        18.43
SOARPQ-shift0.5-m32-nl223-np4                            990.63        83.01     1_073.64       0.4906          1.0722            1.0705        12.42
IVFPQ-m32-nl223-np8                                      842.49       101.21       943.70       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np8                                      902.18       139.46     1_041.64       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np8                            990.63        99.62     1_090.25       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl223-np11                                     842.49       110.05       952.54       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np11                                     902.18       161.90     1_064.08       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np11                           990.63       110.99     1_101.62       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl223-np14                                     842.49       124.32       966.81       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np14                                     902.18       182.87     1_085.04       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np14                           990.63       120.30     1_110.93       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl316-np1                                      886.71        49.64       936.34       0.3503          1.1213            1.1184        13.02
IVFPQ-m64-nl316-np1                                      974.17        71.06     1_045.23       0.3990          1.0925            1.0871        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_047.53        55.74     1_103.27       0.4261          1.0933            1.0924        15.52
IVFPQ-m32-nl316-np2                                      886.71        56.65       943.36       0.4261          1.0917            1.0908        13.02
IVFPQ-m64-nl316-np2                                      974.17        71.38     1_045.55       0.5212          1.0577            1.0551        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_047.53        65.96     1_113.49       0.4658          1.0802            1.0791        15.52
IVFPQ-m32-nl316-np4                                      886.71        73.54       960.24       0.4735          1.0772            1.0760        13.02
IVFPQ-m64-nl316-np4                                      974.17        98.88     1_073.05       0.6051          1.0398            1.0378        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_047.53        80.48     1_128.01       0.4837          1.0745            1.0734        15.52
IVFPQ-m32-nl316-np8                                      886.71        94.07       980.78       0.4869          1.0734            1.0722        13.02
IVFPQ-m64-nl316-np8                                      974.17       133.53     1_107.69       0.6333          1.0342            1.0327        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_047.53        93.95     1_141.48       0.4871          1.0733            1.0721        15.52
IVFPQ-m32-nl316-np15                                     886.71       121.31     1_008.01       0.4874          1.0732            1.0720        13.02
IVFPQ-m64-nl316-np15                                     974.17       185.79     1_159.96       0.6347          1.0339            1.0324        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_047.53       125.69     1_173.22       0.4874          1.0732            1.0720        15.52
IVFPQ-m32-nl316-np17                                     886.71       124.73     1_011.44       0.4874          1.0732            1.0720        13.02
IVFPQ-m64-nl316-np17                                     974.17       198.80     1_172.97       0.6347          1.0339            1.0324        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_047.53       124.69     1_172.22       0.4874          1.0732            1.0720        15.52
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
Exhaustive (query)                                        69.10     1_268.68     1_337.78       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_117.43        75.03     1_192.46       0.4766          1.0798            1.0760        10.26
SOARPQ-near-np2                                        1_117.43        82.53     1_199.96       0.4888          1.0735            1.0718        10.26
SOARPQ-near-np4                                        1_117.43        90.51     1_207.94       0.4902          1.0727            1.0709        10.26
SOARPQ-near-np7                                        1_117.43       102.58     1_220.01       0.4902          1.0727            1.0708        10.26
SOARPQ-near-np8                                        1_117.43       108.83     1_226.25       0.4902          1.0727            1.0708        10.26
SOARPQ-near-np12                                       1_117.43       129.13     1_246.56       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.3-np1                                    1_049.38        68.64     1_118.02       0.4772          1.0795            1.0759        10.26
SOARPQ-shift0.3-np2                                    1_049.38        78.09     1_127.48       0.4888          1.0735            1.0718        10.26
SOARPQ-shift0.3-np4                                    1_049.38        85.25     1_134.64       0.4902          1.0727            1.0709        10.26
SOARPQ-shift0.3-np7                                    1_049.38        99.10     1_148.48       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.3-np8                                    1_049.38       102.22     1_151.60       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.3-np12                                   1_049.38       127.66     1_177.04       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.7-np1                                    1_050.96        71.59     1_122.56       0.4772          1.0794            1.0759        10.26
SOARPQ-shift0.7-np2                                    1_050.96        77.34     1_128.30       0.4887          1.0735            1.0718        10.26
SOARPQ-shift0.7-np4                                    1_050.96        86.97     1_137.93       0.4902          1.0727            1.0709        10.26
SOARPQ-shift0.7-np7                                    1_050.96        98.33     1_149.30       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.7-np8                                    1_050.96       104.37     1_155.33       0.4902          1.0727            1.0708        10.26
SOARPQ-shift0.7-np12                                   1_050.96       125.02     1_175.99       0.4902          1.0727            1.0708        10.26
SOARPQ-orth1-np1                                       1_069.61        70.01     1_139.62       0.4770          1.0795            1.0760        10.26
SOARPQ-orth1-np2                                       1_069.61        76.25     1_145.86       0.4887          1.0735            1.0718        10.26
SOARPQ-orth1-np4                                       1_069.61        84.31     1_153.92       0.4902          1.0727            1.0709        10.26
SOARPQ-orth1-np7                                       1_069.61       103.93     1_173.55       0.4902          1.0727            1.0708        10.26
SOARPQ-orth1-np8                                       1_069.61       101.08     1_170.69       0.4902          1.0727            1.0708        10.26
SOARPQ-orth1-np12                                      1_069.61       128.47     1_198.08       0.4902          1.0727            1.0708        10.26
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Euclidean (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.30     1_249.77     1_320.08       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      776.61        52.54       829.14       0.6957          1.1946            1.1094         6.21
IVFPQ-m64-nl111-np1                                      856.34        64.24       920.58       0.7084          1.1834            1.0985        11.21
SOARPQ-shift0.5-m32-nl111-np1                            890.78        64.63       955.42       0.8094          1.0790            1.0499         8.71
IVFPQ-m32-nl111-np2                                      776.61        65.33       841.94       0.8166          1.0678            1.0432         6.21
IVFPQ-m64-nl111-np2                                      856.34        90.39       946.73       0.8398          1.0553            1.0292        11.21
SOARPQ-shift0.5-m32-nl111-np2                            890.78        86.76       977.55       0.8469          1.0463            1.0348         8.71
IVFPQ-m32-nl111-np4                                      776.61        94.43       871.04       0.8524          1.0396            1.0315         6.21
IVFPQ-m64-nl111-np4                                      856.34       138.12       994.46       0.8810          1.0262            1.0192        11.21
SOARPQ-shift0.5-m32-nl111-np4                            890.78       124.16     1_014.95       0.8546          1.0397            1.0314         8.71
IVFPQ-m32-nl111-np5                                      776.61       108.64       885.25       0.8548          1.0382            1.0308         6.21
IVFPQ-m64-nl111-np5                                      856.34       166.45     1_022.79       0.8834          1.0248            1.0185        11.21
SOARPQ-shift0.5-m32-nl111-np5                            890.78       141.51     1_032.29       0.8552          1.0389            1.0310         8.71
IVFPQ-m32-nl111-np8                                      776.61       154.59       931.19       0.8559          1.0375            1.0303         6.21
IVFPQ-m64-nl111-np8                                      856.34       234.97     1_091.31       0.8847          1.0241            1.0182        11.21
SOARPQ-shift0.5-m32-nl111-np8                            890.78       187.75     1_078.53       0.8559          1.0378            1.0304         8.71
IVFPQ-m32-nl111-np10                                     776.61       177.91       954.51       0.8560          1.0375            1.0303         6.21
IVFPQ-m64-nl111-np10                                     856.34       277.88     1_134.22       0.8848          1.0240            1.0182        11.21
SOARPQ-shift0.5-m32-nl111-np10                           890.78       238.68     1_129.47       0.8559          1.0376            1.0303         8.71
IVFPQ-m32-nl158-np1                                      940.09        48.00       988.09       0.6948          1.1931            1.1102         7.77
IVFPQ-m64-nl158-np1                                    1_029.16        59.38     1_088.54       0.7041          1.1842            1.1019        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_050.40        56.75     1_107.15       0.8148          1.0760            1.0451        10.29
IVFPQ-m32-nl158-np2                                      940.09        61.56     1_001.65       0.8250          1.0626            1.0379         7.77
IVFPQ-m64-nl158-np2                                    1_029.16        78.53     1_107.69       0.8439          1.0526            1.0271        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_050.40        74.33     1_124.73       0.8575          1.0419            1.0289        10.29
IVFPQ-m32-nl158-np4                                      940.09        79.82     1_019.91       0.8648          1.0337            1.0256         7.77
IVFPQ-m64-nl158-np4                                    1_029.16       114.01     1_143.16       0.8875          1.0231            1.0166        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_050.40       104.33     1_154.73       0.8669          1.0346            1.0257        10.29
IVFPQ-m32-nl158-np7                                      940.09       110.51     1_050.60       0.8688          1.0313            1.0244         7.77
IVFPQ-m64-nl158-np7                                    1_029.16       169.10     1_198.25       0.8922          1.0204            1.0155        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_050.40       150.37     1_200.77       0.8685          1.0323            1.0248        10.29
IVFPQ-m32-nl158-np8                                      940.09       119.51     1_059.59       0.8690          1.0312            1.0243         7.77
IVFPQ-m64-nl158-np8                                    1_029.16       190.73     1_219.89       0.8925          1.0203            1.0155        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_050.40       158.69     1_209.09       0.8688          1.0319            1.0245        10.29
IVFPQ-m32-nl158-np12                                     940.09       166.87     1_106.96       0.8692          1.0311            1.0243         7.77
IVFPQ-m64-nl158-np12                                   1_029.16       258.97     1_288.13       0.8927          1.0202            1.0154        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_050.40       199.58     1_249.98       0.8691          1.0313            1.0243        10.29
IVFPQ-m32-nl223-np1                                      837.05        46.82       883.87       0.6921          1.1905            1.1182         9.93
IVFPQ-m64-nl223-np1                                      920.94        56.41       977.35       0.6987          1.1833            1.1111        18.43
SOARPQ-shift0.5-m32-nl223-np1                            960.33        56.70     1_017.03       0.8163          1.0795            1.0457        12.44
IVFPQ-m32-nl223-np2                                      837.05        56.04       893.09       0.8302          1.0608            1.0354         9.93
IVFPQ-m64-nl223-np2                                      920.94        71.77       992.71       0.8444          1.0531            1.0266        18.43
SOARPQ-shift0.5-m32-nl223-np2                            960.33        66.72     1_027.05       0.8673          1.0408            1.0255        12.44
IVFPQ-m32-nl223-np4                                      837.05        71.38       908.43       0.8770          1.0286            1.0206         9.93
IVFPQ-m64-nl223-np4                                      920.94        98.08     1_019.02       0.8951          1.0206            1.0142        18.43
SOARPQ-shift0.5-m32-nl223-np4                            960.33        88.44     1_048.77       0.8788          1.0317            1.0210        12.44
IVFPQ-m32-nl223-np8                                      837.05       102.41       939.46       0.8831          1.0253            1.0190         9.93
IVFPQ-m64-nl223-np8                                      920.94       152.52     1_073.46       0.9021          1.0172            1.0128        18.43
SOARPQ-shift0.5-m32-nl223-np8                            960.33       132.02     1_092.35       0.8825          1.0270            1.0194        12.44
IVFPQ-m32-nl223-np11                                     837.05       125.24       962.29       0.8835          1.0251            1.0189         9.93
IVFPQ-m64-nl223-np11                                     920.94       192.66     1_113.60       0.9025          1.0170            1.0127        18.43
SOARPQ-shift0.5-m32-nl223-np11                           960.33       162.70     1_123.03       0.8832          1.0259            1.0191        12.44
IVFPQ-m32-nl223-np14                                     837.05       149.39       986.45       0.8836          1.0251            1.0188         9.93
IVFPQ-m64-nl223-np14                                     920.94       238.19     1_159.13       0.9026          1.0170            1.0126        18.43
SOARPQ-shift0.5-m32-nl223-np14                           960.33       197.63     1_157.96       0.8835          1.0254            1.0189        12.44
IVFPQ-m32-nl316-np1                                      886.02        48.16       934.19       0.6743          1.2059            1.1402        13.02
IVFPQ-m64-nl316-np1                                      980.42        55.01     1_035.43       0.6787          1.2003            1.1353        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_042.71        53.08     1_095.79       0.8095          1.0848            1.0492        15.56
IVFPQ-m32-nl316-np2                                      886.02        54.80       940.82       0.8249          1.0652            1.0373        13.02
IVFPQ-m64-nl316-np2                                      980.42        66.31     1_046.74       0.8350          1.0594            1.0302        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_042.71        61.69     1_104.40       0.8720          1.0397            1.0237        15.56
IVFPQ-m32-nl316-np4                                      886.02        67.17       953.19       0.8833          1.0261            1.0182        13.02
IVFPQ-m64-nl316-np4                                      980.42        91.03     1_071.45       0.8979          1.0200            1.0129        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_042.71        81.11     1_123.82       0.8862          1.0293            1.0184        15.56
IVFPQ-m32-nl316-np8                                      886.02        93.37       979.39       0.8918          1.0216            1.0159        13.02
IVFPQ-m64-nl316-np8                                      980.42       140.43     1_120.85       0.9071          1.0153            1.0110        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_042.71       115.34     1_158.05       0.8908          1.0239            1.0166        15.56
IVFPQ-m32-nl316-np15                                     886.02       132.45     1_018.47       0.8924          1.0213            1.0158        13.02
IVFPQ-m64-nl316-np15                                     980.42       216.80     1_197.22       0.9077          1.0150            1.0109        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_042.71       168.29     1_211.00       0.8921          1.0217            1.0159        15.56
IVFPQ-m32-nl316-np17                                     886.02       148.73     1_034.76       0.8924          1.0213            1.0158        13.02
IVFPQ-m64-nl316-np17                                     980.42       243.29     1_223.71       0.9077          1.0150            1.0109        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_042.71       187.26     1_229.97       0.8922          1.0215            1.0158        15.56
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
Exhaustive (query)                                        70.30     1_249.77     1_320.08       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_040.63        56.02     1_096.65       0.8136          1.0778            1.0433        10.29
SOARPQ-near-np2                                        1_040.63        78.86     1_119.49       0.8589          1.0401            1.0281        10.29
SOARPQ-near-np4                                        1_040.63       105.10     1_145.73       0.8676          1.0332            1.0251        10.29
SOARPQ-near-np7                                        1_040.63       147.97     1_188.61       0.8688          1.0317            1.0245        10.29
SOARPQ-near-np8                                        1_040.63       158.39     1_199.02       0.8690          1.0315            1.0244        10.29
SOARPQ-near-np12                                       1_040.63       205.27     1_245.90       0.8692          1.0312            1.0243        10.29
SOARPQ-shift0.3-np1                                    1_057.14        55.78     1_112.92       0.8171          1.0739            1.0436        10.29
SOARPQ-shift0.3-np2                                    1_057.14        74.17     1_131.31       0.8588          1.0406            1.0283        10.29
SOARPQ-shift0.3-np4                                    1_057.14       104.32     1_161.47       0.8672          1.0340            1.0255        10.29
SOARPQ-shift0.3-np7                                    1_057.14       142.81     1_199.95       0.8686          1.0321            1.0247        10.29
SOARPQ-shift0.3-np8                                    1_057.14       153.88     1_211.02       0.8689          1.0317            1.0244        10.29
SOARPQ-shift0.3-np12                                   1_057.14       210.58     1_267.72       0.8691          1.0312            1.0243        10.29
SOARPQ-shift0.7-np1                                    1_045.63        55.77     1_101.40       0.8120          1.0789            1.0467        10.29
SOARPQ-shift0.7-np2                                    1_045.63        72.72     1_118.35       0.8562          1.0433            1.0295        10.29
SOARPQ-shift0.7-np4                                    1_045.63       104.19     1_149.81       0.8666          1.0352            1.0259        10.29
SOARPQ-shift0.7-np7                                    1_045.63       154.28     1_199.91       0.8684          1.0326            1.0249        10.29
SOARPQ-shift0.7-np8                                    1_045.63       155.24     1_200.87       0.8688          1.0321            1.0246        10.29
SOARPQ-shift0.7-np12                                   1_045.63       213.48     1_259.10       0.8691          1.0313            1.0243        10.29
SOARPQ-orth1-np1                                       1_080.31        55.75     1_136.06       0.8140          1.0778            1.0441        10.29
SOARPQ-orth1-np2                                       1_080.31        72.98     1_153.29       0.8584          1.0413            1.0285        10.29
SOARPQ-orth1-np4                                       1_080.31       102.23     1_182.54       0.8672          1.0342            1.0254        10.29
SOARPQ-orth1-np7                                       1_080.31       144.32     1_224.63       0.8686          1.0322            1.0247        10.29
SOARPQ-orth1-np8                                       1_080.31       156.27     1_236.58       0.8689          1.0318            1.0244        10.29
SOARPQ-orth1-np12                                      1_080.31       202.32     1_282.63       0.8691          1.0312            1.0243        10.29
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Cosine (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        73.02     1_302.72     1_375.74       1.0000          1.0000            1.0000        97.85
IVFPQ-m32-nl111-np1                                      797.23        49.82       847.05       0.7656          1.1464            1.0636         6.21
IVFPQ-m64-nl111-np1                                      890.44        61.68       952.13       0.7732          1.1390            1.0537        11.21
SOARPQ-orth1-m32-nl111-np1                               921.25        59.66       980.91       0.8458          1.0693            1.0366         8.71
IVFPQ-m32-nl111-np2                                      797.23        60.88       858.11       0.8632          1.0458            1.0276         6.21
IVFPQ-m64-nl111-np2                                      890.44        85.25       975.69       0.8766          1.0377            1.0203        11.21
SOARPQ-orth1-m32-nl111-np2                               921.25        78.54       999.79       0.8754          1.0407            1.0261         8.71
IVFPQ-m32-nl111-np4                                      797.23        86.28       883.51       0.8824          1.0311            1.0231         6.21
IVFPQ-m64-nl111-np4                                      890.44       124.89     1_015.34       0.8976          1.0229            1.0164        11.21
SOARPQ-orth1-m32-nl111-np4                               921.25       113.18     1_034.43       0.8822          1.0330            1.0235         8.71
IVFPQ-m32-nl111-np5                                      797.23        96.98       894.21       0.8833          1.0306            1.0228         6.21
IVFPQ-m64-nl111-np5                                      890.44       144.61     1_035.05       0.8985          1.0224            1.0161        11.21
SOARPQ-orth1-m32-nl111-np5                               921.25       129.34     1_050.59       0.8829          1.0320            1.0232         8.71
IVFPQ-m32-nl111-np8                                      797.23       137.03       934.26       0.8837          1.0304            1.0227         6.21
IVFPQ-m64-nl111-np8                                      890.44       210.06     1_100.50       0.8991          1.0221            1.0160        11.21
SOARPQ-orth1-m32-nl111-np8                               921.25       178.63     1_099.88       0.8836          1.0308            1.0228         8.71
IVFPQ-m32-nl111-np10                                     797.23       165.62       962.85       0.8838          1.0304            1.0227         6.21
IVFPQ-m64-nl111-np10                                     890.44       249.17     1_139.61       0.8992          1.0221            1.0160        11.21
SOARPQ-orth1-m32-nl111-np10                              921.25       212.73     1_133.98       0.8838          1.0306            1.0227         8.71
IVFPQ-m32-nl158-np1                                      946.84        47.35       994.19       0.7548          1.1545            1.0732         7.77
IVFPQ-m64-nl158-np1                                    1_042.14        58.57     1_100.70       0.7599          1.1495            1.0669        14.24
SOARPQ-orth1-m32-nl158-np1                             1_106.68        55.56     1_162.24       0.8459          1.0754            1.0343        10.29
IVFPQ-m32-nl158-np2                                      946.84        58.18     1_005.02       0.8655          1.0455            1.0254         7.77
IVFPQ-m64-nl158-np2                                    1_042.14        75.97     1_118.11       0.8747          1.0401            1.0200        14.24
SOARPQ-orth1-m32-nl158-np2                             1_106.68        71.16     1_177.84       0.8830          1.0403            1.0229        10.29
IVFPQ-m32-nl158-np4                                      946.84        78.13     1_024.97       0.8931          1.0254            1.0186         7.77
IVFPQ-m64-nl158-np4                                    1_042.14       110.08     1_152.22       0.9032          1.0200            1.0142        14.24
SOARPQ-orth1-m32-nl158-np4                             1_106.68        99.99     1_206.67       0.8929          1.0294            1.0192        10.29
IVFPQ-m32-nl158-np7                                      946.84       110.43     1_057.27       0.8955          1.0241            1.0180         7.77
IVFPQ-m64-nl158-np7                                    1_042.14       172.14     1_214.27       0.9057          1.0188            1.0135        14.24
SOARPQ-orth1-m32-nl158-np7                             1_106.68       136.73     1_243.40       0.8951          1.0255            1.0182        10.29
IVFPQ-m32-nl158-np8                                      946.84       119.82     1_066.66       0.8956          1.0241            1.0180         7.77
IVFPQ-m64-nl158-np8                                    1_042.14       179.92     1_222.06       0.9059          1.0187            1.0134        14.24
SOARPQ-orth1-m32-nl158-np8                             1_106.68       154.34     1_261.02       0.8953          1.0250            1.0181        10.29
IVFPQ-m32-nl158-np12                                     946.84       159.23     1_106.07       0.8957          1.0241            1.0179         7.77
IVFPQ-m64-nl158-np12                                   1_042.14       253.48     1_295.61       0.9059          1.0187            1.0134        14.24
SOARPQ-orth1-m32-nl158-np12                            1_106.68       196.57     1_303.25       0.8956          1.0243            1.0180        10.29
IVFPQ-m32-nl223-np1                                      844.31        45.65       889.96       0.7294          1.1793            1.1017         9.93
IVFPQ-m64-nl223-np1                                      950.56        55.44     1_006.00       0.7345          1.1745            1.0950        18.43
SOARPQ-orth1-m32-nl223-np1                             1_038.83        51.61     1_090.43       0.8375          1.0792            1.0390        12.44
IVFPQ-m32-nl223-np2                                      844.31        53.03       897.34       0.8598          1.0505            1.0273         9.93
IVFPQ-m64-nl223-np2                                      950.56        67.67     1_018.24       0.8698          1.0453            1.0215        18.43
SOARPQ-orth1-m32-nl223-np2                             1_038.83        62.22     1_101.05       0.8844          1.0391            1.0216        12.44
IVFPQ-m32-nl223-np4                                      844.31        67.57       911.88       0.8955          1.0240            1.0173         9.93
IVFPQ-m64-nl223-np4                                      950.56        95.98     1_046.54       0.9083          1.0185            1.0126        18.43
SOARPQ-orth1-m32-nl223-np4                             1_038.83        81.85     1_120.68       0.8948          1.0289            1.0180        12.44
IVFPQ-m32-nl223-np8                                      844.31        99.86       944.16       0.8984          1.0224            1.0166         9.93
IVFPQ-m64-nl223-np8                                      950.56       145.02     1_095.58       0.9116          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np8                             1_038.83       116.92     1_155.74       0.8980          1.0237            1.0169        12.44
IVFPQ-m32-nl223-np11                                     844.31       115.89       960.20       0.8986          1.0223            1.0166         9.93
IVFPQ-m64-nl223-np11                                     950.56       176.80     1_127.36       0.9118          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np11                            1_038.83       146.87     1_185.70       0.8984          1.0228            1.0167        12.44
IVFPQ-m32-nl223-np14                                     844.31       144.41       988.72       0.8986          1.0223            1.0166         9.93
IVFPQ-m64-nl223-np14                                     950.56       221.76     1_172.33       0.9118          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np14                            1_038.83       179.42     1_218.25       0.8986          1.0225            1.0166        12.44
IVFPQ-m32-nl316-np1                                      963.07        48.49     1_011.56       0.7028          1.2100            1.1294        13.02
IVFPQ-m64-nl316-np1                                    1_162.58        63.96     1_226.54       0.7064          1.2057            1.1253        24.42
SOARPQ-orth1-m32-nl316-np1                             1_158.59        50.10     1_208.69       0.8276          1.0861            1.0428        15.56
IVFPQ-m32-nl316-np2                                      963.07        52.84     1_015.91       0.8497          1.0588            1.0299        13.02
IVFPQ-m64-nl316-np2                                    1_162.58        65.35     1_227.93       0.8576          1.0543            1.0245        24.42
SOARPQ-orth1-m32-nl316-np2                             1_158.59        59.25     1_217.84       0.8875          1.0362            1.0203        15.56
IVFPQ-m32-nl316-np4                                      963.07        63.29     1_026.36       0.8998          1.0219            1.0153        13.02
IVFPQ-m64-nl316-np4                                    1_162.58        86.47     1_249.05       0.9104          1.0175            1.0115        24.42
SOARPQ-orth1-m32-nl316-np4                             1_158.59        75.24     1_233.83       0.9009          1.0258            1.0159        15.56
IVFPQ-m32-nl316-np8                                      963.07        90.33     1_053.40       0.9045          1.0193            1.0143        13.02
IVFPQ-m64-nl316-np8                                    1_162.58       126.39     1_288.97       0.9154          1.0150            1.0105        24.42
SOARPQ-orth1-m32-nl316-np8                             1_158.59       101.05     1_259.64       0.9040          1.0211            1.0146        15.56
IVFPQ-m32-nl316-np15                                     963.07       126.36     1_089.43       0.9047          1.0192            1.0143        13.02
IVFPQ-m64-nl316-np15                                   1_162.58       200.31     1_362.89       0.9156          1.0149            1.0105        24.42
SOARPQ-orth1-m32-nl316-np15                            1_158.59       150.39     1_308.98       0.9046          1.0195            1.0143        15.56
IVFPQ-m32-nl316-np17                                     963.07       134.35     1_097.42       0.9047          1.0192            1.0143        13.02
IVFPQ-m64-nl316-np17                                   1_162.58       218.25     1_380.83       0.9156          1.0149            1.0105        24.42
SOARPQ-orth1-m32-nl316-np17                            1_158.59       167.67     1_326.26       0.9047          1.0193            1.0143        15.56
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
Exhaustive (query)                                        73.02     1_302.72     1_375.74       1.0000          1.0000            1.0000        97.85
SOARPQ-near-np1                                        1_089.21        56.27     1_145.47       0.8522          1.0645            1.0324        10.27
SOARPQ-near-np2                                        1_089.21        75.14     1_164.34       0.8856          1.0347            1.0219        10.27
SOARPQ-near-np4                                        1_089.21        96.93     1_186.14       0.8939          1.0269            1.0187        10.27
SOARPQ-near-np7                                        1_089.21       142.66     1_231.87       0.8955          1.0245            1.0181        10.27
SOARPQ-near-np8                                        1_089.21       150.75     1_239.96       0.8955          1.0243            1.0180        10.27
SOARPQ-near-np12                                       1_089.21       193.13     1_282.34       0.8957          1.0241            1.0179        10.27
SOARPQ-shift0.3-np1                                    1_086.79        55.58     1_142.37       0.8504          1.0685            1.0339        10.29
SOARPQ-shift0.3-np2                                    1_086.79        70.80     1_157.59       0.8839          1.0381            1.0227        10.29
SOARPQ-shift0.3-np4                                    1_086.79        97.82     1_184.61       0.8928          1.0287            1.0192        10.29
SOARPQ-shift0.3-np7                                    1_086.79       144.51     1_231.30       0.8951          1.0251            1.0182        10.29
SOARPQ-shift0.3-np8                                    1_086.79       153.25     1_240.03       0.8953          1.0247            1.0181        10.29
SOARPQ-shift0.3-np12                                   1_086.79       198.57     1_285.36       0.8956          1.0242            1.0180        10.29
SOARPQ-shift0.7-np1                                    1_075.46        55.95     1_131.41       0.8449          1.0770            1.0360        10.29
SOARPQ-shift0.7-np2                                    1_075.46        72.36     1_147.82       0.8806          1.0438            1.0238        10.29
SOARPQ-shift0.7-np4                                    1_075.46        99.41     1_174.87       0.8912          1.0318            1.0198        10.29
SOARPQ-shift0.7-np7                                    1_075.46       141.83     1_217.29       0.8946          1.0263            1.0184        10.29
SOARPQ-shift0.7-np8                                    1_075.46       151.97     1_227.43       0.8949          1.0256            1.0183        10.29
SOARPQ-shift0.7-np12                                   1_075.46       193.60     1_269.06       0.8956          1.0244            1.0180        10.29
SOARPQ-orth1-np1                                       1_130.87        55.78     1_186.65       0.8459          1.0754            1.0343        10.29
SOARPQ-orth1-np2                                       1_130.87        72.18     1_203.06       0.8830          1.0403            1.0229        10.29
SOARPQ-orth1-np4                                       1_130.87        98.75     1_229.62       0.8929          1.0294            1.0192        10.29
SOARPQ-orth1-np7                                       1_130.87       138.03     1_268.90       0.8951          1.0255            1.0182        10.29
SOARPQ-orth1-np8                                       1_130.87       153.82     1_284.69       0.8953          1.0250            1.0181        10.29
SOARPQ-orth1-np12                                      1_130.87       199.98     1_330.85       0.8956          1.0243            1.0180        10.29
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### SOAR-OPQ

<details>
<summary><b>SOAR-OPQ - Euclidean (Correlated, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.52     1_211.46     1_281.99       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   2_734.20        84.01     2_818.21       0.3599          1.0700            1.0689         7.46
IVFOPQ-m64-nl111-np1                                   3_070.06       104.43     3_174.50       0.4579          1.0469            1.0429        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         2_895.05        86.58     2_981.62       0.3494          1.1073            1.0710         9.95
IVFOPQ-m32-nl111-np2                                   2_734.20        89.80     2_824.00       0.3628          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np2                                   3_070.06       127.75     3_197.81       0.4645          1.0449            1.0419        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         2_895.05        95.97     2_991.01       0.3618          1.0698            1.0685         9.95
IVFOPQ-m32-nl111-np4                                   2_734.20       101.83     2_836.02       0.3630          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np4                                   3_070.06       135.22     3_205.29       0.4649          1.0448            1.0418        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         2_895.05       107.21     3_002.25       0.3630          1.0687            1.0682         9.95
IVFOPQ-m32-nl111-np5                                   2_734.20       107.86     2_842.06       0.3630          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np5                                   3_070.06       144.71     3_214.77       0.4649          1.0448            1.0418        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         2_895.05       112.59     3_007.64       0.3630          1.0687            1.0682         9.95
IVFOPQ-m32-nl111-np8                                   2_734.20       125.93     2_860.13       0.3630          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np8                                   3_070.06       172.04     3_242.10       0.4649          1.0448            1.0418        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         2_895.05       137.36     3_032.40       0.3630          1.0687            1.0682         9.95
IVFOPQ-m32-nl111-np10                                  2_734.20       128.03     2_862.23       0.3630          1.0687            1.0682         7.46
IVFOPQ-m64-nl111-np10                                  3_070.06       188.71     3_258.78       0.4649          1.0448            1.0418        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        2_895.05       148.99     3_044.03       0.3630          1.0687            1.0682         9.95
IVFOPQ-m32-nl158-np1                                   3_093.13        74.82     3_167.94       0.3622          1.0670            1.0676         9.27
IVFOPQ-m64-nl158-np1                                   3_464.61        91.77     3_556.38       0.4613          1.0452            1.0420        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_321.17        84.04     3_405.21       0.3388          1.1233            1.0713        11.76
IVFOPQ-m32-nl158-np2                                   3_093.13        86.33     3_179.45       0.3690          1.0645            1.0659         9.27
IVFOPQ-m64-nl158-np2                                   3_464.61       111.40     3_576.01       0.4755          1.0416            1.0398        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_321.17        91.52     3_412.69       0.3675          1.0672            1.0664        11.76
IVFOPQ-m32-nl158-np4                                   3_093.13        99.45     3_192.58       0.3695          1.0643            1.0658         9.27
IVFOPQ-m64-nl158-np4                                   3_464.61       131.50     3_596.10       0.4767          1.0414            1.0396        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_321.17        99.92     3_421.09       0.3694          1.0645            1.0659        11.76
IVFOPQ-m32-nl158-np7                                   3_093.13       110.45     3_203.58       0.3695          1.0643            1.0658         9.27
IVFOPQ-m64-nl158-np7                                   3_464.61       165.54     3_630.15       0.4768          1.0414            1.0396        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_321.17       118.63     3_439.79       0.3695          1.0643            1.0658        11.76
IVFOPQ-m32-nl158-np8                                   3_093.13       118.82     3_211.95       0.3695          1.0643            1.0658         9.27
IVFOPQ-m64-nl158-np8                                   3_464.61       162.72     3_627.33       0.4768          1.0414            1.0396        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_321.17       121.58     3_442.74       0.3695          1.0643            1.0658        11.76
IVFOPQ-m32-nl158-np12                                  3_093.13       135.28     3_228.41       0.3695          1.0643            1.0658         9.27
IVFOPQ-m64-nl158-np12                                  3_464.61       191.50     3_656.11       0.4768          1.0414            1.0396        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_321.17       141.13     3_462.30       0.3695          1.0643            1.0658        11.76
IVFOPQ-m32-nl223-np1                                   3_233.01        65.05     3_298.06       0.3636          1.0657            1.0659        11.43
IVFOPQ-m64-nl223-np1                                   3_596.00        75.77     3_671.77       0.4527          1.0457            1.0425        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_424.35        75.31     3_499.66       0.3388          1.1083            1.0710        13.92
IVFOPQ-m32-nl223-np2                                   3_233.01        76.20     3_309.20       0.3792          1.0607            1.0625        11.43
IVFOPQ-m64-nl223-np2                                   3_596.00        95.97     3_691.97       0.4857          1.0388            1.0376        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_424.35        84.10     3_508.46       0.3752          1.0635            1.0642        13.92
IVFOPQ-m32-nl223-np4                                   3_233.01        92.41     3_325.42       0.3813          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np4                                   3_596.00       119.64     3_715.64       0.4923          1.0378            1.0366        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_424.35        97.85     3_522.20       0.3804          1.0609            1.0622        13.92
IVFOPQ-m32-nl223-np8                                   3_233.01       118.74     3_351.75       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np8                                   3_596.00       160.23     3_756.23       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_424.35       113.44     3_537.79       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl223-np11                                  3_233.01       125.38     3_358.39       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np11                                  3_596.00       178.23     3_774.23       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_424.35       130.62     3_554.98       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl223-np14                                  3_233.01       137.94     3_370.95       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np14                                  3_596.00       201.42     3_797.42       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_424.35       137.10     3_561.46       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl316-np1                                   3_245.88        61.91     3_307.79       0.3641          1.0647            1.0652        15.02
IVFOPQ-m64-nl316-np1                                   3_674.24        70.87     3_745.11       0.4454          1.0455            1.0429        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         3_675.62        68.11     3_743.73       0.3369          1.1127            1.0691        17.52
IVFOPQ-m32-nl316-np2                                   3_245.88        71.06     3_316.94       0.3854          1.0581            1.0608        15.02
IVFOPQ-m64-nl316-np2                                   3_674.24        88.98     3_763.22       0.4876          1.0369            1.0368        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         3_675.62        78.10     3_753.72       0.3812          1.0609            1.0626        17.52
IVFOPQ-m32-nl316-np4                                   3_245.88        85.51     3_331.38       0.3905          1.0570            1.0595        15.02
IVFOPQ-m64-nl316-np4                                   3_674.24       108.82     3_783.06       0.5014          1.0349            1.0349        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         3_675.62        92.60     3_768.22       0.3874          1.0588            1.0605        17.52
IVFOPQ-m32-nl316-np8                                   3_245.88       107.25     3_353.13       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np8                                   3_674.24       147.64     3_821.89       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         3_675.62       112.35     3_787.97       0.3908          1.0571            1.0595        17.52
IVFOPQ-m32-nl316-np15                                  3_245.88       137.05     3_382.92       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np15                                  3_674.24       203.31     3_877.55       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        3_675.62       138.17     3_813.79       0.3910          1.0568            1.0594        17.52
IVFOPQ-m32-nl316-np17                                  3_245.88       142.39     3_388.27       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np17                                  3_674.24       214.19     3_888.43       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        3_675.62       142.96     3_818.58       0.3910          1.0568            1.0594        17.52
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
Exhaustive (query)                                        70.52     1_211.46     1_281.99       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_305.90        82.03     3_387.92       0.3401          1.1216            1.0712        11.76
SOAROPQ-near-np2                                       3_305.90        91.69     3_397.59       0.3679          1.0668            1.0663        11.76
SOAROPQ-near-np4                                       3_305.90        99.95     3_405.85       0.3694          1.0645            1.0659        11.76
SOAROPQ-near-np7                                       3_305.90       117.45     3_423.35       0.3695          1.0643            1.0658        11.76
SOAROPQ-near-np8                                       3_305.90       121.37     3_427.26       0.3695          1.0643            1.0658        11.76
SOAROPQ-near-np12                                      3_305.90       140.23     3_446.13       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.3-np1                                   3_351.95        84.12     3_436.07       0.3393          1.1227            1.0712        11.76
SOAROPQ-shift0.3-np2                                   3_351.95        94.55     3_446.50       0.3676          1.0671            1.0664        11.76
SOAROPQ-shift0.3-np4                                   3_351.95       103.19     3_455.14       0.3694          1.0645            1.0659        11.76
SOAROPQ-shift0.3-np7                                   3_351.95       118.28     3_470.23       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.3-np8                                   3_351.95       121.17     3_473.12       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.3-np12                                  3_351.95       141.02     3_492.97       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.7-np1                                   3_336.35        85.63     3_421.99       0.3386          1.1236            1.0714        11.76
SOAROPQ-shift0.7-np2                                   3_336.35        91.51     3_427.87       0.3674          1.0672            1.0664        11.76
SOAROPQ-shift0.7-np4                                   3_336.35       100.23     3_436.59       0.3694          1.0645            1.0659        11.76
SOAROPQ-shift0.7-np7                                   3_336.35       121.98     3_458.33       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.7-np8                                   3_336.35       121.01     3_457.36       0.3695          1.0643            1.0658        11.76
SOAROPQ-shift0.7-np12                                  3_336.35       140.88     3_477.23       0.3695          1.0643            1.0658        11.76
SOAROPQ-orth1-np1                                      3_406.71        84.38     3_491.08       0.3397          1.1228            1.0712        11.76
SOAROPQ-orth1-np2                                      3_406.71        90.63     3_497.33       0.3677          1.0670            1.0663        11.76
SOAROPQ-orth1-np4                                      3_406.71       101.38     3_508.09       0.3694          1.0645            1.0659        11.76
SOAROPQ-orth1-np7                                      3_406.71       118.06     3_524.77       0.3695          1.0643            1.0658        11.76
SOAROPQ-orth1-np8                                      3_406.71       122.03     3_528.74       0.3695          1.0643            1.0658        11.76
SOAROPQ-orth1-np12                                     3_406.71       142.81     3_549.52       0.3695          1.0643            1.0658        11.76
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Euclidean (LowRank, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.60     1_272.53     1_343.13       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   2_846.61        83.60     2_930.21       0.6633          1.0306            1.0248         7.46
IVFOPQ-m64-nl111-np1                                   3_223.12       103.60     3_326.72       0.7519          1.0179            1.0115        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         3_090.14        84.76     3_174.90       0.6701          1.0307            1.0246         9.95
IVFOPQ-m32-nl111-np2                                   2_846.61        86.23     2_932.83       0.6816          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np2                                   3_223.12       113.36     3_336.49       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         3_090.14        89.81     3_179.95       0.6813          1.0253            1.0238         9.95
IVFOPQ-m32-nl111-np4                                   2_846.61        97.66     2_944.27       0.6817          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np4                                   3_223.12       139.51     3_362.64       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         3_090.14       101.68     3_191.82       0.6817          1.0251            1.0237         9.95
IVFOPQ-m32-nl111-np5                                   2_846.61       101.80     2_948.41       0.6817          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np5                                   3_223.12       140.96     3_364.08       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         3_090.14       108.71     3_198.84       0.6817          1.0251            1.0237         9.95
IVFOPQ-m32-nl111-np8                                   2_846.61       119.87     2_966.48       0.6817          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np8                                   3_223.12       169.32     3_392.44       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         3_090.14       142.87     3_233.00       0.6817          1.0251            1.0237         9.95
IVFOPQ-m32-nl111-np10                                  2_846.61       126.40     2_973.01       0.6817          1.0251            1.0237         7.46
IVFOPQ-m64-nl111-np10                                  3_223.12       182.44     3_405.56       0.7742          1.0121            1.0109        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        3_090.14       154.17     3_244.31       0.6817          1.0251            1.0237         9.95
IVFOPQ-m32-nl158-np1                                   3_213.53        73.01     3_286.55       0.6009          1.0434            1.0325         9.27
IVFOPQ-m64-nl158-np1                                   3_567.64        92.04     3_659.68       0.6720          1.0313            1.0180        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_412.84        81.30     3_494.14       0.6626          1.0298            1.0258        11.76
IVFOPQ-m32-nl158-np2                                   3_213.53        85.91     3_299.44       0.6732          1.0265            1.0245         9.27
IVFOPQ-m64-nl158-np2                                   3_567.64       108.48     3_676.12       0.7628          1.0137            1.0113        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_412.84        88.83     3_501.67       0.6827          1.0249            1.0236        11.76
IVFOPQ-m32-nl158-np4                                   3_213.53        93.88     3_307.42       0.6846          1.0244            1.0233         9.27
IVFOPQ-m64-nl158-np4                                   3_567.64       127.06     3_694.70       0.7779          1.0116            1.0105        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_412.84        95.88     3_508.73       0.6851          1.0244            1.0233        11.76
IVFOPQ-m32-nl158-np7                                   3_213.53       107.79     3_321.33       0.6850          1.0244            1.0233         9.27
IVFOPQ-m64-nl158-np7                                   3_567.64       149.62     3_717.26       0.7785          1.0115            1.0104        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_412.84       110.77     3_523.61       0.6850          1.0244            1.0233        11.76
IVFOPQ-m32-nl158-np8                                   3_213.53       112.27     3_325.80       0.6850          1.0244            1.0233         9.27
IVFOPQ-m64-nl158-np8                                   3_567.64       160.76     3_728.40       0.7785          1.0115            1.0104        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_412.84       114.58     3_527.42       0.6850          1.0244            1.0233        11.76
IVFOPQ-m32-nl158-np12                                  3_213.53       130.26     3_343.79       0.6850          1.0244            1.0233         9.27
IVFOPQ-m64-nl158-np12                                  3_567.64       190.74     3_758.38       0.7785          1.0115            1.0104        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_412.84       152.51     3_565.35       0.6850          1.0244            1.0233        11.76
IVFOPQ-m32-nl223-np1                                   3_300.14        68.42     3_368.56       0.5148          1.0613            1.0521        11.43
IVFOPQ-m64-nl223-np1                                   3_680.21        81.12     3_761.33       0.5596          1.0502            1.0411        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_505.37        78.16     3_583.53       0.6279          1.0356            1.0312        13.92
IVFOPQ-m32-nl223-np2                                   3_300.14        77.84     3_377.98       0.6390          1.0326            1.0291        11.43
IVFOPQ-m64-nl223-np2                                   3_680.21       100.85     3_781.06       0.7154          1.0207            1.0158        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_505.37        85.51     3_590.88       0.6773          1.0259            1.0245        13.92
IVFOPQ-m32-nl223-np4                                   3_300.14        91.55     3_391.69       0.6861          1.0242            1.0230        11.43
IVFOPQ-m64-nl223-np4                                   3_680.21       129.25     3_809.46       0.7776          1.0119            1.0108        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_505.37        97.06     3_602.43       0.6903          1.0235            1.0224        13.92
IVFOPQ-m32-nl223-np8                                   3_300.14       109.86     3_410.00       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np8                                   3_680.21       154.56     3_834.77       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_505.37       111.13     3_616.50       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl223-np11                                  3_300.14       122.69     3_422.83       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np11                                  3_680.21       174.12     3_854.34       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_505.37       124.31     3_629.67       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl223-np14                                  3_300.14       133.22     3_433.36       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np14                                  3_680.21       195.35     3_875.56       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_505.37       132.22     3_637.58       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl316-np1                                   3_336.47        62.01     3_398.48       0.4112          1.0845            1.0784        15.02
IVFOPQ-m64-nl316-np1                                   3_709.49        69.35     3_778.83       0.4292          1.0746            1.0679        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         3_617.76        70.79     3_688.54       0.5461          1.0506            1.0474        17.52
IVFOPQ-m32-nl316-np2                                   3_336.47        70.56     3_407.03       0.5566          1.0475            1.0444        15.02
IVFOPQ-m64-nl316-np2                                   3_709.49        84.84     3_794.33       0.6052          1.0365            1.0329        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         3_617.76        78.91     3_696.66       0.6412          1.0320            1.0298        17.52
IVFOPQ-m32-nl316-np4                                   3_336.47        84.15     3_420.62       0.6579          1.0290            1.0271        15.02
IVFOPQ-m64-nl316-np4                                   3_709.49       110.13     3_819.61       0.7360          1.0174            1.0147        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         3_617.76        93.32     3_711.08       0.6857          1.0243            1.0229        17.52
IVFOPQ-m32-nl316-np8                                   3_336.47       105.19     3_441.66       0.6929          1.0231            1.0217        15.02
IVFOPQ-m64-nl316-np8                                   3_709.49       147.22     3_856.71       0.7821          1.0112            1.0102        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         3_617.76       109.84     3_727.60       0.6945          1.0228            1.0215        17.52
IVFOPQ-m32-nl316-np15                                  3_336.47       128.43     3_464.90       0.6949          1.0228            1.0215        15.02
IVFOPQ-m64-nl316-np15                                  3_709.49       194.86     3_904.35       0.7844          1.0109            1.0100        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        3_617.76       132.08     3_749.83       0.6949          1.0228            1.0215        17.52
IVFOPQ-m32-nl316-np17                                  3_336.47       138.87     3_475.34       0.6949          1.0228            1.0215        15.02
IVFOPQ-m64-nl316-np17                                  3_709.49       219.56     3_929.04       0.7844          1.0109            1.0100        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        3_617.76       140.79     3_758.54       0.6949          1.0228            1.0215        17.52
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
Exhaustive (query)                                        70.60     1_272.53     1_343.13       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_371.86        88.99     3_460.85       0.6614          1.0303            1.0259        11.76
SOAROPQ-near-np2                                       3_371.86        88.10     3_459.95       0.6828          1.0249            1.0236        11.76
SOAROPQ-near-np4                                       3_371.86        97.81     3_469.66       0.6851          1.0244            1.0233        11.76
SOAROPQ-near-np7                                       3_371.86       112.01     3_483.86       0.6850          1.0244            1.0233        11.76
SOAROPQ-near-np8                                       3_371.86       118.59     3_490.45       0.6850          1.0244            1.0233        11.76
SOAROPQ-near-np12                                      3_371.86       137.22     3_509.07       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.3-np1                                   3_403.74        81.38     3_485.13       0.6624          1.0299            1.0258        11.76
SOAROPQ-shift0.3-np2                                   3_403.74        88.00     3_491.74       0.6827          1.0249            1.0236        11.76
SOAROPQ-shift0.3-np4                                   3_403.74        98.54     3_502.28       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.3-np7                                   3_403.74       112.20     3_515.95       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.3-np8                                   3_403.74       116.68     3_520.42       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.3-np12                                  3_403.74       138.21     3_541.95       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.7-np1                                   3_379.36        81.23     3_460.59       0.6625          1.0298            1.0259        11.76
SOAROPQ-shift0.7-np2                                   3_379.36        92.02     3_471.38       0.6827          1.0249            1.0236        11.76
SOAROPQ-shift0.7-np4                                   3_379.36        96.04     3_475.40       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.7-np7                                   3_379.36       109.90     3_489.26       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.7-np8                                   3_379.36       115.79     3_495.15       0.6850          1.0244            1.0233        11.76
SOAROPQ-shift0.7-np12                                  3_379.36       144.22     3_523.58       0.6850          1.0244            1.0233        11.76
SOAROPQ-orth1-np1                                      3_435.56        82.59     3_518.16       0.6621          1.0299            1.0260        11.76
SOAROPQ-orth1-np2                                      3_435.56        90.19     3_525.76       0.6826          1.0249            1.0236        11.76
SOAROPQ-orth1-np4                                      3_435.56        97.19     3_532.76       0.6850          1.0244            1.0233        11.76
SOAROPQ-orth1-np7                                      3_435.56       111.46     3_547.02       0.6850          1.0244            1.0233        11.76
SOAROPQ-orth1-np8                                      3_435.56       114.47     3_550.03       0.6850          1.0244            1.0233        11.76
SOAROPQ-orth1-np12                                     3_435.56       139.29     3_574.85       0.6850          1.0244            1.0233        11.76
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Euclidean (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.81     1_306.50     1_375.32       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   2_899.79        65.14     2_964.93       0.7108          1.1808            1.0958         7.46
IVFOPQ-m64-nl111-np1                                   3_259.99        80.35     3_340.34       0.7147          1.1780            1.0933        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         3_033.05        75.73     3_108.78       0.8389          1.0602            1.0300         9.96
IVFOPQ-m32-nl111-np2                                   2_899.79        77.61     2_977.40       0.8467          1.0518            1.0256         7.46
IVFOPQ-m64-nl111-np2                                   3_259.99       101.39     3_361.38       0.8548          1.0486            1.0219        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         3_033.05       100.12     3_133.17       0.8841          1.0270            1.0175         9.96
IVFOPQ-m32-nl111-np4                                   2_899.79       109.66     3_009.45       0.8894          1.0225            1.0159         7.46
IVFOPQ-m64-nl111-np4                                   3_259.99       149.01     3_409.00       0.9004          1.0190            1.0125        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         3_033.05       150.38     3_183.43       0.8922          1.0214            1.0154         9.96
IVFOPQ-m32-nl111-np5                                   2_899.79       120.85     3_020.65       0.8921          1.0210            1.0154         7.46
IVFOPQ-m64-nl111-np5                                   3_259.99       173.55     3_433.54       0.9033          1.0175            1.0120        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         3_033.05       162.38     3_195.43       0.8928          1.0208            1.0153         9.96
IVFOPQ-m32-nl111-np8                                   2_899.79       165.57     3_065.36       0.8934          1.0202            1.0151         7.46
IVFOPQ-m64-nl111-np8                                   3_259.99       249.80     3_509.80       0.9049          1.0167            1.0117        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         3_033.05       215.59     3_248.64       0.8934          1.0203            1.0151         9.96
IVFOPQ-m32-nl111-np10                                  2_899.79       194.03     3_093.82       0.8935          1.0202            1.0150         7.46
IVFOPQ-m64-nl111-np10                                  3_259.99       293.92     3_553.91       0.9050          1.0167            1.0116        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        3_033.05       242.57     3_275.62       0.8935          1.0202            1.0150         9.96
IVFOPQ-m32-nl158-np1                                   3_207.45        60.23     3_267.69       0.7063          1.1823            1.1002         9.27
IVFOPQ-m64-nl158-np1                                   3_651.20        71.96     3_723.16       0.7095          1.1793            1.0982        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_417.11        71.63     3_488.74       0.8383          1.0603            1.0294        11.79
IVFOPQ-m32-nl158-np2                                   3_207.45        71.30     3_278.75       0.8499          1.0500            1.0244         9.27
IVFOPQ-m64-nl158-np2                                   3_651.20        89.70     3_740.90       0.8570          1.0470            1.0204        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_417.11        86.88     3_503.99       0.8896          1.0251            1.0157        11.79
IVFOPQ-m32-nl158-np4                                   3_207.45        92.92     3_300.37       0.8960          1.0201            1.0139         9.27
IVFOPQ-m64-nl158-np4                                   3_651.20       126.13     3_777.33       0.9055          1.0167            1.0109        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_417.11       119.70     3_536.80       0.8998          1.0188            1.0132        11.79
IVFOPQ-m32-nl158-np7                                   3_207.45       125.92     3_333.37       0.9010          1.0174            1.0128         9.27
IVFOPQ-m64-nl158-np7                                   3_651.20       180.65     3_831.85       0.9110          1.0140            1.0098        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_417.11       163.52     3_580.62       0.9011          1.0177            1.0128        11.79
IVFOPQ-m32-nl158-np8                                   3_207.45       135.88     3_343.34       0.9013          1.0173            1.0127         9.27
IVFOPQ-m64-nl158-np8                                   3_651.20       196.31     3_847.51       0.9112          1.0138            1.0098        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_417.11       172.13     3_589.24       0.9013          1.0175            1.0128        11.79
IVFOPQ-m32-nl158-np12                                  3_207.45       181.84     3_389.29       0.9015          1.0172            1.0126         9.27
IVFOPQ-m64-nl158-np12                                  3_651.20       265.03     3_916.23       0.9115          1.0137            1.0097        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_417.11       218.98     3_636.08       0.9015          1.0172            1.0127        11.79
IVFOPQ-m32-nl223-np1                                   3_311.36        64.29     3_375.65       0.6999          1.1824            1.1101        11.43
IVFOPQ-m64-nl223-np1                                   3_717.34        67.66     3_784.99       0.7028          1.1792            1.1075        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_517.96        65.62     3_583.58       0.8355          1.0643            1.0322        13.94
IVFOPQ-m32-nl223-np2                                   3_311.36        67.29     3_378.65       0.8479          1.0517            1.0252        11.43
IVFOPQ-m64-nl223-np2                                   3_717.34        84.39     3_801.72       0.8547          1.0483            1.0209        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_517.96        79.69     3_597.65       0.8928          1.0254            1.0149        13.94
IVFOPQ-m32-nl223-np4                                   3_311.36        82.14     3_393.50       0.9003          1.0190            1.0125        11.43
IVFOPQ-m64-nl223-np4                                   3_717.34       110.26     3_827.60       0.9096          1.0155            1.0096        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_517.96       101.24     3_619.20       0.9049          1.0181            1.0119        13.94
IVFOPQ-m32-nl223-np8                                   3_311.36       117.98     3_429.34       0.9076          1.0155            1.0110        11.43
IVFOPQ-m64-nl223-np8                                   3_717.34       164.94     3_882.28       0.9174          1.0119            1.0081        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_517.96       149.25     3_667.21       0.9075          1.0160            1.0111        13.94
IVFOPQ-m32-nl223-np11                                  3_311.36       141.92     3_453.28       0.9080          1.0153            1.0109        11.43
IVFOPQ-m64-nl223-np11                                  3_717.34       204.22     3_921.55       0.9179          1.0117            1.0080        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_517.96       177.74     3_695.70       0.9079          1.0156            1.0110        13.94
IVFOPQ-m32-nl223-np14                                  3_311.36       169.76     3_481.12       0.9081          1.0152            1.0109        11.43
IVFOPQ-m64-nl223-np14                                  3_717.34       248.31     3_965.65       0.9180          1.0116            1.0080        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_517.96       199.34     3_717.31       0.9081          1.0154            1.0109        13.94
IVFOPQ-m32-nl316-np1                                   3_348.16        59.31     3_407.47       0.6802          1.1986            1.1335        15.02
IVFOPQ-m64-nl316-np1                                   3_778.75        67.00     3_845.75       0.6816          1.1968            1.1316        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         3_591.36        64.66     3_656.02       0.8253          1.0714            1.0362        17.57
IVFOPQ-m32-nl316-np2                                   3_348.16        72.16     3_420.32       0.8395          1.0575            1.0274        15.02
IVFOPQ-m64-nl316-np2                                   3_778.75        82.43     3_861.18       0.8437          1.0555            1.0255        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         3_591.36        80.21     3_671.57       0.8947          1.0260            1.0140        17.57
IVFOPQ-m32-nl316-np4                                   3_348.16        79.55     3_427.71       0.9044          1.0178            1.0110        15.02
IVFOPQ-m64-nl316-np4                                   3_778.75       101.12     3_879.88       0.9109          1.0157            1.0090        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         3_591.36        91.69     3_683.05       0.9104          1.0168            1.0101        17.57
IVFOPQ-m32-nl316-np8                                   3_348.16       105.52     3_453.68       0.9143          1.0131            1.0090        15.02
IVFOPQ-m64-nl316-np8                                   3_778.75       146.03     3_924.78       0.9211          1.0108            1.0073        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         3_591.36       126.49     3_717.85       0.9140          1.0139            1.0092        17.57
IVFOPQ-m32-nl316-np15                                  3_348.16       160.99     3_509.15       0.9150          1.0128            1.0089        15.02
IVFOPQ-m64-nl316-np15                                  3_778.75       228.91     4_007.66       0.9219          1.0105            1.0071        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        3_591.36       182.53     3_773.89       0.9149          1.0129            1.0089        17.57
IVFOPQ-m32-nl316-np17                                  3_348.16       163.41     3_511.57       0.9150          1.0128            1.0089        15.02
IVFOPQ-m64-nl316-np17                                  3_778.75       243.56     4_022.31       0.9219          1.0105            1.0071        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        3_591.36       198.30     3_789.66       0.9150          1.0129            1.0089        17.57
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
Exhaustive (query)                                        68.81     1_306.50     1_375.32       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_373.25        70.40     3_443.65       0.8364          1.0630            1.0279        11.79
SOAROPQ-near-np2                                       3_373.25        88.15     3_461.40       0.8905          1.0243            1.0153        11.79
SOAROPQ-near-np4                                       3_373.25       124.47     3_497.72       0.9004          1.0182            1.0131        11.79
SOAROPQ-near-np7                                       3_373.25       162.07     3_535.32       0.9013          1.0174            1.0128        11.79
SOAROPQ-near-np8                                       3_373.25       172.09     3_545.34       0.9014          1.0173            1.0127        11.79
SOAROPQ-near-np12                                      3_373.25       219.70     3_592.95       0.9015          1.0172            1.0127        11.79
SOAROPQ-shift0.3-np1                                   3_406.05        71.27     3_477.32       0.8406          1.0586            1.0282        11.79
SOAROPQ-shift0.3-np2                                   3_406.05        88.86     3_494.91       0.8906          1.0243            1.0154        11.79
SOAROPQ-shift0.3-np4                                   3_406.05       119.80     3_525.85       0.9000          1.0185            1.0132        11.79
SOAROPQ-shift0.3-np7                                   3_406.05       160.56     3_566.60       0.9012          1.0175            1.0128        11.79
SOAROPQ-shift0.3-np8                                   3_406.05       177.79     3_583.84       0.9013          1.0174            1.0127        11.79
SOAROPQ-shift0.3-np12                                  3_406.05       222.22     3_628.26       0.9015          1.0172            1.0127        11.79
SOAROPQ-shift0.7-np1                                   3_391.72        70.85     3_462.57       0.8354          1.0629            1.0307        11.79
SOAROPQ-shift0.7-np2                                   3_391.72        87.52     3_479.24       0.8886          1.0260            1.0160        11.79
SOAROPQ-shift0.7-np4                                   3_391.72       119.66     3_511.38       0.8995          1.0191            1.0133        11.79
SOAROPQ-shift0.7-np7                                   3_391.72       159.07     3_550.79       0.9010          1.0178            1.0129        11.79
SOAROPQ-shift0.7-np8                                   3_391.72       172.76     3_564.48       0.9012          1.0176            1.0128        11.79
SOAROPQ-shift0.7-np12                                  3_391.72       221.51     3_613.22       0.9015          1.0172            1.0127        11.79
SOAROPQ-orth1-np1                                      3_456.23        70.79     3_527.02       0.8374          1.0621            1.0285        11.79
SOAROPQ-orth1-np2                                      3_456.23        94.37     3_550.60       0.8900          1.0248            1.0154        11.79
SOAROPQ-orth1-np4                                      3_456.23       121.67     3_577.89       0.9000          1.0186            1.0131        11.79
SOAROPQ-orth1-np7                                      3_456.23       160.13     3_616.36       0.9012          1.0176            1.0128        11.79
SOAROPQ-orth1-np8                                      3_456.23       181.72     3_637.95       0.9013          1.0175            1.0128        11.79
SOAROPQ-orth1-np12                                     3_456.23       220.30     3_676.53       0.9015          1.0172            1.0127        11.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Cosine (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-12-g175648b), run on 2026-12-03
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        75.73     1_298.54     1_374.27       1.0000          1.0000            1.0000        97.85
IVFOPQ-m32-nl111-np1                                   3_005.53        62.18     3_067.71       0.7747          1.1390            1.0539         7.46
IVFOPQ-m64-nl111-np1                                   3_297.85        73.52     3_371.37       0.7778          1.1357            1.0498        12.46
SOAROPQ-orth1-m32-nl111-np1                            3_155.64        72.03     3_227.67       0.8622          1.0564            1.0265         9.96
IVFOPQ-m32-nl111-np2                                   3_005.53        77.34     3_082.87       0.8792          1.0372            1.0196         7.46
IVFOPQ-m64-nl111-np2                                   3_297.85        95.53     3_393.38       0.8848          1.0339            1.0168        12.46
SOAROPQ-orth1-m32-nl111-np2                            3_155.64        92.21     3_247.85       0.8943          1.0287            1.0173         9.96
IVFOPQ-m32-nl111-np4                                   3_005.53        98.59     3_104.12       0.9006          1.0223            1.0155         7.46
IVFOPQ-m64-nl111-np4                                   3_297.85       146.84     3_444.70       0.9071          1.0189            1.0130        12.46
SOAROPQ-orth1-m32-nl111-np4                            3_155.64       126.98     3_282.62       0.9008          1.0232            1.0156         9.96
IVFOPQ-m32-nl111-np5                                   3_005.53       113.33     3_118.86       0.9015          1.0218            1.0153         7.46
IVFOPQ-m64-nl111-np5                                   3_297.85       159.77     3_457.63       0.9081          1.0184            1.0127        12.46
SOAROPQ-orth1-m32-nl111-np5                            3_155.64       142.53     3_298.18       0.9014          1.0226            1.0154         9.96
IVFOPQ-m32-nl111-np8                                   3_005.53       151.01     3_156.54       0.9020          1.0216            1.0151         7.46
IVFOPQ-m64-nl111-np8                                   3_297.85       230.30     3_528.15       0.9088          1.0181            1.0125        12.46
SOAROPQ-orth1-m32-nl111-np8                            3_155.64       193.40     3_349.04       0.9019          1.0218            1.0151         9.96
IVFOPQ-m32-nl111-np10                                  3_005.53       171.87     3_177.40       0.9021          1.0216            1.0151         7.46
IVFOPQ-m64-nl111-np10                                  3_297.85       268.82     3_566.67       0.9089          1.0181            1.0125        12.46
SOAROPQ-orth1-m32-nl111-np10                           3_155.64       219.07     3_374.71       0.9020          1.0217            1.0151         9.96
IVFOPQ-m32-nl158-np1                                   3_287.33        62.64     3_349.97       0.7615          1.1488            1.0665         9.27
IVFOPQ-m64-nl158-np1                                   3_632.86        73.89     3_706.75       0.7638          1.1465            1.0637        15.74
SOAROPQ-orth1-m32-nl158-np1                            3_534.18        68.41     3_602.59       0.8579          1.0630            1.0259        11.79
IVFOPQ-m32-nl158-np2                                   3_287.33        69.81     3_357.14       0.8775          1.0392            1.0188         9.27
IVFOPQ-m64-nl158-np2                                   3_632.86        87.21     3_720.07       0.8819          1.0371            1.0168        15.74
SOAROPQ-orth1-m32-nl158-np2                            3_534.18        83.88     3_618.06       0.8982          1.0286            1.0155        11.79
IVFOPQ-m32-nl158-np4                                   3_287.33        92.15     3_379.48       0.9071          1.0189            1.0130         9.27
IVFOPQ-m64-nl158-np4                                   3_632.86       125.12     3_757.98       0.9119          1.0171            1.0115        15.74
SOAROPQ-orth1-m32-nl158-np4                            3_534.18       113.97     3_648.15       0.9077          1.0205            1.0131        11.79
IVFOPQ-m32-nl158-np7                                   3_287.33       122.62     3_409.95       0.9096          1.0176            1.0124         9.27
IVFOPQ-m64-nl158-np7                                   3_632.86       178.34     3_811.20       0.9145          1.0158            1.0109        15.74
SOAROPQ-orth1-m32-nl158-np7                            3_534.18       154.92     3_689.09       0.9094          1.0183            1.0125        11.79
IVFOPQ-m32-nl158-np8                                   3_287.33       135.50     3_422.83       0.9098          1.0175            1.0124         9.27
IVFOPQ-m64-nl158-np8                                   3_632.86       193.42     3_826.29       0.9147          1.0157            1.0108        15.74
SOAROPQ-orth1-m32-nl158-np8                            3_534.18       164.77     3_698.95       0.9095          1.0181            1.0125        11.79
IVFOPQ-m32-nl158-np12                                  3_287.33       178.20     3_465.53       0.9098          1.0175            1.0124         9.27
IVFOPQ-m64-nl158-np12                                  3_632.86       262.01     3_894.88       0.9147          1.0157            1.0108        15.74
SOAROPQ-orth1-m32-nl158-np12                           3_534.18       211.93     3_746.10       0.9098          1.0176            1.0124        11.79
IVFOPQ-m32-nl223-np1                                   3_336.19        59.14     3_395.33       0.7350          1.1743            1.0954        11.43
IVFOPQ-m64-nl223-np1                                   3_708.12        67.68     3_775.80       0.7371          1.1717            1.0929        19.93
SOAROPQ-orth1-m32-nl223-np1                            3_574.72        63.54     3_638.26       0.8488          1.0698            1.0308        13.94
IVFOPQ-m32-nl223-np2                                   3_336.19        69.18     3_405.37       0.8710          1.0451            1.0209        11.43
IVFOPQ-m64-nl223-np2                                   3_708.12        80.29     3_788.41       0.8752          1.0426            1.0184        19.93
SOAROPQ-orth1-m32-nl223-np2                            3_574.72        75.08     3_649.80       0.8987          1.0296            1.0151        13.94
IVFOPQ-m32-nl223-np4                                   3_336.19        80.27     3_416.46       0.9096          1.0183            1.0120        11.43
IVFOPQ-m64-nl223-np4                                   3_708.12       108.27     3_816.39       0.9156          1.0157            1.0102        19.93
SOAROPQ-orth1-m32-nl223-np4                            3_574.72        92.47     3_667.19       0.9099          1.0206            1.0123        13.94
IVFOPQ-m32-nl223-np8                                   3_336.19       120.47     3_456.66       0.9129          1.0166            1.0113        11.43
IVFOPQ-m64-nl223-np8                                   3_708.12       168.00     3_876.12       0.9193          1.0140            1.0094        19.93
SOAROPQ-orth1-m32-nl223-np8                            3_574.72       135.41     3_710.14       0.9126          1.0174            1.0115        13.94
IVFOPQ-m32-nl223-np11                                  3_336.19       133.34     3_469.53       0.9131          1.0165            1.0113        11.43
IVFOPQ-m64-nl223-np11                                  3_708.12       203.68     3_911.79       0.9194          1.0140            1.0093        19.93
SOAROPQ-orth1-m32-nl223-np11                           3_574.72       166.35     3_741.07       0.9130          1.0168            1.0113        13.94
IVFOPQ-m32-nl223-np14                                  3_336.19       157.88     3_494.08       0.9131          1.0165            1.0113        11.43
IVFOPQ-m64-nl223-np14                                  3_708.12       250.20     3_958.32       0.9194          1.0140            1.0093        19.93
SOAROPQ-orth1-m32-nl223-np14                           3_574.72       193.21     3_767.93       0.9131          1.0166            1.0113        13.94
IVFOPQ-m32-nl316-np1                                   3_710.50        66.35     3_776.85       0.7069          1.2052            1.1249        15.02
IVFOPQ-m64-nl316-np1                                   4_032.60        67.94     4_100.54       0.7085          1.2033            1.1226        26.42
SOAROPQ-orth1-m32-nl316-np1                            4_187.90        64.28     4_252.18       0.8365          1.0789            1.0355        17.57
IVFOPQ-m32-nl316-np2                                   3_710.50        65.15     3_775.64       0.8592          1.0540            1.0239        15.02
IVFOPQ-m64-nl316-np2                                   4_032.60        79.29     4_111.89       0.8628          1.0520            1.0215        26.42
SOAROPQ-orth1-m32-nl316-np2                            4_187.90        73.21     4_261.11       0.9007          1.0281            1.0144        17.57
IVFOPQ-m32-nl316-np4                                   3_710.50        76.82     3_787.32       0.9127          1.0170            1.0107        15.02
IVFOPQ-m64-nl316-np4                                   4_032.60        98.67     4_131.27       0.9183          1.0150            1.0089        26.42
SOAROPQ-orth1-m32-nl316-np4                            4_187.90        94.75     4_282.65       0.9147          1.0182            1.0106        17.57
IVFOPQ-m32-nl316-np8                                   3_710.50        98.36     3_808.85       0.9177          1.0143            1.0097        15.02
IVFOPQ-m64-nl316-np8                                   4_032.60       138.20     4_170.81       0.9240          1.0122            1.0078        26.42
SOAROPQ-orth1-m32-nl316-np8                            4_187.90       121.83     4_309.73       0.9175          1.0151            1.0099        17.57
IVFOPQ-m32-nl316-np15                                  3_710.50       143.13     3_853.63       0.9181          1.0142            1.0096        15.02
IVFOPQ-m64-nl316-np15                                  4_032.60       213.21     4_245.81       0.9244          1.0121            1.0077        26.42
SOAROPQ-orth1-m32-nl316-np15                           4_187.90       169.50     4_357.40       0.9180          1.0142            1.0097        17.57
IVFOPQ-m32-nl316-np17                                  3_710.50       151.79     3_862.28       0.9181          1.0141            1.0096        15.02
IVFOPQ-m64-nl316-np17                                  4_032.60       232.78     4_265.38       0.9244          1.0121            1.0077        26.42
SOAROPQ-orth1-m32-nl316-np17                           4_187.90       183.90     4_371.80       0.9180          1.0142            1.0096        17.57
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
Exhaustive (query)                                        75.73     1_298.54     1_374.27       1.0000          1.0000            1.0000        97.85
SOAROPQ-near-np1                                       3_487.28        68.62     3_555.90       0.8640          1.0547            1.0244        11.77
SOAROPQ-near-np2                                       3_487.28        83.96     3_571.23       0.9004          1.0253            1.0151        11.77
SOAROPQ-near-np4                                       3_487.28       116.86     3_604.14       0.9084          1.0190            1.0128        11.77
SOAROPQ-near-np7                                       3_487.28       154.78     3_642.06       0.9096          1.0177            1.0124        11.77
SOAROPQ-near-np8                                       3_487.28       170.66     3_657.93       0.9097          1.0176            1.0124        11.77
SOAROPQ-near-np12                                      3_487.28       220.15     3_707.43       0.9098          1.0175            1.0124        11.77
SOAROPQ-shift0.3-np1                                   3_467.19        69.97     3_537.16       0.8627          1.0570            1.0257        11.79
SOAROPQ-shift0.3-np2                                   3_467.19        92.36     3_559.55       0.8989          1.0272            1.0155        11.79
SOAROPQ-shift0.3-np4                                   3_467.19       113.16     3_580.35       0.9075          1.0202            1.0131        11.79
SOAROPQ-shift0.3-np7                                   3_467.19       154.40     3_621.60       0.9094          1.0181            1.0125        11.79
SOAROPQ-shift0.3-np8                                   3_467.19       170.43     3_637.62       0.9095          1.0179            1.0125        11.79
SOAROPQ-shift0.3-np12                                  3_467.19       207.74     3_674.93       0.9098          1.0176            1.0124        11.79
SOAROPQ-shift0.7-np1                                   3_468.13        69.20     3_537.34       0.8573          1.0641            1.0271        11.79
SOAROPQ-shift0.7-np2                                   3_468.13        84.22     3_552.35       0.8958          1.0315            1.0162        11.79
SOAROPQ-shift0.7-np4                                   3_468.13       114.75     3_582.89       0.9060          1.0224            1.0135        11.79
SOAROPQ-shift0.7-np7                                   3_468.13       152.53     3_620.67       0.9089          1.0192            1.0127        11.79
SOAROPQ-shift0.7-np8                                   3_468.13       171.84     3_639.98       0.9092          1.0187            1.0126        11.79
SOAROPQ-shift0.7-np12                                  3_468.13       208.21     3_676.34       0.9097          1.0177            1.0124        11.79
SOAROPQ-orth1-np1                                      3_528.33        69.42     3_597.75       0.8579          1.0630            1.0259        11.79
SOAROPQ-orth1-np2                                      3_528.33        83.23     3_611.56       0.8982          1.0286            1.0155        11.79
SOAROPQ-orth1-np4                                      3_528.33       110.78     3_639.11       0.9077          1.0205            1.0131        11.79
SOAROPQ-orth1-np7                                      3_528.33       151.95     3_680.28       0.9094          1.0183            1.0125        11.79
SOAROPQ-orth1-np8                                      3_528.33       161.53     3_689.86       0.9095          1.0181            1.0125        11.79
SOAROPQ-orth1-np12                                     3_528.33       210.79     3_739.12       0.9098          1.0176            1.0124        11.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
