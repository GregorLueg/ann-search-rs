## Binarised indices benchmarks and parameter

Binarised indices push the compression to (roughly) bits. Three consequences:

1. The index footprint collapses.
2. Queries usually get faster, because bitwise operations are cheap on modern
   CPUs.
3. Without re-ranking the top candidates, recall drops hard. Less so for RaBitQ,
   and for TurboQuant it depends on the data.

The two graph indices split on that first point. The quantised graph (QG)
spends its bits on locality rather than on compression and comes out *larger*
than the raw vectors, so read it as a speed structure that happens to use
RaBitQ codes. HNSW-RaBitQ goes the other way and drops the vectors entirely.
Both live in their own section below.

The benchmarks below show both, with and without re-ranking. For the simple
binary versions use:

```bash
cargo run --example gridsearch_binary --release --features binary -- --dim 512 --n-samples 50000 --data embedding
```

For RaBitQ:

```bash
cargo run --example gridsearch_rabitq --release --features binary -- --dim 512 --n-samples 50000 --data embedding
```

For the two RaBitQ graph indices, which need both feature flags:

```bash
cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --dim 512 --n-samples 50000 --data embedding
```

For TurboQuantisation

```bash
cargo run --example gridsearch_tq --release --features binary -- --dim 512 --n-samples 50000 --data embedding
```

For SAQ, whose example also covers its graph index and so needs both flags:

```bash
cargo run --example gridsearch_saq --release --features binary,quantised -- --dim 512 --n-samples 50000 --data embedding
```

As with the other benchmarks: index build, query against a 10% subsample with
noise added, and full self-kNN generation, plus the in-memory index size. These
runs use `"correlated"`, `"lowrank"` and `"embedding"` at higher dimensionality
with fewer samples, since that is where binarisation belongs.

**On the distance-ratio column.** A binarised index reports an approximate
distance, not the distance. Every ratio here is recomputed in `f32` from the
original vectors against the neighbours the index returned, so it measures
retrieval quality alone and the re-ranked and non-re-ranked rows sit on the same
footing.

## Table of Contents

- [Binarisation](#binary-ivf-and-exhaustive)
- [RaBitQ](#rabitq-ivf-and-exhaustive)
- [RaBitQ graphs](#rabitq-graphs-qg-and-hnsw-rabitq)
  - [Quantised graph](#quantised-graph-qg)
  - [HNSW-RaBitQ](#hnsw-rabitq)
- [TurboQuant](#turboquant-ivf-and-exhaustive)
- [SAQ](#saq-exhaustive-ivf-and-hnsw-saq)

### <u>Binary (IVF and exhaustive)</u>

Three binarisations are offered in this crate:

- **SimHash**: Projects vectors onto random hyperplanes and encodes the sign of
  each projection as a bit. The random planes are orthogonalised to improve
  coverage of the vector space. The training data is only used to fit a
  per-feature mean: the hyperplanes pass through the origin, so on data sitting
  far from it every bit would otherwise land on the same side of every plane.
- **PCA Hashing**: Fits PCA on the (centred) training data and takes the sign of
  each point's score on a principal component as a bit. Only the leading
  components that cumulatively explain 90% of the variance are kept, and that
  count is capped at a sixteenth of the bit budget. The retained block is then
  rotated by ITQ (Gong and Lazebnik, "Iterative Quantization: A Procrustean
  Approach to Learning Binary Codes", CVPR 2011), which spreads variance evenly
  across those bits: raw PCA loadings pile nearly all of it into the first few
  components, leaving the trailing sign bits decided by rounding noise while
  they still count for a full unit of Hamming distance.

  Every bit past the retained block is a random orthogonal hyperplane, and that
  padding is the normal case rather than an edge case. At 512 bits at most 32
  are PCA bits, whatever the dimensionality. The cap is deliberate: past the
  genuinely structured directions a random hyperplane beats a PCA one, because
  it preserves angular distance by construction and a low-variance loading does
  not.

  More expensive to build than SimHash. Whether the data-adapted bits actually
  buy recall depends on the spectrum, so read it off the tables below rather
  than assuming they do.
- **Sign-based**: Simply encodes the sign of each embedding dimension directly
  as a bit, meaning `n_bits` is fixed to the number of dimensions.
  Straightforward but only sensible for high-dimensional data; at low
  dimensionality the recall degrades dramatically. Codes live in one global
  frame, on the IVF index too, so Hamming distances compare across Voronoi
  cells and widening `nprobe` can only add candidates.

These indices can keep the original vectors in a `VecStore` on disk for
re-ranking. Recommended if you want the recall to stay usable. Their home ground
is very high-dimensional data where memory is the binding constraint.

**Tunable parameters *(general)*:**

- *n_bits*: How many bits to encode each vector into. More bits, better recall,
  bigger index. For `"pca"` it also sets how many principal components can be
  spent, since the retained count is capped at `n_bits / 16`. The grid runs
  `256` and `512`, plus `1024` past 128 dimensions, each with `"random"` and
  `"pca"`. `"sign"` ignores the value and always emits `dim` bits, so it gets
  one row rather than a sweep.
- *binarisation_init*: Three options are provided in the crate. `"random"` for
  random planes that are subsequently orthogonalised, `"pca"` to identify axes
  of maximum variation, or `"sign"` to just use the sign of the respective
  embedding dimensions. In that last case
  `n_bits` is set automatically to `n_dim`. Sign-based only really makes sense
  if you have a lot of dimensions; otherwise the performance is not great (at
  all). Unrecognised strings print a warning and fall back to `"random"`, so
  watch the spelling: `"random_projections"`, `"pca_hashing"` and `"sign_based"`
  are the accepted long forms, and `"signed"` is not one of them.
- *reranking_factor*: Hamming distance picks the candidates, then the on-disk
  vectors are loaded and the candidates re-scored exactly. The factor is how
  many more than `k` get re-scored, so `10` means `10 * k` vectors. More
  candidates, better recall. Default `20`; the grid runs `10` and `20`, plus a
  `no_rr` row with no re-ranking at all.

**Tunable parameters *(IVF-specific)*:**

- *Number of lists (nl)*: Number of k-means clusters, `sqrt(n)` as a default.
  The grid runs `sqrt(n/2)`, `sqrt(n)` and `sqrt(2n)`.
- *Number of probes (np)*: `sqrt(nlist)`, `sqrt(2 * nlist)` and 5% of `nlist`,
  deduplicated.

Self queries run with `reranking_factor = 10`, the IVF ones at
`np = sqrt(nlist)`.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.12       707.08       740.21       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.12     2_243.22     2_276.35       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 70.24       239.18       309.42       0.1199          1.4617            1.4199         1.78
ExhaustiveBinary-256-random-rf10 (query)                  70.24       349.87       420.11       0.3411          1.0941            1.0814         1.78
ExhaustiveBinary-256-random-rf20 (query)                  70.24       451.99       522.23       0.4467          1.0571            1.0475         1.78
ExhaustiveBinary-256-random (self)                        70.24     1_139.75     1_209.99       0.3454          1.0895            1.0798         1.78
ExhaustiveBinary-256-pca_no_rr (query)                   104.00       238.99       342.98       0.1153          1.4748            1.4212         1.78
ExhaustiveBinary-256-pca-rf10 (query)                    104.00       346.67       450.67       0.3323          1.1029            1.0834         1.78
ExhaustiveBinary-256-pca-rf20 (query)                    104.00       456.35       560.34       0.4387          1.0631            1.0485         1.78
ExhaustiveBinary-256-pca (self)                          104.00     1_129.41     1_233.41       0.3391          1.0957            1.0813         1.78
ExhaustiveBinary-512-random_no_rr (query)                229.26       352.33       581.59       0.1588          1.3547            1.3300         3.55
ExhaustiveBinary-512-random-rf10 (query)                 229.26       470.48       699.74       0.3786          1.0692            1.0677         3.55
ExhaustiveBinary-512-random-rf20 (query)                 229.26       581.85       811.11       0.4874          1.0424            1.0395         3.55
ExhaustiveBinary-512-random (self)                       229.26     1_529.10     1_758.36       0.3805          1.0675            1.0675         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   117.78       353.00       470.78       0.1564          1.3535            1.3265         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    117.78       472.35       590.13       0.3789          1.0710            1.0663         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    117.78       583.24       701.03       0.4903          1.0433            1.0387         3.55
ExhaustiveBinary-512-pca (self)                          117.78     1_530.30     1_648.08       0.3823          1.0678            1.0665         3.55
ExhaustiveBinary-1024-random_no_rr (query)               117.35       500.67       618.01       0.1929          1.2764            1.2696         7.10
ExhaustiveBinary-1024-random-rf10 (query)                117.35       634.28       751.63       0.4214          1.0550            1.0552         7.10
ExhaustiveBinary-1024-random-rf20 (query)                117.35       745.87       863.22       0.5434          1.0327            1.0308         7.10
ExhaustiveBinary-1024-random (self)                      117.35     2_045.70     2_163.04       0.4232          1.0547            1.0552         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  149.90       500.51       650.41       0.1921          1.2733            1.2652         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   149.90       626.43       776.33       0.4226          1.0546            1.0544         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   149.90       797.08       946.98       0.5443          1.0326            1.0305         7.10
ExhaustiveBinary-1024-pca (self)                         149.90     2_048.97     2_198.87       0.4236          1.0546            1.0548         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   40.87       429.04       469.91       0.1211          1.4987            1.4523         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    40.87       461.37       502.24       0.3284          1.1039            1.0884         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    40.87       706.90       747.77       0.4385          1.0624            1.0494         1.53
ExhaustiveBinary-256-sign (self)                          40.87     1_526.52     1_567.39       0.3334          1.0988            1.0859         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              252.96        51.26       304.21       0.1295          1.4040            1.3634         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             252.96        55.92       308.87       0.1295          1.4040            1.3634         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             252.96        56.57       309.52       0.1295          1.4040            1.3634         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             252.96        97.88       350.83       0.3669          1.0780            1.0703         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             252.96       151.39       404.35       0.4763          1.0477            1.0412         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            252.96        96.90       349.86       0.3669          1.0780            1.0703         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            252.96       151.05       404.01       0.4763          1.0477            1.0412         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            252.96       100.11       353.06       0.3669          1.0780            1.0703         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            252.96       153.96       406.92       0.4763          1.0477            1.0412         1.93
IVF-Binary-256-nl158-random (self)                       252.96       210.83       463.78       0.3716          1.0736            1.0691         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             195.03        45.41       240.43       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             195.03        47.20       242.23       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             195.03        51.40       246.42       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            195.03        98.76       293.79       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            195.03       154.06       349.09       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            195.03        99.00       294.03       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            195.03       153.24       348.27       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            195.03       102.24       297.27       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            195.03       158.69       353.71       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-random (self)                       195.03       219.52       414.55       0.3927          1.0646            1.0619         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             220.86        48.57       269.43       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             220.86        49.58       270.44       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             220.86        54.13       274.99       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            220.86       102.06       322.93       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            220.86       152.92       373.78       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            220.86       101.28       322.14       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            220.86       153.63       374.49       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            220.86       104.14       325.00       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            220.86       167.30       388.16       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-random (self)                       220.86       230.86       451.72       0.4082          1.0595            1.0572         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 285.77        50.77       336.54       0.1257          1.4100            1.3677         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                285.77        45.77       331.55       0.1257          1.4100            1.3677         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                285.77        46.57       332.34       0.1257          1.4100            1.3677         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                285.77        96.75       382.52       0.3611          1.0855            1.0711         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                285.77       147.61       433.39       0.4750          1.0512            1.0412         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               285.77        94.80       380.57       0.3611          1.0855            1.0711         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               285.77       149.57       435.34       0.4750          1.0512            1.0412         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               285.77        98.18       383.95       0.3611          1.0855            1.0711         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               285.77       154.55       440.32       0.4750          1.0512            1.0412         1.93
IVF-Binary-256-nl158-pca (self)                          285.77       212.27       498.05       0.3675          1.0789            1.0698         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                258.42        45.48       303.90       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                258.42        46.25       304.67       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                258.42        48.15       306.57       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               258.42        98.67       357.09       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               258.42       152.08       410.49       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               258.42        96.74       355.15       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               258.42       150.91       409.33       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               258.42        99.52       357.93       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               258.42       152.94       411.36       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-pca (self)                          258.42       211.09       469.51       0.3882          1.0696            1.0628         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                251.42        48.11       299.53       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                251.42        48.97       300.39       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                251.42        51.87       303.28       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               251.42       101.16       352.57       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               251.42       154.76       406.18       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               251.42        99.58       351.00       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               251.42       153.12       404.53       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               251.42       102.98       354.39       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               251.42       156.40       407.82       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-pca (self)                          251.42       224.06       475.48       0.4073          1.0624            1.0573         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              262.06        63.84       325.91       0.1648          1.3234            1.3029         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             262.06        66.29       328.35       0.1648          1.3234            1.3029         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             262.06        71.66       333.72       0.1648          1.3234            1.3029         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             262.06       125.72       387.79       0.3925          1.0635            1.0625         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             262.06       179.46       441.52       0.5048          1.0390            1.0365         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            262.06       128.38       390.45       0.3925          1.0635            1.0625         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            262.06       181.65       443.72       0.5048          1.0390            1.0365         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            262.06       133.15       395.22       0.3925          1.0635            1.0625         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            262.06       183.68       445.75       0.5048          1.0390            1.0365         3.71
IVF-Binary-512-nl158-random (self)                       262.06       329.86       591.93       0.3950          1.0620            1.0624         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             206.74        63.62       270.36       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             206.74        68.38       275.13       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             206.74        69.88       276.62       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            206.74       119.93       326.68       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            206.74       173.85       380.59       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            206.74       125.56       332.31       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            206.74       175.86       382.60       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            206.74       128.26       335.00       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            206.74       180.27       387.01       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-random (self)                       206.74       295.88       502.63       0.4038          1.0593            1.0592         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             244.32        68.94       313.26       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             244.32        68.28       312.60       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             244.32        72.57       316.90       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            244.32       123.26       367.58       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            244.32       178.56       422.89       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            244.32       123.96       368.29       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            244.32       177.68       422.01       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            244.32       128.82       373.15       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            244.32       189.38       433.70       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-random (self)                       244.32       303.85       548.18       0.4103          1.0578            1.0576         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 302.44        59.62       362.06       0.1636          1.3225            1.2970         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                302.44        62.41       364.86       0.1636          1.3225            1.2970         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                302.44        69.05       371.49       0.1636          1.3225            1.2970         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                302.44       126.75       429.19       0.3947          1.0651            1.0609         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                302.44       174.06       476.50       0.5095          1.0396            1.0354         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               302.44       119.81       422.25       0.3947          1.0651            1.0609         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               302.44       176.74       479.18       0.5095          1.0396            1.0354         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               302.44       121.64       424.08       0.3947          1.0651            1.0609         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               302.44       178.91       481.35       0.5095          1.0396            1.0354         3.71
IVF-Binary-512-nl158-pca (self)                          302.44       290.92       593.36       0.3976          1.0625            1.0612         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                242.17        62.56       304.73       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                242.17        65.55       307.71       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                242.17        70.20       312.37       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               242.17       119.66       361.83       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               242.17       175.37       417.54       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               242.17       120.52       362.69       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               242.17       185.22       427.38       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               242.17       123.91       366.07       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               242.17       179.56       421.73       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-pca (self)                          242.17       292.82       534.99       0.4068          1.0596            1.0581         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                270.57        67.21       337.78       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                270.57        68.92       339.49       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                270.57        71.98       342.55       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               270.57       122.59       393.16       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               270.57       176.09       446.66       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               270.57       122.95       393.52       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               270.57       177.18       447.75       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               270.57       126.62       397.19       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               270.57       182.58       453.15       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-pca (self)                          270.57       302.77       573.34       0.4141          1.0578            1.0561         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             298.86        94.67       393.54       0.1957          1.2639            1.2577         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            298.86        96.46       395.32       0.1957          1.2639            1.2577         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            298.86       101.08       399.95       0.1957          1.2639            1.2577         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            298.86       153.11       451.97       0.4295          1.0528            1.0529         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            298.86       213.92       512.78       0.5527          1.0314            1.0294         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           298.86       156.54       455.41       0.4295          1.0528            1.0529         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           298.86       216.51       515.37       0.5527          1.0314            1.0294         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           298.86       161.24       460.11       0.4295          1.0528            1.0529         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           298.86       233.94       532.80       0.5527          1.0314            1.0294         7.26
IVF-Binary-1024-nl158-random (self)                      298.86       417.55       716.41       0.4313          1.0525            1.0529         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            251.10        95.48       346.59       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            251.10        99.07       350.17       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            251.10       104.71       355.81       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           251.10       156.42       407.52       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           251.10       212.86       463.96       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           251.10       158.47       409.57       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           251.10       215.97       467.07       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           251.10       163.79       414.90       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           251.10       250.68       501.78       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-random (self)                      251.10       419.14       670.25       0.4356          1.0515            1.0517         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            269.63       113.78       383.41       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            269.63       112.87       382.50       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            269.63       120.46       390.09       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           269.63       173.00       442.63       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           269.63       226.54       496.17       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           269.63       172.57       442.20       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           269.63       220.80       490.43       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           269.63       177.06       446.69       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           269.63       234.17       503.80       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-random (self)                      269.63       475.31       744.94       0.4392          1.0507            1.0509         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                334.16        91.51       425.67       0.1950          1.2612            1.2537         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               334.16        95.93       430.09       0.1950          1.2612            1.2537         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               334.16       100.36       434.52       0.1950          1.2612            1.2537         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               334.16       151.43       485.59       0.4314          1.0521            1.0517         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               334.16       207.49       541.65       0.5548          1.0311            1.0288         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              334.16       156.49       490.65       0.4314          1.0521            1.0517         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              334.16       211.78       545.94       0.5548          1.0311            1.0288         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              334.16       162.56       496.72       0.4314          1.0521            1.0517         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              334.16       220.23       554.39       0.5548          1.0311            1.0288         7.26
IVF-Binary-1024-nl158-pca (self)                         334.16       418.65       752.81       0.4322          1.0522            1.0524         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               276.73        96.55       373.28       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               276.73        98.08       374.81       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               276.73       102.81       379.54       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              276.73       154.92       431.65       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              276.73       208.70       485.43       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              276.73       155.48       432.21       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              276.73       213.34       490.08       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              276.73       161.44       438.17       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              276.73       222.69       499.42       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-pca (self)                         276.73       420.48       697.21       0.4366          1.0511            1.0511         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               304.03       106.40       410.42       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               304.03       100.96       404.98       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               304.03       105.64       409.66       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              304.03       158.45       462.48       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              304.03       213.90       517.93       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              304.03       165.78       469.81       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              304.03       214.70       518.73       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              304.03       167.31       471.33       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              304.03       224.54       528.56       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-pca (self)                         304.03       433.64       737.67       0.4409          1.0502            1.0503         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                218.34       138.74       357.08       0.1215          1.4891            1.4318         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               218.34       133.06       351.40       0.1215          1.4891            1.4318         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               218.34       134.75       353.09       0.1215          1.4891            1.4318         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               218.34       167.22       385.56       0.3438          1.0943            1.0804         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               218.34       313.78       532.13       0.4524          1.0579            1.0456         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              218.34       167.10       385.45       0.3438          1.0943            1.0804         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              218.34       295.68       514.03       0.4524          1.0579            1.0456         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              218.34       169.54       387.88       0.3438          1.0943            1.0804         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              218.34       297.56       515.90       0.4524          1.0579            1.0456         1.68
IVF-Binary-256-nl158-sign (self)                         218.34       434.17       652.51       0.3486          1.0893            1.0789         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               169.01       129.90       298.91       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               169.01       146.18       315.19       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               169.01       145.74       314.75       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              169.01       185.26       354.27       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              169.01       297.16       466.17       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              169.01       171.46       340.47       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              169.01       296.12       465.13       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              169.01       172.36       341.37       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              169.01       309.03       478.03       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-sign (self)                         169.01       440.23       609.24       0.3631          1.0837            1.0727         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               200.80       146.54       347.35       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               200.80       133.18       333.99       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               200.80       136.29       337.09       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              200.80       172.65       373.45       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              200.80       301.15       501.95       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              200.80       174.89       375.70       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              200.80       303.31       504.11       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              200.80       176.45       377.25       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              200.80       310.57       511.37       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-sign (self)                         200.80       476.46       677.26       0.3649          1.0824            1.0718         1.84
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
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.38     1_376.85     1_445.23       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.38     4_737.75     4_806.13       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                131.77       268.98       400.75       0.1109          1.3512            1.3092         2.03
ExhaustiveBinary-256-random-rf10 (query)                 131.77       394.91       526.68       0.3143          1.0825            1.0613         2.03
ExhaustiveBinary-256-random-rf20 (query)                 131.77       521.71       653.48       0.4100          1.0523            1.0368         2.03
ExhaustiveBinary-256-random (self)                       131.77     1_239.95     1_371.72       0.3161          1.0784            1.0600         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   229.99       276.14       506.13       0.1167          1.3480            1.2981         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    229.99       393.33       623.32       0.3159          1.0791            1.0596         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    229.99       524.27       754.26       0.4121          1.0505            1.0362         2.03
ExhaustiveBinary-256-pca (self)                          229.99     1_242.50     1_472.49       0.3171          1.0782            1.0588         2.03
ExhaustiveBinary-512-random_no_rr (query)                204.54       387.64       592.18       0.1528          1.2601            1.2299         4.05
ExhaustiveBinary-512-random-rf10 (query)                 204.54       523.17       727.71       0.3465          1.0565            1.0514         4.05
ExhaustiveBinary-512-random-rf20 (query)                 204.54       660.79       865.33       0.4452          1.0358            1.0312         4.05
ExhaustiveBinary-512-random (self)                       204.54     1_684.15     1_888.69       0.3476          1.0547            1.0512         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   296.87       386.89       683.76       0.1558          1.2535            1.2254         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    296.87       527.81       824.68       0.3512          1.0523            1.0507         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    296.87       675.65       972.52       0.4484          1.0329            1.0309         4.05
ExhaustiveBinary-512-pca (self)                          296.87     1_683.52     1_980.39       0.3515          1.0522            1.0505         4.05
ExhaustiveBinary-1024-random_no_rr (query)               255.75       579.52       835.27       0.1816          1.2043            1.1936         8.11
ExhaustiveBinary-1024-random-rf10 (query)                255.75       737.05       992.79       0.3747          1.0447            1.0452         8.11
ExhaustiveBinary-1024-random-rf20 (query)                255.75       877.84     1_133.58       0.4789          1.0282            1.0270         8.11
ExhaustiveBinary-1024-random (self)                      255.75     2_388.69     2_644.44       0.3754          1.0447            1.0451         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  357.26       587.48       944.73       0.1832          1.2013            1.1905         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   357.26       737.45     1_094.71       0.3798          1.0434            1.0443         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   357.26       895.34     1_252.60       0.4867          1.0272            1.0261         8.11
ExhaustiveBinary-1024-pca (self)                         357.26     2_412.95     2_770.21       0.3787          1.0436            1.0444         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   87.09       653.14       740.24       0.1518          1.2701            1.2528         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    87.09       717.45       804.54       0.3399          1.0607            1.0535         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    87.09     1_089.13     1_176.23       0.4406          1.0369            1.0319         3.05
ExhaustiveBinary-512-sign (self)                          87.09     2_312.28     2_399.38       0.3409          1.0595            1.0531         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              432.11        76.11       508.22       0.1197          1.3113            1.2724         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             432.11        77.78       509.89       0.1197          1.3113            1.2724         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             432.11        81.48       513.59       0.1197          1.3113            1.2724         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             432.11       158.44       590.55       0.3417          1.0668            1.0524         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             432.11       247.43       679.54       0.4430          1.0412            1.0314         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            432.11       159.72       591.83       0.3417          1.0668            1.0524         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            432.11       250.41       682.51       0.4430          1.0412            1.0314         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            432.11       155.72       587.83       0.3417          1.0668            1.0524         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            432.11       262.05       694.15       0.4430          1.0412            1.0314         2.34
IVF-Binary-256-nl158-random (self)                       432.11       293.06       725.17       0.3436          1.0628            1.0515         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             331.87        74.01       405.88       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             331.87        74.37       406.25       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             331.87        76.72       408.60       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            331.87       160.82       492.69       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            331.87       252.44       584.32       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            331.87       164.82       496.70       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            331.87       291.89       623.76       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            331.87       162.82       494.69       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            331.87       256.86       588.73       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-random (self)                       331.87       309.81       641.69       0.3719          1.0512            1.0446         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             380.84        79.30       460.14       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             380.84        80.10       460.94       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             380.84        81.94       462.78       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            380.84       167.60       548.44       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            380.84       259.88       640.71       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            380.84       168.25       549.08       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            380.84       268.11       648.95       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            380.84       176.41       557.25       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            380.84       266.28       647.12       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-random (self)                       380.84       349.79       730.63       0.3830          1.0473            1.0420         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 549.75        66.14       615.89       0.1256          1.3082            1.2639         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                549.75        69.16       618.91       0.1256          1.3083            1.2639         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                549.75        70.29       620.04       0.1256          1.3083            1.2639         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                549.75       152.97       702.72       0.3406          1.0646            1.0521         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                549.75       247.98       797.73       0.4427          1.0398            1.0314         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               549.75       154.07       703.82       0.3406          1.0646            1.0521         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               549.75       249.39       799.14       0.4427          1.0398            1.0314         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               549.75       156.05       705.81       0.3406          1.0646            1.0521         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               549.75       250.74       800.50       0.4427          1.0398            1.0314         2.34
IVF-Binary-256-nl158-pca (self)                          549.75       296.92       846.67       0.3421          1.0637            1.0516         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                430.98        72.38       503.36       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                430.98        75.43       506.40       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                430.98        77.11       508.09       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               430.98       161.81       592.79       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               430.98       253.40       684.38       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               430.98       162.43       593.41       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               430.98       255.46       686.44       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               430.98       162.32       593.30       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               430.98       259.69       690.67       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-pca (self)                          430.98       317.85       748.83       0.3695          1.0523            1.0446         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                493.30        79.33       572.62       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                493.30        81.15       574.45       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                493.30        82.45       575.75       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               493.30       171.03       664.33       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               493.30       261.03       754.33       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               493.30       166.79       660.09       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               493.30       263.48       756.78       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               493.30       169.95       663.25       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               493.30       262.87       756.16       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-pca (self)                          493.30       340.55       833.85       0.3797          1.0486            1.0422         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              534.72        93.00       627.72       0.1585          1.2385            1.2123         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             534.72        98.50       633.22       0.1585          1.2385            1.2123         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             534.72       109.04       643.76       0.1585          1.2385            1.2123         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             534.72       203.79       738.51       0.3600          1.0509            1.0475         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             534.72       286.78       821.50       0.4602          1.0328            1.0290         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            534.72       189.88       724.61       0.3600          1.0509            1.0475         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            534.72       283.92       818.64       0.4602          1.0328            1.0290         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            534.72       189.38       724.10       0.3600          1.0509            1.0475         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            534.72       283.90       818.62       0.4602          1.0328            1.0290         4.36
IVF-Binary-512-nl158-random (self)                       534.72       434.02       968.74       0.3609          1.0495            1.0474         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             445.15       100.66       545.81       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             445.15       101.14       546.29       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             445.15       105.32       550.46       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            445.15       190.93       636.08       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            445.15       284.51       729.66       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            445.15       195.21       640.36       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            445.15       286.19       731.34       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            445.15       192.98       638.13       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            445.15       289.15       734.30       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-random (self)                       445.15       440.87       886.02       0.3718          1.0466            1.0447         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             464.65       106.35       571.00       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             464.65       121.70       586.35       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             464.65       112.62       577.27       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            464.65       195.91       660.56       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            464.65       294.23       758.87       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            464.65       196.08       660.73       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            464.65       290.30       754.95       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            464.65       200.14       664.78       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            464.65       295.27       759.92       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-random (self)                       464.65       473.36       938.01       0.3752          1.0456            1.0439         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 634.71        93.51       728.23       0.1616          1.2328            1.2085         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                634.71        95.93       730.65       0.1616          1.2328            1.2085         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                634.71        99.64       734.36       0.1616          1.2328            1.2085         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                634.71       185.05       819.77       0.3633          1.0479            1.0472         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                634.71       286.33       921.04       0.4636          1.0303            1.0286         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               634.71       184.66       819.37       0.3633          1.0479            1.0472         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               634.71       290.93       925.65       0.4636          1.0303            1.0286         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               634.71       188.65       823.37       0.3633          1.0479            1.0472         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               634.71       285.53       920.24       0.4636          1.0303            1.0286         4.36
IVF-Binary-512-nl158-pca (self)                          634.71       458.03     1_092.74       0.3635          1.0480            1.0470         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                509.02        99.91       608.93       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                509.02       103.24       612.26       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                509.02       105.39       614.41       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               509.02       199.59       708.62       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               509.02       284.72       793.74       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               509.02       191.75       700.77       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               509.02       286.68       795.70       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               509.02       205.66       714.69       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               509.02       291.72       800.74       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-pca (self)                          509.02       444.36       953.38       0.3737          1.0457            1.0445         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                550.01       107.32       657.33       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                550.01       106.96       656.97       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                550.01       116.68       666.70       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               550.01       196.75       746.76       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               550.01       290.81       840.83       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               550.01       196.63       746.65       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               550.01       309.57       859.58       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               550.01       202.41       752.42       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               550.01       294.85       844.86       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-pca (self)                          550.01       467.70     1_017.72       0.3771          1.0448            1.0438         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             565.94       146.28       712.22       0.1839          1.1956            1.1862         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            565.94       148.73       714.67       0.1839          1.1956            1.1862         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            565.94       155.05       720.99       0.1839          1.1956            1.1862         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            565.94       236.62       802.56       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            565.94       344.41       910.35       0.4874          1.0271            1.0258         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           565.94       241.97       807.91       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           565.94       348.57       914.51       0.4874          1.0271            1.0258         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           565.94       246.61       812.55       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           565.94       349.28       915.22       0.4874          1.0271            1.0258         8.42
IVF-Binary-1024-nl158-random (self)                      565.94       652.40     1_218.34       0.3822          1.0430            1.0433         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            482.17       154.78       636.95       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            482.17       154.91       637.08       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            482.17       159.34       641.52       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           482.17       245.59       727.76       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           482.17       351.84       834.01       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           482.17       255.08       737.25       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           482.17       359.37       841.55       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           482.17       264.64       746.81       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           482.17       361.75       843.93       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-random (self)                      482.17       663.97     1_146.14       0.3883          1.0417            1.0420         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            512.92       163.76       676.68       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            512.92       161.35       674.27       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            512.92       176.47       689.39       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           512.92       255.82       768.73       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           512.92       358.33       871.25       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           512.92       257.79       770.70       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           512.92       362.59       875.51       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           512.92       262.74       775.65       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           512.92       366.58       879.49       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-random (self)                      512.92       704.65     1_217.57       0.3898          1.0413            1.0417         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                697.11       150.83       847.94       0.1854          1.1929            1.1838         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               697.11       152.13       849.24       0.1854          1.1929            1.1838         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               697.11       154.94       852.05       0.1854          1.1929            1.1838         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               697.11       254.11       951.22       0.3869          1.0417            1.0427         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               697.11       337.74     1_034.85       0.4952          1.0260            1.0250         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              697.11       247.54       944.65       0.3869          1.0417            1.0427         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              697.11       345.38     1_042.49       0.4952          1.0260            1.0250         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              697.11       247.13       944.24       0.3869          1.0417            1.0427         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              697.11       350.20     1_047.31       0.4952          1.0260            1.0250         8.42
IVF-Binary-1024-nl158-pca (self)                         697.11       649.54     1_346.65       0.3858          1.0418            1.0427         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               564.29       156.17       720.46       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               564.29       155.32       719.61       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               564.29       178.06       742.35       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              564.29       246.14       810.43       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              564.29       347.11       911.40       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              564.29       253.41       817.69       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              564.29       348.16       912.44       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              564.29       254.65       818.94       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              564.29       355.99       920.28       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-pca (self)                         564.29       661.98     1_226.27       0.3913          1.0407            1.0414         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               614.18       168.82       783.00       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               614.18       162.56       776.74       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               614.18       170.22       784.40       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              614.18       265.21       879.39       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              614.18       355.71       969.89       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              614.18       254.03       868.20       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              614.18       359.46       973.64       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              614.18       262.16       876.34       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              614.18       369.78       983.96       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-pca (self)                         614.18       696.80     1_310.98       0.3927          1.0405            1.0411         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                409.74       267.01       676.75       0.1520          1.2666            1.2502         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               409.74       261.89       671.63       0.1520          1.2666            1.2502         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               409.74       265.28       675.02       0.1520          1.2666            1.2502         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               409.74       327.92       737.66       0.3458          1.0574            1.0515         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               409.74       596.31     1_006.06       0.4446          1.0360            1.0312         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              409.74       330.46       740.20       0.3458          1.0574            1.0515         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              409.74       585.09       994.83       0.4446          1.0360            1.0312         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              409.74       333.05       742.79       0.3458          1.0574            1.0515         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              409.74       599.38     1_009.13       0.4446          1.0360            1.0312         3.36
IVF-Binary-512-nl158-sign (self)                         409.74       884.27     1_294.01       0.3470          1.0564            1.0511         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               297.47       264.36       561.83       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               297.47       265.43       562.89       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               297.47       267.97       565.43       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              297.47       332.46       629.93       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              297.47       585.24       882.71       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              297.47       343.87       641.34       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              297.47       592.18       889.65       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              297.47       338.39       635.85       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              297.47       594.09       891.55       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-sign (self)                         297.47       893.59     1_191.06       0.3526          1.0544            1.0494         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               339.00       268.38       607.38       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               339.00       269.05       608.05       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               339.00       274.89       613.89       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              339.00       339.95       678.96       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              339.00       600.90       939.90       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              339.00       340.07       679.07       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              339.00       602.45       941.45       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              339.00       343.92       682.92       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              339.00       598.45       937.45       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-sign (self)                         339.00       927.59     1_266.60       0.3536          1.0540            1.0493         3.67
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
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.74     1_968.41     2_068.15       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.74     6_625.00     6_724.73       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                195.43       283.30       478.73       0.1140          1.2809            1.2433         2.28
ExhaustiveBinary-256-random-rf10 (query)                 195.43       431.17       626.59       0.3148          1.0656            1.0476         2.28
ExhaustiveBinary-256-random-rf20 (query)                 195.43       618.36       813.79       0.4075          1.0420            1.0293         2.28
ExhaustiveBinary-256-random (self)                       195.43     1_352.91     1_548.34       0.3168          1.0618            1.0471         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   419.46       297.79       717.25       0.1054          1.3026            1.2617         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    419.46       458.95       878.41       0.3012          1.0735            1.0517         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    419.46       587.64     1_007.11       0.3931          1.0471            1.0315         2.28
ExhaustiveBinary-256-pca (self)                          419.46     1_343.02     1_762.49       0.3048          1.0710            1.0504         2.28
ExhaustiveBinary-512-random_no_rr (query)                310.23       434.77       745.00       0.1506          1.2094            1.1809         4.55
ExhaustiveBinary-512-random-rf10 (query)                 310.23       589.96       900.19       0.3395          1.0453            1.0426         4.55
ExhaustiveBinary-512-random-rf20 (query)                 310.23       754.14     1_064.38       0.4326          1.0293            1.0264         4.55
ExhaustiveBinary-512-random (self)                       310.23     1_843.51     2_153.74       0.3401          1.0435            1.0423         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   533.70       412.66       946.36       0.1459          1.2162            1.1914         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    533.70       569.75     1_103.45       0.3341          1.0468            1.0435         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    533.70       742.51     1_276.21       0.4278          1.0295            1.0269         4.55
ExhaustiveBinary-512-pca (self)                          533.70     1_832.22     2_365.92       0.3355          1.0454            1.0433         4.55
ExhaustiveBinary-1024-random_no_rr (query)               502.85       648.66     1_151.51       0.1761          1.1673            1.1571         9.11
ExhaustiveBinary-1024-random-rf10 (query)                502.85       824.95     1_327.80       0.3603          1.0383            1.0383         9.11
ExhaustiveBinary-1024-random-rf20 (query)                502.85       987.94     1_490.79       0.4618          1.0244            1.0230         9.11
ExhaustiveBinary-1024-random (self)                      502.85     2_668.00     3_170.84       0.3602          1.0377            1.0383         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  711.10       650.72     1_361.82       0.1756          1.1686            1.1586         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   711.10       812.43     1_523.53       0.3594          1.0382            1.0385         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   711.10       989.20     1_700.30       0.4576          1.0246            1.0237         9.11
ExhaustiveBinary-1024-pca (self)                         711.10     2_650.75     3_361.85       0.3584          1.0383            1.0389         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  130.13       846.30       976.43       0.1691          1.1871            1.1718         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   130.13       921.50     1_051.63       0.3431          1.0433            1.0415         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   130.13     1_416.46     1_546.59       0.4437          1.0266            1.0250         4.58
ExhaustiveBinary-768-sign (self)                         130.13     2_962.46     3_092.59       0.3438          1.0424            1.0413         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              629.93        86.30       716.23       0.1208          1.2561            1.2248         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             629.93        88.90       718.83       0.1208          1.2561            1.2248         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             629.93        90.71       720.64       0.1208          1.2561            1.2248         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             629.93       195.69       825.62       0.3292          1.0572            1.0437         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             629.93       320.63       950.56       0.4271          1.0368            1.0267         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            629.93       194.59       824.52       0.3292          1.0572            1.0437         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            629.93       319.60       949.54       0.4271          1.0368            1.0267         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            629.93       197.39       827.32       0.3292          1.0572            1.0437         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            629.93       320.84       950.78       0.4271          1.0368            1.0267         2.74
IVF-Binary-256-nl158-random (self)                       629.93       399.37     1_029.30       0.3307          1.0538            1.0434         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             464.71        94.51       559.22       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             464.71        99.68       564.39       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             464.71        97.42       562.13       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            464.71       206.83       671.54       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            464.71       330.69       795.40       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            464.71       205.31       670.02       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            464.71       323.53       788.24       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            464.71       206.84       671.55       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            464.71       324.85       789.57       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-random (self)                       464.71       427.69       892.40       0.3526          1.0462            1.0387         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             524.44       102.84       627.28       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             524.44       103.80       628.24       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             524.44       107.24       631.68       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            524.44       214.61       739.05       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            524.44       339.63       864.06       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            524.44       212.55       736.99       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            524.44       341.70       866.14       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            524.44       218.72       743.15       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            524.44       334.51       858.95       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-random (self)                       524.44       469.93       994.36       0.3652          1.0415            1.0361         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 836.37        84.71       921.08       0.1127          1.2726            1.2404         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                836.37        86.88       923.25       0.1127          1.2726            1.2404         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                836.37        89.29       925.65       0.1127          1.2726            1.2404         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                836.37       191.61     1_027.98       0.3191          1.0634            1.0465         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                836.37       308.31     1_144.67       0.4160          1.0396            1.0281         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               836.37       190.88     1_027.24       0.3191          1.0634            1.0465         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               836.37       311.89     1_148.26       0.4160          1.0396            1.0281         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               836.37       194.14     1_030.51       0.3191          1.0634            1.0465         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               836.37       312.33     1_148.70       0.4160          1.0396            1.0281         2.74
IVF-Binary-256-nl158-pca (self)                          836.37       378.22     1_214.58       0.3223          1.0605            1.0455         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                685.18        96.42       781.59       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                685.18        95.55       780.73       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                685.18        98.10       783.28       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               685.18       205.36       890.54       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               685.18       320.05     1_005.23       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               685.18       201.42       886.59       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               685.18       321.49     1_006.67       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               685.18       203.17       888.35       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               685.18       323.73     1_008.91       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-pca (self)                          685.18       409.83     1_095.01       0.3497          1.0507            1.0393         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                745.23       101.88       847.11       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                745.23       104.40       849.63       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                745.23       106.23       851.46       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               745.23       213.48       958.71       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               745.23       327.31     1_072.54       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               745.23       209.02       954.25       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               745.23       327.52     1_072.75       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               745.23       211.92       957.15       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               745.23       330.47     1_075.70       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-pca (self)                          745.23       467.06     1_212.29       0.3727          1.0425            1.0352         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              745.82       121.93       867.74       0.1546          1.1976            1.1715         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             745.82       125.13       870.94       0.1546          1.1976            1.1715         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             745.82       128.39       874.20       0.1546          1.1976            1.1715         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             745.82       236.80       982.62       0.3469          1.0430            1.0407         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             745.82       353.09     1_098.90       0.4426          1.0279            1.0250         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            745.82       241.30       987.12       0.3469          1.0430            1.0407         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            745.82       362.06     1_107.88       0.4426          1.0279            1.0250         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            745.82       240.21       986.03       0.3469          1.0430            1.0407         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            745.82       366.18     1_112.00       0.4426          1.0279            1.0250         5.02
IVF-Binary-512-nl158-random (self)                       745.82       563.81     1_309.63       0.3471          1.0415            1.0405         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             575.62       130.98       706.60       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             575.62       131.75       707.38       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             575.62       136.87       712.49       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            575.62       243.18       818.80       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            575.62       368.82       944.44       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            575.62       245.21       820.83       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            575.62       371.48       947.10       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            575.62       247.79       823.41       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            575.62       372.89       948.51       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-random (self)                       575.62       591.29     1_166.92       0.3569          1.0390            1.0383         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             636.49       141.07       777.56       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             636.49       142.19       778.68       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             636.49       144.68       781.17       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            636.49       260.33       896.82       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            636.49       379.97     1_016.46       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            636.49       252.70       889.19       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            636.49       377.42     1_013.92       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            636.49       258.00       894.49       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            636.49       387.89     1_024.38       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-random (self)                       636.49       627.38     1_263.87       0.3618          1.0380            1.0373         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)                 933.19       122.37     1_055.56       0.1500          1.2030            1.1794         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)                933.19       125.42     1_058.61       0.1500          1.2030            1.1794         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)                933.19       128.22     1_061.41       0.1500          1.2030            1.1794         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)                933.19       246.85     1_180.04       0.3425          1.0437            1.0412         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)                933.19       352.99     1_286.18       0.4393          1.0279            1.0255         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)               933.19       234.66     1_167.85       0.3425          1.0437            1.0412         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)               933.19       356.29     1_289.48       0.4393          1.0279            1.0255         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)               933.19       254.71     1_187.90       0.3425          1.0437            1.0412         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)               933.19       361.03     1_294.22       0.4393          1.0279            1.0255         5.02
IVF-Binary-512-nl158-pca (self)                          933.19       571.95     1_505.14       0.3438          1.0428            1.0411         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                817.11       131.05       948.17       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                817.11       132.57       949.68       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                817.11       135.74       952.86       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               817.11       244.14     1_061.26       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               817.11       364.04     1_181.16       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               817.11       251.55     1_068.66       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               817.11       365.82     1_182.93       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               817.11       247.35     1_064.46       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               817.11       372.89     1_190.00       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-pca (self)                          817.11       588.44     1_405.55       0.3565          1.0396            1.0384         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                843.57       140.47       984.04       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                843.57       140.28       983.85       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                843.57       143.59       987.16       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               843.57       253.54     1_097.11       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               843.57       372.79     1_216.36       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               843.57       251.52     1_095.09       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               843.57       379.45     1_223.02       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               843.57       263.94     1_107.51       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               843.57       382.07     1_225.64       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-pca (self)                          843.57       635.55     1_479.12       0.3629          1.0383            1.0371         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)             938.84       202.28     1_141.12       0.1776          1.1627            1.1532         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)            938.84       204.56     1_143.39       0.1776          1.1627            1.1532         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)            938.84       204.83     1_143.67       0.1776          1.1627            1.1532         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)            938.84       316.96     1_255.80       0.3646          1.0374            1.0373         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)            938.84       447.00     1_385.83       0.4669          1.0238            1.0224         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)           938.84       322.89     1_261.73       0.3646          1.0374            1.0373         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)           938.84       459.64     1_398.48       0.4669          1.0238            1.0224         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)           938.84       326.69     1_265.53       0.3646          1.0374            1.0373         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)           938.84       463.95     1_402.78       0.4669          1.0238            1.0224         9.57
IVF-Binary-1024-nl158-random (self)                      938.84       893.63     1_832.47       0.3645          1.0367            1.0373         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            769.41       219.93       989.34       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            769.41       209.01       978.42       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            769.41       217.91       987.32       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           769.41       332.80     1_102.21       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           769.41       464.77     1_234.18       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           769.41       330.68     1_100.09       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           769.41       465.86     1_235.27       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           769.41       340.54     1_109.95       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           769.41       475.25     1_244.65       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-random (self)                      769.41       902.34     1_671.75       0.3699          1.0357            1.0362         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            848.51       221.15     1_069.67       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            848.51       218.58     1_067.09       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            848.51       224.47     1_072.99       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           848.51       344.03     1_192.54       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           848.51       476.93     1_325.45       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           848.51       355.32     1_203.84       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           848.51       480.72     1_329.23       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           848.51       373.49     1_222.01       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           848.51       487.99     1_336.51       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-random (self)                      848.51       937.77     1_786.29       0.3729          1.0352            1.0358        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_153.32       201.84     1_355.17       0.1773          1.1632            1.1536         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_153.32       202.53     1_355.86       0.1773          1.1632            1.1536         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_153.32       207.74     1_361.07       0.1773          1.1632            1.1536         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_153.32       323.48     1_476.80       0.3643          1.0372            1.0375         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_153.32       451.25     1_604.57       0.4640          1.0239            1.0230         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_153.32       324.19     1_477.51       0.3643          1.0372            1.0375         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_153.32       477.75     1_631.07       0.4640          1.0239            1.0230         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_153.32       337.83     1_491.15       0.3643          1.0372            1.0375         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_153.32       467.75     1_621.07       0.4640          1.0239            1.0230         9.57
IVF-Binary-1024-nl158-pca (self)                       1_153.32       879.80     2_033.12       0.3633          1.0373            1.0378         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               983.91       215.80     1_199.71       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               983.91       211.83     1_195.74       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               983.91       214.80     1_198.71       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              983.91       332.30     1_316.20       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              983.91       464.80     1_448.71       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              983.91       332.19     1_316.10       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              983.91       478.47     1_462.38       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              983.91       341.79     1_325.70       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              983.91       483.42     1_467.33       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-pca (self)                         983.91       903.58     1_887.49       0.3689          1.0362            1.0366         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_061.23       224.58     1_285.82       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_061.23       222.01     1_283.25       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_061.23       228.00     1_289.23       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_061.23       345.80     1_407.04       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_061.23       476.68     1_537.92       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_061.23       347.29     1_408.52       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_061.23       479.70     1_540.94       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_061.23       355.83     1_417.06       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_061.23       507.12     1_568.36       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-pca (self)                       1_061.23       944.95     2_006.18       0.3717          1.0357            1.0362        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                577.53       382.75       960.28       0.1693          1.1870            1.1718         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               577.53       387.93       965.46       0.1693          1.1870            1.1718         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               577.53       391.02       968.55       0.1693          1.1870            1.1718         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               577.53       477.76     1_055.29       0.3461          1.0423            1.0408         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               577.53       851.74     1_429.27       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              577.53       474.79     1_052.32       0.3461          1.0423            1.0408         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              577.53       857.36     1_434.89       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              577.53       478.31     1_055.85       0.3461          1.0423            1.0408         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              577.53       862.42     1_439.95       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-sign (self)                         577.53     1_336.51     1_914.04       0.3467          1.0415            1.0406         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               417.86       395.60       813.46       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               417.86       392.17       810.03       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               417.86       406.36       824.22       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              417.86       488.12       905.98       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              417.86       885.91     1_303.77       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              417.86       482.05       899.91       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              417.86       916.12     1_333.98       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              417.86       487.78       905.64       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              417.86       884.59     1_302.45       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-sign (self)                         417.86     1_349.80     1_767.66       0.3488          1.0409            1.0401         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               526.45       401.10       927.56       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               526.45       399.85       926.31       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               526.45       404.51       930.96       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              526.45       500.40     1_026.85       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              526.45       885.61     1_412.07       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              526.45       489.16     1_015.61       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              526.45       871.83     1_398.29       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              526.45       496.25     1_022.70       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              526.45       875.99     1_402.44       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-sign (self)                         526.45     1_381.66     1_908.11       0.3502          1.0406            1.0398         5.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.05       718.68       751.73       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.05     2_428.08     2_461.13       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 69.07       242.41       311.48       0.0970          1.6334            1.6378         1.78
ExhaustiveBinary-256-random-rf10 (query)                  69.07       355.63       424.70       0.3643          1.1391            1.1302         1.78
ExhaustiveBinary-256-random-rf20 (query)                  69.07       461.18       530.25       0.5087          1.0798            1.0701         1.78
ExhaustiveBinary-256-random (self)                        69.07     1_145.03     1_214.10       0.3862          1.1443            1.1409         1.78
ExhaustiveBinary-256-pca_no_rr (query)                    96.31       242.41       338.73       0.0922          1.6524            1.6606         1.78
ExhaustiveBinary-256-pca-rf10 (query)                     96.31       372.24       468.55       0.3517          1.1465            1.1384         1.78
ExhaustiveBinary-256-pca-rf20 (query)                     96.31       459.88       556.19       0.4943          1.0846            1.0744         1.78
ExhaustiveBinary-256-pca (self)                           96.31     1_145.30     1_241.61       0.3764          1.1502            1.1477         1.78
ExhaustiveBinary-512-random_no_rr (query)                 84.47       354.65       439.12       0.1464          1.5035            1.5085         3.55
ExhaustiveBinary-512-random-rf10 (query)                  84.47       473.12       557.59       0.4596          1.0936            1.0901         3.55
ExhaustiveBinary-512-random-rf20 (query)                  84.47       587.14       671.61       0.6085          1.0504            1.0459         3.55
ExhaustiveBinary-512-random (self)                        84.47     1_552.91     1_637.38       0.4800          1.0996            1.0995         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   108.92       357.51       466.42       0.1458          1.5041            1.5097         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    108.92       482.19       591.11       0.4543          1.0952            1.0911         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    108.92       589.82       698.74       0.6037          1.0513            1.0464         3.55
ExhaustiveBinary-512-pca (self)                          108.92     1_552.74     1_661.66       0.4777          1.1003            1.0997         3.55
ExhaustiveBinary-1024-random_no_rr (query)               116.75       530.54       647.29       0.2155          1.3655            1.3721         7.10
ExhaustiveBinary-1024-random-rf10 (query)                116.75       659.61       776.36       0.5869          1.0540            1.0515         7.10
ExhaustiveBinary-1024-random-rf20 (query)                116.75       764.14       880.89       0.7380          1.0260            1.0224         7.10
ExhaustiveBinary-1024-random (self)                      116.75     2_144.04     2_260.79       0.6118          1.0576            1.0546         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  143.94       534.11       678.04       0.2122          1.3735            1.3798         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   143.94       650.23       794.17       0.5776          1.0560            1.0532         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   143.94       781.77       925.71       0.7291          1.0273            1.0232         7.10
ExhaustiveBinary-1024-pca (self)                         143.94     2_142.00     2_285.94       0.6017          1.0602            1.0571         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   50.39       455.24       505.62       0.1044          1.6421            1.6499         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    50.39       479.93       530.32       0.3737          1.1368            1.1275         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    50.39       719.72       770.11       0.5265          1.0745            1.0646         1.53
ExhaustiveBinary-256-sign (self)                          50.39     1_545.04     1_595.42       0.3940          1.1439            1.1394         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              291.30        51.29       342.59       0.1070          1.6028            1.6092         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             291.30        55.35       346.65       0.1070          1.6028            1.6092         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             291.30        58.08       349.38       0.1070          1.6028            1.6092         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             291.30       105.82       397.12       0.3847          1.1274            1.1207         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             291.30       156.68       447.98       0.5298          1.0724            1.0649         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            291.30       104.65       395.95       0.3844          1.1275            1.1207         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            291.30       155.56       446.86       0.5294          1.0725            1.0649         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            291.30       111.41       402.71       0.3844          1.1275            1.1207         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            291.30       157.74       449.04       0.5294          1.0725            1.0649         1.93
IVF-Binary-256-nl158-random (self)                       291.30       237.29       528.59       0.4061          1.1324            1.1316         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             186.65        48.45       235.11       0.1131          1.5832            1.5861         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             186.65        48.33       234.98       0.1131          1.5833            1.5862         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             186.65        69.87       256.52       0.1131          1.5833            1.5862         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            186.65       110.81       297.47       0.3976          1.1211            1.1139         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            186.65       150.91       337.56       0.5393          1.0695            1.0619         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            186.65       100.93       287.58       0.3975          1.1212            1.1139         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            186.65       153.47       340.12       0.5392          1.0695            1.0619         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            186.65       105.98       292.63       0.3975          1.1212            1.1139         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            186.65       159.40       346.05       0.5391          1.0695            1.0619         2.00
IVF-Binary-256-nl223-random (self)                       186.65       238.07       424.73       0.4179          1.1260            1.1253         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             278.93        53.59       332.52       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             278.93        50.19       329.12       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             278.93        54.74       333.67       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            278.93       103.97       382.89       0.4042          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            278.93       155.49       434.42       0.5466          1.0673            1.0605         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            278.93       111.44       390.37       0.4041          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            278.93       164.55       443.48       0.5465          1.0674            1.0605         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            278.93       107.14       386.07       0.4040          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            278.93       159.79       438.71       0.5464          1.0674            1.0605         2.09
IVF-Binary-256-nl316-random (self)                       278.93       242.56       521.48       0.4258          1.1212            1.1215         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 282.60        41.81       324.41       0.1021          1.6200            1.6292         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                282.60        45.28       327.88       0.1021          1.6201            1.6293         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                282.60        48.91       331.51       0.1021          1.6201            1.6293         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                282.60       100.98       383.58       0.3744          1.1333            1.1269         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                282.60       147.35       429.96       0.5167          1.0765            1.0687         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               282.60        98.49       381.09       0.3742          1.1334            1.1269         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               282.60       157.09       439.70       0.5164          1.0766            1.0687         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               282.60       102.39       384.99       0.3742          1.1334            1.1269         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               282.60       153.61       436.22       0.5163          1.0766            1.0687         1.93
IVF-Binary-256-nl158-pca (self)                          282.60       223.45       506.05       0.3986          1.1369            1.1369         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                224.01        47.16       271.17       0.1108          1.5929            1.5980         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                224.01        46.27       270.28       0.1108          1.5930            1.5981         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                224.01        51.44       275.45       0.1108          1.5930            1.5981         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               224.01        99.66       323.66       0.3884          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               224.01       149.45       373.46       0.5286          1.0726            1.0651         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               224.01       100.64       324.64       0.3883          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               224.01       149.78       373.79       0.5285          1.0726            1.0651         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               224.01       104.65       328.66       0.3883          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               224.01       156.06       380.07       0.5284          1.0726            1.0651         2.00
IVF-Binary-256-nl223-pca (self)                          224.01       229.24       453.25       0.4110          1.1294            1.1295         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                250.24        48.86       299.10       0.1162          1.5739            1.5756         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                250.24        50.38       300.62       0.1161          1.5740            1.5756         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                250.24        54.86       305.10       0.1161          1.5740            1.5756         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               250.24       105.67       355.91       0.3964          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               250.24       152.86       403.10       0.5365          1.0702            1.0629         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               250.24       102.72       352.96       0.3963          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               250.24       153.51       403.75       0.5363          1.0703            1.0629         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               250.24       107.24       357.48       0.3963          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               250.24       156.67       406.91       0.5363          1.0703            1.0629         2.09
IVF-Binary-256-nl316-pca (self)                          250.24       242.47       492.71       0.4201          1.1244            1.1253         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              269.85        59.11       328.97       0.1531          1.4876            1.4927         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             269.85        63.59       333.44       0.1531          1.4876            1.4927         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             269.85        69.75       339.60       0.1531          1.4876            1.4927         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             269.85       118.42       388.27       0.4708          1.0894            1.0869         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             269.85       168.50       438.36       0.6178          1.0482            1.0440         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            269.85       121.73       391.58       0.4707          1.0894            1.0869         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            269.85       174.76       444.61       0.6178          1.0482            1.0440         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            269.85       129.31       399.16       0.4707          1.0894            1.0869         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            269.85       180.47       450.32       0.6178          1.0482            1.0440         3.71
IVF-Binary-512-nl158-random (self)                       269.85       305.60       575.45       0.4902          1.0957            1.0954         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             207.82        64.91       272.73       0.1575          1.4765            1.4813         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             207.82        63.85       271.67       0.1575          1.4766            1.4813         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             207.82        72.61       280.43       0.1575          1.4766            1.4813         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            207.82       120.26       328.08       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            207.82       177.04       384.86       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            207.82       123.81       331.63       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            207.82       173.51       381.33       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            207.82       128.89       336.71       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            207.82       180.74       388.56       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-random (self)                       207.82       312.96       520.78       0.4964          1.0933            1.0930         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             239.00        66.73       305.73       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             239.00        68.41       307.41       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             239.00        73.76       312.76       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            239.00       123.68       362.68       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            239.00       174.96       413.96       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            239.00       123.58       362.58       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            239.00       175.58       414.57       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            239.00       130.23       369.23       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            239.00       182.18       421.18       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-random (self)                       239.00       311.99       550.99       0.4998          1.0920            1.0916         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 285.24        58.75       343.99       0.1524          1.4888            1.4941         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                285.24        63.82       349.06       0.1524          1.4888            1.4941         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                285.24        69.19       354.43       0.1524          1.4888            1.4941         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                285.24       117.67       402.91       0.4662          1.0907            1.0872         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                285.24       168.81       454.05       0.6141          1.0487            1.0443         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               285.24       131.69       416.93       0.4662          1.0908            1.0872         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               285.24       176.49       461.73       0.6140          1.0487            1.0443         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               285.24       128.33       413.57       0.4662          1.0908            1.0872         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               285.24       180.96       466.20       0.6140          1.0487            1.0443         3.71
IVF-Binary-512-nl158-pca (self)                          285.24       307.20       592.44       0.4883          1.0963            1.0960         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                234.71        62.60       297.31       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                234.71        64.64       299.35       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                234.71        71.60       306.30       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               234.71       120.78       355.48       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               234.71       185.75       420.45       0.6195          1.0476            1.0433         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               234.71       121.11       355.81       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               234.71       173.26       407.96       0.6194          1.0476            1.0433         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               234.71       130.48       365.18       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               234.71       181.61       416.32       0.6194          1.0476            1.0433         3.77
IVF-Binary-512-nl223-pca (self)                          234.71       303.77       538.47       0.4939          1.0941            1.0935         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                270.70        67.25       337.96       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                270.70        68.00       338.70       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                270.70       102.55       373.26       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               270.70       127.69       398.39       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               270.70       179.12       449.82       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               270.70       127.31       398.02       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               270.70       180.80       451.51       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               270.70       133.66       404.37       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               270.70       183.49       454.20       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-pca (self)                          270.70       315.76       586.47       0.4983          1.0925            1.0920         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             299.79        93.55       393.33       0.2185          1.3602            1.3674         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            299.79        97.79       397.57       0.2185          1.3602            1.3674         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            299.79       104.56       404.35       0.2185          1.3602            1.3674         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            299.79       154.60       454.39       0.5915          1.0528            1.0505         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            299.79       209.05       508.84       0.7424          1.0253            1.0217         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           299.79       158.00       457.78       0.5915          1.0528            1.0505         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           299.79       214.12       513.90       0.7424          1.0253            1.0217         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           299.79       166.74       466.53       0.5915          1.0528            1.0505         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           299.79       225.53       525.32       0.7424          1.0253            1.0217         7.26
IVF-Binary-1024-nl158-random (self)                      299.79       460.36       760.14       0.6168          1.0562            1.0534         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            244.01        94.80       338.81       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            244.01        97.44       341.44       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            244.01       107.11       351.11       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           244.01       155.38       399.38       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           244.01       212.66       456.67       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           244.01       156.97       400.98       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           244.01       212.16       456.17       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           244.01       167.06       411.07       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           244.01       224.30       468.31       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-random (self)                      244.01       428.43       672.44       0.6190          1.0557            1.0528         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            282.27       103.64       385.91       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            282.27       101.68       383.95       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            282.27       108.05       390.32       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           282.27       159.78       442.05       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           282.27       214.43       496.70       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           282.27       161.12       443.39       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           282.27       215.46       497.73       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           282.27       177.92       460.19       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           282.27       225.32       507.59       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-random (self)                      282.27       443.96       726.23       0.6207          1.0553            1.0525         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                321.92        91.25       413.17       0.2157          1.3673            1.3747         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               321.92        97.21       419.13       0.2157          1.3673            1.3747         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               321.92       105.25       427.17       0.2157          1.3673            1.3747         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               321.92       154.23       476.15       0.5828          1.0547            1.0519         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               321.92       214.16       536.08       0.7339          1.0265            1.0226         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              321.92       161.11       483.03       0.5828          1.0547            1.0519         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              321.92       213.92       535.84       0.7339          1.0265            1.0226         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              321.92       165.90       487.82       0.5828          1.0547            1.0519         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              321.92       223.72       545.64       0.7339          1.0265            1.0226         7.26
IVF-Binary-1024-nl158-pca (self)                         321.92       434.71       756.63       0.6069          1.0587            1.0557         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               287.16        94.62       381.77       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               287.16        96.79       383.95       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               287.16       109.91       397.06       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              287.16       159.73       446.89       0.5854          1.0540            1.0509         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              287.16       215.17       502.32       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              287.16       158.35       445.50       0.5854          1.0540            1.0510         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              287.16       215.58       502.73       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              287.16       169.23       456.38       0.5854          1.0540            1.0510         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              287.16       223.67       510.83       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-pca (self)                         287.16       434.38       721.53       0.6099          1.0580            1.0548         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               292.19       100.33       392.52       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               292.19        99.75       391.94       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               292.19       107.89       400.08       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              292.19       159.23       451.42       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              292.19       216.11       508.30       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              292.19       163.21       455.40       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              292.19       225.71       517.89       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              292.19       168.37       460.56       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              292.19       224.21       516.40       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-pca (self)                         292.19       446.82       739.01       0.6119          1.0574            1.0542         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                229.11       135.73       364.83       0.1042          1.6412            1.6488         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               229.11       136.98       366.08       0.1042          1.6413            1.6488         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               229.11       141.60       370.71       0.1042          1.6413            1.6488         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               229.11       175.97       405.08       0.3829          1.1317            1.1232         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               229.11       296.80       525.90       0.5345          1.0721            1.0635         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              229.11       172.62       401.73       0.3823          1.1318            1.1233         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              229.11       303.07       532.18       0.5338          1.0722            1.0635         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              229.11       176.52       405.63       0.3823          1.1318            1.1233         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              229.11       311.66       540.77       0.5338          1.0722            1.0635         1.68
IVF-Binary-256-nl158-sign (self)                         229.11       465.61       694.72       0.4016          1.1396            1.1359         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               171.80       135.59       307.38       0.1045          1.6388            1.6464         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               171.80       134.61       306.41       0.1045          1.6389            1.6465         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               171.80       140.03       311.83       0.1045          1.6389            1.6465         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              171.80       174.54       346.33       0.3881          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              171.80       299.91       471.71       0.5362          1.0716            1.0629         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              171.80       175.98       347.78       0.3879          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              171.80       305.60       477.40       0.5360          1.0716            1.0629         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              171.80       177.50       349.29       0.3878          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              171.80       312.50       484.30       0.5358          1.0717            1.0630         1.74
IVF-Binary-256-nl223-sign (self)                         171.80       462.90       634.69       0.4072          1.1361            1.1333         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               179.44       138.15       317.60       0.1053          1.6356            1.6439         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               179.44       137.21       316.66       0.1052          1.6357            1.6441         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               179.44       141.57       321.01       0.1052          1.6358            1.6441         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              179.44       178.76       358.20       0.3920          1.1263            1.1192         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              179.44       309.19       488.64       0.5384          1.0708            1.0621         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              179.44       178.57       358.01       0.3919          1.1264            1.1192         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              179.44       312.19       491.63       0.5382          1.0708            1.0621         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              179.44       181.04       360.49       0.3918          1.1264            1.1192         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              179.44       309.70       489.14       0.5380          1.0708            1.0622         1.84
IVF-Binary-256-nl316-sign (self)                         179.44       482.16       661.60       0.4115          1.1336            1.1313         1.84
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
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.11     1_387.04     1_455.15       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.11     4_610.90     4_679.01       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                136.71       270.48       407.19       0.0733          1.4884            1.4968         2.03
ExhaustiveBinary-256-random-rf10 (query)                 136.71       392.79       529.50       0.2947          1.1327            1.1260         2.03
ExhaustiveBinary-256-random-rf20 (query)                 136.71       533.31       670.02       0.4174          1.0830            1.0716         2.03
ExhaustiveBinary-256-random (self)                       136.71     1_235.02     1_371.73       0.3150          1.1321            1.1268         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   224.32       276.34       500.66       0.0722          1.4941            1.5001         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    224.32       398.97       623.29       0.2934          1.1324            1.1267         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    224.32       528.94       753.26       0.4181          1.0813            1.0715         2.03
ExhaustiveBinary-256-pca (self)                          224.32     1_257.14     1_481.45       0.3112          1.1338            1.1298         2.03
ExhaustiveBinary-512-random_no_rr (query)                206.05       393.32       599.37       0.1110          1.4064            1.4153         4.05
ExhaustiveBinary-512-random-rf10 (query)                 206.05       536.98       743.03       0.3695          1.0935            1.0919         4.05
ExhaustiveBinary-512-random-rf20 (query)                 206.05       665.12       871.17       0.4981          1.0544            1.0517         4.05
ExhaustiveBinary-512-random (self)                       206.05     1_728.77     1_934.82       0.3856          1.0953            1.0998         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   292.77       387.23       680.00       0.1063          1.4156            1.4272         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    292.77       541.91       834.68       0.3574          1.0990            1.0958         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    292.77       698.21       990.98       0.4853          1.0582            1.0544         4.05
ExhaustiveBinary-512-pca (self)                          292.77     1_720.73     2_013.50       0.3753          1.0995            1.1040         4.05
ExhaustiveBinary-1024-random_no_rr (query)               256.11       585.70       841.81       0.1593          1.3242            1.3318         8.11
ExhaustiveBinary-1024-random-rf10 (query)                256.11       741.82       997.93       0.4456          1.0660            1.0678         8.11
ExhaustiveBinary-1024-random-rf20 (query)                256.11       889.03     1_145.14       0.5824          1.0370            1.0362         8.11
ExhaustiveBinary-1024-random (self)                      256.11     2_421.88     2_678.00       0.4595          1.0714            1.0740         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  344.60       600.63       945.23       0.1599          1.3236            1.3333         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   344.60       751.40     1_096.00       0.4446          1.0658            1.0680         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   344.60       887.23     1_231.83       0.5812          1.0370            1.0362         8.11
ExhaustiveBinary-1024-pca (self)                         344.60     2_423.49     2_768.09       0.4582          1.0716            1.0746         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   84.86       661.40       746.26       0.1292          1.3815            1.3877         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    84.86       727.34       812.20       0.3927          1.0844            1.0833         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    84.86     1_092.21     1_177.07       0.5336          1.0464            1.0444         3.05
ExhaustiveBinary-512-sign (self)                          84.86     2_334.83     2_419.70       0.4063          1.0885            1.0916         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              445.35        75.84       521.19       0.0805          1.4699            1.4811         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             445.35        79.84       525.19       0.0805          1.4701            1.4812         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             445.35        80.51       525.85       0.0805          1.4701            1.4812         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             445.35       157.69       603.03       0.3103          1.1242            1.1175         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             445.35       245.51       690.86       0.4322          1.0773            1.0678         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            445.35       157.59       602.94       0.3099          1.1242            1.1175         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            445.35       251.60       696.95       0.4317          1.0774            1.0678         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            445.35       155.45       600.80       0.3098          1.1242            1.1175         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            445.35       254.77       700.12       0.4317          1.0774            1.0678         2.34
IVF-Binary-256-nl158-random (self)                       445.35       303.69       749.04       0.3292          1.1235            1.1211         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             322.75        73.22       395.97       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             322.75        76.08       398.83       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             322.75        76.02       398.77       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            322.75       158.18       480.93       0.3210          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            322.75       249.54       572.29       0.4453          1.0725            1.0641         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            322.75       159.21       481.96       0.3209          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            322.75       251.41       574.16       0.4452          1.0725            1.0641         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            322.75       160.16       482.91       0.3209          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            322.75       253.55       576.30       0.4451          1.0725            1.0641         2.46
IVF-Binary-256-nl223-random (self)                       322.75       321.39       644.15       0.3394          1.1177            1.1162         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             376.13        78.01       454.15       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             376.13        79.98       456.11       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             376.13        82.44       458.57       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            376.13       166.50       542.63       0.3359          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            376.13       258.57       634.70       0.4642          1.0651            1.0594         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            376.13       164.27       540.40       0.3358          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            376.13       260.94       637.07       0.4641          1.0651            1.0594         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            376.13       169.56       545.69       0.3358          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            376.13       261.37       637.50       0.4640          1.0651            1.0594         2.65
IVF-Binary-256-nl316-random (self)                       376.13       347.34       723.47       0.3546          1.1076            1.1101         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 521.75        66.73       588.48       0.0796          1.4739            1.4846         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                521.75        73.42       595.17       0.0796          1.4740            1.4847         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                521.75        72.78       594.53       0.0796          1.4740            1.4847         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                521.75       157.51       679.26       0.3104          1.1224            1.1176         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                521.75       247.21       768.96       0.4353          1.0745            1.0667         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               521.75       166.81       688.55       0.3100          1.1225            1.1176         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               521.75       247.42       769.17       0.4345          1.0746            1.0667         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               521.75       154.72       676.47       0.3100          1.1225            1.1176         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               521.75       251.68       773.42       0.4345          1.0746            1.0667         2.34
IVF-Binary-256-nl158-pca (self)                          521.75       306.84       828.59       0.3278          1.1228            1.1230         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                432.74        72.79       505.52       0.0856          1.4582            1.4654         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                432.74        73.39       506.13       0.0856          1.4583            1.4654         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                432.74        76.39       509.12       0.0856          1.4583            1.4654         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               432.74       163.19       595.93       0.3255          1.1136            1.1084         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               432.74       251.98       684.71       0.4490          1.0696            1.0626         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               432.74       160.26       593.00       0.3253          1.1137            1.1084         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               432.74       255.14       687.87       0.4488          1.0696            1.0626         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               432.74       164.88       597.62       0.3253          1.1137            1.1084         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               432.74       259.21       691.94       0.4488          1.0696            1.0626         2.46
IVF-Binary-256-nl223-pca (self)                          432.74       322.64       755.38       0.3435          1.1121            1.1151         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                717.04        78.99       796.03       0.0943          1.4379            1.4397         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                717.04        78.86       795.90       0.0943          1.4380            1.4397         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                717.04        82.56       799.61       0.0943          1.4380            1.4397         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               717.04       166.26       883.31       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               717.04       258.33       975.37       0.4601          1.0666            1.0601         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               717.04       165.64       882.68       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               717.04       259.88       976.93       0.4601          1.0666            1.0601         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               717.04       168.02       885.07       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               717.04       261.33       978.37       0.4600          1.0666            1.0601         2.65
IVF-Binary-256-nl316-pca (self)                          717.04       349.04     1_066.08       0.3564          1.1050            1.1086         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              517.76        94.71       612.47       0.1161          1.3972            1.4064         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             517.76        95.35       613.12       0.1161          1.3972            1.4064         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             517.76        99.67       617.43       0.1161          1.3972            1.4064         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             517.76       183.92       701.69       0.3762          1.0908            1.0897         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             517.76       276.91       794.68       0.5045          1.0529            1.0505         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            517.76       184.66       702.42       0.3761          1.0908            1.0897         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            517.76       280.33       798.10       0.5043          1.0529            1.0505         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            517.76       190.05       707.81       0.3761          1.0908            1.0897         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            517.76       285.33       803.09       0.5043          1.0529            1.0505         4.36
IVF-Binary-512-nl158-random (self)                       517.76       432.49       950.25       0.3916          1.0931            1.0979         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             405.41        98.91       504.32       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             405.41       100.44       505.85       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             405.41       104.05       509.46       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            405.41       190.74       596.15       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            405.41       282.87       688.28       0.5105          1.0513            1.0495         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            405.41       194.66       600.07       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            405.41       308.16       713.57       0.5104          1.0513            1.0495         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            405.41       195.30       600.71       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            405.41       291.77       697.18       0.5104          1.0513            1.0495         4.49
IVF-Binary-512-nl223-random (self)                       405.41       444.14       849.55       0.3975          1.0909            1.0956         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             455.51       109.33       564.85       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             455.51       106.10       561.61       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             455.51       116.49       572.00       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            455.51       198.57       654.09       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            455.51       309.00       764.51       0.5169          1.0501            1.0480         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            455.51       199.13       654.64       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            455.51       290.34       745.86       0.5168          1.0501            1.0480         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            455.51       199.81       655.32       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            455.51       308.20       763.71       0.5168          1.0501            1.0480         4.67
IVF-Binary-512-nl316-random (self)                       455.51       481.92       937.44       0.4038          1.0884            1.0931         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 643.63        94.95       738.58       0.1116          1.4053            1.4161         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                643.63       106.87       750.50       0.1116          1.4053            1.4161         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                643.63       100.63       744.26       0.1116          1.4053            1.4161         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                643.63       188.30       831.93       0.3652          1.0954            1.0932         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                643.63       280.57       924.20       0.4926          1.0560            1.0530         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               643.63       191.13       834.76       0.3651          1.0955            1.0932         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               643.63       282.06       925.69       0.4924          1.0561            1.0531         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               643.63       217.96       861.59       0.3651          1.0955            1.0932         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               643.63       284.23       927.86       0.4924          1.0561            1.0531         4.36
IVF-Binary-512-nl158-pca (self)                          643.63       431.41     1_075.04       0.3821          1.0965            1.1016         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                501.05        98.72       599.77       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                501.05       100.11       601.16       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                501.05       105.22       606.26       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               501.05       190.24       691.29       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               501.05       295.44       796.49       0.5003          1.0542            1.0515         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               501.05       190.06       691.11       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               501.05       283.05       784.10       0.5002          1.0542            1.0515         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               501.05       196.45       697.50       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               501.05       289.84       790.89       0.5002          1.0542            1.0515         4.49
IVF-Binary-512-nl223-pca (self)                          501.05       445.73       946.77       0.3895          1.0936            1.0987         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                537.72       106.00       643.72       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                537.72       106.07       643.79       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                537.72       109.84       647.56       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               537.72       196.62       734.34       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               537.72       305.43       843.15       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               537.72       194.65       732.37       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               537.72       291.48       829.20       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               537.72       198.98       736.70       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               537.72       297.46       835.18       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-pca (self)                          537.72       470.76     1_008.48       0.3954          1.0912            1.0960         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             574.64       144.49       719.13       0.1617          1.3203            1.3290         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            574.64       149.08       723.72       0.1617          1.3203            1.3290         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            574.64       153.87       728.51       0.1617          1.3203            1.3290         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            574.64       241.08       815.72       0.4487          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            574.64       338.17       912.81       0.5846          1.0366            1.0358         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           574.64       242.54       817.18       0.4487          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           574.64       351.04       925.68       0.5846          1.0366            1.0358         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           574.64       258.35       832.99       0.4487          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           574.64       360.86       935.50       0.5846          1.0366            1.0358         8.42
IVF-Binary-1024-nl158-random (self)                      574.64       656.55     1_231.19       0.4626          1.0705            1.0733         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            447.34       154.05       601.39       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            447.34       161.85       609.19       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            447.34       157.38       604.72       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           447.34       248.80       696.14       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           447.34       357.67       805.01       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           447.34       260.89       708.23       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           447.34       360.44       807.78       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           447.34       255.43       702.77       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           447.34       360.55       807.89       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-random (self)                      447.34       662.58     1_109.92       0.4664          1.0695            1.0722         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            522.65       161.45       684.11       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            522.65       171.72       694.37       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            522.65       172.23       694.89       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           522.65       268.46       791.11       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           522.65       377.25       899.90       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           522.65       264.97       787.63       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           522.65       382.02       904.67       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           522.65       294.54       817.20       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           522.65       370.89       893.54       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-random (self)                      522.65       687.98     1_210.64       0.4694          1.0686            1.0714         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                662.71       147.01       809.73       0.1623          1.3197            1.3298         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               662.71       160.72       823.44       0.1623          1.3197            1.3298         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               662.71       154.68       817.40       0.1623          1.3197            1.3298         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               662.71       244.58       907.29       0.4480          1.0648            1.0672         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               662.71       336.05       998.76       0.5842          1.0364            1.0358         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              662.71       242.74       905.45       0.4480          1.0648            1.0672         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              662.71       347.60     1_010.32       0.5842          1.0364            1.0358         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              662.71       259.54       922.25       0.4480          1.0648            1.0672         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              662.71       354.70     1_017.42       0.5842          1.0364            1.0358         8.42
IVF-Binary-1024-nl158-pca (self)                         662.71       664.72     1_327.43       0.4613          1.0707            1.0738         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               556.68       163.94       720.62       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               556.68       159.89       716.57       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               556.68       159.49       716.17       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              556.68       252.60       809.28       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              556.68       349.65       906.33       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              556.68       248.10       804.78       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              556.68       353.89       910.58       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              556.68       267.65       824.33       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              556.68       365.86       922.54       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-pca (self)                         556.68       667.44     1_224.12       0.4642          1.0699            1.0728         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               597.54       163.33       760.87       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               597.54       163.56       761.10       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               597.54       166.03       763.57       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              597.54       254.04       851.58       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              597.54       359.05       956.59       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              597.54       255.40       852.94       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              597.54       359.73       957.27       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              597.54       270.05       867.59       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              597.54       365.29       962.83       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-pca (self)                         597.54       704.29     1_301.83       0.4672          1.0690            1.0721         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                404.81       259.06       663.87       0.1292          1.3817            1.3866         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               404.81       263.24       668.05       0.1292          1.3817            1.3866         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               404.81       269.35       674.16       0.1292          1.3817            1.3866         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               404.81       328.98       733.80       0.3969          1.0827            1.0824         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               404.81       600.29     1_005.10       0.5361          1.0458            1.0441         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              404.81       333.52       738.33       0.3967          1.0828            1.0824         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              404.81       604.84     1_009.65       0.5357          1.0459            1.0442         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              404.81       340.45       745.26       0.3967          1.0828            1.0824         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              404.81       595.08       999.89       0.5357          1.0459            1.0442         3.36
IVF-Binary-512-nl158-sign (self)                         404.81       896.99     1_301.80       0.4096          1.0874            1.0907         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               284.77       265.12       549.89       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               284.77       266.08       550.86       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               284.77       306.17       590.94       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              284.77       340.37       625.14       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              284.77       588.06       872.84       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              284.77       343.49       628.26       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              284.77       593.82       878.59       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              284.77       348.41       633.18       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              284.77       611.79       896.56       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-sign (self)                         284.77       920.73     1_205.50       0.4111          1.0869            1.0902         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               331.77       274.91       606.68       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               331.77       270.65       602.42       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               331.77       275.26       607.03       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              331.77       353.93       685.70       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              331.77       594.94       926.71       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              331.77       341.84       673.61       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              331.77       598.89       930.66       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              331.77       344.63       676.40       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              331.77       603.25       935.02       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-sign (self)                         331.77       946.30     1_278.07       0.4138          1.0859            1.0894         3.67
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
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.58     1_925.14     2_025.72       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.58     6_521.54     6_622.12       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                233.27       322.45       555.72       0.0662          1.3769            1.3786         2.28
ExhaustiveBinary-256-random-rf10 (query)                 233.27       444.60       677.87       0.2741          1.1112            1.1017         2.28
ExhaustiveBinary-256-random-rf20 (query)                 233.27       596.49       829.76       0.3877          1.0706            1.0590         2.28
ExhaustiveBinary-256-random (self)                       233.27     1_322.57     1_555.84       0.2874          1.1077            1.0994         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   394.61       284.54       679.16       0.0653          1.3793            1.3770         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    394.61       432.40       827.01       0.2701          1.1138            1.1018         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    394.61       599.06       993.67       0.3852          1.0726            1.0585         2.28
ExhaustiveBinary-256-pca (self)                          394.61     1_333.98     1_728.59       0.2820          1.1100            1.0990         2.28
ExhaustiveBinary-512-random_no_rr (query)                298.28       411.40       709.68       0.0934          1.3249            1.3316         4.55
ExhaustiveBinary-512-random-rf10 (query)                 298.28       567.78       866.06       0.3220          1.0860            1.0806         4.55
ExhaustiveBinary-512-random-rf20 (query)                 298.28       731.86     1_030.15       0.4345          1.0527            1.0485         4.55
ExhaustiveBinary-512-random (self)                       298.28     1_827.09     2_125.38       0.3344          1.0826            1.0842         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   492.10       411.67       903.77       0.0951          1.3226            1.3263         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    492.10       571.64     1_063.74       0.3246          1.0847            1.0788         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    492.10       733.40     1_225.50       0.4400          1.0517            1.0468         4.55
ExhaustiveBinary-512-pca (self)                          492.10     1_822.01     2_314.11       0.3361          1.0819            1.0825         4.55
ExhaustiveBinary-1024-random_no_rr (query)               500.71       632.05     1_132.77       0.1319          1.2685            1.2723         9.11
ExhaustiveBinary-1024-random-rf10 (query)                500.71       810.58     1_311.29       0.3742          1.0644            1.0666         9.11
ExhaustiveBinary-1024-random-rf20 (query)                500.71       991.47     1_492.18       0.4906          1.0386            1.0390         9.11
ExhaustiveBinary-1024-random (self)                      500.71     2_657.05     3_157.76       0.3823          1.0666            1.0715         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  698.42       650.74     1_349.16       0.1355          1.2623            1.2651         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   698.42       820.90     1_519.32       0.3804          1.0622            1.0643         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   698.42     1_000.41     1_698.84       0.4993          1.0369            1.0374         9.11
ExhaustiveBinary-1024-pca (self)                         698.42     2_679.51     3_377.93       0.3870          1.0651            1.0695         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  132.65       850.29       982.94       0.1284          1.2822            1.2821         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   132.65       925.50     1_058.16       0.3618          1.0706            1.0699         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   132.65     1_443.33     1_575.98       0.4847          1.0407            1.0395         4.58
ExhaustiveBinary-768-sign (self)                         132.65     3_023.89     3_156.54       0.3694          1.0716            1.0747         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              669.43        98.37       767.80       0.0717          1.3654            1.3713         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             669.43        98.88       768.31       0.0717          1.3654            1.3713         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             669.43       103.76       773.19       0.0717          1.3654            1.3713         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             669.43       197.87       867.30       0.2882          1.1032            1.0952         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             669.43       313.91       983.34       0.4024          1.0646            1.0558         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            669.43       225.78       895.21       0.2880          1.1033            1.0952         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            669.43       322.05       991.48       0.4019          1.0646            1.0558         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            669.43       200.51       869.94       0.2880          1.1033            1.0952         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            669.43       314.43       983.86       0.4019          1.0646            1.0558         2.74
IVF-Binary-256-nl158-random (self)                       669.43       429.24     1_098.66       0.3017          1.0989            1.0947         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             466.14        96.73       562.88       0.0767          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             466.14        94.68       560.82       0.0766          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             466.14        96.11       562.25       0.0766          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            466.14       207.10       673.25       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            466.14       320.55       786.69       0.4133          1.0600            1.0531         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            466.14       201.14       667.28       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            466.14       322.32       788.47       0.4132          1.0600            1.0531         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            466.14       202.72       668.86       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            466.14       326.75       792.89       0.4132          1.0600            1.0531         2.93
IVF-Binary-256-nl223-random (self)                       466.14       415.79       881.94       0.3130          1.0920            1.0906         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             551.12       102.89       654.02       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             551.12       103.28       654.41       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             551.12       104.84       655.96       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            551.12       213.97       765.09       0.3158          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            551.12       345.53       896.66       0.4294          1.0546            1.0494         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            551.12       213.04       764.16       0.3157          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            551.12       335.10       886.22       0.4293          1.0546            1.0494         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            551.12       215.52       766.64       0.3157          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            551.12       336.36       887.48       0.4293          1.0547            1.0494         3.21
IVF-Binary-256-nl316-random (self)                       551.12       459.19     1_010.31       0.3296          1.0820            1.0840         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 861.90        84.09       945.99       0.0712          1.3661            1.3696         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                861.90        86.59       948.49       0.0712          1.3661            1.3696         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                861.90        89.32       951.22       0.0712          1.3661            1.3696         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                861.90       199.99     1_061.89       0.2836          1.1060            1.0947         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                861.90       315.60     1_177.50       0.3991          1.0670            1.0556         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               861.90       191.60     1_053.50       0.2834          1.1060            1.0947         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               861.90       313.24     1_175.14       0.3987          1.0670            1.0556         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               861.90       198.04     1_059.94       0.2834          1.1060            1.0947         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               861.90       320.63     1_182.53       0.3987          1.0670            1.0556         2.74
IVF-Binary-256-nl158-pca (self)                          861.90       387.46     1_249.36       0.2954          1.1018            1.0949         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                718.83        94.58       813.41       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                718.83        93.25       812.08       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                718.83        95.45       814.27       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               718.83       202.14       920.97       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               718.83       329.14     1_047.97       0.4111          1.0605            1.0529         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               718.83       220.50       939.32       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               718.83       325.59     1_044.42       0.4109          1.0605            1.0529         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               718.83       205.01       923.84       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               718.83       328.76     1_047.59       0.4109          1.0605            1.0529         2.93
IVF-Binary-256-nl223-pca (self)                          718.83       420.58     1_139.41       0.3086          1.0922            1.0903         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                735.38       102.46       837.84       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                735.38       102.29       837.67       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                735.38       104.25       839.63       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               735.38       213.91       949.29       0.3099          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               735.38       331.71     1_067.09       0.4237          1.0569            1.0501         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               735.38       209.19       944.57       0.3098          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               735.38       333.17     1_068.55       0.4237          1.0569            1.0501         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               735.38       211.69       947.07       0.3098          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               735.38       343.56     1_078.94       0.4236          1.0569            1.0501         3.21
IVF-Binary-256-nl316-pca (self)                          735.38       465.50     1_200.88       0.3216          1.0842            1.0848         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              750.51       120.05       870.56       0.0979          1.3172            1.3238         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             750.51       123.53       874.04       0.0979          1.3172            1.3238         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             750.51       126.46       876.97       0.0979          1.3172            1.3238         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             750.51       233.32       983.82       0.3289          1.0826            1.0789         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             750.51       354.24     1_104.75       0.4420          1.0501            1.0472         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            750.51       232.55       983.06       0.3288          1.0826            1.0789         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            750.51       360.02     1_110.53       0.4420          1.0501            1.0472         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            750.51       237.06       987.56       0.3288          1.0826            1.0789         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            750.51       364.43     1_114.93       0.4420          1.0501            1.0472         5.02
IVF-Binary-512-nl158-random (self)                       750.51       589.75     1_340.26       0.3408          1.0795            1.0827         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             575.16       129.37       704.53       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             575.16       131.19       706.35       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             575.16       134.60       709.75       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            575.16       243.59       818.74       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            575.16       366.32       941.48       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            575.16       249.94       825.09       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            575.16       373.03       948.19       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            575.16       248.57       823.72       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            575.16       374.70       949.85       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-random (self)                       575.16       621.40     1_196.56       0.3467          1.0771            1.0811         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             649.86       139.21       789.07       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             649.86       141.49       791.34       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             649.86       142.39       792.25       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            649.86       252.86       902.72       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            649.86       379.72     1_029.58       0.4550          1.0469            1.0448         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            649.86       252.65       902.51       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            649.86       381.04     1_030.90       0.4549          1.0469            1.0448         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            649.86       258.44       908.30       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            649.86       390.03     1_039.89       0.4549          1.0469            1.0448         5.48
IVF-Binary-512-nl316-random (self)                       649.86       642.93     1_292.79       0.3533          1.0738            1.0787         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)                 948.15       133.53     1_081.67       0.0991          1.3158            1.3193         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)                948.15       124.68     1_072.83       0.0991          1.3158            1.3193         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)                948.15       132.52     1_080.67       0.0991          1.3158            1.3193         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)                948.15       234.03     1_182.17       0.3315          1.0820            1.0771         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)                948.15       358.54     1_306.69       0.4459          1.0503            1.0460         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)               948.15       241.38     1_189.52       0.3314          1.0820            1.0771         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)               948.15       368.35     1_316.50       0.4458          1.0503            1.0460         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)               948.15       245.18     1_193.32       0.3314          1.0820            1.0771         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)               948.15       364.40     1_312.55       0.4458          1.0503            1.0460         5.02
IVF-Binary-512-nl158-pca (self)                          948.15       573.43     1_521.58       0.3418          1.0797            1.0813         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                763.82       134.47       898.29       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                763.82       141.18       905.00       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                763.82       140.02       903.84       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               763.82       250.90     1_014.72       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               763.82       369.48     1_133.30       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               763.82       248.43     1_012.25       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               763.82       372.47     1_136.29       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               763.82       253.60     1_017.42       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               763.82       378.43     1_142.25       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-pca (self)                          763.82       618.82     1_382.64       0.3477          1.0767            1.0799         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                942.47       142.01     1_084.48       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                942.47       141.83     1_084.31       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                942.47       145.76     1_088.23       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               942.47       256.12     1_198.59       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               942.47       379.45     1_321.92       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               942.47       255.77     1_198.24       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               942.47       380.90     1_323.38       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               942.47       260.42     1_202.89       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               942.47       389.16     1_331.63       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-pca (self)                          942.47       640.56     1_583.03       0.3534          1.0743            1.0778         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)           1_173.70       198.47     1_372.17       0.1345          1.2652            1.2700         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)          1_173.70       212.19     1_385.89       0.1345          1.2652            1.2700         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)          1_173.70       208.02     1_381.73       0.1345          1.2652            1.2700         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)          1_173.70       320.94     1_494.65       0.3775          1.0632            1.0658         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)          1_173.70       447.38     1_621.09       0.4935          1.0379            1.0386         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)         1_173.70       329.85     1_503.55       0.3775          1.0632            1.0658         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)         1_173.70       462.66     1_636.37       0.4935          1.0379            1.0386         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)         1_173.70       337.02     1_510.72       0.3775          1.0632            1.0658         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)         1_173.70       467.95     1_641.65       0.4935          1.0379            1.0386         9.57
IVF-Binary-1024-nl158-random (self)                    1_173.70       861.77     2_035.47       0.3852          1.0657            1.0708         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            778.29       209.14       987.43       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            778.29       209.63       987.92       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            778.29       215.30       993.59       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           778.29       342.10     1_120.39       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           778.29       468.37     1_246.66       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           778.29       342.16     1_120.46       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           778.29       487.88     1_266.18       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           778.29       352.00     1_130.29       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           778.29       483.79     1_262.08       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-random (self)                      778.29       937.96     1_716.25       0.3882          1.0648            1.0699         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            839.00       223.48     1_062.48       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            839.00       219.58     1_058.58       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            839.00       225.89     1_064.89       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           839.00       356.53     1_195.53       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           839.00       490.52     1_329.52       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           839.00       368.36     1_207.36       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           839.00       510.02     1_349.02       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           839.00       372.73     1_211.73       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           839.00       496.48     1_335.48       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-random (self)                      839.00       960.26     1_799.26       0.3916          1.0637            1.0688        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_134.51       201.80     1_336.31       0.1376          1.2595            1.2634         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_134.51       202.36     1_336.88       0.1376          1.2595            1.2634         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_134.51       210.60     1_345.11       0.1376          1.2595            1.2634         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_134.51       357.50     1_492.01       0.3834          1.0614            1.0637         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_134.51       454.29     1_588.80       0.5014          1.0366            1.0371         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_134.51       337.63     1_472.14       0.3834          1.0614            1.0637         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_134.51       473.86     1_608.37       0.5014          1.0366            1.0371         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_134.51       339.55     1_474.07       0.3834          1.0614            1.0637         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_134.51       472.28     1_606.79       0.5014          1.0366            1.0371         9.57
IVF-Binary-1024-nl158-pca (self)                       1_134.51       888.30     2_022.81       0.3894          1.0645            1.0690         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               989.37       216.14     1_205.51       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               989.37       215.99     1_205.36       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               989.37       217.05     1_206.42       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              989.37       344.53     1_333.90       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              989.37       468.95     1_458.32       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              989.37       352.17     1_341.54       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              989.37       474.10     1_463.47       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              989.37       349.91     1_339.29       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              989.37       490.16     1_479.53       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-pca (self)                         989.37       928.53     1_917.90       0.3926          1.0635            1.0681         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_051.18       223.57     1_274.75       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_051.18       219.87     1_271.05       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_051.18       263.27     1_314.46       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_051.18       357.03     1_408.21       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_051.18       535.40     1_586.59       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_051.18       409.69     1_460.87       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_051.18       498.82     1_550.01       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_051.18       362.01     1_413.19       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_051.18       494.34     1_545.52       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-pca (self)                       1_051.18       959.84     2_011.03       0.3956          1.0626            1.0672        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                573.82       381.71       955.52       0.1284          1.2835            1.2815         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               573.82       385.70       959.51       0.1284          1.2835            1.2815         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               573.82       391.06       964.87       0.1284          1.2835            1.2815         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               573.82       479.82     1_053.64       0.3643          1.0698            1.0695         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               573.82       859.83     1_433.65       0.4864          1.0404            1.0394         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              573.82       479.80     1_053.61       0.3642          1.0698            1.0695         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              573.82       867.42     1_441.23       0.4864          1.0404            1.0394         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              573.82       490.46     1_064.28       0.3642          1.0698            1.0695         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              573.82       872.81     1_446.62       0.4864          1.0404            1.0394         5.04
IVF-Binary-768-nl158-sign (self)                         573.82     1_326.11     1_899.93       0.3714          1.0711            1.0744         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               409.32       399.25       808.58       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               409.32       392.90       802.22       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               409.32       395.75       805.07       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              409.32       479.70       889.02       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              409.32       859.62     1_268.94       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              409.32       486.52       895.85       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              409.32       876.64     1_285.96       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              409.32       487.11       896.43       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              409.32       869.96     1_279.28       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-sign (self)                         409.32     1_343.53     1_752.85       0.3732          1.0703            1.0739         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               471.01       396.62       867.63       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               471.01       396.85       867.87       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               471.01       419.62       890.63       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              471.01       508.92       979.93       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              471.01       866.94     1_337.96       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              471.01       497.58       968.60       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              471.01       882.69     1_353.70       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              471.01       493.39       964.40       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              471.01       902.11     1_373.12       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-sign (self)                         471.01     1_374.68     1_845.70       0.3745          1.0699            1.0735         5.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.17       739.87       773.04       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.17     2_466.46     2_499.63       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 73.48       252.94       326.42       0.5519          1.8826            1.5884         1.78
ExhaustiveBinary-256-random-rf10 (query)                  73.48       376.18       449.66       0.9881          1.0022            1.0000         1.78
ExhaustiveBinary-256-random-rf20 (query)                  73.48       485.97       559.44       0.9980          1.0003            1.0000         1.78
ExhaustiveBinary-256-random (self)                        73.48     1_210.67     1_284.15       0.9881          1.0022            1.0000         1.78
ExhaustiveBinary-256-pca_no_rr (query)                    96.40       247.15       343.55       0.5930          1.6081            1.4152         1.78
ExhaustiveBinary-256-pca-rf10 (query)                     96.40       370.11       466.51       0.9919          1.0013            1.0000         1.78
ExhaustiveBinary-256-pca-rf20 (query)                     96.40       496.57       592.97       0.9988          1.0001            1.0000         1.78
ExhaustiveBinary-256-pca (self)                           96.40     1_212.28     1_308.68       0.9915          1.0014            1.0000         1.78
ExhaustiveBinary-512-random_no_rr (query)                 84.15       360.09       444.24       0.6306          1.5767            1.3633         3.55
ExhaustiveBinary-512-random-rf10 (query)                  84.15       486.58       570.73       0.9975          1.0004            1.0000         3.55
ExhaustiveBinary-512-random-rf20 (query)                  84.15       609.49       693.64       0.9998          1.0000            1.0000         3.55
ExhaustiveBinary-512-random (self)                        84.15     1_598.41     1_682.56       0.9973          1.0004            1.0000         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   108.21       361.84       470.05       0.6479          1.4884            1.3147         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    108.21       488.34       596.55       0.9983          1.0002            1.0000         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    108.21       610.64       718.85       0.9998          1.0000            1.0000         3.55
ExhaustiveBinary-512-pca (self)                          108.21     1_603.01     1_711.22       0.9981          1.0002            1.0000         3.55
ExhaustiveBinary-1024-random_no_rr (query)               118.41       537.16       655.56       0.6758          1.4452            1.2804         7.10
ExhaustiveBinary-1024-random-rf10 (query)                118.41       676.75       795.16       0.9995          1.0001            1.0000         7.10
ExhaustiveBinary-1024-random-rf20 (query)                118.41       794.98       913.39       0.9999          1.0000            1.0000         7.10
ExhaustiveBinary-1024-random (self)                      118.41     2_201.92     2_320.33       0.9993          1.0001            1.0000         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  142.72       532.57       675.28       0.6838          1.4142            1.2651         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   142.72       659.64       802.35       0.9996          1.0000            1.0000         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   142.72       809.65       952.36       1.0000          1.0000            1.0000         7.10
ExhaustiveBinary-1024-pca (self)                         142.72     2_201.33     2_344.04       0.9995          1.0001            1.0000         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   41.24       423.63       464.87       0.0376         19.4734           14.8778         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    41.24       454.92       496.16       0.1617          2.7567            2.6548         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    41.24       700.83       742.07       0.2739          1.9837            1.9249         1.53
ExhaustiveBinary-256-sign (self)                          41.24     1_491.64     1_532.88       0.1691          2.7353            2.6299         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              244.23        55.84       300.07       0.5659          1.6650            1.5101         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             244.23        65.56       309.80       0.5593          1.7235            1.5473         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             244.23        72.86       317.10       0.5573          1.7568            1.5619         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             244.23       122.41       366.64       0.9900          1.0019            1.0000         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             244.23       169.59       413.82       0.9963          1.0008            1.0000         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            244.23       126.73       370.97       0.9906          1.0017            1.0000         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            244.23       179.03       423.26       0.9986          1.0002            1.0000         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            244.23       137.27       381.50       0.9897          1.0018            1.0000         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            244.23       187.13       431.36       0.9984          1.0002            1.0000         1.93
IVF-Binary-256-nl158-random (self)                       244.23       317.30       561.53       0.9904          1.0017            1.0000         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             195.63        62.68       258.31       0.5628          1.6781            1.5260         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             195.63        54.20       249.83       0.5603          1.7037            1.5421         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             195.63        62.08       257.72       0.5576          1.7448            1.5600         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            195.63       111.80       307.43       0.9913          1.0015            1.0000         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            195.63       170.42       366.05       0.9984          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            195.63       114.78       310.41       0.9910          1.0016            1.0000         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            195.63       171.66       367.29       0.9986          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            195.63       123.92       319.55       0.9900          1.0017            1.0000         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            195.63       182.53       378.17       0.9985          1.0002            1.0000         2.00
IVF-Binary-256-nl223-random (self)                       195.63       290.46       486.09       0.9907          1.0016            1.0000         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             219.02        53.72       272.74       0.5631          1.6756            1.5249         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             219.02        55.34       274.36       0.5617          1.6898            1.5331         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             219.02        61.73       280.75       0.5587          1.7346            1.5511         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            219.02       112.37       331.39       0.9916          1.0014            1.0000         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            219.02       171.30       390.32       0.9987          1.0002            1.0000         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            219.02       114.76       333.78       0.9914          1.0014            1.0000         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            219.02       174.75       393.77       0.9988          1.0002            1.0000         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            219.02       122.43       341.45       0.9904          1.0017            1.0000         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            219.02       178.13       397.15       0.9986          1.0002            1.0000         2.09
IVF-Binary-256-nl316-random (self)                       219.02       294.11       513.13       0.9912          1.0015            1.0000         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 270.51        49.89       320.40       0.6041          1.4864            1.3741         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                270.51        55.99       326.50       0.5993          1.5196            1.3915         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                270.51        65.16       335.67       0.5977          1.5391            1.3979         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                270.51       110.85       381.37       0.9923          1.0014            1.0000         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                270.51       166.94       437.45       0.9966          1.0007            1.0000         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               270.51       119.02       389.53       0.9933          1.0010            1.0000         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               270.51       177.29       447.80       0.9990          1.0001            1.0000         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               270.51       128.67       399.19       0.9928          1.0011            1.0000         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               270.51       189.50       460.01       0.9990          1.0001            1.0000         1.93
IVF-Binary-256-nl158-pca (self)                          270.51       320.11       590.62       0.9929          1.0011            1.0000         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                266.15        51.39       317.53       0.6022          1.4952            1.3803         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                266.15        55.56       321.70       0.6001          1.5103            1.3880         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                266.15        61.91       328.06       0.5981          1.5331            1.3963         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               266.15       111.22       377.36       0.9935          1.0010            1.0000         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               266.15       168.76       434.91       0.9987          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               266.15       116.74       382.88       0.9933          1.0010            1.0000         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               266.15       170.32       436.47       0.9990          1.0001            1.0000         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               266.15       122.40       388.54       0.9928          1.0011            1.0000         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               266.15       179.17       445.32       0.9990          1.0001            1.0000         2.00
IVF-Binary-256-nl223-pca (self)                          266.15       287.01       553.16       0.9930          1.0011            1.0000         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                493.39        56.15       549.54       0.6016          1.4963            1.3821         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                493.39        77.77       571.16       0.6007          1.5047            1.3864         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                493.39        64.32       557.71       0.5987          1.5267            1.3946         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               493.39       112.17       605.56       0.9938          1.0009            1.0000         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               493.39       168.67       662.06       0.9989          1.0001            1.0000         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               493.39       112.88       606.27       0.9937          1.0010            1.0000         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               493.39       170.08       663.47       0.9991          1.0001            1.0000         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               493.39       119.99       613.38       0.9931          1.0011            1.0000         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               493.39       180.24       673.63       0.9991          1.0001            1.0000         2.09
IVF-Binary-256-nl316-pca (self)                          493.39       281.68       775.07       0.9933          1.0011            1.0000         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              285.49        69.05       354.55       0.6413          1.4450            1.3286         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             285.49        80.31       365.80       0.6358          1.4838            1.3485         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             285.49        91.67       377.16       0.6339          1.5064            1.3542         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             285.49       131.90       417.40       0.9959          1.0008            1.0000         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             285.49       186.45       471.94       0.9972          1.0007            1.0000         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            285.49       144.08       429.57       0.9980          1.0003            1.0000         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            285.49       204.23       489.72       0.9998          1.0000            1.0000         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            285.49       162.77       448.26       0.9978          1.0003            1.0000         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            285.49       217.37       502.87       0.9998          1.0000            1.0000         3.71
IVF-Binary-512-nl158-random (self)                       285.49       398.92       684.41       0.9978          1.0003            1.0000         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             193.68        69.60       263.29       0.6386          1.4543            1.3368         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             193.68        74.99       268.67       0.6363          1.4730            1.3448         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             193.68        87.72       281.40       0.6339          1.5008            1.3535         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            193.68       134.01       327.69       0.9978          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            193.68       188.24       381.92       0.9993          1.0001            1.0000         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            193.68       138.49       332.18       0.9980          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            193.68       194.90       388.58       0.9997          1.0000            1.0000         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            193.68       149.31       342.99       0.9979          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            193.68       208.47       402.15       0.9998          1.0000            1.0000         3.77
IVF-Binary-512-nl223-random (self)                       193.68       363.02       556.71       0.9978          1.0003            1.0000         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             240.89        71.75       312.65       0.6384          1.4561            1.3391         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             240.89        80.69       321.59       0.6372          1.4667            1.3435         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             240.89        86.30       327.19       0.6344          1.4971            1.3518         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            240.89       145.50       386.39       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            240.89       206.74       447.63       0.9995          1.0001            1.0000         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            240.89       141.09       381.98       0.9981          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            240.89       214.05       454.94       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            240.89       171.56       412.46       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            240.89       214.43       455.33       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-random (self)                       240.89       362.91       603.81       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 297.00        69.15       366.15       0.6577          1.3876            1.2868         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                297.00        82.45       379.45       0.6525          1.4199            1.3023         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                297.00        94.74       391.74       0.6509          1.4373            1.3074         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                297.00       138.19       435.18       0.9963          1.0008            1.0000         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                297.00       188.43       485.43       0.9971          1.0007            1.0000         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               297.00       152.43       449.42       0.9986          1.0002            1.0000         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               297.00       210.17       507.17       0.9998          1.0000            1.0000         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               297.00       158.12       455.12       0.9984          1.0002            1.0000         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               297.00       221.30       518.29       0.9999          1.0000            1.0000         3.71
IVF-Binary-512-nl158-pca (self)                          297.00       396.27       693.27       0.9985          1.0002            1.0000         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                228.98        69.60       298.59       0.6553          1.3966            1.2913         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                228.98        75.22       304.20       0.6532          1.4106            1.2977         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                228.98        87.12       316.10       0.6513          1.4322            1.3056         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               228.98       132.16       361.15       0.9983          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               228.98       192.82       421.80       0.9994          1.0001            1.0000         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               228.98       138.62       367.61       0.9985          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               228.98       197.32       426.31       0.9998          1.0000            1.0000         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               228.98       153.19       382.18       0.9984          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               228.98       208.91       437.90       0.9999          1.0000            1.0000         3.77
IVF-Binary-512-nl223-pca (self)                          228.98       362.41       591.40       0.9985          1.0002            1.0000         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                256.68        71.29       327.97       0.6548          1.3991            1.2940         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                256.68        75.18       331.86       0.6538          1.4070            1.2973         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                256.68        84.42       341.10       0.6515          1.4289            1.3052         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               256.68       133.07       389.75       0.9985          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               256.68       203.90       460.58       0.9995          1.0001            1.0000         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               256.68       133.71       390.39       0.9986          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               256.68       194.57       451.26       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               256.68       144.90       401.58       0.9985          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               256.68       204.68       461.36       0.9999          1.0000            1.0000         3.86
IVF-Binary-512-nl316-pca (self)                          256.68       366.49       623.17       0.9986          1.0002            1.0000         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             297.51       100.14       397.65       0.6850          1.3503            1.2541         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            297.51       116.83       414.34       0.6800          1.3813            1.2699         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            297.51       135.28       432.79       0.6782          1.3988            1.2746         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            297.51       165.85       463.36       0.9970          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            297.51       225.63       523.13       0.9972          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           297.51       184.68       482.19       0.9996          1.0001            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           297.51       253.51       551.02       0.9999          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           297.51       213.49       511.00       0.9996          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           297.51       267.68       565.19       0.9999          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-random (self)                      297.51       540.92       838.43       0.9994          1.0001            1.0000         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            228.39       107.25       335.64       0.6827          1.3604            1.2598         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            228.39       111.52       339.91       0.6806          1.3751            1.2657         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            228.39       128.50       356.89       0.6785          1.3958            1.2733         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           228.39       168.29       396.68       0.9991          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           228.39       234.19       462.58       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           228.39       179.52       407.91       0.9995          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           228.39       237.55       465.94       0.9998          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           228.39       193.06       421.45       0.9996          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           228.39       260.09       488.48       0.9999          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-random (self)                      228.39       502.06       730.45       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            278.71       106.05       384.76       0.6820          1.3626            1.2613         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            278.71       110.20       388.91       0.6810          1.3706            1.2646         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            278.71       132.81       411.52       0.6786          1.3927            1.2726         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           278.71       168.86       447.57       0.9993          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           278.71       230.30       509.01       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           278.71       171.57       450.28       0.9995          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           278.71       233.05       511.76       0.9998          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           278.71       188.28       466.99       0.9996          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           278.71       255.67       534.37       0.9999          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-random (self)                      278.71       497.25       775.96       0.9994          1.0001            1.0000         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                330.94       100.10       431.04       0.6928          1.3307            1.2401         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               330.94       118.14       449.08       0.6877          1.3588            1.2547         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               330.94       135.27       466.20       0.6861          1.3745            1.2595         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               330.94       175.96       506.90       0.9971          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               330.94       225.11       556.05       0.9972          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              330.94       185.67       516.60       0.9996          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              330.94       247.99       578.93       0.9999          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              330.94       203.09       534.03       0.9996          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              330.94       267.13       598.06       1.0000          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-pca (self)                         330.94       548.29       879.23       0.9996          1.0001            1.0000         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               272.01       105.39       377.40       0.6901          1.3419            1.2466         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               272.01       116.65       388.66       0.6881          1.3546            1.2524         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               272.01       131.74       403.75       0.6861          1.3743            1.2579         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              272.01       168.73       440.74       0.9992          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              272.01       231.07       503.07       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              272.01       175.43       447.44       0.9996          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              272.01       247.71       519.72       0.9998          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              272.01       193.51       465.51       0.9996          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              272.01       257.86       529.87       1.0000          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-pca (self)                         272.01       507.58       779.58       0.9995          1.0001            1.0000         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               295.31       108.43       403.74       0.6896          1.3424            1.2461         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               295.31       112.63       407.94       0.6887          1.3491            1.2492         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               295.31       124.45       419.76       0.6866          1.3683            1.2569         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              295.31       169.06       464.38       0.9994          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              295.31       228.56       523.87       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              295.31       171.48       466.79       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              295.31       239.16       534.47       0.9998          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              295.31       194.57       489.88       0.9997          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              295.31       248.43       543.74       1.0000          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-pca (self)                         295.31       516.35       811.66       0.9995          1.0001            1.0000         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                219.45       157.61       377.06       0.0702          6.5012            5.9593         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               219.45       170.79       390.24       0.0569          7.6990            7.0407         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               219.45       181.86       401.31       0.0516          8.5681            7.7948         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               219.45       198.03       417.47       0.4086          1.5860            1.5019         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               219.45       342.17       561.61       0.6588          1.2254            1.1711         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              219.45       208.55       428.00       0.3190          1.8128            1.7163         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              219.45       363.03       582.47       0.4987          1.4165            1.3496         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              219.45       223.23       442.68       0.2839          1.9440            1.8465         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              219.45       385.58       605.03       0.4258          1.5383            1.4599         1.68
IVF-Binary-256-nl158-sign (self)                         219.45       621.95       841.39       0.3247          1.8006            1.7051         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               236.14       155.14       391.29       0.0657          6.5478            6.0793         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               236.14       159.96       396.11       0.0605          7.0103            6.4875         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               236.14       171.72       407.87       0.0536          7.9113            7.3016         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              236.14       195.23       431.37       0.3689          1.6592            1.5777         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              236.14       335.85       571.99       0.5986          1.2821            1.2287         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              236.14       196.68       432.82       0.3351          1.7485            1.6627         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              236.14       355.08       591.22       0.5338          1.3563            1.2976         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              236.14       207.64       443.78       0.2928          1.8998            1.8082         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              236.14       363.83       599.97       0.4453          1.4917            1.4259         1.74
IVF-Binary-256-nl223-sign (self)                         236.14       563.77       799.91       0.3404          1.7398            1.6540         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               194.30       150.54       344.83       0.0654          6.5521            6.1037         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               194.30       152.62       346.92       0.0628          6.7792            6.3025         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               194.30       162.94       357.24       0.0562          7.5430            6.9699         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              194.30       190.15       384.45       0.3629          1.6757            1.5919         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              194.30       332.51       526.80       0.5856          1.2996            1.2410         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              194.30       195.48       389.77       0.3461          1.7205            1.6321         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              194.30       346.02       540.32       0.5530          1.3369            1.2786         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              194.30       204.57       398.86       0.3042          1.8584            1.7663         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              194.30       357.69       551.99       0.4668          1.4566            1.3918         1.84
IVF-Binary-256-nl316-sign (self)                         194.30       544.92       739.22       0.3516          1.7088            1.6228         1.84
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
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.31     1_379.09     1_447.39       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.31     4_629.36     4_697.67       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                135.91       266.28       402.18       0.5547          1.7646            1.5366         2.03
ExhaustiveBinary-256-random-rf10 (query)                 135.91       418.78       554.69       0.9898          1.0017            1.0000         2.03
ExhaustiveBinary-256-random-rf20 (query)                 135.91       561.38       697.29       0.9985          1.0002            1.0000         2.03
ExhaustiveBinary-256-random (self)                       135.91     1_330.73     1_466.64       0.9899          1.0016            1.0000         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   222.10       271.00       493.10       0.5767          1.6243            1.4311         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    222.10       441.97       664.06       0.9904          1.0016            1.0000         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    222.10       577.97       800.06       0.9984          1.0002            1.0000         2.03
ExhaustiveBinary-256-pca (self)                          222.10     1_329.74     1_551.84       0.9905          1.0016            1.0000         2.03
ExhaustiveBinary-512-random_no_rr (query)                205.09       390.68       595.76       0.6013          1.6760            1.4608         4.05
ExhaustiveBinary-512-random-rf10 (query)                 205.09       551.82       756.91       0.9977          1.0003            1.0000         4.05
ExhaustiveBinary-512-random-rf20 (query)                 205.09       743.93       949.02       0.9998          1.0000            1.0000         4.05
ExhaustiveBinary-512-random (self)                       205.09     1_757.47     1_962.56       0.9975          1.0003            1.0000         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   292.38       389.50       681.88       0.6443          1.4426            1.3064         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    292.38       545.87       838.25       0.9985          1.0002            1.0000         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    292.38       705.97       998.35       0.9999          1.0000            1.0000         4.05
ExhaustiveBinary-512-pca (self)                          292.38     1_754.01     2_046.38       0.9984          1.0002            1.0000         4.05
ExhaustiveBinary-1024-random_no_rr (query)               256.72       597.50       854.22       0.6624          1.4553            1.3048         8.11
ExhaustiveBinary-1024-random-rf10 (query)                256.72       766.45     1_023.17       0.9995          1.0001            1.0000         8.11
ExhaustiveBinary-1024-random-rf20 (query)                256.72       914.24     1_170.96       1.0000          1.0000            1.0000         8.11
ExhaustiveBinary-1024-random (self)                      256.72     2_499.67     2_756.39       0.9994          1.0001            1.0000         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  345.73       599.68       945.41       0.6865          1.3603            1.2383         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   345.73       761.59     1_107.32       0.9996          1.0001            1.0000         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   345.73       914.55     1_260.28       1.0000          1.0000            1.0000         8.11
ExhaustiveBinary-1024-pca (self)                         345.73     2_501.60     2_847.34       0.9996          1.0001            1.0000         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   88.62       643.15       731.77       0.0400         18.1511           13.6734         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    88.62       703.72       792.34       0.1821          2.5573            2.4620         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    88.62     1_073.62     1_162.25       0.3140          1.8429            1.7786         3.05
ExhaustiveBinary-512-sign (self)                          88.62     2_286.28     2_374.90       0.1897          2.5286            2.4283         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              455.13        82.88       538.01       0.5634          1.6373            1.4869         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             455.13        90.71       545.83       0.5600          1.6733            1.5065         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             455.13       101.95       557.08       0.5587          1.6948            1.5123         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             455.13       169.97       625.10       0.9915          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             455.13       276.32       731.45       0.9978          1.0004            1.0000         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            455.13       181.21       636.34       0.9913          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            455.13       277.13       732.26       0.9988          1.0001            1.0000         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            455.13       186.62       641.75       0.9906          1.0015            1.0000         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            455.13       284.90       740.03       0.9987          1.0002            1.0000         2.34
IVF-Binary-256-nl158-random (self)                       455.13       389.56       844.69       0.9915          1.0013            1.0000         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             332.79        79.63       412.41       0.5614          1.6502            1.4940         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             332.79        81.98       414.76       0.5601          1.6630            1.5026         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             332.79        89.13       421.92       0.5587          1.6842            1.5117         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            332.79       173.85       506.63       0.9922          1.0012            1.0000         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            332.79       270.12       602.91       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            332.79       177.34       510.13       0.9918          1.0013            1.0000         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            332.79       273.62       606.41       0.9989          1.0001            1.0000         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            332.79       179.77       512.56       0.9910          1.0014            1.0000         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            332.79       281.08       613.87       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-random (self)                       332.79       386.65       719.43       0.9920          1.0012            1.0000         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             413.45        84.02       497.47       0.5614          1.6495            1.4999         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             413.45        86.95       500.40       0.5610          1.6549            1.5018         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             413.45        92.52       505.97       0.5597          1.6741            1.5100         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            413.45       180.46       593.91       0.9924          1.0011            1.0000         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            413.45       288.07       701.52       0.9991          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            413.45       174.53       587.98       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            413.45       282.54       695.99       0.9990          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            413.45       180.99       594.44       0.9914          1.0013            1.0000         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            413.45       292.88       706.33       0.9988          1.0001            1.0000         2.65
IVF-Binary-256-nl316-random (self)                       413.45       388.68       802.13       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 543.71        72.89       616.59       0.5836          1.5300            1.4064         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                543.71        79.35       623.06       0.5809          1.5561            1.4172         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                543.71        90.09       633.79       0.5800          1.5725            1.4204         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                543.71       168.25       711.96       0.9915          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                543.71       275.62       819.32       0.9977          1.0004            1.0000         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               543.71       172.45       716.16       0.9915          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               543.71       273.50       817.21       0.9987          1.0002            1.0000         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               543.71       179.35       723.06       0.9911          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               543.71       279.93       823.63       0.9986          1.0002            1.0000         2.34
IVF-Binary-256-nl158-pca (self)                          543.71       385.54       929.25       0.9916          1.0014            1.0000         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                417.84        80.34       498.18       0.5829          1.5345            1.4098         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                417.84        81.41       499.25       0.5819          1.5433            1.4140         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                417.84        89.15       506.99       0.5807          1.5577            1.4197         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               417.84       172.21       590.04       0.9924          1.0012            1.0000         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               417.84       281.13       698.97       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               417.84       170.21       588.05       0.9919          1.0013            1.0000         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               417.84       276.92       694.76       0.9989          1.0001            1.0000         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               417.84       179.13       596.96       0.9913          1.0014            1.0000         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               417.84       283.23       701.07       0.9987          1.0002            1.0000         2.46
IVF-Binary-256-nl223-pca (self)                          417.84       381.00       798.83       0.9921          1.0013            1.0000         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                465.15        84.58       549.73       0.5828          1.5372            1.4101         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                465.15        84.28       549.43       0.5823          1.5411            1.4120         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                465.15        92.75       557.90       0.5813          1.5534            1.4174         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               465.15       176.98       642.13       0.9923          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               465.15       273.59       738.74       0.9989          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               465.15       172.46       637.61       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               465.15       276.33       741.48       0.9989          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               465.15       189.03       654.18       0.9915          1.0013            1.0000         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               465.15       282.33       747.48       0.9988          1.0002            1.0000         2.65
IVF-Binary-256-nl316-pca (self)                          465.15       383.75       848.90       0.9923          1.0012            1.0000         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              528.72       100.47       629.19       0.6086          1.5700            1.4226         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             528.72       112.28       641.00       0.6048          1.6057            1.4407         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             528.72       123.43       652.15       0.6035          1.6257            1.4476         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             528.72       193.23       721.95       0.9971          1.0004            1.0000         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             528.72       310.42       839.13       0.9985          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            528.72       205.07       733.78       0.9981          1.0002            1.0000         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            528.72       306.99       835.71       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            528.72       216.77       745.49       0.9979          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            528.72       321.59       850.31       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-random (self)                       528.72       514.07     1_042.78       0.9980          1.0003            1.0000         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             409.72       106.38       516.10       0.6070          1.5829            1.4302         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             409.72       110.82       520.54       0.6056          1.5947            1.4377         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             409.72       123.15       532.87       0.6042          1.6130            1.4461         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            409.72       199.84       609.56       0.9982          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            409.72       301.64       711.36       0.9996          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            409.72       202.65       612.37       0.9983          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            409.72       306.13       715.85       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            409.72       224.56       634.29       0.9980          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            409.72       319.92       729.64       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-random (self)                       409.72       496.10       905.82       0.9982          1.0002            1.0000         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             458.34       115.67       574.00       0.6066          1.5816            1.4306         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             458.34       113.85       572.19       0.6060          1.5872            1.4332         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             458.34       123.44       581.78       0.6046          1.6067            1.4417         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            458.34       206.60       664.94       0.9984          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            458.34       307.55       765.89       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            458.34       203.86       662.19       0.9984          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            458.34       310.81       769.14       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            458.34       215.13       673.47       0.9982          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            458.34       323.50       781.84       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-random (self)                       458.34       486.02       944.36       0.9983          1.0002            1.0000         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 599.71        98.51       698.22       0.6495          1.3870            1.2897         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                599.71       111.10       710.81       0.6469          1.4063            1.2984         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                599.71       122.72       722.43       0.6459          1.4169            1.3015         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                599.71       193.25       792.96       0.9975          1.0004            1.0000         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                599.71       293.85       893.56       0.9985          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               599.71       203.41       803.12       0.9986          1.0002            1.0000         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               599.71       312.17       911.88       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               599.71       215.32       815.03       0.9986          1.0002            1.0000         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               599.71       323.04       922.75       0.9999          1.0000            1.0000         4.36
IVF-Binary-512-nl158-pca (self)                          599.71       513.74     1_113.46       0.9986          1.0002            1.0000         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                500.81       108.64       609.44       0.6485          1.3923            1.2910         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                500.81       111.04       611.85       0.6475          1.3989            1.2951         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                500.81       123.15       623.96       0.6463          1.4102            1.2992         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               500.81       199.97       700.78       0.9986          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               500.81       303.62       804.43       0.9996          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               500.81       204.94       705.74       0.9987          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               500.81       309.88       810.69       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               500.81       217.95       718.76       0.9986          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               500.81       322.26       823.07       0.9999          1.0000            1.0000         4.49
IVF-Binary-512-nl223-pca (self)                          500.81       492.55       993.36       0.9987          1.0002            1.0000         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                544.49       110.99       655.48       0.6479          1.3962            1.2944         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                544.49       113.86       658.35       0.6475          1.3988            1.2956         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                544.49       125.38       669.87       0.6465          1.4082            1.2988         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               544.49       202.93       747.42       0.9987          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               544.49       304.69       849.18       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               544.49       204.44       748.93       0.9987          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               544.49       311.85       856.33       0.9999          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               544.49       214.23       758.72       0.9986          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               544.49       327.14       871.63       0.9999          1.0000            1.0000         4.67
IVF-Binary-512-nl316-pca (self)                          544.49       485.00     1_029.48       0.9987          1.0001            1.0000         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             580.44       158.64       739.08       0.6684          1.3902            1.2852         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            580.44       175.31       755.75       0.6650          1.4127            1.2951         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            580.44       186.38       766.82       0.6638          1.4277            1.2989         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            580.44       251.87       832.31       0.9982          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            580.44       352.52       932.96       0.9985          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           580.44       270.10       850.54       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           580.44       381.73       962.17       0.9999          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           580.44       289.45       869.89       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           580.44       400.48       980.92       0.9999          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-random (self)                      580.44       747.91     1_328.36       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            464.19       162.02       626.21       0.6665          1.4019            1.2893         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            464.19       166.83       631.01       0.6653          1.4101            1.2935         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            464.19       186.55       650.74       0.6639          1.4229            1.2995         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           464.19       258.02       722.20       0.9994          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           464.19       366.04       830.23       0.9997          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           464.19       265.15       729.33       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           464.19       393.53       857.72       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           464.19       289.14       753.33       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           464.19       411.84       876.02       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-random (self)                      464.19       723.64     1_187.83       0.9995          1.0001            1.0000         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            507.98       172.05       680.03       0.6661          1.4029            1.2911         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            507.98       173.44       681.42       0.6658          1.4056            1.2923         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            507.98       190.79       698.77       0.6646          1.4176            1.2976         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           507.98       269.54       777.52       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           507.98       375.68       883.66       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           507.98       266.03       774.01       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           507.98       380.66       888.64       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           507.98       283.36       791.34       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           507.98       397.58       905.56       1.0000          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-random (self)                      507.98       713.88     1_221.86       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                668.31       155.33       823.64       0.6911          1.3166            1.2268         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               668.31       170.62       838.93       0.6886          1.3332            1.2328         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               668.31       191.54       859.85       0.6877          1.3423            1.2348         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               668.31       248.61       916.93       0.9983          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               668.31       348.31     1_016.62       0.9985          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              668.31       266.05       934.36       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              668.31       372.51     1_040.82       0.9999          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              668.31       285.85       954.16       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              668.31       395.69     1_064.00       1.0000          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-pca (self)                         668.31       747.27     1_415.58       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               561.32       164.58       725.90       0.6899          1.3227            1.2295         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               561.32       169.65       730.97       0.6889          1.3281            1.2312         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               561.32       186.66       747.98       0.6878          1.3378            1.2349         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              561.32       259.33       820.66       0.9994          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              561.32       364.93       926.25       0.9997          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              561.32       263.27       824.59       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              561.32       372.12       933.44       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              561.32       282.67       843.99       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              561.32       403.59       964.91       1.0000          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-pca (self)                         561.32       732.52     1_293.84       0.9996          1.0000            1.0000         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               606.61       172.07       778.68       0.6894          1.3254            1.2310         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               606.61       180.66       787.27       0.6891          1.3273            1.2321         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               606.61       187.24       793.85       0.6881          1.3357            1.2348         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              606.61       267.22       873.83       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              606.61       372.31       978.93       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              606.61       268.97       875.58       0.9997          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              606.61       386.07       992.68       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              606.61       284.06       890.68       0.9997          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              606.61       394.39     1_001.00       1.0000          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-pca (self)                         606.61       717.59     1_324.20       0.9996          1.0000            1.0000         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                410.78       259.91       670.68       0.0599          7.8187            7.0837         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               410.78       276.92       687.70       0.0531          8.8976            7.9526         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               410.78       293.63       704.41       0.0490          9.8779            8.5677         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               410.78       330.85       741.63       0.3280          1.8159            1.7167         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               410.78       585.57       996.35       0.5253          1.3907            1.3172         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              410.78       344.71       755.49       0.2847          1.9641            1.8465         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              410.78       610.90     1_021.68       0.4484          1.5123            1.4339         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              410.78       363.66       774.44       0.2613          2.0647            1.9344         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              410.78       629.46     1_040.23       0.4068          1.5960            1.5104         3.36
IVF-Binary-512-nl158-sign (self)                         410.78       982.26     1_393.03       0.2912          1.9452            1.8236         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               280.15       264.43       544.58       0.0577          7.8281            7.1585         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               280.15       281.44       561.59       0.0546          8.3001            7.5057         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               280.15       285.71       565.86       0.0505          9.1439            8.1402         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              280.15       335.64       615.78       0.3147          1.8520            1.7431         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              280.15       599.39       879.53       0.5027          1.4125            1.3453         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              280.15       339.37       619.52       0.2947          1.9188            1.8045         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              280.15       604.40       884.55       0.4678          1.4692            1.3975         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              280.15       372.74       652.89       0.2692          2.0240            1.8933         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              280.15       659.61       939.76       0.4177          1.5636            1.4849         3.49
IVF-Binary-512-nl223-sign (self)                         280.15       936.39     1_216.54       0.3024          1.8948            1.7792         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               334.96       269.36       604.32       0.0577          7.7120            7.0592         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               334.96       272.15       607.12       0.0559          7.9326            7.2580         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               334.96       283.09       618.05       0.0521          8.6287            7.8189         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              334.96       340.86       675.82       0.3158          1.8398            1.7379         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              334.96       605.70       940.66       0.5020          1.4135            1.3477         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              334.96       342.82       677.78       0.3056          1.8727            1.7707         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              334.96       603.89       938.85       0.4830          1.4414            1.3763         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              334.96       368.92       703.88       0.2803          1.9712            1.8511         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              334.96       620.22       955.18       0.4348          1.5263            1.4540         3.67
IVF-Binary-512-nl316-sign (self)                         334.96       949.79     1_284.75       0.3123          1.8552            1.7464         3.67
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
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.12     1_950.11     2_050.22       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.12     6_606.28     6_706.40       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                191.28       299.40       490.68       0.5361          1.8068            1.5908         2.28
ExhaustiveBinary-256-random-rf10 (query)                 191.28       453.00       644.28       0.9868          1.0022            1.0000         2.28
ExhaustiveBinary-256-random-rf20 (query)                 191.28       620.86       812.13       0.9980          1.0003            1.0000         2.28
ExhaustiveBinary-256-random (self)                       191.28     1_423.08     1_614.36       0.9876          1.0021            1.0000         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   402.82       295.18       698.00       0.5754          1.5495            1.4128         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    402.82       455.02       857.84       0.9895          1.0018            1.0000         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    402.82       635.93     1_038.75       0.9983          1.0002            1.0000         2.28
ExhaustiveBinary-256-pca (self)                          402.82     1_422.77     1_825.60       0.9897          1.0017            1.0000         2.28
ExhaustiveBinary-512-random_no_rr (query)                298.80       414.75       713.55       0.5866          1.6778            1.4946         4.55
ExhaustiveBinary-512-random-rf10 (query)                 298.80       593.06       891.86       0.9966          1.0005            1.0000         4.55
ExhaustiveBinary-512-random-rf20 (query)                 298.80       761.31     1_060.11       0.9997          1.0001            1.0000         4.55
ExhaustiveBinary-512-random (self)                       298.80     1_896.06     2_194.87       0.9969          1.0004            1.0000         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   493.24       420.27       913.52       0.6388          1.4217            1.3032         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    493.24       618.10     1_111.35       0.9979          1.0003            1.0000         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    493.24       768.10     1_261.34       0.9998          1.0000            1.0000         4.55
ExhaustiveBinary-512-pca (self)                          493.24     1_893.28     2_386.52       0.9981          1.0002            1.0000         4.55
ExhaustiveBinary-1024-random_no_rr (query)               501.66       646.45     1_148.10       0.6446          1.4909            1.3512         9.11
ExhaustiveBinary-1024-random-rf10 (query)                501.66       824.85     1_326.51       0.9993          1.0001            1.0000         9.11
ExhaustiveBinary-1024-random-rf20 (query)                501.66     1_013.48     1_515.14       0.9999          1.0000            1.0000         9.11
ExhaustiveBinary-1024-random (self)                      501.66     2_752.04     3_253.70       0.9994          1.0001            1.0000         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  703.16       644.84     1_347.99       0.6795          1.3452            1.2483         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   703.16       839.18     1_542.33       0.9996          1.0001            1.0000         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   703.16     1_013.45     1_716.61       1.0000          1.0000            1.0000         9.11
ExhaustiveBinary-1024-pca (self)                         703.16     2_721.23     3_424.39       0.9997          1.0000            1.0000         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  127.20       818.74       945.94       0.0420         17.7082           13.0970         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   127.20       917.94     1_045.15       0.1896          2.5240            2.4052         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   127.20     1_388.97     1_516.17       0.3229          1.8300            1.7348         4.58
ExhaustiveBinary-768-sign (self)                         127.20     2_894.48     3_021.68       0.1997          2.4832            2.3546         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              620.23       101.47       721.70       0.5428          1.7090            1.5496         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             620.23       107.80       728.03       0.5406          1.7334            1.5625         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             620.23       122.06       742.29       0.5396          1.7531            1.5705         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             620.23       217.08       837.31       0.9891          1.0018            1.0000         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             620.23       330.55       950.78       0.9982          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            620.23       219.57       839.80       0.9884          1.0020            1.0000         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            620.23       336.69       956.92       0.9984          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            620.23       221.62       841.86       0.9878          1.0021            1.0000         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            620.23       349.44       969.67       0.9982          1.0002            1.0000         2.74
IVF-Binary-256-nl158-random (self)                       620.23       482.82     1_103.05       0.9891          1.0018            1.0000         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             458.12        99.80       557.92       0.5422          1.7157            1.5515         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             458.12       103.22       561.34       0.5414          1.7255            1.5576         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             458.12       110.30       568.42       0.5404          1.7477            1.5654         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            458.12       215.17       673.29       0.9890          1.0018            1.0000         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            458.12       333.73       791.85       0.9986          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            458.12       255.18       713.30       0.9885          1.0019            1.0000         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            458.12       341.65       799.77       0.9985          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            458.12       233.31       691.43       0.9878          1.0021            1.0000         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            458.12       349.95       808.07       0.9983          1.0002            1.0000         2.93
IVF-Binary-256-nl223-random (self)                       458.12       483.45       941.57       0.9892          1.0018            1.0000         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             527.32       108.31       635.63       0.5421          1.7133            1.5522         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             527.32       110.83       638.15       0.5417          1.7180            1.5546         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             527.32       116.30       643.62       0.5407          1.7339            1.5610         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            527.32       222.70       750.02       0.9892          1.0018            1.0000         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            527.32       343.78       871.09       0.9987          1.0002            1.0000         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            527.32       225.39       752.70       0.9889          1.0018            1.0000         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            527.32       348.66       875.98       0.9987          1.0002            1.0000         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            527.32       230.70       758.01       0.9882          1.0020            1.0000         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            527.32       362.85       890.17       0.9985          1.0002            1.0000         3.21
IVF-Binary-256-nl316-random (self)                       527.32       499.36     1_026.68       0.9895          1.0017            1.0000         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 842.37        91.16       933.53       0.5809          1.4971            1.3930         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                842.37        99.43       941.80       0.5792          1.5101            1.3989         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                842.37       107.01       949.38       0.5786          1.5188            1.4015         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                842.37       209.38     1_051.75       0.9910          1.0014            1.0000         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                842.37       327.85     1_170.22       0.9984          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               842.37       215.53     1_057.90       0.9906          1.0015            1.0000         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               842.37       337.41     1_179.78       0.9987          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               842.37       220.59     1_062.96       0.9902          1.0016            1.0000         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               842.37       343.45     1_185.82       0.9985          1.0002            1.0000         2.74
IVF-Binary-256-nl158-pca (self)                          842.37       491.29     1_333.66       0.9909          1.0014            1.0000         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                672.69        99.59       772.27       0.5803          1.5034            1.3951         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                672.69       102.76       775.45       0.5797          1.5083            1.3974         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                672.69       110.00       782.68       0.5789          1.5174            1.3997         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               672.69       216.52       889.20       0.9910          1.0015            1.0000         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               672.69       341.52     1_014.21       0.9987          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               672.69       216.09       888.77       0.9906          1.0015            1.0000         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               672.69       338.91     1_011.60       0.9987          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               672.69       233.80       906.49       0.9902          1.0016            1.0000         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               672.69       358.91     1_031.60       0.9985          1.0002            1.0000         2.93
IVF-Binary-256-nl223-pca (self)                          672.69       484.90     1_157.58       0.9910          1.0014            1.0000         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                731.76       109.47       841.23       0.5801          1.5018            1.3952         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                731.76       130.49       862.26       0.5799          1.5047            1.3966         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                731.76       116.09       847.85       0.5792          1.5123            1.3987         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               731.76       234.71       966.47       0.9912          1.0014            1.0000         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               731.76       344.56     1_076.32       0.9988          1.0001            1.0000         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               731.76       227.19       958.95       0.9910          1.0014            1.0000         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               731.76       347.80     1_079.56       0.9988          1.0001            1.0000         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               731.76       233.35       965.11       0.9903          1.0016            1.0000         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               731.76       353.01     1_084.77       0.9986          1.0002            1.0000         3.21
IVF-Binary-256-nl316-pca (self)                          731.76       514.26     1_246.03       0.9914          1.0013            1.0000         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              729.20       131.42       860.62       0.5923          1.6023            1.4620         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             729.20       141.05       870.25       0.5899          1.6243            1.4744         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             729.20       153.92       883.12       0.5888          1.6417            1.4804         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             729.20       246.73       975.93       0.9971          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             729.20       367.43     1_096.63       0.9992          1.0001            1.0000         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            729.20       261.93       991.12       0.9971          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            729.20       383.40     1_112.60       0.9998          1.0000            1.0000         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            729.20       269.63       998.83       0.9969          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            729.20       399.88     1_129.08       0.9997          1.0000            1.0000         5.02
IVF-Binary-512-nl158-random (self)                       729.20       641.96     1_371.16       0.9974          1.0003            1.0000         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             586.90       139.76       726.65       0.5911          1.6103            1.4676         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             586.90       142.19       729.08       0.5902          1.6197            1.4730         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             586.90       157.40       744.30       0.5889          1.6399            1.4803         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            586.90       255.30       842.19       0.9973          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            586.90       386.85       973.74       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            586.90       258.31       845.21       0.9972          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            586.90       389.96       976.86       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            586.90       270.10       857.00       0.9970          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            586.90       406.51       993.40       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-random (self)                       586.90       637.02     1_223.92       0.9974          1.0003            1.0000         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             648.38       149.76       798.14       0.5912          1.6086            1.4684         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             648.38       149.31       797.69       0.5909          1.6125            1.4703         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             648.38       158.32       806.69       0.5898          1.6268            1.4764         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            648.38       265.89       914.27       0.9974          1.0003            1.0000         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            648.38       398.84     1_047.21       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            648.38       263.47       911.85       0.9974          1.0004            1.0000         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            648.38       398.88     1_047.25       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            648.38       275.14       923.52       0.9971          1.0004            1.0000         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            648.38       423.50     1_071.88       0.9997          1.0000            1.0000         5.48
IVF-Binary-512-nl316-random (self)                       648.38       648.90     1_297.27       0.9976          1.0003            1.0000         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)                 940.78       129.16     1_069.94       0.6430          1.3832            1.2899         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)                940.78       141.63     1_082.41       0.6414          1.3947            1.2951         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)                940.78       160.00     1_100.78       0.6405          1.4045            1.2983         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)                940.78       247.92     1_188.70       0.9980          1.0003            1.0000         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)                940.78       366.05     1_306.84       0.9993          1.0001            1.0000         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)               940.78       256.77     1_197.55       0.9982          1.0002            1.0000         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)               940.78       384.87     1_325.65       0.9998          1.0000            1.0000         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)               940.78       279.17     1_219.96       0.9980          1.0003            1.0000         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)               940.78       402.43     1_343.21       0.9998          1.0000            1.0000         5.02
IVF-Binary-512-nl158-pca (self)                          940.78       649.69     1_590.47       0.9983          1.0002            1.0000         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                795.52       140.39       935.91       0.6422          1.3884            1.2919         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                795.52       142.02       937.54       0.6415          1.3935            1.2938         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                795.52       155.89       951.42       0.6407          1.4024            1.2975         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               795.52       253.71     1_049.23       0.9983          1.0002            1.0000         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               795.52       381.98     1_177.50       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               795.52       256.91     1_052.43       0.9983          1.0002            1.0000         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               795.52       386.97     1_182.50       0.9998          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               795.52       269.55     1_065.07       0.9981          1.0003            1.0000         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               795.52       403.60     1_199.12       0.9998          1.0000            1.0000         5.21
IVF-Binary-512-nl223-pca (self)                          795.52       644.48     1_440.00       0.9984          1.0002            1.0000         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                837.31       163.21     1_000.52       0.6423          1.3903            1.2927         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                837.31       147.65       984.96       0.6420          1.3925            1.2937         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                837.31       157.75       995.06       0.6414          1.3991            1.2961         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               837.31       261.97     1_099.28       0.9984          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               837.31       384.80     1_222.11       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               837.31       261.81     1_099.12       0.9983          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               837.31       391.78     1_229.09       0.9999          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               837.31       272.50     1_109.81       0.9982          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               837.31       408.80     1_246.11       0.9999          1.0000            1.0000         5.48
IVF-Binary-512-nl316-pca (self)                          837.31       663.44     1_500.75       0.9985          1.0002            1.0000         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)             949.52       208.81     1_158.32       0.6491          1.4436            1.3314         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)            949.52       223.71     1_173.22       0.6468          1.4602            1.3409         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)            949.52       239.80     1_189.32       0.6457          1.4722            1.3447         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)            949.52       328.45     1_277.96       0.9990          1.0002            1.0000         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)            949.52       462.50     1_412.01       0.9993          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)           949.52       353.51     1_303.02       0.9994          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)           949.52       489.84     1_439.36       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)           949.52       367.80     1_317.32       0.9994          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)           949.52       513.52     1_463.03       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-random (self)                      949.52       982.73     1_932.24       0.9995          1.0001            1.0000         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            773.99       218.27       992.27       0.6479          1.4492            1.3354         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            773.99       222.45       996.44       0.6470          1.4558            1.3394         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            773.99       240.13     1_014.13       0.6459          1.4693            1.3443         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           773.99       349.42     1_123.41       0.9993          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           773.99       481.43     1_255.42       0.9998          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           773.99       352.26     1_126.26       0.9994          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           773.99       508.40     1_282.40       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           773.99       375.17     1_149.17       0.9994          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           773.99       535.01     1_309.01       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-random (self)                      773.99       977.51     1_751.51       0.9995          1.0001            1.0000         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            882.16       234.22     1_116.38       0.6477          1.4477            1.3364        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            882.16       234.40     1_116.55       0.6473          1.4509            1.3386        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            882.16       244.27     1_126.43       0.6464          1.4612            1.3420        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           882.16       361.84     1_244.00       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           882.16       496.61     1_378.77       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           882.16       366.22     1_248.37       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           882.16       503.00     1_385.16       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           882.16       382.58     1_264.73       0.9994          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           882.16       522.32     1_404.48       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-random (self)                      882.16       974.15     1_856.31       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_150.95       209.77     1_360.72       0.6828          1.3188            1.2377         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_150.95       224.08     1_375.03       0.6811          1.3289            1.2434         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_150.95       250.87     1_401.83       0.6804          1.3356            1.2451         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_150.95       342.95     1_493.91       0.9991          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_150.95       461.99     1_612.95       0.9993          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_150.95       348.93     1_499.88       0.9996          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_150.95       491.86     1_642.81       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_150.95       370.82     1_521.78       0.9996          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_150.95       512.54     1_663.49       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-pca (self)                       1_150.95       983.90     2_134.86       0.9997          1.0000            1.0000         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               981.64       223.23     1_204.87       0.6818          1.3245            1.2403         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               981.64       238.55     1_220.19       0.6812          1.3284            1.2421         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               981.64       240.92     1_222.55       0.6805          1.3347            1.2444         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              981.64       343.20     1_324.84       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              981.64       476.92     1_458.56       0.9998          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              981.64       366.85     1_348.49       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              981.64       489.16     1_470.80       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              981.64       373.49     1_355.12       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              981.64       516.19     1_497.83       1.0000          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-pca (self)                         981.64       959.20     1_940.83       0.9997          1.0000            1.0000         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_060.65       231.22     1_291.87       0.6816          1.3253            1.2414        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_060.65       231.71     1_292.36       0.6814          1.3274            1.2423        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_060.65       245.96     1_306.61       0.6807          1.3324            1.2441        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_060.65       363.20     1_423.84       0.9996          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_060.65       496.85     1_557.49       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_060.65       365.18     1_425.83       0.9997          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_060.65       500.78     1_561.43       1.0000          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_060.65       390.72     1_451.37       0.9996          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_060.65       535.18     1_595.83       1.0000          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-pca (self)                       1_060.65       980.80     2_041.45       0.9997          1.0000            1.0000        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                575.10       377.19       952.29       0.0583          8.1268            7.2961         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               575.10       394.56       969.66       0.0529          9.3091            7.9708         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               575.10       413.58       988.67       0.0505         10.1556            8.5015         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               575.10       469.48     1_044.57       0.3170          1.8630            1.7551         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               575.10       841.20     1_416.30       0.4855          1.4615            1.3677         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              575.10       487.45     1_062.55       0.2845          1.9753            1.8503         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              575.10       887.51     1_462.61       0.4332          1.5441            1.4471         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              575.10       504.01     1_079.10       0.2675          2.0445            1.9133         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              575.10       897.60     1_472.70       0.4073          1.5928            1.4944         5.04
IVF-Binary-768-nl158-sign (self)                         575.10     1_365.12     1_940.21       0.2972          1.9369            1.8085         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               412.53       396.42       808.95       0.0576          8.2518            7.3733         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               412.53       397.00       809.53       0.0551          8.6834            7.6674         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               412.53       417.69       830.23       0.0516          9.5662            8.2933         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              412.53       476.90       889.43       0.3089          1.8833            1.7710         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              412.53       853.42     1_265.95       0.4712          1.4806            1.3939         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              412.53       483.10       895.63       0.2945          1.9305            1.8092         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              412.53       863.34     1_275.87       0.4486          1.5152            1.4266         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              412.53       528.24       940.77       0.2746          2.0094            1.8730         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              412.53       895.95     1_308.49       0.4160          1.5734            1.4836         5.23
IVF-Binary-768-nl223-sign (self)                         412.53     1_357.63     1_770.17       0.3066          1.8971            1.7753         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               469.93       397.53       867.47       0.0578          8.0396            7.2472         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               469.93       398.13       868.06       0.0567          8.2545            7.4105         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               469.93       411.45       881.38       0.0535          8.9914            7.9034         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              469.93       495.51       965.44       0.3154          1.8548            1.7481         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              469.93       865.82     1_335.75       0.4766          1.4696            1.3796         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              469.93       517.60       987.53       0.3078          1.8784            1.7688         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              469.93       891.36     1_361.29       0.4650          1.4877            1.3979         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              469.93       528.95       998.88       0.2871          1.9530            1.8316         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              469.93       911.91     1_381.85       0.4311          1.5454            1.4535         5.51
IVF-Binary-768-nl316-sign (self)                         469.93     1_393.33     1_863.26       0.3198          1.8447            1.7339         5.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### <u>RaBitQ (IVF and exhaustive)</u>

[RaBitQ](https://arxiv.org/abs/2405.12497) binarises against a centroid and
keeps enough side information to reconstruct an unbiased distance estimate, so
it holds up without re-ranking where plain sign bits do not. Better the higher
the dimensionality. `ExhaustiveRaBitQ` trains its own `sqrt(n)` centroids;
`IVF-RaBitQ` reuses the IVF centroids directly. The price against a plain binary
index is query speed, since the approximate distance is more work than a popcount.

**Tunable parameters *(RaBitQ)*:**

- *n_probe*: `ExhaustiveRaBitQ` is exhaustive only in the sense that there is no
  IVF above it. The query still probes a share of its own `sqrt(n)` centroids,
  25% of them when left at `None`, which is what the grid runs. It is not swept.
- *reranking_factor (rf)*: The RaBitQ estimate picks the candidates, then the
  on-disk vectors are loaded and re-scored exactly. `10` means `10 * k` vectors
  get re-scored. `rfB` is the default (`None`): every estimate carries an error
  bound, and only candidates whose lower bound still beats the current k-th
  distance are re-scored, so the shortlist sizes itself per query. The
  exhaustive grid runs `rf0` (the estimate alone, no re-ranking), `5`, `10`,
  `20` and `B`; the IVF grid runs `rf0`, `10`, `20` and `B`.
- *ex_bits (ex)*: Magnitude bits per coordinate on top of the sign bit, `0` by
  default. With `ex_bits > 0` the candidates the one-bit bound cannot rule out
  are re-scored on the wider code instead of from disk, so there is no store at
  all. The `ex` rows run `2`, `4` and `8` at `nl = sqrt(n)` with `np` at
  `sqrt(nlist)` and 5% of `nlist`.

**Tunable parameters *(IVF-specific)*:**

- *Number of lists (nl)*: Number of k-means clusters, `sqrt(n)` as a default.
  The grid runs `sqrt(n/2)`, `sqrt(n)` and `sqrt(2n)`.
- *Number of probes (np)*: `sqrt(nlist)`, `sqrt(2 * nlist)` and 5% of `nlist`,
  deduplicated.

Self queries run at `reranking_factor = 10` for the exhaustive index and at the
bound-gated default for IVF, the latter at `np = sqrt(2 * nlist)`.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.02       709.64       742.66       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.02     2_309.22     2_342.23       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             266.40        62.00       328.40       0.4587          1.0613            1.0633         2.56
ExhaustiveRaBitQ-rf5 (query)                             266.40       115.35       381.75       0.8093          1.0067            1.0054         2.56
ExhaustiveRaBitQ-rf10 (query)                            266.40       169.30       435.70       0.9208          1.0021            1.0006         2.56
ExhaustiveRaBitQ-rf20 (query)                            266.40       253.56       519.96       0.9802          1.0004            1.0000         2.56
ExhaustiveRaBitQ-rfB (query)                             266.40       161.22       427.62       0.9787          1.0005            1.0000         2.56
ExhaustiveRaBitQ (self)                                  266.40       518.94       785.34       0.9199          1.0022            1.0007         2.56
IVF-RaBitQ-nl158-np7-rf0 (query)                         251.66        47.38       299.03       0.4737          1.0570            1.0594         2.68
IVF-RaBitQ-nl158-np12-rf0 (query)                        251.66        49.30       300.95       0.4737          1.0570            1.0594         2.68
IVF-RaBitQ-nl158-np17-rf0 (query)                        251.66        52.05       303.70       0.4737          1.0570            1.0594         2.68
IVF-RaBitQ-nl158-np7-rf10 (query)                        251.66       128.43       380.09       0.9287          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np7-rf20 (query)                        251.66       199.89       451.54       0.9829          1.0004            1.0000         2.68
IVF-RaBitQ-nl158-np7-rfB (query)                         251.66       113.30       364.95       0.9781          1.0005            1.0000         2.68
IVF-RaBitQ-nl158-np12-rf10 (query)                       251.66       128.41       380.07       0.9287          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np12-rf20 (query)                       251.66       202.47       454.13       0.9829          1.0004            1.0000         2.68
IVF-RaBitQ-nl158-np12-rfB (query)                        251.66       119.40       371.06       0.9781          1.0005            1.0000         2.68
IVF-RaBitQ-nl158-np17-rf10 (query)                       251.66       130.48       382.14       0.9287          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np17-rf20 (query)                       251.66       204.67       456.32       0.9829          1.0004            1.0000         2.68
IVF-RaBitQ-nl158-np17-rfB (query)                        251.66       117.29       368.95       0.9781          1.0005            1.0000         2.68
IVF-RaBitQ-nl158 (self)                                  251.66       356.13       607.78       0.9781          1.0005            1.0000         2.68
IVF-RaBitQ-nl223-np11-rf0 (query)                        206.52        52.05       258.57       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np14-rf0 (query)                        206.52        52.67       259.19       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np21-rf0 (query)                        206.52        55.50       262.02       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np11-rf10 (query)                       206.52       126.11       332.63       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np11-rf20 (query)                       206.52       196.43       402.95       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np11-rfB (query)                        206.52       110.50       317.02       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf10 (query)                       206.52       127.33       333.85       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np14-rf20 (query)                       206.52       199.21       405.73       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np14-rfB (query)                        206.52       111.47       317.99       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf10 (query)                       206.52       132.40       338.92       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np21-rf20 (query)                       206.52       209.50       416.02       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np21-rfB (query)                        206.52       114.59       321.11       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223 (self)                                  206.52       356.40       562.92       0.9781          1.0005            1.0000         2.83
IVF-RaBitQ-nl316-np15-rf0 (query)                        230.86        53.37       284.23       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np17-rf0 (query)                        230.86        55.23       286.09       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np25-rf0 (query)                        230.86        57.49       288.35       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np15-rf10 (query)                       230.86       127.20       358.06       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np15-rf20 (query)                       230.86       195.96       426.81       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np15-rfB (query)                        230.86       109.30       340.15       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316-np17-rf10 (query)                       230.86       127.70       358.55       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np17-rf20 (query)                       230.86       196.58       427.43       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np17-rfB (query)                        230.86       110.26       341.11       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316-np25-rf10 (query)                       230.86       131.38       362.23       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np25-rf20 (query)                       230.86       206.48       437.33       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np25-rfB (query)                        230.86       115.76       346.62       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316 (self)                                  230.86       343.78       574.63       0.9781          1.0005            1.0000         3.05
IVF-RaBitQ-nl223-ex2-np14 (query)                        231.73       119.72       351.45       0.8667          1.0029            1.0025         6.26
IVF-RaBitQ-nl223-ex2-np21 (query)                        231.73       122.91       354.64       0.8667          1.0029            1.0025         6.26
IVF-RaBitQ-nl223-ex4-np14 (query)                        219.21       135.62       354.82       0.9451          1.0007            1.0002         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        219.21       138.37       357.57       0.9451          1.0007            1.0002         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        250.33       121.75       372.08       0.9713          1.0005            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        250.33       126.31       376.63       0.9713          1.0005            1.0000        15.42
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
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.26     1_338.60     1_406.86       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.26     4_547.02     4_615.28       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             383.32        99.04       482.36       0.4490          1.0427            1.0449         4.37
ExhaustiveRaBitQ-rf5 (query)                             383.32       170.37       553.68       0.7775          1.0056            1.0048         4.37
ExhaustiveRaBitQ-rf10 (query)                            383.32       232.57       615.89       0.8975          1.0019            1.0010         4.37
ExhaustiveRaBitQ-rf20 (query)                            383.32       351.83       735.15       0.9713          1.0005            1.0000         4.37
ExhaustiveRaBitQ-rfB (query)                             383.32       330.04       713.36       0.9714          1.0005            1.0000         4.37
ExhaustiveRaBitQ (self)                                  383.32       708.64     1_091.96       0.8982          1.0020            1.0010         4.37
IVF-RaBitQ-nl158-np7-rf0 (query)                         469.77        82.55       552.32       0.4604          1.0403            1.0428         4.59
IVF-RaBitQ-nl158-np12-rf0 (query)                        469.77        87.36       557.13       0.4604          1.0403            1.0428         4.59
IVF-RaBitQ-nl158-np17-rf0 (query)                        469.77        89.51       559.28       0.4604          1.0403            1.0428         4.59
IVF-RaBitQ-nl158-np7-rf10 (query)                        469.77       199.24       669.00       0.9052          1.0018            1.0008         4.59
IVF-RaBitQ-nl158-np7-rf20 (query)                        469.77       337.59       807.36       0.9742          1.0004            1.0000         4.59
IVF-RaBitQ-nl158-np7-rfB (query)                         469.77       232.22       701.99       0.9713          1.0005            1.0000         4.59
IVF-RaBitQ-nl158-np12-rf10 (query)                       469.77       201.52       671.29       0.9052          1.0018            1.0008         4.59
IVF-RaBitQ-nl158-np12-rf20 (query)                       469.77       313.16       782.93       0.9742          1.0004            1.0000         4.59
IVF-RaBitQ-nl158-np12-rfB (query)                        469.77       236.78       706.55       0.9713          1.0005            1.0000         4.59
IVF-RaBitQ-nl158-np17-rf10 (query)                       469.77       214.84       684.61       0.9052          1.0018            1.0008         4.59
IVF-RaBitQ-nl158-np17-rf20 (query)                       469.77       329.46       799.23       0.9742          1.0004            1.0000         4.59
IVF-RaBitQ-nl158-np17-rfB (query)                        469.77       240.45       710.22       0.9713          1.0005            1.0000         4.59
IVF-RaBitQ-nl158 (self)                                  469.77       722.77     1_192.54       0.9712          1.0005            1.0000         4.59
IVF-RaBitQ-nl223-np11-rf0 (query)                        366.97        88.26       455.23       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np14-rf0 (query)                        366.97        90.22       457.19       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np21-rf0 (query)                        366.97        93.71       460.68       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np11-rf10 (query)                       366.97       202.71       569.68       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np11-rf20 (query)                       366.97       313.25       680.22       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np11-rfB (query)                        366.97       225.34       592.31       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np14-rf10 (query)                       366.97       207.03       574.00       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np14-rf20 (query)                       366.97       315.00       681.97       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np14-rfB (query)                        366.97       227.37       594.34       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np21-rf10 (query)                       366.97       207.46       574.43       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np21-rf20 (query)                       366.97       317.56       684.54       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np21-rfB (query)                        366.97       231.89       598.86       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223 (self)                                  366.97       713.93     1_080.91       0.9717          1.0004            1.0000         4.89
IVF-RaBitQ-nl316-np15-rf0 (query)                        409.07        93.87       502.94       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np17-rf0 (query)                        409.07        95.70       504.77       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np25-rf0 (query)                        409.07       101.19       510.27       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np15-rf10 (query)                       409.07       209.78       618.85       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np15-rf20 (query)                       409.07       317.97       727.04       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np15-rfB (query)                        409.07       223.33       632.40       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np17-rf10 (query)                       409.07       219.73       628.80       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np17-rf20 (query)                       409.07       322.67       731.74       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np17-rfB (query)                        409.07       224.60       633.67       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np25-rf10 (query)                       409.07       214.49       623.56       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np25-rf20 (query)                       409.07       323.85       732.93       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np25-rfB (query)                        409.07       231.23       640.30       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316 (self)                                  409.07       695.59     1_104.66       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl223-ex2-np14 (query)                        417.43       236.49       653.92       0.8652          1.0020            1.0017        11.37
IVF-RaBitQ-nl223-ex2-np21 (query)                        417.43       241.29       658.72       0.8652          1.0020            1.0017        11.37
IVF-RaBitQ-nl223-ex4-np14 (query)                        428.46       263.42       691.89       0.9419          1.0006            1.0002        17.48
IVF-RaBitQ-nl223-ex4-np21 (query)                        428.46       268.37       696.84       0.9419          1.0006            1.0002        17.48
IVF-RaBitQ-nl223-ex8-np14 (query)                        486.45       239.97       726.42       0.9676          1.0004            1.0000        29.68
IVF-RaBitQ-nl223-ex8-np21 (query)                        486.45       241.92       728.37       0.9676          1.0004            1.0000        29.68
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
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.20     1_965.86     2_067.06       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.20     6_634.96     6_736.15       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             546.75       124.84       671.59       0.4437          1.0346            1.0365         6.16
ExhaustiveRaBitQ-rf5 (query)                             546.75       205.14       751.89       0.7684          1.0047            1.0042         6.16
ExhaustiveRaBitQ-rf10 (query)                            546.75       281.23       827.98       0.8898          1.0017            1.0010         6.16
ExhaustiveRaBitQ-rf20 (query)                            546.75       449.41       996.16       0.9668          1.0004            1.0000         6.16
ExhaustiveRaBitQ-rfB (query)                             546.75       417.92       964.67       0.9693          1.0004            1.0000         6.16
ExhaustiveRaBitQ (self)                                  546.75       854.31     1_401.06       0.8897          1.0017            1.0010         6.16
IVF-RaBitQ-nl158-np7-rf0 (query)                         668.79       104.69       773.48       0.4547          1.0327            1.0351         6.49
IVF-RaBitQ-nl158-np12-rf0 (query)                        668.79       110.71       779.50       0.4547          1.0327            1.0351         6.49
IVF-RaBitQ-nl158-np17-rf0 (query)                        668.79       116.18       784.97       0.4547          1.0327            1.0351         6.49
IVF-RaBitQ-nl158-np7-rf10 (query)                        668.79       263.03       931.82       0.8974          1.0016            1.0008         6.49
IVF-RaBitQ-nl158-np7-rf20 (query)                        668.79       377.66     1_046.45       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np7-rfB (query)                         668.79       309.95       978.74       0.9691          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np12-rf10 (query)                       668.79       251.11       919.90       0.8974          1.0016            1.0008         6.49
IVF-RaBitQ-nl158-np12-rf20 (query)                       668.79       395.91     1_064.70       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np12-rfB (query)                        668.79       320.86       989.65       0.9691          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np17-rf10 (query)                       668.79       254.67       923.46       0.8974          1.0016            1.0008         6.49
IVF-RaBitQ-nl158-np17-rf20 (query)                       668.79       394.42     1_063.21       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np17-rfB (query)                        668.79       327.75       996.54       0.9691          1.0004            1.0000         6.49
IVF-RaBitQ-nl158 (self)                                  668.79       987.82     1_656.62       0.9688          1.0004            1.0000         6.49
IVF-RaBitQ-nl223-np11-rf0 (query)                        505.28       114.32       619.60       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np14-rf0 (query)                        505.28       114.72       620.00       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np21-rf0 (query)                        505.28       122.45       627.73       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np11-rf10 (query)                       505.28       252.88       758.16       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np11-rf20 (query)                       505.28       383.84       889.12       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np11-rfB (query)                        505.28       328.49       833.77       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223-np14-rf10 (query)                       505.28       259.90       765.18       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np14-rf20 (query)                       505.28       392.37       897.65       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np14-rfB (query)                        505.28       303.78       809.06       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223-np21-rf10 (query)                       505.28       260.65       765.93       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np21-rf20 (query)                       505.28       398.99       904.27       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np21-rfB (query)                        505.28       310.35       815.63       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223 (self)                                  505.28       955.47     1_460.75       0.9692          1.0004            1.0000         6.99
IVF-RaBitQ-nl316-np15-rf0 (query)                        740.67       126.86       867.53       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np17-rf0 (query)                        740.67       125.06       865.72       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np25-rf0 (query)                        740.67       132.67       873.34       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np15-rf10 (query)                       740.67       269.02     1_009.69       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np15-rf20 (query)                       740.67       400.07     1_140.74       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np15-rfB (query)                        740.67       303.51     1_044.18       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316-np17-rf10 (query)                       740.67       266.83     1_007.49       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np17-rf20 (query)                       740.67       401.52     1_142.19       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np17-rfB (query)                        740.67       333.15     1_073.82       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316-np25-rf10 (query)                       740.67       273.60     1_014.27       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np25-rf20 (query)                       740.67       413.29     1_153.96       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np25-rfB (query)                        740.67       326.02     1_066.68       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316 (self)                                  740.67     1_018.83     1_759.49       0.9693          1.0004            1.0000         7.64
IVF-RaBitQ-nl223-ex2-np14 (query)                        653.51       342.63       996.14       0.8637          1.0016            1.0014        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        653.51       355.32     1_008.83       0.8637          1.0016            1.0014        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        699.24       401.77     1_101.02       0.9396          1.0005            1.0001        25.65
IVF-RaBitQ-nl223-ex4-np21 (query)                        699.24       410.71     1_109.95       0.9396          1.0005            1.0001        25.65
IVF-RaBitQ-nl223-ex8-np14 (query)                        769.83       353.51     1_123.35       0.9652          1.0004            1.0000        43.96
IVF-RaBitQ-nl223-ex8-np21 (query)                        769.83       354.73     1_124.56       0.9652          1.0004            1.0000        43.96
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.09       705.95       739.04       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.09     2_387.56     2_420.65       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             256.94        82.56       339.50       0.6872          1.0347            1.0333         2.57
ExhaustiveRaBitQ-rf5 (query)                             256.94       138.15       395.09       0.9895          1.0003            1.0000         2.57
ExhaustiveRaBitQ-rf10 (query)                            256.94       193.71       450.65       0.9995          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rf20 (query)                            256.94       309.76       566.70       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rfB (query)                             256.94       131.04       387.98       0.9959          1.0001            1.0000         2.57
ExhaustiveRaBitQ (self)                                  256.94       612.45       869.39       0.9997          1.0000            1.0000         2.57
IVF-RaBitQ-nl158-np7-rf0 (query)                         245.18        48.01       293.19       0.6910          1.0338            1.0325         2.67
IVF-RaBitQ-nl158-np12-rf0 (query)                        245.18        50.49       295.68       0.6910          1.0338            1.0325         2.67
IVF-RaBitQ-nl158-np17-rf0 (query)                        245.18        55.48       300.66       0.6910          1.0338            1.0325         2.67
IVF-RaBitQ-nl158-np7-rf10 (query)                        245.18       130.98       376.16       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np7-rf20 (query)                        245.18       205.42       450.60       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np7-rfB (query)                         245.18        84.41       329.59       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158-np12-rf10 (query)                       245.18       133.96       379.14       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np12-rf20 (query)                       245.18       209.78       454.96       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np12-rfB (query)                        245.18        85.53       330.71       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158-np17-rf10 (query)                       245.18       137.65       382.83       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rf20 (query)                       245.18       211.77       456.95       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rfB (query)                        245.18        90.88       336.06       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158 (self)                                  245.18       259.68       504.86       0.9956          1.0001            1.0000         2.67
IVF-RaBitQ-nl223-np11-rf0 (query)                        197.33        50.55       247.88       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np14-rf0 (query)                        197.33        54.36       251.69       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np21-rf0 (query)                        197.33        63.93       261.26       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np11-rf10 (query)                       197.33       132.14       329.47       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np11-rf20 (query)                       197.33       204.92       402.25       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np11-rfB (query)                        197.33        84.78       282.11       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223-np14-rf10 (query)                       197.33       132.02       329.35       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np14-rf20 (query)                       197.33       207.22       404.55       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np14-rfB (query)                        197.33        86.59       283.92       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223-np21-rf10 (query)                       197.33       136.88       334.21       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np21-rf20 (query)                       197.33       212.37       409.70       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np21-rfB (query)                        197.33        90.77       288.10       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223 (self)                                  197.33       260.40       457.73       0.9959          1.0001            1.0000         2.84
IVF-RaBitQ-nl316-np15-rf0 (query)                        213.23        53.50       266.73       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np17-rf0 (query)                        213.23        53.75       266.98       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np25-rf0 (query)                        213.23        59.87       273.11       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np15-rf10 (query)                       213.23       136.78       350.02       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rf20 (query)                       213.23       210.70       423.94       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rfB (query)                        213.23        87.58       300.81       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf10 (query)                       213.23       136.11       349.34       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf20 (query)                       213.23       211.91       425.14       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rfB (query)                        213.23        88.26       301.50       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf10 (query)                       213.23       138.50       351.73       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf20 (query)                       213.23       221.37       434.61       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rfB (query)                        213.23        93.03       306.27       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316 (self)                                  213.23       267.17       480.40       0.9960          1.0001            1.0000         3.06
IVF-RaBitQ-nl223-ex2-np14 (query)                        233.89        92.66       326.56       0.9249          1.0016            1.0012         6.27
IVF-RaBitQ-nl223-ex2-np21 (query)                        233.89        97.37       331.26       0.9249          1.0016            1.0012         6.27
IVF-RaBitQ-nl223-ex4-np14 (query)                        224.77       100.45       325.22       0.9733          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        224.77       109.97       334.73       0.9733          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        245.02        97.45       342.47       0.9915          1.0001            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        245.02       101.04       346.06       0.9915          1.0001            1.0000        15.42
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
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.37     1_381.53     1_449.90       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.37     4_610.25     4_678.62       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             405.96       127.30       533.26       0.6581          1.0282            1.0278         4.35
ExhaustiveRaBitQ-rf5 (query)                             405.96       194.57       600.53       0.9782          1.0005            1.0000         4.35
ExhaustiveRaBitQ-rf10 (query)                            405.96       271.45       677.42       0.9981          1.0000            1.0000         4.35
ExhaustiveRaBitQ-rf20 (query)                            405.96       389.84       795.80       0.9999          1.0000            1.0000         4.35
ExhaustiveRaBitQ-rfB (query)                             405.96       237.60       643.57       0.9902          1.0002            1.0000         4.35
ExhaustiveRaBitQ (self)                                  405.96       819.51     1_225.47       0.9985          1.0000            1.0000         4.35
IVF-RaBitQ-nl158-np7-rf0 (query)                         473.25        84.40       557.65       0.6616          1.0278            1.0276         4.59
IVF-RaBitQ-nl158-np12-rf0 (query)                        473.25        86.16       559.41       0.6616          1.0278            1.0276         4.59
IVF-RaBitQ-nl158-np17-rf0 (query)                        473.25        90.16       563.41       0.6616          1.0278            1.0276         4.59
IVF-RaBitQ-nl158-np7-rf10 (query)                        473.25       200.90       674.15       0.9981          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np7-rf20 (query)                        473.25       308.46       781.72       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np7-rfB (query)                         473.25       154.13       627.38       0.9901          1.0002            1.0000         4.59
IVF-RaBitQ-nl158-np12-rf10 (query)                       473.25       201.19       674.44       0.9981          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np12-rf20 (query)                       473.25       314.46       787.71       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np12-rfB (query)                        473.25       159.56       632.81       0.9901          1.0002            1.0000         4.59
IVF-RaBitQ-nl158-np17-rf10 (query)                       473.25       206.81       680.07       0.9981          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np17-rf20 (query)                       473.25       321.77       795.02       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np17-rfB (query)                        473.25       169.03       642.29       0.9901          1.0002            1.0000         4.59
IVF-RaBitQ-nl158 (self)                                  473.25       454.28       927.53       0.9890          1.0003            1.0000         4.59
IVF-RaBitQ-nl223-np11-rf0 (query)                        362.13        88.44       450.57       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np14-rf0 (query)                        362.13        89.22       451.35       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np21-rf0 (query)                        362.13        94.94       457.08       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np11-rf10 (query)                       362.13       206.13       568.26       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np11-rf20 (query)                       362.13       316.69       678.83       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np11-rfB (query)                        362.13       159.44       521.58       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223-np14-rf10 (query)                       362.13       207.10       569.23       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np14-rf20 (query)                       362.13       319.65       681.79       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np14-rfB (query)                        362.13       162.92       525.06       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223-np21-rf10 (query)                       362.13       213.14       575.27       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np21-rf20 (query)                       362.13       326.13       688.26       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np21-rfB (query)                        362.13       165.73       527.86       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223 (self)                                  362.13       469.83       831.96       0.9890          1.0003            1.0000         4.88
IVF-RaBitQ-nl316-np15-rf0 (query)                        408.23        94.74       502.97       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np17-rf0 (query)                        408.23        95.94       504.17       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np25-rf0 (query)                        408.23       101.58       509.81       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np15-rf10 (query)                       408.23       214.76       623.00       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rf20 (query)                       408.23       323.08       731.31       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rfB (query)                        408.23       165.71       573.94       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf10 (query)                       408.23       213.42       621.65       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf20 (query)                       408.23       326.25       734.48       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rfB (query)                        408.23       169.87       578.11       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf10 (query)                       408.23       219.21       627.44       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf20 (query)                       408.23       332.67       740.90       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rfB (query)                        408.23       172.50       580.73       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316 (self)                                  408.23       488.53       896.76       0.9893          1.0003            1.0000         5.36
IVF-RaBitQ-nl223-ex2-np14 (query)                        409.81       184.82       594.63       0.9257          1.0011            1.0008        11.37
IVF-RaBitQ-nl223-ex2-np21 (query)                        409.81       178.69       588.50       0.9257          1.0011            1.0008        11.37
IVF-RaBitQ-nl223-ex4-np14 (query)                        431.96       193.14       625.10       0.9699          1.0003            1.0000        17.47
IVF-RaBitQ-nl223-ex4-np21 (query)                        431.96       198.65       630.61       0.9699          1.0003            1.0000        17.47
IVF-RaBitQ-nl223-ex8-np14 (query)                        484.51       180.51       665.02       0.9867          1.0002            1.0000        29.68
IVF-RaBitQ-nl223-ex8-np21 (query)                        484.51       186.65       671.17       0.9867          1.0002            1.0000        29.68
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
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.54     1_921.26     2_021.81       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.54     6_556.69     6_657.23       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             563.41       165.89       729.30       0.5777          1.0323            1.0331         6.17
ExhaustiveRaBitQ-rf5 (query)                             563.41       244.40       807.82       0.9286          1.0016            1.0006         6.17
ExhaustiveRaBitQ-rf10 (query)                            563.41       327.38       890.79       0.9841          1.0003            1.0000         6.17
ExhaustiveRaBitQ-rf20 (query)                            563.41       476.49     1_039.90       0.9987          1.0000            1.0000         6.17
ExhaustiveRaBitQ-rfB (query)                             563.41       344.05       907.46       0.9772          1.0004            1.0000         6.17
ExhaustiveRaBitQ (self)                                  563.41     1_018.57     1_581.98       0.9852          1.0003            1.0000         6.17
IVF-RaBitQ-nl158-np7-rf0 (query)                         681.65       105.50       787.14       0.5836          1.0314            1.0324         6.50
IVF-RaBitQ-nl158-np12-rf0 (query)                        681.65       109.69       791.34       0.5836          1.0314            1.0324         6.50
IVF-RaBitQ-nl158-np17-rf0 (query)                        681.65       116.21       797.86       0.5836          1.0314            1.0324         6.50
IVF-RaBitQ-nl158-np7-rf10 (query)                        681.65       246.46       928.11       0.9852          1.0003            1.0000         6.50
IVF-RaBitQ-nl158-np7-rf20 (query)                        681.65       377.87     1_059.52       0.9987          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np7-rfB (query)                         681.65       224.82       906.46       0.9775          1.0004            1.0000         6.50
IVF-RaBitQ-nl158-np12-rf10 (query)                       681.65       252.37       934.02       0.9852          1.0003            1.0000         6.50
IVF-RaBitQ-nl158-np12-rf20 (query)                       681.65       387.61     1_069.26       0.9987          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np12-rfB (query)                        681.65       226.47       908.12       0.9775          1.0004            1.0000         6.50
IVF-RaBitQ-nl158-np17-rf10 (query)                       681.65       257.61       939.26       0.9852          1.0003            1.0000         6.50
IVF-RaBitQ-nl158-np17-rf20 (query)                       681.65       408.87     1_090.52       0.9987          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np17-rfB (query)                        681.65       231.91       913.56       0.9775          1.0004            1.0000         6.50
IVF-RaBitQ-nl158 (self)                                  681.65       668.02     1_349.67       0.9755          1.0005            1.0000         6.50
IVF-RaBitQ-nl223-np11-rf0 (query)                        507.55       114.57       622.12       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np14-rf0 (query)                        507.55       114.00       621.55       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np21-rf0 (query)                        507.55       124.27       631.82       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np11-rf10 (query)                       507.55       263.92       771.46       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np11-rf20 (query)                       507.55       390.65       898.20       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np11-rfB (query)                        507.55       230.91       738.45       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223-np14-rf10 (query)                       507.55       256.20       763.75       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np14-rf20 (query)                       507.55       395.07       902.62       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np14-rfB (query)                        507.55       232.28       739.83       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223-np21-rf10 (query)                       507.55       265.33       772.88       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np21-rf20 (query)                       507.55       405.12       912.66       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np21-rfB (query)                        507.55       237.43       744.98       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223 (self)                                  507.55       687.04     1_194.59       0.9758          1.0005            1.0000         6.94
IVF-RaBitQ-nl316-np15-rf0 (query)                        575.48       122.64       698.12       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np17-rf0 (query)                        575.48       126.14       701.63       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np25-rf0 (query)                        575.48       129.94       705.43       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np15-rf10 (query)                       575.48       268.29       843.77       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np15-rf20 (query)                       575.48       402.23       977.71       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np15-rfB (query)                        575.48       240.39       815.88       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316-np17-rf10 (query)                       575.48       267.26       842.74       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np17-rf20 (query)                       575.48       417.59       993.07       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np17-rfB (query)                        575.48       238.73       814.21       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316-np25-rf10 (query)                       575.48       280.96       856.44       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np25-rf20 (query)                       575.48       420.71       996.20       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np25-rfB (query)                        575.48       246.03       821.51       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316 (self)                                  575.48       730.58     1_306.07       0.9760          1.0005            1.0000         7.65
IVF-RaBitQ-nl223-ex2-np14 (query)                        578.69       266.48       845.17       0.9138          1.0012            1.0008        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        578.69       269.49       848.17       0.9138          1.0012            1.0008        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        607.32       300.96       908.28       0.9590          1.0005            1.0000        25.65
IVF-RaBitQ-nl223-ex4-np21 (query)                        607.32       301.31       908.63       0.9590          1.0005            1.0000        25.65
IVF-RaBitQ-nl223-ex8-np14 (query)                        677.34       276.98       954.32       0.9748          1.0004            1.0000        43.96
IVF-RaBitQ-nl223-ex8-np21 (query)                        677.34       285.88       963.22       0.9748          1.0004            1.0000        43.96
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.02       719.95       752.97       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.02     2_443.17     2_476.20       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             384.23       100.14       484.37       0.8703          1.0284            1.0233         2.57
ExhaustiveRaBitQ-rf5 (query)                             384.23       166.08       550.31       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rf10 (query)                            384.23       226.83       611.06       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rf20 (query)                            384.23       336.25       720.48       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rfB (query)                             384.23       142.94       527.17       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ (self)                                  384.23       725.67     1_109.89       1.0000          1.0000            1.0000         2.57
IVF-RaBitQ-nl158-np7-rf0 (query)                         242.93        50.18       293.11       0.8746          1.0263            1.0216         2.68
IVF-RaBitQ-nl158-np12-rf0 (query)                        242.93        58.24       301.17       0.8752          1.0259            1.0214         2.68
IVF-RaBitQ-nl158-np17-rf0 (query)                        242.93        66.55       309.48       0.8753          1.0259            1.0213         2.68
IVF-RaBitQ-nl158-np7-rf10 (query)                        242.93       137.87       380.80       0.9972          1.0006            1.0000         2.68
IVF-RaBitQ-nl158-np7-rf20 (query)                        242.93       210.02       452.95       0.9972          1.0006            1.0000         2.68
IVF-RaBitQ-nl158-np7-rfB (query)                         242.93        76.26       319.18       0.9972          1.0006            1.0000         2.68
IVF-RaBitQ-nl158-np12-rf10 (query)                       242.93       146.08       389.00       0.9998          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np12-rf20 (query)                       242.93       222.95       465.88       0.9998          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np12-rfB (query)                        242.93        82.88       325.81       0.9998          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np17-rf10 (query)                       242.93       153.76       396.69       1.0000          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np17-rf20 (query)                       242.93       231.36       474.28       1.0000          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np17-rfB (query)                        242.93        92.39       335.32       1.0000          1.0000            1.0000         2.68
IVF-RaBitQ-nl158 (self)                                  242.93       270.49       513.42       1.0000          1.0000            1.0000         2.68
IVF-RaBitQ-nl223-np11-rf0 (query)                        205.15        53.22       258.37       0.8826          1.0229            1.0188         2.83
IVF-RaBitQ-nl223-np14-rf0 (query)                        205.15        56.95       262.11       0.8827          1.0228            1.0187         2.83
IVF-RaBitQ-nl223-np21-rf0 (query)                        205.15        64.25       269.40       0.8828          1.0228            1.0187         2.83
IVF-RaBitQ-nl223-np11-rf10 (query)                       205.15       137.68       342.84       0.9994          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np11-rf20 (query)                       205.15       212.05       417.21       0.9994          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np11-rfB (query)                        205.15        76.29       281.44       0.9993          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf10 (query)                       205.15       140.51       345.67       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf20 (query)                       205.15       216.14       421.29       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np14-rfB (query)                        205.15        79.47       284.63       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf10 (query)                       205.15       148.82       353.98       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf20 (query)                       205.15       236.90       442.06       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rfB (query)                        205.15        87.82       292.97       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223 (self)                                  205.15       257.62       462.78       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl316-np15-rf0 (query)                        226.13        56.48       282.61       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np17-rf0 (query)                        226.13        56.89       283.03       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np25-rf0 (query)                        226.13        64.46       290.59       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np15-rf10 (query)                       226.13       140.60       366.73       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rf20 (query)                       226.13       208.99       435.13       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rfB (query)                        226.13        77.41       303.55       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf10 (query)                       226.13       137.98       364.12       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf20 (query)                       226.13       211.99       438.13       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rfB (query)                        226.13        78.21       304.35       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf10 (query)                       226.13       145.80       371.93       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf20 (query)                       226.13       219.97       446.11       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rfB (query)                        226.13        85.25       311.38       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316 (self)                                  226.13       254.55       480.69       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl223-ex2-np14 (query)                        230.49        93.48       323.97       0.9661          1.0014            1.0000         6.27
IVF-RaBitQ-nl223-ex2-np21 (query)                        230.49        93.01       323.50       0.9661          1.0014            1.0000         6.27
IVF-RaBitQ-nl223-ex4-np14 (query)                        217.50        90.84       308.34       0.9886          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        217.50        99.71       317.21       0.9887          1.0001            1.0000         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        254.16        86.94       341.09       0.9977          1.0000            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        254.16        94.48       348.64       0.9978          1.0000            1.0000        15.42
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
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.35     1_360.76     1_429.12       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.35     4_604.43     4_672.78       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             602.69       159.09       761.78       0.9088          1.0131            1.0099         4.36
ExhaustiveRaBitQ-rf5 (query)                             602.69       237.20       839.89       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rf10 (query)                            602.69       315.23       917.92       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rf20 (query)                            602.69       462.92     1_065.61       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rfB (query)                             602.69       230.63       833.32       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ (self)                                  602.69       976.01     1_578.70       1.0000          1.0000            1.0000         4.36
IVF-RaBitQ-nl158-np7-rf0 (query)                         481.35        85.21       566.55       0.9165          1.0109            1.0081         4.57
IVF-RaBitQ-nl158-np12-rf0 (query)                        481.35       100.01       581.35       0.9170          1.0107            1.0079         4.57
IVF-RaBitQ-nl158-np17-rf0 (query)                        481.35       110.45       591.79       0.9170          1.0107            1.0079         4.57
IVF-RaBitQ-nl158-np7-rf10 (query)                        481.35       201.48       682.83       0.9986          1.0003            1.0000         4.57
IVF-RaBitQ-nl158-np7-rf20 (query)                        481.35       313.66       795.01       0.9986          1.0003            1.0000         4.57
IVF-RaBitQ-nl158-np7-rfB (query)                         481.35       125.64       606.99       0.9986          1.0003            1.0000         4.57
IVF-RaBitQ-nl158-np12-rf10 (query)                       481.35       213.10       694.44       0.9999          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np12-rf20 (query)                       481.35       330.03       811.37       0.9999          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np12-rfB (query)                        481.35       133.70       615.05       0.9999          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np17-rf10 (query)                       481.35       224.21       705.56       1.0000          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np17-rf20 (query)                       481.35       341.80       823.15       1.0000          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np17-rfB (query)                        481.35       149.96       631.31       1.0000          1.0000            1.0000         4.57
IVF-RaBitQ-nl158 (self)                                  481.35       430.85       912.20       1.0000          1.0000            1.0000         4.57
IVF-RaBitQ-nl223-np11-rf0 (query)                        359.84        93.18       453.02       0.9215          1.0093            1.0069         4.90
IVF-RaBitQ-nl223-np14-rf0 (query)                        359.84        97.16       457.01       0.9216          1.0093            1.0068         4.90
IVF-RaBitQ-nl223-np21-rf0 (query)                        359.84       114.24       474.08       0.9216          1.0093            1.0068         4.90
IVF-RaBitQ-nl223-np11-rf10 (query)                       359.84       207.34       567.19       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np11-rf20 (query)                       359.84       318.34       678.19       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np11-rfB (query)                        359.84       125.47       485.32       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rf10 (query)                       359.84       210.65       570.50       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rf20 (query)                       359.84       335.16       695.00       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rfB (query)                        359.84       130.26       490.10       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rf10 (query)                       359.84       248.16       608.00       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rf20 (query)                       359.84       368.22       728.06       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rfB (query)                        359.84       154.63       514.47       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223 (self)                                  359.84       406.70       766.54       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl316-np15-rf0 (query)                        497.45        98.76       596.21       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np17-rf0 (query)                        497.45       103.19       600.64       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np25-rf0 (query)                        497.45       110.91       608.36       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np15-rf10 (query)                       497.45       214.33       711.79       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rf20 (query)                       497.45       333.76       831.21       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rfB (query)                        497.45       130.42       627.88       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf10 (query)                       497.45       216.12       713.58       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf20 (query)                       497.45       329.82       827.28       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rfB (query)                        497.45       134.30       631.76       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf10 (query)                       497.45       225.17       722.62       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf20 (query)                       497.45       347.35       844.81       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rfB (query)                        497.45       145.07       642.52       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316 (self)                                  497.45       412.24       909.69       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl223-ex2-np14 (query)                        426.65       141.46       568.11       0.9761          1.0007            1.0000        11.39
IVF-RaBitQ-nl223-ex2-np21 (query)                        426.65       151.95       578.59       0.9761          1.0007            1.0000        11.39
IVF-RaBitQ-nl223-ex4-np14 (query)                        429.33       157.88       587.21       0.9921          1.0001            1.0000        17.49
IVF-RaBitQ-nl223-ex4-np21 (query)                        429.33       162.93       592.26       0.9921          1.0001            1.0000        17.49
IVF-RaBitQ-nl223-ex8-np14 (query)                        484.16       144.99       629.15       0.9988          1.0000            1.0000        29.70
IVF-RaBitQ-nl223-ex8-np21 (query)                        484.16       164.78       648.94       0.9989          1.0000            1.0000        29.70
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
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.10     1_955.02     2_056.13       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.10     6_573.65     6_674.76       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             906.60       211.22     1_117.82       0.9143          1.0117            1.0085         6.16
ExhaustiveRaBitQ-rf5 (query)                             906.60       292.06     1_198.65       1.0000          1.0000            1.0000         6.16
ExhaustiveRaBitQ-rf10 (query)                            906.60       377.56     1_284.16       1.0000          1.0000            1.0000         6.16
ExhaustiveRaBitQ-rf20 (query)                            906.60       545.60     1_452.19       1.0000          1.0000            1.0000         6.16
ExhaustiveRaBitQ-rfB (query)                             906.60       320.62     1_227.22       0.9999          1.0000            1.0000         6.16
ExhaustiveRaBitQ (self)                                  906.60     1_185.88     2_092.48       1.0000          1.0000            1.0000         6.16
IVF-RaBitQ-nl158-np7-rf0 (query)                         663.75       111.76       775.52       0.9182          1.0105            1.0075         6.48
IVF-RaBitQ-nl158-np12-rf0 (query)                        663.75       129.93       793.69       0.9184          1.0104            1.0075         6.48
IVF-RaBitQ-nl158-np17-rf0 (query)                        663.75       140.36       804.11       0.9184          1.0104            1.0075         6.48
IVF-RaBitQ-nl158-np7-rf10 (query)                        663.75       269.17       932.92       0.9994          1.0001            1.0000         6.48
IVF-RaBitQ-nl158-np7-rf20 (query)                        663.75       377.47     1_041.23       0.9994          1.0001            1.0000         6.48
IVF-RaBitQ-nl158-np7-rfB (query)                         663.75       155.26       819.01       0.9994          1.0001            1.0000         6.48
IVF-RaBitQ-nl158-np12-rf10 (query)                       663.75       269.86       933.62       1.0000          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np12-rf20 (query)                       663.75       403.11     1_066.87       1.0000          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np12-rfB (query)                        663.75       171.13       834.88       0.9999          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np17-rf10 (query)                       663.75       286.73       950.49       1.0000          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np17-rf20 (query)                       663.75       420.91     1_084.67       1.0000          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np17-rfB (query)                        663.75       186.28       850.03       0.9999          1.0000            1.0000         6.48
IVF-RaBitQ-nl158 (self)                                  663.75       548.65     1_212.40       0.9999          1.0000            1.0000         6.48
IVF-RaBitQ-nl223-np11-rf0 (query)                        510.21       124.78       634.99       0.9222          1.0095            1.0066         6.95
IVF-RaBitQ-nl223-np14-rf0 (query)                        510.21       125.85       636.07       0.9223          1.0094            1.0066         6.95
IVF-RaBitQ-nl223-np21-rf0 (query)                        510.21       142.56       652.78       0.9223          1.0094            1.0066         6.95
IVF-RaBitQ-nl223-np11-rf10 (query)                       510.21       260.23       770.44       0.9998          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np11-rf20 (query)                       510.21       391.70       901.91       0.9998          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np11-rfB (query)                        510.21       164.32       674.54       0.9997          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rf10 (query)                       510.21       264.09       774.30       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rf20 (query)                       510.21       407.47       917.68       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rfB (query)                        510.21       191.99       702.20       0.9999          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rf10 (query)                       510.21       298.15       808.37       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rf20 (query)                       510.21       429.28       939.49       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rfB (query)                        510.21       187.93       698.14       0.9999          1.0000            1.0000         6.95
IVF-RaBitQ-nl223 (self)                                  510.21       573.34     1_083.56       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl316-np15-rf0 (query)                        577.40       129.61       707.01       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np17-rf0 (query)                        577.40       133.70       711.10       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np25-rf0 (query)                        577.40       151.62       729.02       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np15-rf10 (query)                       577.40       280.10       857.49       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np15-rf20 (query)                       577.40       411.27       988.66       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np15-rfB (query)                        577.40       169.18       746.58       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rf10 (query)                       577.40       275.57       852.97       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rf20 (query)                       577.40       412.52       989.92       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rfB (query)                        577.40       174.91       752.31       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rf10 (query)                       577.40       291.98       869.38       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rf20 (query)                       577.40       458.38     1_035.77       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rfB (query)                        577.40       195.95       773.35       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316 (self)                                  577.40       549.33     1_126.73       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl223-ex2-np14 (query)                        614.24       186.35       800.59       0.9645          1.0018            1.0000        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        614.24       204.34       818.58       0.9645          1.0018            1.0000        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        598.62       199.72       798.34       0.9777          1.0007            1.0000        25.64
IVF-RaBitQ-nl223-ex4-np21 (query)                        598.62       216.16       814.79       0.9777          1.0007            1.0000        25.64
IVF-RaBitQ-nl223-ex8-np14 (query)                        683.72       191.22       874.94       0.9835          1.0004            1.0000        43.95
IVF-RaBitQ-nl223-ex8-np21 (query)                        683.72       204.31       888.03       0.9835          1.0004            1.0000        43.95
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### <u>RaBitQ graphs (QG and HNSW-RaBitQ)</u>

Two graph indices built on RaBitQ codes, pulling in opposite directions. QG
keeps the float vectors and duplicates every code once per in-edge to make one
hop a single SIMD sweep: fast, but bigger than the data. HNSW-RaBitQ throws the
vectors away and keeps one multi-bit code per vertex: small, and the `ex_bits`
width is what buys the accuracy back. The column to read across the two is
`index_size_mb` at matched recall.

Both run from one example:

```bash
cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data embedding --n-samples 50000 --dim 512
```

Euclidean and cosine only for both, no Manhattan.

#### Quantised graph (QG)

`QgIndex` is a SymphonyQG-style index (Gou et al., SIGMOD 2025): a Vamana graph
where every vertex additionally stores its own neighbours' one-bit RaBitQ codes,
quantised against that vertex and pre-transposed into the fast-scan block
layout. One hop is therefore a contiguous read plus one byte-shuffle sweep that
estimates all 32 neighbour distances at once, instead of one random memory
access and one distance kernel per neighbour. Exact distances are computed only
for the vertices the walk actually pops, which the estimator needs as its anchor
anyway, so there is no separate re-ranking stage and no `VecStore`.

**This one is not about memory.** Each vector's code is duplicated once per
in-edge, and the raw vectors have to stay resident for the exact distances, so
the index lands at roughly two to three times the size of the data. The point is
query speed at a given recall. If memory is the binding constraint, look at
HNSW-RaBitQ below or at `IVF-RaBitQ` above.

The graph is not from the paper. SymphonyQG builds its own topology with
random init, repeated search-prune-reverse rounds and a cosine-threshold refill
to force exact degree; here `VamanaIndex` builds the topology and what is kept
from the paper is the storage layout and the estimator. Vamana's pruning leaves
slots empty, and an empty fast-scan lane costs the same as a full one, so the
build fills the empty slots of every partly filled batch with the nearest 2-hop
neighbours, and the query stops at the first batch that is empty throughout.

**Tunable parameters *(QG)*:**

- *degree (d)*: Neighbour slots per vertex, a non-zero multiple of 32. Default
  `32`, which is exactly one fast-scan sweep per hop. Doubling it doubles both
  the code footprint and the per-hop work, so it wants a reason; the grid runs
  `32` and `64` to show whether the extra edges pay.
- *l_build (l)*: Beam width during construction, second Vamana pass. This is
  where the build time goes: the encoding is a flat few hundred milliseconds and
  everything else is Vamana. The first pass runs at the crate default, which is
  a small constant, because a wide first pass is both slower and worse. The grid
  runs `64` and `128`.
- *ef_search (ef)*: Beam width at query time, the usual recall/latency dial. The
  grid runs `k`, `2k`, `4k` and `8k`.

#### HNSW-RaBitQ

`HnswRaBitQIndex` links an ordinary HNSW graph on exact distances and then drops
the float vectors. What is left is the topology plus one RaBitQ+ code per
vertex, so the search answers from the codes alone and the footprint falls to a
fraction of the raw data. No `VecStore`, no re-ranking stage: if you need exact
distances back, re-rank against your own vectors.

Quantisation happens after the graph is built, so `ex_bits` moves accuracy and
size together without touching the topology. `ex_bits = 0` is plain one-bit
RaBitQ; the grid starts at `1`, so the codes are 2, 4, 6 and 9 bits wide per
coordinate. That is the dial worth sweeping first, and the tables are where you
read off what each step costs.

**Tunable parameters *(HNSW-RaBitQ)*:**

- *m*: Base connectivity. Layer 0 gets `2 * m` slots. The grid runs `16` and
  `32`.
- *ef_construction*: Beam width during construction, fixed at `200` in the grid.
- *ex_bits (ex)*: Magnitude bits per coordinate on top of the sign bit, so the
  code is `ex_bits + 1` bits wide. `0` is plain one-bit RaBitQ; the grid runs
  `1`, `3`, `5` and `8`.
- *ef_search (ef)*: Beam width at query time. Same `k`, `2k`, `4k`, `8k` grid as
  QG.

Self queries run at `ef_search = 4k` for both.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.13       703.15       736.28       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.13     2_274.59     2_307.72       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_281.63       299.16     2_580.79       0.9858          1.3889            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_281.63       426.92     2_708.55       0.9917          1.1306            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_281.63       613.14     2_894.77       0.9940          1.0199            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_281.63       905.21     3_186.84       0.9951          1.0075            1.0000       116.16
QG-d32-l64 (self)                                      2_281.63     2_006.72     4_288.35       0.9943          1.0198            1.0000       116.16
QG-d32-l128-ef15 (query)                               2_498.53       294.86     2_793.39       0.9868          1.3973            1.0000       116.16
QG-d32-l128-ef30 (query)                               2_498.53       427.54     2_926.07       0.9927          1.1304            1.0000       116.16
QG-d32-l128-ef60 (query)                               2_498.53       614.52     3_113.04       0.9950          1.0197            1.0000       116.16
QG-d32-l128-ef120 (query)                              2_498.53       896.58     3_395.11       0.9961          1.0077            1.0000       116.16
QG-d32-l128 (self)                                     2_498.53     1_996.41     4_494.94       0.9954          1.0211            1.0000       116.16
QG-d64-l64-ef15 (query)                                8_230.63       666.35     8_896.98       0.9993          1.0003            1.0000       183.30
QG-d64-l64-ef30 (query)                                8_230.63       901.42     9_132.05       0.9996          1.0002            1.0000       183.30
QG-d64-l64-ef60 (query)                                8_230.63     1_256.18     9_486.81       0.9997          1.0002            1.0000       183.30
QG-d64-l64-ef120 (query)                               8_230.63     1_803.89    10_034.52       0.9997          1.0002            1.0000       183.30
QG-d64-l64 (self)                                      8_230.63     4_152.68    12_383.31       0.9996          1.0002            1.0000       183.30
QG-d64-l128-ef15 (query)                               8_882.37       665.38     9_547.75       0.9994          1.0002            1.0000       183.30
QG-d64-l128-ef30 (query)                               8_882.37       906.38     9_788.74       0.9997          1.0002            1.0000       183.30
QG-d64-l128-ef60 (query)                               8_882.37     1_261.33    10_143.69       0.9998          1.0002            1.0000       183.30
QG-d64-l128-ef120 (query)                              8_882.37     1_805.56    10_687.93       0.9998          1.0002            1.0000       183.30
QG-d64-l128 (self)                                     8_882.37     4_184.88    13_067.24       0.9998          1.0002            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_186.70        90.38     1_277.08       0.7546         54.8097            1.0083        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_186.70       113.78     1_300.48       0.7767          1.4225            1.0079        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_186.70       140.67     1_327.37       0.7785          1.0097            1.0079        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_186.70       178.05     1_364.75       0.7789          1.0088            1.0079        10.85
HnswRaBitQ-m16-ex1 (self)                              1_186.70     4_852.26     6_038.96       0.6973          1.0178            1.0160        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_237.06       100.62     1_337.68       0.8854         44.9154            1.0010        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_237.06       122.75     1_359.82       0.9041         44.4340            1.0007        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_237.06       152.75     1_389.82       0.9270          1.0012            1.0005        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_237.06       193.94     1_431.00       0.9283          1.0010            1.0005        13.90
HnswRaBitQ-m16-ex3 (self)                              1_237.06     5_171.69     6_408.76       0.9034          1.0019            1.0012        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_376.25       105.05     1_481.30       0.9384          1.0093            1.0001        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_376.25       131.89     1_508.14       0.9640          1.0050            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_376.25       166.12     1_542.36       0.9736          1.0015            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_376.25       206.24     1_582.49       0.9761          1.0006            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_376.25     5_025.57     6_401.81       0.9694          1.0016            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        2_066.84       106.06     2_172.90       0.9467          1.4362            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        2_066.84       131.18     2_198.02       0.9782          1.1460            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        2_066.84       166.77     2_233.61       0.9910          1.0006            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       2_066.84       217.02     2_283.86       0.9938          1.0003            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              2_066.84     4_967.22     7_034.06       0.9926          1.0012            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_206.26       100.81     1_307.08       0.7774          1.0140            1.0079        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_206.26       125.44     1_331.71       0.7787          1.0098            1.0078        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_206.26       154.31     1_360.57       0.7788          1.0087            1.0079        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_206.26       194.96     1_401.22       0.7792          1.0083            1.0079        16.95
HnswRaBitQ-m32-ex1 (self)                              1_206.26     5_964.73     7_171.00       0.6971          1.0170            1.0160        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_290.73       113.44     1_404.17       0.9166          1.0396            1.0007        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_290.73       138.20     1_428.93       0.9259          1.0016            1.0006        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_290.73       172.49     1_463.22       0.9284          1.0010            1.0005        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_290.73       213.19     1_503.92       0.9289          1.0008            1.0005        20.00
HnswRaBitQ-m32-ex3 (self)                              1_290.73     6_053.35     7_344.08       0.9045          1.0014            1.0011        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_463.44       122.19     1_585.63       0.9591          1.0114            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_463.44       157.79     1_621.23       0.9724          1.0009            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_463.44       186.22     1_649.66       0.9762          1.0003            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_463.44       235.23     1_698.67       0.9769          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_463.44     6_168.30     7_631.74       0.9712          1.0002            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_121.54       116.10     2_237.64       0.9717          1.0090            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_121.54       146.39     2_267.93       0.9886          1.0018            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_121.54       180.08     2_301.63       0.9935          1.0003            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_121.54       228.60     2_350.14       0.9945          1.0001            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_121.54     6_139.03     8_260.57       0.9951          1.0002            1.0000        27.63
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
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        71.39     1_363.90     1_435.29       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         71.39     4_569.51     4_640.90       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                4_589.90       517.18     5_107.08       0.9763          1.0134            1.0000       213.81
QG-d32-l64-ef30 (query)                                4_589.90       699.34     5_289.24       0.9818          1.0125            1.0000       213.81
QG-d32-l64-ef60 (query)                                4_589.90       936.28     5_526.17       0.9841          1.0119            1.0000       213.81
QG-d32-l64-ef120 (query)                               4_589.90     1_274.80     5_864.70       0.9852          1.0116            1.0000       213.81
QG-d32-l64 (self)                                      4_589.90     3_036.60     7_626.49       0.9843          1.0108            1.0000       213.81
QG-d32-l128-ef15 (query)                               4_955.32       513.28     5_468.60       0.9831          1.0078            1.0000       213.81
QG-d32-l128-ef30 (query)                               4_955.32       683.39     5_638.71       0.9884          1.0069            1.0000       213.81
QG-d32-l128-ef60 (query)                               4_955.32       928.42     5_883.73       0.9908          1.0064            1.0000       213.81
QG-d32-l128-ef120 (query)                              4_955.32     1_266.78     6_222.10       0.9918          1.0062            1.0000       213.81
QG-d32-l128 (self)                                     4_955.32     3_087.27     8_042.59       0.9906          1.0061            1.0000       213.81
QG-d64-l64-ef15 (query)                               17_188.14     1_039.78    18_227.92       0.9974          1.0013            1.0000       329.78
QG-d64-l64-ef30 (query)                               17_188.14     1_335.83    18_523.97       0.9979          1.0012            1.0000       329.78
QG-d64-l64-ef60 (query)                               17_188.14     1_744.08    18_932.22       0.9981          1.0011            1.0000       329.78
QG-d64-l64-ef120 (query)                              17_188.14     2_351.71    19_539.85       0.9982          1.0011            1.0000       329.78
QG-d64-l64 (self)                                     17_188.14     5_765.68    22_953.81       0.9981          1.0012            1.0000       329.78
QG-d64-l128-ef15 (query)                              17_427.28     1_025.89    18_453.16       0.9983          1.0009            1.0000       329.78
QG-d64-l128-ef30 (query)                              17_427.28     1_326.18    18_753.46       0.9988          1.0009            1.0000       329.78
QG-d64-l128-ef60 (query)                              17_427.28     1_739.77    19_167.05       0.9990          1.0009            1.0000       329.78
QG-d64-l128-ef120 (query)                             17_427.28     2_352.94    19_780.21       0.9991          1.0008            1.0000       329.78
QG-d64-l128 (self)                                    17_427.28     5_739.22    23_166.49       0.9988          1.0009            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_242.62       167.57     2_410.18       0.7651          1.1028            1.0056        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_242.62       202.37     2_444.98       0.7750          1.0204            1.0053        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_242.62       248.85     2_491.47       0.7789          1.0066            1.0052        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_242.62       333.50     2_576.12       0.7797          1.0056            1.0052        14.15
HnswRaBitQ-m16-ex1 (self)                              2_242.62     9_451.97    11_694.59       0.6967          1.0133            1.0107        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_429.82       188.41     2_618.23       0.8894          1.1518            1.0008        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_429.82       229.82     2_659.64       0.9150          1.0060            1.0005        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_429.82       282.44     2_712.26       0.9247          1.0020            1.0004        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_429.82       343.36     2_773.18       0.9275          1.0008            1.0004        20.25
HnswRaBitQ-m16-ex3 (self)                              2_429.82     9_673.60    12_103.42       0.9005          1.0022            1.0008        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        2_686.24       204.04     2_890.27       0.9240          1.0808            1.0001        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        2_686.24       261.31     2_947.55       0.9573          1.0407            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        2_686.24       303.99     2_990.22       0.9711          1.0117            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       2_686.24       363.12     3_049.35       0.9751          1.0005            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              2_686.24    10_038.00    12_724.24       0.9657          1.0036            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        4_186.19       193.97     4_380.16       0.9116         50.0361            1.0001        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        4_186.19       237.85     4_424.04       0.9662          5.6588            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        4_186.19       291.69     4_477.88       0.9876          1.3762            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       4_186.19       358.22     4_544.41       0.9928          1.0016            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              4_186.19     9_796.71    13_982.90       0.9887          1.4182            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_361.35       206.41     2_567.76       0.7749          1.0300            1.0053        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_361.35       239.03     2_600.38       0.7779          1.0135            1.0052        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_361.35       285.62     2_646.97       0.7794          1.0057            1.0052        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_361.35       344.15     2_705.50       0.7798          1.0056            1.0052        20.25
HnswRaBitQ-m32-ex1 (self)                              2_361.35    11_840.57    14_201.92       0.6966          1.0116            1.0107        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_581.10       219.95     2_801.05       0.9096          1.0715            1.0005        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_581.10       265.12     2_846.22       0.9222          1.0212            1.0004        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_581.10       319.99     2_901.10       0.9270          1.0011            1.0004        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_581.10       392.54     2_973.65       0.9280          1.0006            1.0004        26.36
HnswRaBitQ-m32-ex3 (self)                              2_581.10    12_131.60    14_712.70       0.9025          1.0018            1.0008        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_822.63       249.01     3_071.63       0.9508          1.0841            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_822.63       329.03     3_151.66       0.9691          1.0020            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_822.63       339.51     3_162.14       0.9744          1.0005            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_822.63       400.68     3_223.31       0.9757          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_822.63    13_242.54    16_065.17       0.9691          1.0003            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_236.83       255.47     4_492.29       0.9664          1.0128            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_236.83       324.91     4_561.74       0.9861          1.0030            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_236.83       353.81     4_590.63       0.9928          1.0003            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_236.83       420.53     4_657.36       0.9941          1.0001            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_236.83    12_764.11    17_000.94       0.9938          1.0003            1.0000        41.62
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
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.73     2_031.65     2_133.37       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.73     6_757.76     6_859.49       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                6_852.97       682.85     7_535.82       0.9785          1.0151            1.0000       311.47
QG-d32-l64-ef30 (query)                                6_852.97       918.39     7_771.37       0.9842          1.0148            1.0000       311.47
QG-d32-l64-ef60 (query)                                6_852.97     1_154.06     8_007.04       0.9870          1.0146            1.0000       311.47
QG-d32-l64-ef120 (query)                               6_852.97     1_540.72     8_393.69       0.9882          1.0145            1.0000       311.47
QG-d32-l64 (self)                                      6_852.97     3_929.67    10_782.65       0.9867          1.0155            1.0000       311.47
QG-d32-l128-ef15 (query)                               7_301.45       657.90     7_959.35       0.9844          1.0048            1.0000       311.47
QG-d32-l128-ef30 (query)                               7_301.45       869.97     8_171.42       0.9899          1.0045            1.0000       311.47
QG-d32-l128-ef60 (query)                               7_301.45     1_151.10     8_452.55       0.9924          1.0044            1.0000       311.47
QG-d32-l128-ef120 (query)                              7_301.45     1_541.41     8_842.86       0.9935          1.0043            1.0000       311.47
QG-d32-l128 (self)                                     7_301.45     3_765.54    11_066.99       0.9928          1.0042            1.0000       311.47
QG-d64-l64-ef15 (query)                               26_220.17     1_356.51    27_576.68       0.9930          1.0026            1.0000       476.27
QG-d64-l64-ef30 (query)                               26_220.17     1_714.23    27_934.40       0.9941          1.0024            1.0000       476.27
QG-d64-l64-ef60 (query)                               26_220.17     2_236.19    28_456.36       0.9947          1.0024            1.0000       476.27
QG-d64-l64-ef120 (query)                              26_220.17     2_879.34    29_099.51       0.9949          1.0023            1.0000       476.27
QG-d64-l64 (self)                                     26_220.17     7_242.30    33_462.47       0.9946          1.0023            1.0000       476.27
QG-d64-l128-ef15 (query)                              26_266.00     1_369.13    27_635.13       0.9961          1.0019            1.0000       476.27
QG-d64-l128-ef30 (query)                              26_266.00     1_717.03    27_983.03       0.9967          1.0019            1.0000       476.27
QG-d64-l128-ef60 (query)                              26_266.00     2_193.49    28_459.49       0.9970          1.0018            1.0000       476.27
QG-d64-l128-ef120 (query)                             26_266.00     2_878.61    29_144.61       0.9972          1.0017            1.0000       476.27
QG-d64-l128 (self)                                    26_266.00     7_265.61    33_531.61       0.9970          1.0018            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        3_171.90       240.38     3_412.28       0.7607          1.5237            1.0045        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        3_171.90       293.15     3_465.04       0.7752          1.0182            1.0042        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        3_171.90       360.25     3_532.14       0.7786          1.0054            1.0041        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       3_171.90       429.65     3_601.54       0.7794          1.0047            1.0041        17.45
HnswRaBitQ-m16-ex1 (self)                              3_171.90    13_466.82    16_638.71       0.6954          1.0101            1.0086        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_482.49       269.79     3_752.28       0.8867          1.0876            1.0007        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_482.49       328.34     3_810.83       0.9128          1.0054            1.0004        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_482.49       395.57     3_878.06       0.9244          1.0014            1.0003        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_482.49       485.56     3_968.05       0.9274          1.0008            1.0003        26.61
HnswRaBitQ-m16-ex3 (self)                              3_482.49    13_168.97    16_651.45       0.8994          1.0019            1.0007        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        3_799.35       311.92     4_111.27       0.9120          2.5394            1.0002        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        3_799.35       354.63     4_153.97       0.9489          2.3933            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        3_799.35       445.05     4_244.40       0.9700          1.0026            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       3_799.35       517.24     4_316.59       0.9746          1.0003            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              3_799.35    13_691.22    17_490.57       0.9648          1.0338            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        5_984.76       266.48     6_251.24       0.9271          1.0374            1.0001        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        5_984.76       324.71     6_309.47       0.9675          1.0075            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        5_984.76       395.82     6_380.58       0.9867          1.0012            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       5_984.76       479.43     6_464.19       0.9923          1.0005            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              5_984.76    13_128.30    19_113.06       0.9887          1.0012            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        3_227.41       268.89     3_496.30       0.7388        132.1380            1.0043        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        3_227.41       323.15     3_550.56       0.7422        132.0608            1.0043        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        3_227.41       409.73     3_637.13       0.7780          1.8691            1.0041        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       3_227.41       488.82     3_716.23       0.7796          1.0044            1.0041        23.56
HnswRaBitQ-m32-ex1 (self)                              3_227.41    16_130.99    19_358.40       0.6941          3.6160            1.0086        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_490.93       311.30     3_802.23       0.9071          1.1567            1.0004        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_490.93       377.62     3_868.55       0.9223          1.0502            1.0003        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_490.93       446.11     3_937.05       0.9273          1.0005            1.0003        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_490.93       524.18     4_015.12       0.9280          1.0005            1.0003        32.71
HnswRaBitQ-m32-ex3 (self)                              3_490.93    16_846.83    20_337.76       0.9017          1.0010            1.0006        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_796.12       339.05     4_135.17       0.9497          1.0426            1.0000        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_796.12       406.69     4_202.80       0.9676          1.0023            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_796.12       479.19     4_275.31       0.9740          1.0003            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_796.12       559.51     4_355.63       0.9753          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_796.12    17_103.59    20_899.71       0.9681          1.0003            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        6_048.81       315.68     6_364.49       0.9614          1.3779            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        6_048.81       379.12     6_427.93       0.9832          1.2949            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        6_048.81       449.61     6_498.42       0.9910          1.2904            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       6_048.81       530.04     6_578.85       0.9934          1.0001            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              6_048.81    16_542.33    22_591.13       0.9935          1.0002            1.0000        55.60
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.19       740.82       774.01       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.19     2_488.66     2_521.84       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_838.57        86.39     2_924.96       0.9733          1.0008            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_838.57       147.54     2_986.12       0.9985          1.0000            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_838.57       273.99     3_112.56       0.9999          1.0000            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_838.57       514.99     3_353.56       1.0000          1.0000            1.0000       116.16
QG-d32-l64 (self)                                      2_838.57       835.61     3_674.18       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef15 (query)                               3_128.24       104.24     3_232.48       0.9732          1.0008            1.0000       116.16
QG-d32-l128-ef30 (query)                               3_128.24       155.48     3_283.72       0.9987          1.0000            1.0000       116.16
QG-d32-l128-ef60 (query)                               3_128.24       266.44     3_394.67       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef120 (query)                              3_128.24       509.90     3_638.14       1.0000          1.0000            1.0000       116.16
QG-d32-l128 (self)                                     3_128.24       813.37     3_941.61       1.0000          1.0000            1.0000       116.16
QG-d64-l64-ef15 (query)                                5_595.86       129.02     5_724.88       0.9942          1.0001            1.0000       183.30
QG-d64-l64-ef30 (query)                                5_595.86       237.85     5_833.72       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef60 (query)                                5_595.86       446.87     6_042.73       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef120 (query)                               5_595.86       884.22     6_480.08       1.0000          1.0000            1.0000       183.30
QG-d64-l64 (self)                                      5_595.86     1_439.40     7_035.26       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef15 (query)                               6_115.88       131.33     6_247.21       0.9941          1.0001            1.0000       183.30
QG-d64-l128-ef30 (query)                               6_115.88       238.11     6_354.00       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef60 (query)                               6_115.88       450.89     6_566.77       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef120 (query)                              6_115.88       866.82     6_982.71       1.0000          1.0000            1.0000       183.30
QG-d64-l128 (self)                                     6_115.88     1_431.29     7_547.18       1.0000          1.0000            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_277.28        82.78     1_360.06       0.8534          1.0073            1.0059        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_277.28       101.75     1_379.03       0.8661          1.0057            1.0049        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_277.28       128.81     1_406.09       0.8691          1.0053            1.0047        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_277.28       178.18     1_455.45       0.8695          1.0053            1.0046        10.85
HnswRaBitQ-m16-ex1 (self)                              1_277.28     5_848.17     7_125.45       0.8312          1.0108            1.0097        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_430.95        93.17     1_524.12       0.9234          2.0488            1.0008        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_430.95       108.03     1_538.98       0.9487          1.3197            1.0003        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_430.95       134.82     1_565.77       0.9565          1.0006            1.0001        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_430.95       178.69     1_609.64       0.9576          1.0005            1.0001        13.90
HnswRaBitQ-m16-ex3 (self)                              1_430.95     5_576.61     7_007.56       0.9468          1.0056            1.0005        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_533.15        90.93     1_624.08       0.9474          1.0024            1.0001        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_533.15       113.33     1_646.48       0.9769          1.0006            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_533.15       143.60     1_676.75       0.9854          1.0002            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_533.15       191.00     1_724.15       0.9866          1.0001            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_533.15     5_406.34     6_939.49       0.9836          1.0002            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        2_443.65       103.10     2_546.75       0.9531          1.0023            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        2_443.65       116.14     2_559.79       0.9857          1.0006            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        2_443.65       150.51     2_594.16       0.9954          1.0002            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       2_443.65       191.61     2_635.26       0.9971          1.0001            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              2_443.65     5_640.78     8_084.42       0.9966          1.0001            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_589.47        94.87     1_684.35       0.8622          1.0061            1.0052        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_589.47       117.78     1_707.25       0.8684          1.0054            1.0047        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_589.47       160.47     1_749.95       0.8696          1.0052            1.0046        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_589.47       203.36     1_792.84       0.8697          1.0052            1.0046        16.95
HnswRaBitQ-m32-ex1 (self)                              1_589.47     6_268.54     7_858.02       0.8314          1.0108            1.0097        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_389.68        98.74     1_488.43       0.9431          1.0016            1.0004        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_389.68       120.94     1_510.63       0.9550          1.0007            1.0002        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_389.68       154.96     1_544.64       0.9573          1.0005            1.0001        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_389.68       202.37     1_592.05       0.9577          1.0004            1.0001        20.00
HnswRaBitQ-m32-ex3 (self)                              1_389.68     6_616.45     8_006.14       0.9475          1.0009            1.0005        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_543.00       104.86     1_647.86       0.9662          1.0018            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_543.00       131.20     1_674.20       0.9829          1.0003            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_543.00       164.04     1_707.04       0.9862          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_543.00       210.75     1_753.75       0.9867          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_543.00     6_742.91     8_285.92       0.9845          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_228.17       114.64     2_342.81       0.9744          1.0011            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_228.17       130.20     2_358.37       0.9929          1.0002            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_228.17       171.89     2_400.06       0.9969          1.0000            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_228.17       207.54     2_435.71       0.9974          1.0000            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_228.17     6_398.62     8_626.79       0.9975          1.0000            1.0000        27.63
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
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.48     1_359.96     1_428.44       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.48     4_638.09     4_706.57       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                5_361.63       147.72     5_509.35       0.9602          1.0032            1.0000       213.81
QG-d32-l64-ef30 (query)                                5_361.63       242.84     5_604.47       0.9917          1.0014            1.0000       213.81
QG-d32-l64-ef60 (query)                                5_361.63       421.36     5_782.99       0.9978          1.0007            1.0000       213.81
QG-d32-l64-ef120 (query)                               5_361.63       751.77     6_113.39       0.9991          1.0004            1.0000       213.81
QG-d32-l64 (self)                                      5_361.63     1_279.01     6_640.64       0.9977          1.0008            1.0000       213.81
QG-d32-l128-ef15 (query)                               5_814.63       152.03     5_966.66       0.9618          1.0031            1.0000       213.81
QG-d32-l128-ef30 (query)                               5_814.63       242.51     6_057.13       0.9932          1.0013            1.0000       213.81
QG-d32-l128-ef60 (query)                               5_814.63       418.10     6_232.73       0.9987          1.0005            1.0000       213.81
QG-d32-l128-ef120 (query)                              5_814.63       743.81     6_558.43       0.9995          1.0003            1.0000       213.81
QG-d32-l128 (self)                                     5_814.63     1_289.68     7_104.31       0.9987          1.0006            1.0000       213.81
QG-d64-l64-ef15 (query)                               16_233.63       248.91    16_482.54       0.9930          1.0002            1.0000       329.78
QG-d64-l64-ef30 (query)                               16_233.63       404.27    16_637.89       0.9997          1.0000            1.0000       329.78
QG-d64-l64-ef60 (query)                               16_233.63       716.83    16_950.46       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef120 (query)                              16_233.63     1_295.06    17_528.69       1.0000          1.0000            1.0000       329.78
QG-d64-l64 (self)                                     16_233.63     2_271.81    18_505.44       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef15 (query)                              16_380.66       232.33    16_612.99       0.9929          1.0002            1.0000       329.78
QG-d64-l128-ef30 (query)                              16_380.66       410.27    16_790.92       0.9998          1.0000            1.0000       329.78
QG-d64-l128-ef60 (query)                              16_380.66       717.31    17_097.96       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef120 (query)                             16_380.66     1_287.66    17_668.32       1.0000          1.0000            1.0000       329.78
QG-d64-l128 (self)                                    16_380.66     2_239.32    18_619.98       1.0000          1.0000            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_363.16       159.41     2_522.57       0.8473          1.0064            1.0043        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_363.16       181.33     2_544.49       0.8674          1.0042            1.0033        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_363.16       228.87     2_592.04       0.8739          1.0035            1.0029        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_363.16       284.59     2_647.75       0.8750          1.0034            1.0029        14.15
HnswRaBitQ-m16-ex1 (self)                              2_363.16    11_032.51    13_395.67       0.8358          1.0068            1.0060        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_550.68       164.22     2_714.91       0.9093          1.0037            1.0010        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_550.68       194.20     2_744.89       0.9436          1.0013            1.0003        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_550.68       240.24     2_790.92       0.9559          1.0006            1.0001        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_550.68       304.93     2_855.62       0.9584          1.0004            1.0001        20.25
HnswRaBitQ-m16-ex3 (self)                              2_550.68    11_440.17    13_990.85       0.9464          1.0008            1.0003        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        2_745.17       176.62     2_921.79       0.9241          1.0034            1.0007        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        2_745.17       210.13     2_955.30       0.9657          1.0011            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        2_745.17       259.75     3_004.92       0.9821          1.0004            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       2_745.17       318.16     3_063.33       0.9856          1.0002            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              2_745.17    11_452.02    14_197.19       0.9810          1.0004            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        4_307.79       168.47     4_476.26       0.9283          1.0033            1.0006        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        4_307.79       203.76     4_511.55       0.9738          1.0011            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        4_307.79       255.49     4_563.28       0.9920          1.0004            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       4_307.79       315.54     4_623.33       0.9962          1.0002            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              4_307.79    11_066.06    15_373.85       0.9936          1.0003            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_472.63       176.31     2_648.94       0.8637          1.0044            1.0034        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_472.63       212.86     2_685.48       0.8728          1.0035            1.0030        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_472.63       261.85     2_734.48       0.8750          1.0033            1.0029        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_472.63       321.53     2_794.15       0.8752          1.0033            1.0028        20.25
HnswRaBitQ-m32-ex1 (self)                              2_472.63    12_348.46    14_821.09       0.8364          1.0066            1.0059        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_614.49       194.01     2_808.49       0.9368          1.0016            1.0004        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_614.49       228.80     2_843.28       0.9543          1.0006            1.0001        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_614.49       282.81     2_897.30       0.9583          1.0004            1.0001        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_614.49       341.81     2_956.30       0.9588          1.0003            1.0001        26.36
HnswRaBitQ-m32-ex3 (self)                              2_614.49    13_470.50    16_084.98       0.9482          1.0006            1.0003        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_794.71       205.49     3_000.21       0.9570          1.0014            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_794.71       238.93     3_033.65       0.9798          1.0003            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_794.71       291.88     3_086.59       0.9856          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_794.71       347.84     3_142.55       0.9864          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_794.71    13_218.67    16_013.38       0.9838          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_316.27       201.19     4_517.46       0.9640          1.0014            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_316.27       236.41     4_552.68       0.9896          1.0003            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_316.27       284.76     4_601.03       0.9960          1.0001            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_316.27       343.24     4_659.51       0.9970          1.0001            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_316.27    12_871.59    17_187.87       0.9969          1.0001            1.0000        41.62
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
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.05     1_873.46     1_973.50       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.05     6_397.11     6_497.16       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                7_169.37       257.86     7_427.23       0.9463          1.0143            1.0000       311.47
QG-d32-l64-ef30 (query)                                7_169.37       413.50     7_582.86       0.9760          1.0115            1.0000       311.47
QG-d32-l64-ef60 (query)                                7_169.37       677.91     7_847.28       0.9866          1.0081            1.0000       311.47
QG-d32-l64-ef120 (query)                               7_169.37     1_095.35     8_264.72       0.9908          1.0049            1.0000       311.47
QG-d32-l64 (self)                                      7_169.37     2_140.95     9_310.32       0.9871          1.0077            1.0000       311.47
QG-d32-l128-ef15 (query)                               7_751.68       253.59     8_005.27       0.9533          1.0069            1.0000       311.47
QG-d32-l128-ef30 (query)                               7_751.68       411.21     8_162.89       0.9820          1.0051            1.0000       311.47
QG-d32-l128-ef60 (query)                               7_751.68       679.82     8_431.50       0.9906          1.0043            1.0000       311.47
QG-d32-l128-ef120 (query)                              7_751.68     1_097.18     8_848.85       0.9935          1.0037            1.0000       311.47
QG-d32-l128 (self)                                     7_751.68     2_123.92     9_875.60       0.9909          1.0046            1.0000       311.47
QG-d64-l64-ef15 (query)                               29_196.22       498.93    29_695.15       0.9919          1.0013            1.0000       476.27
QG-d64-l64-ef30 (query)                               29_196.22       816.16    30_012.38       0.9981          1.0006            1.0000       476.27
QG-d64-l64-ef60 (query)                               29_196.22     1_311.57    30_507.79       0.9993          1.0003            1.0000       476.27
QG-d64-l64-ef120 (query)                              29_196.22     2_073.76    31_269.98       0.9997          1.0001            1.0000       476.27
QG-d64-l64 (self)                                     29_196.22     4_216.67    33_412.90       0.9995          1.0002            1.0000       476.27
QG-d64-l128-ef15 (query)                              28_782.14       501.47    29_283.61       0.9933          1.0008            1.0000       476.27
QG-d64-l128-ef30 (query)                              28_782.14       824.31    29_606.45       0.9987          1.0003            1.0000       476.27
QG-d64-l128-ef60 (query)                              28_782.14     1_316.82    30_098.96       0.9996          1.0002            1.0000       476.27
QG-d64-l128-ef120 (query)                             28_782.14     2_096.07    30_878.21       0.9999          1.0001            1.0000       476.27
QG-d64-l128 (self)                                    28_782.14     4_274.26    33_056.40       0.9997          1.0002            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        3_301.21       219.30     3_520.51       0.8241          1.0093            1.0039        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        3_301.21       261.67     3_562.89       0.8517          1.0048            1.0029        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        3_301.21       323.85     3_625.07       0.8625          1.0035            1.0025        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       3_301.21       400.96     3_702.17       0.8653          1.0030            1.0024        17.45
HnswRaBitQ-m16-ex1 (self)                              3_301.21    17_371.19    20_672.40       0.8186          1.0060            1.0051        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_593.80       239.26     3_833.06       0.8168        335.5341            1.0015        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_593.80       299.56     3_893.36       0.8949        150.1397            1.0004        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_593.80       381.29     3_975.09       0.9499          1.0011            1.0001        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_593.80       530.99     4_124.79       0.9546          1.0005            1.0001        26.61
HnswRaBitQ-m16-ex3 (self)                              3_593.80    16_690.89    20_284.69       0.9385          1.0011            1.0003        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        4_023.71       255.25     4_278.96       0.9008          1.0075            1.0010        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        4_023.71       321.30     4_345.00       0.9530          1.0024            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        4_023.71       369.14     4_392.85       0.9772          1.0007            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       4_023.71       448.44     4_472.14       0.9833          1.0004            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              4_023.71    15_981.72    20_005.42       0.9754          1.0008            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        6_266.43       245.03     6_511.46       0.9057          1.0063            1.0010        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        6_266.43       287.85     6_554.28       0.9603          1.0019            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        6_266.43       351.44     6_617.87       0.9871          1.0007            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       6_266.43       433.25     6_699.68       0.9945          1.0003            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              6_266.43    15_445.46    21_711.89       0.9891          1.0007            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        3_421.30       281.75     3_703.05       0.8443          8.2221            1.0030        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        3_421.30       338.64     3_759.94       0.8611          1.0693            1.0025        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        3_421.30       399.54     3_820.84       0.8651          1.0028            1.0024        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       3_421.30       474.08     3_895.38       0.8659          1.0027            1.0024        23.56
HnswRaBitQ-m32-ex1 (self)                              3_421.30    19_526.17    22_947.47       0.8200          1.0056            1.0050        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_658.47       302.06     3_960.53       0.8952        186.1681            1.0004        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_658.47       347.80     4_006.27       0.9482          1.0076            1.0002        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_658.47       408.27     4_066.74       0.9545          1.0004            1.0001        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_658.47       509.64     4_168.11       0.9556          1.0003            1.0001        32.71
HnswRaBitQ-m32-ex3 (self)                              3_658.47    19_535.23    23_193.70       0.9423          1.0006            1.0003        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_985.04       328.67     4_313.70       0.9469          1.0645            1.0000        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_985.04       377.71     4_362.75       0.9737          1.0485            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_985.04       441.32     4_426.36       0.9833          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_985.04       512.87     4_497.91       0.9847          1.0001            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_985.04    20_136.99    24_122.03       0.9805          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        6_258.68       306.12     6_564.80       0.9533          1.0023            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        6_258.68       338.44     6_597.12       0.9842          1.0007            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        6_258.68       400.12     6_658.80       0.9943          1.0002            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       6_258.68       476.19     6_734.87       0.9962          1.0001            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              6_258.68    19_590.90    25_849.58       0.9955          1.0002            1.0000        55.60
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.91       738.45       771.36       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.91     2_504.62     2_537.53       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_639.53        62.32     2_701.84       0.9964          1.0001            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_639.53        98.75     2_738.28       1.0000          1.0000            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_639.53       170.68     2_810.20       1.0000          1.0000            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_639.53       327.77     2_967.29       1.0000          1.0000            1.0000       116.16
QG-d32-l64 (self)                                      2_639.53       529.14     3_168.67       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef15 (query)                               3_734.70        60.66     3_795.36       0.9958          1.0001            1.0000       116.16
QG-d32-l128-ef30 (query)                               3_734.70        97.56     3_832.26       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef60 (query)                               3_734.70       167.92     3_902.62       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef120 (query)                              3_734.70       325.38     4_060.08       1.0000          1.0000            1.0000       116.16
QG-d32-l128 (self)                                     3_734.70       517.85     4_252.55       1.0000          1.0000            1.0000       116.16
QG-d64-l64-ef15 (query)                                3_352.11        68.85     3_420.96       0.9980          1.0000            1.0000       183.30
QG-d64-l64-ef30 (query)                                3_352.11       119.26     3_471.37       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef60 (query)                                3_352.11       196.86     3_548.97       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef120 (query)                               3_352.11       384.69     3_736.80       1.0000          1.0000            1.0000       183.30
QG-d64-l64 (self)                                      3_352.11       633.51     3_985.61       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef15 (query)                               4_825.44        71.23     4_896.67       0.9981          1.0000            1.0000       183.30
QG-d64-l128-ef30 (query)                               4_825.44       111.51     4_936.95       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef60 (query)                               4_825.44       202.79     5_028.22       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef120 (query)                              4_825.44       404.15     5_229.58       1.0000          1.0000            1.0000       183.30
QG-d64-l128 (self)                                     4_825.44       697.22     5_522.66       1.0000          1.0000            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_479.61        70.37     1_549.97       0.9373          1.0183            1.0033        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_479.61        76.31     1_555.91       0.9389          1.0147            1.0032        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_479.61        94.08     1_573.69       0.9398          1.0105            1.0032        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_479.61       131.66     1_611.27       0.9401          1.0086            1.0032        10.85
HnswRaBitQ-m16-ex1 (self)                              1_479.61     3_350.14     4_829.75       0.9128          1.0151            1.0086        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_411.88        69.12     1_481.01       0.9777          1.0049            1.0000        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_411.88        80.25     1_492.13       0.9799          1.0028            1.0000        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_411.88       101.32     1_513.20       0.9802          1.0017            1.0000        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_411.88       136.97     1_548.85       0.9804          1.0009            1.0000        13.90
HnswRaBitQ-m16-ex3 (self)                              1_411.88     3_390.69     4_802.58       0.9734          1.0040            1.0000        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_564.92        71.44     1_636.37       0.9875          1.0372            1.0000        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_564.92        87.20     1_652.12       0.9908          1.0288            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_564.92       106.21     1_671.14       0.9923          1.0184            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_564.92       141.21     1_706.13       0.9932          1.0099            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_564.92     3_640.27     5_205.19       0.9910          1.0093            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        2_373.11        70.59     2_443.70       0.9935          1.0224            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        2_373.11        98.19     2_471.30       0.9973          1.0135            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        2_373.11       104.59     2_477.70       0.9987          1.0041            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       2_373.11       141.81     2_514.92       0.9989          1.0022            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              2_373.11     3_053.75     5_426.86       0.9979          1.0058            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_347.66        72.96     1_420.62       0.9393          1.0104            1.0033        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_347.66        86.04     1_433.71       0.9399          1.0099            1.0032        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_347.66       108.04     1_455.70       0.9404          1.0078            1.0032        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_347.66       147.20     1_494.86       0.9408          1.0057            1.0031        16.95
HnswRaBitQ-m32-ex1 (self)                              1_347.66     3_977.29     5_324.95       0.9131          1.0142            1.0086        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_452.57        80.11     1_532.67       0.9789          1.0021            1.0000        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_452.57        92.75     1_545.31       0.9802          1.0015            1.0000        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_452.57       115.89     1_568.46       0.9805          1.0009            1.0000        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_452.57       155.00     1_607.57       0.9806          1.0004            1.0000        20.00
HnswRaBitQ-m32-ex3 (self)                              1_452.57     3_945.73     5_398.30       0.9737          1.0026            1.0000        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_538.60        83.37     1_621.97       0.9927          1.0012            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_538.60       102.11     1_640.71       0.9943          1.0009            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_538.60       120.99     1_659.59       0.9944          1.0008            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_538.60       163.69     1_702.29       0.9945          1.0002            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_538.60     3_894.39     5_433.00       0.9925          1.0005            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_299.51        86.86     2_386.38       0.9972          1.0023            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_299.51        97.79     2_397.30       0.9990          1.0011            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_299.51       122.51     2_422.02       0.9992          1.0003            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_299.51       162.42     2_461.93       0.9993          1.0000            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_299.51     3_974.95     6_274.46       0.9989          1.0003            1.0000        27.63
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
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.44     1_383.85     1_452.29       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.44     4_525.19     4_593.63       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                4_994.95        92.39     5_087.34       0.9976          1.0001            1.0000       213.81
QG-d32-l64-ef30 (query)                                4_994.95       133.05     5_128.01       1.0000          1.0000            1.0000       213.81
QG-d32-l64-ef60 (query)                                4_994.95       216.00     5_210.95       1.0000          1.0000            1.0000       213.81
QG-d32-l64-ef120 (query)                               4_994.95       392.76     5_387.71       1.0000          1.0000            1.0000       213.81
QG-d32-l64 (self)                                      4_994.95       654.30     5_649.25       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef15 (query)                               7_151.77       110.24     7_262.01       0.9972          1.0001            1.0000       213.81
QG-d32-l128-ef30 (query)                               7_151.77       132.78     7_284.54       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef60 (query)                               7_151.77       221.47     7_373.24       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef120 (query)                              7_151.77       387.56     7_539.33       1.0000          1.0000            1.0000       213.81
QG-d32-l128 (self)                                     7_151.77       645.59     7_797.36       1.0000          1.0000            1.0000       213.81
QG-d64-l64-ef15 (query)                                6_218.49       100.33     6_318.83       0.9984          1.0000            1.0000       329.78
QG-d64-l64-ef30 (query)                                6_218.49       143.80     6_362.30       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef60 (query)                                6_218.49       238.54     6_457.04       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef120 (query)                               6_218.49       444.11     6_662.60       1.0000          1.0000            1.0000       329.78
QG-d64-l64 (self)                                      6_218.49       725.37     6_943.86       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef15 (query)                               9_206.19        96.43     9_302.62       0.9985          1.0000            1.0000       329.78
QG-d64-l128-ef30 (query)                               9_206.19       144.50     9_350.69       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef60 (query)                               9_206.19       241.04     9_447.23       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef120 (query)                              9_206.19       461.56     9_667.75       1.0000          1.0000            1.0000       329.78
QG-d64-l128 (self)                                     9_206.19       779.74     9_985.93       1.0000          1.0000            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_270.31       112.25     2_382.56       0.9551          1.0298            1.0006        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_270.31       126.47     2_396.78       0.9564          1.0254            1.0005        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_270.31       152.01     2_422.32       0.9571          1.0173            1.0005        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_270.31       195.65     2_465.96       0.9576          1.0096            1.0005        14.15
HnswRaBitQ-m16-ex1 (self)                              2_270.31     5_659.94     7_930.25       0.9336          1.0240            1.0039        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_447.51       152.43     2_599.94       0.9759          1.1142            1.0000        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_447.51       138.34     2_585.85       0.9796          1.0896            1.0000        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_447.51       162.61     2_610.12       0.9820          1.0588            1.0000        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_447.51       207.82     2_655.33       0.9840          1.0325            1.0000        20.25
HnswRaBitQ-m16-ex3 (self)                              2_447.51     5_869.15     8_316.66       0.9780          1.0462            1.0000        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        2_678.33       133.41     2_811.74       0.9806          1.1878            1.0000        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        2_678.33       147.04     2_825.37       0.9877          1.0935            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        2_678.33       174.33     2_852.66       0.9907          1.0559            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       2_678.33       228.21     2_906.54       0.9929          1.0269            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              2_678.33     6_138.30     8_816.63       0.9900          1.0497            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        4_169.28       127.77     4_297.05       0.9838          1.1948            1.0000        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        4_169.28       144.34     4_313.62       0.9894          1.1347            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        4_169.28       169.94     4_339.22       0.9927          1.0820            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       4_169.28       217.39     4_386.67       0.9953          1.0424            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              4_169.28     6_019.71    10_189.00       0.9945          1.0575            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_368.25       127.58     2_495.83       0.9572          1.0034            1.0006        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_368.25       143.36     2_511.61       0.9581          1.0033            1.0005        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_368.25       176.05     2_544.30       0.9583          1.0022            1.0005        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_368.25       220.94     2_589.19       0.9583          1.0022            1.0005        20.25
HnswRaBitQ-m32-ex1 (self)                              2_368.25     6_526.00     8_894.25       0.9352          1.0066            1.0039        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_547.60       135.76     2_683.36       0.9848          1.0020            1.0000        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_547.60       153.96     2_701.55       0.9862          1.0008            1.0000        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_547.60       183.40     2_731.00       0.9864          1.0004            1.0000        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_547.60       232.22     2_779.82       0.9865          1.0002            1.0000        26.36
HnswRaBitQ-m32-ex3 (self)                              2_547.60     6_921.93     9_469.52       0.9817          1.0005            1.0000        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_775.14       146.43     2_921.57       0.9942          1.0025            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_775.14       162.15     2_937.30       0.9958          1.0013            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_775.14       193.94     2_969.08       0.9960          1.0003            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_775.14       245.64     3_020.78       0.9960          1.0000            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_775.14     7_122.63     9_897.77       0.9947          1.0002            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_384.66       143.84     4_528.50       0.9978          1.0002            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_384.66       158.31     4_542.97       0.9994          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_384.66       191.22     4_575.88       0.9995          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_384.66       243.06     4_627.72       0.9995          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_384.66     6_779.96    11_164.62       0.9992          1.0003            1.0000        41.62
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
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.18     1_944.83     2_046.01       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.18     6_533.75     6_634.93       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                7_021.37       113.82     7_135.19       0.9973          1.0001            1.0000       311.47
QG-d32-l64-ef30 (query)                                7_021.37       159.87     7_181.24       1.0000          1.0000            1.0000       311.47
QG-d32-l64-ef60 (query)                                7_021.37       259.94     7_281.31       1.0000          1.0000            1.0000       311.47
QG-d32-l64-ef120 (query)                               7_021.37       453.09     7_474.46       1.0000          1.0000            1.0000       311.47
QG-d32-l64 (self)                                      7_021.37       757.57     7_778.94       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef15 (query)                              10_090.21       129.91    10_220.11       0.9968          1.0001            1.0000       311.47
QG-d32-l128-ef30 (query)                              10_090.21       159.24    10_249.45       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef60 (query)                              10_090.21       251.52    10_341.73       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef120 (query)                             10_090.21       453.98    10_544.19       1.0000          1.0000            1.0000       311.47
QG-d32-l128 (self)                                    10_090.21       750.64    10_840.85       1.0000          1.0000            1.0000       311.47
QG-d64-l64-ef15 (query)                                8_776.59       140.09     8_916.69       0.9981          1.0000            1.0000       476.27
QG-d64-l64-ef30 (query)                                8_776.59       169.18     8_945.77       1.0000          1.0000            1.0000       476.27
QG-d64-l64-ef60 (query)                                8_776.59       273.69     9_050.28       1.0000          1.0000            1.0000       476.27
QG-d64-l64-ef120 (query)                               8_776.59       499.99     9_276.59       1.0000          1.0000            1.0000       476.27
QG-d64-l64 (self)                                      8_776.59       827.12     9_603.71       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef15 (query)                              12_840.65       117.28    12_957.94       0.9980          1.0000            1.0000       476.27
QG-d64-l128-ef30 (query)                              12_840.65       167.90    13_008.55       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef60 (query)                              12_840.65       278.06    13_118.71       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef120 (query)                             12_840.65       502.82    13_343.47       1.0000          1.0000            1.0000       476.27
QG-d64-l128 (self)                                    12_840.65       844.17    13_684.83       1.0000          1.0000            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        2_961.65       158.61     3_120.26       0.9498          1.0102            1.0015        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        2_961.65       175.63     3_137.28       0.9508          1.0099            1.0014        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        2_961.65       206.96     3_168.61       0.9509          1.0095            1.0014        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       2_961.65       263.01     3_224.66       0.9509          1.0091            1.0014        17.45
HnswRaBitQ-m16-ex1 (self)                              2_961.65     7_761.82    10_723.47       0.9209          1.0165            1.0063        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_193.81       170.15     3_363.95       0.9754          1.0150            1.0000        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_193.81       186.29     3_380.10       0.9770          1.0147            1.0000        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_193.81       218.26     3_412.07       0.9773          1.0117            1.0000        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_193.81       271.75     3_465.55       0.9775          1.0090            1.0000        26.61
HnswRaBitQ-m16-ex3 (self)                              3_193.81     7_979.50    11_173.31       0.9705          1.0049            1.0000        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        3_462.67       178.68     3_641.36       0.9917          1.0142            1.0000        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        3_462.67       194.90     3_657.57       0.9943          1.0069            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        3_462.67       227.05     3_689.73       0.9948          1.0011            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       3_462.67       281.48     3_744.16       0.9949          1.0005            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              3_462.67     8_182.65    11_645.32       0.9931          1.0004            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        5_235.97       167.30     5_403.26       0.9961          1.0105            1.0000        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        5_235.97       189.26     5_425.22       0.9986          1.0070            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        5_235.97       220.49     5_456.45       0.9989          1.0049            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       5_235.97       277.53     5_513.50       0.9992          1.0005            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              5_235.97     8_010.60    13_246.57       0.9990          1.0030            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        3_095.93       178.09     3_274.02       0.9507          1.0037            1.0015        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        3_095.93       193.40     3_289.33       0.9513          1.0036            1.0014        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        3_095.93       228.41     3_324.34       0.9514          1.0036            1.0014        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       3_095.93       296.30     3_392.23       0.9514          1.0036            1.0014        23.56
HnswRaBitQ-m32-ex1 (self)                              3_095.93     8_909.29    12_005.22       0.9215          1.0108            1.0063        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_337.68       185.96     3_523.64       0.9768          1.0010            1.0000        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_337.68       207.94     3_545.62       0.9779          1.0008            1.0000        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_337.68       247.55     3_585.22       0.9780          1.0008            1.0000        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_337.68       300.78     3_638.46       0.9780          1.0008            1.0000        32.71
HnswRaBitQ-m32-ex3 (self)                              3_337.68     9_394.00    12_731.68       0.9707          1.0015            1.0000        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_541.21       197.99     3_739.20       0.9934          1.0004            1.0000        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_541.21       219.81     3_761.02       0.9949          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_541.21       258.10     3_799.31       0.9950          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_541.21       313.42     3_854.63       0.9950          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_541.21     9_479.51    13_020.71       0.9931          1.0005            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        5_388.75       219.80     5_608.56       0.9975          1.0004            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        5_388.75       209.26     5_598.01       0.9992          1.0002            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        5_388.75       245.16     5_633.91       0.9993          1.0002            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       5_388.75       301.39     5_690.14       0.9993          1.0002            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              5_388.75     9_214.83    14_603.58       0.9991          1.0005            1.0000        55.60
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### <u>TurboQuant (IVF and exhaustive)</u>

[TurboQuant](https://arxiv.org/abs/2504.19874) is a scalar quantisation scheme.
It applies a fixed random orthogonal rotation to each unit-normalised vector,
which drives every coordinate towards the same Beta distribution, and then
quantises each rotated coordinate against a Lloyd-Max codebook that is optimal
for that distribution. Codes are stored in bit-plane format and scored with a
FAISS PQ4-style fast-scan lookup table, so distance estimation is SIMD-friendly
and fast.

Encoding is data-oblivious: a single shared rotation and a single shared
codebook are used for every vector, with no per-cluster residuals. For the
`ExhaustiveTurboQuant` index every query scans the whole set via the block-fused
SIMD kernel. For the `IVF-TurboQuant` index the clustering is routing only — the
same global encoding is reused and vectors are merely bucketed into cells, so
the IVF centroids do not feed the quantiser (unlike IVF-RaBitQ). As with the
other indices, the original vectors can be stored on disk for exact re-ranking.

**Tunable parameters *(TurboQuant)*:**

- *bits*: Bits per coordinate, 2, 3 or 4. More bits, better recall, more memory.
  3-bit has no SIMD kernel and falls back to the scalar scorer, which is
  markedly slower, so prefer 4-bit unless memory forces otherwise. The grid runs
  2-bit and 4-bit.
- *reranking_factor (rf)*: As for the other indices. Default `20`. The
  exhaustive grid runs `rf0`, `5`, `10` and `20`; the IVF grid runs `rf0`, `10`
  and `20`.

**Tunable parameters *(IVF-specific)*:**

- *Number of lists (nl)*: Number of k-means clusters, `sqrt(n)` as a default.
  The grid runs `sqrt(n/2)`, `sqrt(n)` and `sqrt(2n)`.
- *Number of probes (np)*: `sqrt(nlist)`, `sqrt(2 * nlist)` and 5% of `nlist`,
  deduplicated.

Self queries run with `reranking_factor = 20`. The encoding is data-oblivious,
so this one was designed for high-dimensional neural-network output rather than
for strongly clustered data.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.01       691.68       724.68       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.01     2_325.70     2_358.71       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              145.65       362.72       508.37       0.0971          1.7176            1.5960         7.12
ExhaustiveTQ-b2-rf5 (query)                              145.65       442.24       587.88       0.2336          1.2025            1.2205         7.12
ExhaustiveTQ-b2-rf10 (query)                             145.65       607.73       753.38       0.2853          1.1453            1.1620         7.12
ExhaustiveTQ-b2-rf20 (query)                             145.65       958.86     1_104.51       0.3809          1.0970            1.0941         7.12
ExhaustiveTQ-b2 (self)                                   145.65     3_156.21     3_301.86       0.3815          1.0980            1.0956         7.12
ExhaustiveTQ-b4-rf0 (query)                              224.09       582.45       806.54       0.1094          1.5329            1.4998        13.22
ExhaustiveTQ-b4-rf5 (query)                              224.09       713.66       937.75       0.2368          1.1884            1.2090        13.22
ExhaustiveTQ-b4-rf10 (query)                             224.09       809.79     1_033.88       0.2884          1.1372            1.1544        13.22
ExhaustiveTQ-b4-rf20 (query)                             224.09     1_193.81     1_417.90       0.3823          1.0940            1.0971        13.22
ExhaustiveTQ-b4 (self)                                   224.09     3_934.18     4_158.27       0.3841          1.0937            1.0948        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          323.34       104.43       427.77       0.0971          1.7176            1.5960         7.61
IVF-TQ-b2-nl158-np12-rf0 (query)                         323.34       117.77       441.11       0.0971          1.7176            1.5960         7.61
IVF-TQ-b2-nl158-np17-rf0 (query)                         323.34       128.31       451.65       0.0971          1.7176            1.5960         7.61
IVF-TQ-b2-nl158-np7-rf10 (query)                         323.34       284.39       607.73       0.2853          1.1453            1.1620         7.61
IVF-TQ-b2-nl158-np7-rf20 (query)                         323.34       591.74       915.08       0.3809          1.0970            1.0941         7.61
IVF-TQ-b2-nl158-np12-rf10 (query)                        323.34       296.19       619.53       0.2853          1.1453            1.1620         7.61
IVF-TQ-b2-nl158-np12-rf20 (query)                        323.34       605.95       929.29       0.3809          1.0970            1.0941         7.61
IVF-TQ-b2-nl158-np17-rf10 (query)                        323.34       305.49       628.83       0.2853          1.1453            1.1620         7.61
IVF-TQ-b2-nl158-np17-rf20 (query)                        323.34       613.52       936.86       0.3809          1.0970            1.0941         7.61
IVF-TQ-b2-nl158 (self)                                   323.34     1_047.35     1_370.69       0.3815          1.0980            1.0956         7.61
IVF-TQ-b2-nl223-np11-rf0 (query)                         246.06       112.09       358.15       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np14-rf0 (query)                         246.06       122.41       368.47       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np21-rf0 (query)                         246.06       130.78       376.84       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np11-rf10 (query)                        246.06       301.20       547.26       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np11-rf20 (query)                        246.06       570.80       816.86       0.3809          1.0970            1.0941         7.74
IVF-TQ-b2-nl223-np14-rf10 (query)                        246.06       300.45       546.51       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np14-rf20 (query)                        246.06       576.74       822.80       0.3809          1.0970            1.0941         7.74
IVF-TQ-b2-nl223-np21-rf10 (query)                        246.06       312.21       558.27       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np21-rf20 (query)                        246.06       630.63       876.68       0.3809          1.0970            1.0940         7.74
IVF-TQ-b2-nl223 (self)                                   246.06     1_044.74     1_290.80       0.3815          1.0980            1.0956         7.74
IVF-TQ-b2-nl316-np15-rf0 (query)                         288.79       116.53       405.32       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np17-rf0 (query)                         288.79       121.37       410.15       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np25-rf0 (query)                         288.79       135.28       424.07       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np15-rf10 (query)                        288.79       282.26       571.04       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np15-rf20 (query)                        288.79       527.55       816.34       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316-np17-rf10 (query)                        288.79       286.89       575.68       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np17-rf20 (query)                        288.79       542.42       831.21       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316-np25-rf10 (query)                        288.79       304.19       592.97       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np25-rf20 (query)                        288.79       585.06       873.85       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316 (self)                                   288.79     1_061.69     1_350.48       0.3815          1.0980            1.0957         7.93
IVF-TQ-b4-nl158-np7-rf0 (query)                          408.04       145.63       553.67       0.1094          1.5329            1.4998        13.85
IVF-TQ-b4-nl158-np12-rf0 (query)                         408.04       166.41       574.45       0.1094          1.5329            1.4998        13.85
IVF-TQ-b4-nl158-np17-rf0 (query)                         408.04       184.05       592.09       0.1094          1.5329            1.4998        13.85
IVF-TQ-b4-nl158-np7-rf10 (query)                         408.04       346.41       754.45       0.2884          1.1372            1.1544        13.85
IVF-TQ-b4-nl158-np7-rf20 (query)                         408.04       669.50     1_077.54       0.3823          1.0940            1.0971        13.85
IVF-TQ-b4-nl158-np12-rf10 (query)                        408.04       351.79       759.83       0.2884          1.1372            1.1543        13.85
IVF-TQ-b4-nl158-np12-rf20 (query)                        408.04       686.84     1_094.88       0.3823          1.0940            1.0971        13.85
IVF-TQ-b4-nl158-np17-rf10 (query)                        408.04       369.41       777.45       0.2884          1.1372            1.1544        13.85
IVF-TQ-b4-nl158-np17-rf20 (query)                        408.04       681.83     1_089.87       0.3823          1.0940            1.0971        13.85
IVF-TQ-b4-nl158 (self)                                   408.04     1_152.00     1_560.04       0.3841          1.0937            1.0948        13.85
IVF-TQ-b4-nl223-np11-rf0 (query)                         354.30       154.72       509.02       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np14-rf0 (query)                         354.30       165.28       519.58       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np21-rf0 (query)                         354.30       186.01       540.31       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np11-rf10 (query)                        354.30       346.90       701.19       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np11-rf20 (query)                        354.30       622.71       977.01       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223-np14-rf10 (query)                        354.30       360.12       714.42       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np14-rf20 (query)                        354.30       649.35     1_003.65       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223-np21-rf10 (query)                        354.30       381.45       735.74       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np21-rf20 (query)                        354.30       686.95     1_041.25       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223 (self)                                   354.30     1_169.72     1_524.02       0.3841          1.0937            1.0948        14.05
IVF-TQ-b4-nl316-np15-rf0 (query)                         396.21       160.10       556.30       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np17-rf0 (query)                         396.21       166.28       562.49       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np25-rf0 (query)                         396.21       190.73       586.94       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np15-rf10 (query)                        396.21       339.42       735.63       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np15-rf20 (query)                        396.21       589.20       985.40       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316-np17-rf10 (query)                        396.21       348.35       744.55       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np17-rf20 (query)                        396.21       612.50     1_008.70       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316-np25-rf10 (query)                        396.21       373.81       770.01       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np25-rf20 (query)                        396.21       642.08     1_038.29       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316 (self)                                   396.21     1_176.54     1_572.75       0.3841          1.0937            1.0948        14.34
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
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.69     1_395.66     1_466.35       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         70.69     4_644.56     4_715.25       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              349.68       666.90     1_016.59       0.1208          1.3711            1.3321        13.97
ExhaustiveTQ-b2-rf5 (query)                              349.68       758.41     1_108.09       0.2421          1.1334            1.1574        13.97
ExhaustiveTQ-b2-rf10 (query)                             349.68       891.77     1_241.46       0.2935          1.0981            1.1178        13.97
ExhaustiveTQ-b2-rf20 (query)                             349.68     1_287.51     1_637.20       0.3880          1.0664            1.0469        13.97
ExhaustiveTQ-b2 (self)                                   349.68     4_193.32     4_543.01       0.3879          1.0667            1.0471        13.97
ExhaustiveTQ-b4-rf0 (query)                              453.61     1_147.83     1_601.44       0.1315          1.3171            1.3127        26.18
ExhaustiveTQ-b4-rf5 (query)                              453.61     1_253.45     1_707.06       0.2471          1.1254            1.1483        26.18
ExhaustiveTQ-b4-rf10 (query)                             453.61     1_394.27     1_847.88       0.2970          1.0929            1.0979        26.18
ExhaustiveTQ-b4-rf20 (query)                             453.61     1_781.78     2_235.39       0.3883          1.0643            1.0493        26.18
ExhaustiveTQ-b4 (self)                                   453.61     5_827.60     6_281.21       0.3882          1.0646            1.0495        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          656.10       196.84       852.94       0.1208          1.3711            1.3321        14.78
IVF-TQ-b2-nl158-np12-rf0 (query)                         656.10       217.80       873.90       0.1208          1.3711            1.3321        14.78
IVF-TQ-b2-nl158-np17-rf0 (query)                         656.10       230.51       886.60       0.1208          1.3711            1.3321        14.78
IVF-TQ-b2-nl158-np7-rf10 (query)                         656.10       412.21     1_068.31       0.2934          1.0981            1.1178        14.78
IVF-TQ-b2-nl158-np7-rf20 (query)                         656.10       723.48     1_379.58       0.3880          1.0664            1.0469        14.78
IVF-TQ-b2-nl158-np12-rf10 (query)                        656.10       428.81     1_084.90       0.2935          1.0981            1.1178        14.78
IVF-TQ-b2-nl158-np12-rf20 (query)                        656.10       761.07     1_417.17       0.3880          1.0664            1.0469        14.78
IVF-TQ-b2-nl158-np17-rf10 (query)                        656.10       446.23     1_102.33       0.2934          1.0981            1.1178        14.78
IVF-TQ-b2-nl158-np17-rf20 (query)                        656.10       783.59     1_439.69       0.3880          1.0664            1.0469        14.78
IVF-TQ-b2-nl158 (self)                                   656.10     1_417.98     2_074.08       0.3879          1.0667            1.0471        14.78
IVF-TQ-b2-nl223-np11-rf0 (query)                         560.47       211.12       771.59       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np14-rf0 (query)                         560.47       218.08       778.56       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np21-rf0 (query)                         560.47       235.70       796.18       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np11-rf10 (query)                        560.47       411.42       971.90       0.2935          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np11-rf20 (query)                        560.47       704.41     1_264.88       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223-np14-rf10 (query)                        560.47       422.46       982.94       0.2935          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np14-rf20 (query)                        560.47       731.13     1_291.60       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223-np21-rf10 (query)                        560.47       440.42     1_000.90       0.2934          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np21-rf20 (query)                        560.47       768.45     1_328.92       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223 (self)                                   560.47     1_441.40     2_001.87       0.3879          1.0667            1.0471        15.00
IVF-TQ-b2-nl316-np15-rf0 (query)                         623.65       214.64       838.29       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np17-rf0 (query)                         623.65       221.55       845.20       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np25-rf0 (query)                         623.65       238.21       861.87       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np15-rf10 (query)                        623.65       413.18     1_036.83       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np15-rf20 (query)                        623.65       700.61     1_324.27       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316-np17-rf10 (query)                        623.65       419.56     1_043.21       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np17-rf20 (query)                        623.65       709.13     1_332.78       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316-np25-rf10 (query)                        623.65       448.27     1_071.93       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np25-rf20 (query)                        623.65       777.53     1_401.18       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316 (self)                                   623.65     1_501.62     2_125.27       0.3879          1.0667            1.0471        15.38
IVF-TQ-b4-nl158-np7-rf0 (query)                          813.17       271.21     1_084.38       0.1315          1.3171            1.3127        27.30
IVF-TQ-b4-nl158-np12-rf0 (query)                         813.17       306.56     1_119.73       0.1315          1.3171            1.3127        27.30
IVF-TQ-b4-nl158-np17-rf0 (query)                         813.17       345.38     1_158.56       0.1315          1.3171            1.3127        27.30
IVF-TQ-b4-nl158-np7-rf10 (query)                         813.17       501.07     1_314.25       0.2970          1.0929            1.0979        27.30
IVF-TQ-b4-nl158-np7-rf20 (query)                         813.17       820.72     1_633.90       0.3883          1.0643            1.0493        27.30
IVF-TQ-b4-nl158-np12-rf10 (query)                        813.17       528.58     1_341.75       0.2970          1.0929            1.0979        27.30
IVF-TQ-b4-nl158-np12-rf20 (query)                        813.17       865.42     1_678.59       0.3883          1.0643            1.0493        27.30
IVF-TQ-b4-nl158-np17-rf10 (query)                        813.17       564.41     1_377.59       0.2970          1.0929            1.0979        27.30
IVF-TQ-b4-nl158-np17-rf20 (query)                        813.17       931.06     1_744.24       0.3883          1.0643            1.0493        27.30
IVF-TQ-b4-nl158 (self)                                   813.17     1_633.94     2_447.12       0.3882          1.0646            1.0495        27.30
IVF-TQ-b4-nl223-np11-rf0 (query)                         676.40       289.29       965.69       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np14-rf0 (query)                         676.40       306.59       982.99       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np21-rf0 (query)                         676.40       342.50     1_018.90       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np11-rf10 (query)                        676.40       510.19     1_186.58       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np11-rf20 (query)                        676.40       823.12     1_499.52       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223-np14-rf10 (query)                        676.40       526.56     1_202.95       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np14-rf20 (query)                        676.40       842.11     1_518.50       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223-np21-rf10 (query)                        676.40       565.02     1_241.42       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np21-rf20 (query)                        676.40       890.28     1_566.67       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223 (self)                                   676.40     1_643.57     2_319.97       0.3882          1.0646            1.0495        27.61
IVF-TQ-b4-nl316-np15-rf0 (query)                         738.37       299.73     1_038.10       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np17-rf0 (query)                         738.37       314.08     1_052.45       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np25-rf0 (query)                         738.37       353.77     1_092.13       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np15-rf10 (query)                        738.37       537.04     1_275.41       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np15-rf20 (query)                        738.37       804.89     1_543.26       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316-np17-rf10 (query)                        738.37       525.44     1_263.81       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np17-rf20 (query)                        738.37       831.19     1_569.56       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316-np25-rf10 (query)                        738.37       569.12     1_307.49       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np25-rf20 (query)                        738.37       876.54     1_614.91       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316 (self)                                   738.37     1_674.77     2_413.14       0.3882          1.0646            1.0495        28.19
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
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.37     1_984.18     2_084.55       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.37     6_666.71     6_767.09       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              615.58       981.75     1_597.33       0.1292          1.2710            1.2627        21.33
ExhaustiveTQ-b2-rf5 (query)                              615.58     1_071.13     1_686.71       0.2468          1.1062            1.1333        21.33
ExhaustiveTQ-b2-rf10 (query)                             615.58     1_225.26     1_840.84       0.3000          1.0773            1.0631        21.33
ExhaustiveTQ-b2-rf20 (query)                             615.58     1_632.97     2_248.54       0.3956          1.0509            1.0334        21.33
ExhaustiveTQ-b2 (self)                                   615.58     5_344.15     5_959.72       0.3973          1.0507            1.0331        21.33
ExhaustiveTQ-b4-rf0 (query)                              759.77     1_798.75     2_558.52       0.1340          1.2532            1.2592        39.64
ExhaustiveTQ-b4-rf5 (query)                              759.77     1_885.95     2_645.71       0.2400          1.1136            1.1402        39.64
ExhaustiveTQ-b4-rf10 (query)                             759.77     2_037.42     2_797.18       0.2870          1.0888            1.1143        39.64
ExhaustiveTQ-b4-rf20 (query)                             759.77     2_449.13     3_208.90       0.3752          1.0657            1.0806        39.64
ExhaustiveTQ-b4 (self)                                   759.77     8_022.14     8_781.90       0.3767          1.0654            1.0640        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_288.86       296.46     1_585.32       0.1292          1.2710            1.2627        22.44
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_288.86       333.72     1_622.58       0.1292          1.2710            1.2627        22.44
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_288.86       340.17     1_629.03       0.1292          1.2710            1.2628        22.44
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_288.86       524.71     1_813.57       0.3000          1.0773            1.0631        22.44
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_288.86       889.04     2_177.90       0.3956          1.0509            1.0334        22.44
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_288.86       564.17     1_853.03       0.3000          1.0773            1.0631        22.44
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_288.86       923.69     2_212.55       0.3956          1.0509            1.0334        22.44
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_288.86       587.96     1_876.83       0.3000          1.0773            1.0631        22.44
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_288.86       964.38     2_253.25       0.3956          1.0509            1.0334        22.44
IVF-TQ-b2-nl158 (self)                                 1_288.86     1_843.04     3_131.91       0.3973          1.0507            1.0331        22.44
IVF-TQ-b2-nl223-np11-rf0 (query)                       1_006.55       309.65     1_316.20       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np14-rf0 (query)                       1_006.55       324.18     1_330.73       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np21-rf0 (query)                       1_006.55       347.26     1_353.81       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np11-rf10 (query)                      1_006.55       548.18     1_554.73       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np11-rf20 (query)                      1_006.55       872.53     1_879.08       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223-np14-rf10 (query)                      1_006.55       560.94     1_567.49       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np14-rf20 (query)                      1_006.55       887.74     1_894.30       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223-np21-rf10 (query)                      1_006.55       590.53     1_597.08       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np21-rf20 (query)                      1_006.55       935.06     1_941.61       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223 (self)                                 1_006.55     1_870.64     2_877.19       0.3973          1.0507            1.0331        22.78
IVF-TQ-b2-nl316-np15-rf0 (query)                       1_028.60       333.82     1_362.41       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np17-rf0 (query)                       1_028.60       332.33     1_360.92       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np25-rf0 (query)                       1_028.60       354.95     1_383.54       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np15-rf10 (query)                      1_028.60       550.47     1_579.07       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np15-rf20 (query)                      1_028.60       849.16     1_877.75       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316-np17-rf10 (query)                      1_028.60       556.27     1_584.87       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np17-rf20 (query)                      1_028.60       860.92     1_889.51       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316-np25-rf10 (query)                      1_028.60       591.46     1_620.05       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np25-rf20 (query)                      1_028.60       919.81     1_948.41       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316 (self)                                 1_028.60     1_920.38     2_948.97       0.3973          1.0507            1.0331        23.39
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_178.89       413.22     1_592.12       0.1340          1.2532            1.2592        41.21
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_178.89       467.54     1_646.44       0.1340          1.2532            1.2592        41.21
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_178.89       509.71     1_688.60       0.1340          1.2532            1.2592        41.21
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_178.89       668.64     1_847.53       0.2870          1.0888            1.1143        41.21
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_178.89     1_016.63     2_195.53       0.3752          1.0657            1.0806        41.21
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_178.89       725.10     1_903.99       0.2870          1.0888            1.1143        41.21
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_178.89     1_092.43     2_271.32       0.3752          1.0657            1.0806        41.21
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_178.89       775.01     1_953.91       0.2870          1.0888            1.1143        41.21
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_178.89     1_148.70     2_327.59       0.3752          1.0657            1.0807        41.21
IVF-TQ-b4-nl158 (self)                                 1_178.89     2_160.77     3_339.67       0.3767          1.0654            1.0641        41.21
IVF-TQ-b4-nl223-np11-rf0 (query)                       1_023.14       443.11     1_466.25       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np14-rf0 (query)                       1_023.14       479.79     1_502.92       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np21-rf0 (query)                       1_023.14       516.68     1_539.82       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np11-rf10 (query)                      1_023.14       687.07     1_710.21       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np11-rf20 (query)                      1_023.14     1_008.57     2_031.71       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223-np14-rf10 (query)                      1_023.14       725.15     1_748.28       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np14-rf20 (query)                      1_023.14     1_063.67     2_086.80       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223-np21-rf10 (query)                      1_023.14       779.27     1_802.41       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np21-rf20 (query)                      1_023.14     1_114.41     2_137.55       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223 (self)                                 1_023.14     2_204.89     3_228.03       0.3767          1.0654            1.0640        41.69
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_078.68       467.34     1_546.02       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_078.68       485.23     1_563.91       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_078.68       533.85     1_612.53       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_078.68       703.96     1_782.64       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_078.68     1_003.75     2_082.43       0.3752          1.0657            1.0806        42.65
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_078.68       714.43     1_793.11       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_078.68     1_025.51     2_104.19       0.3752          1.0657            1.0806        42.65
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_078.68       777.91     1_856.59       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_078.68     1_090.30     2_168.98       0.3752          1.0657            1.0807        42.65
IVF-TQ-b4-nl316 (self)                                 1_078.68     2_282.87     3_361.56       0.3767          1.0654            1.0641        42.65
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.48       766.53       800.01       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.48     2_526.63     2_560.11       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              145.37       377.25       522.62       0.0755          2.3282            1.9295         7.12
ExhaustiveTQ-b2-rf5 (query)                              145.37       453.32       598.69       0.2072          1.3307            1.3578         7.12
ExhaustiveTQ-b2-rf10 (query)                             145.37       586.38       731.75       0.2886          1.2207            1.2321         7.12
ExhaustiveTQ-b2-rf20 (query)                             145.37       956.76     1_102.13       0.4151          1.1328            1.1147         7.12
ExhaustiveTQ-b2 (self)                                   145.37     3_166.81     3_312.18       0.4136          1.1619            1.1367         7.12
ExhaustiveTQ-b4-rf0 (query)                              225.96       609.45       835.41       0.1023          1.7129            1.7532        13.22
ExhaustiveTQ-b4-rf5 (query)                              225.96       691.54       917.49       0.2385          1.2770            1.2999        13.22
ExhaustiveTQ-b4-rf10 (query)                             225.96       838.60     1_064.56       0.3201          1.1873            1.1952        13.22
ExhaustiveTQ-b4-rf20 (query)                             225.96     1_186.75     1_412.71       0.4480          1.1142            1.1029        13.22
ExhaustiveTQ-b4 (self)                                   225.96     3_922.74     4_148.69       0.4462          1.1397            1.1285        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          321.08       102.87       423.95       0.0755          2.3282            1.9295         7.60
IVF-TQ-b2-nl158-np12-rf0 (query)                         321.08       119.17       440.25       0.0755          2.3282            1.9295         7.60
IVF-TQ-b2-nl158-np17-rf0 (query)                         321.08       137.03       458.11       0.0755          2.3282            1.9295         7.60
IVF-TQ-b2-nl158-np7-rf10 (query)                         321.08       282.98       604.06       0.2886          1.2207            1.2321         7.60
IVF-TQ-b2-nl158-np7-rf20 (query)                         321.08       570.53       891.61       0.4151          1.1328            1.1147         7.60
IVF-TQ-b2-nl158-np12-rf10 (query)                        321.08       301.22       622.30       0.2886          1.2207            1.2321         7.60
IVF-TQ-b2-nl158-np12-rf20 (query)                        321.08       612.03       933.11       0.4151          1.1328            1.1147         7.60
IVF-TQ-b2-nl158-np17-rf10 (query)                        321.08       327.47       648.55       0.2886          1.2207            1.2322         7.60
IVF-TQ-b2-nl158-np17-rf20 (query)                        321.08       652.00       973.08       0.4151          1.1328            1.1147         7.60
IVF-TQ-b2-nl158 (self)                                   321.08     1_086.73     1_407.81       0.4136          1.1619            1.1367         7.60
IVF-TQ-b2-nl223-np11-rf0 (query)                         250.31       112.20       362.51       0.0756          2.3281            1.9295         7.74
IVF-TQ-b2-nl223-np14-rf0 (query)                         250.31       116.51       366.82       0.0755          2.3282            1.9295         7.74
IVF-TQ-b2-nl223-np21-rf0 (query)                         250.31       139.20       389.51       0.0755          2.3282            1.9295         7.74
IVF-TQ-b2-nl223-np11-rf10 (query)                        250.31       274.59       524.91       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np11-rf20 (query)                        250.31       531.41       781.73       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223-np14-rf10 (query)                        250.31       285.29       535.60       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np14-rf20 (query)                        250.31       550.79       801.11       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223-np21-rf10 (query)                        250.31       321.55       571.86       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np21-rf20 (query)                        250.31       601.34       851.66       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223 (self)                                   250.31     1_136.84     1_387.16       0.4136          1.1619            1.1367         7.74
IVF-TQ-b2-nl316-np15-rf0 (query)                         285.98       114.45       400.43       0.0756          2.3281            1.9295         7.92
IVF-TQ-b2-nl316-np17-rf0 (query)                         285.98       121.61       407.59       0.0755          2.3282            1.9295         7.92
IVF-TQ-b2-nl316-np25-rf0 (query)                         285.98       137.02       423.00       0.0755          2.3282            1.9295         7.92
IVF-TQ-b2-nl316-np15-rf10 (query)                        285.98       290.96       576.94       0.2886          1.2207            1.2321         7.92
IVF-TQ-b2-nl316-np15-rf20 (query)                        285.98       535.83       821.81       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316-np17-rf10 (query)                        285.98       288.01       573.99       0.2886          1.2207            1.2321         7.92
IVF-TQ-b2-nl316-np17-rf20 (query)                        285.98       554.41       840.39       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316-np25-rf10 (query)                        285.98       329.38       615.36       0.2886          1.2207            1.2322         7.92
IVF-TQ-b2-nl316-np25-rf20 (query)                        285.98       569.72       855.69       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316 (self)                                   285.98     1_048.77     1_334.75       0.4136          1.1619            1.1367         7.92
IVF-TQ-b4-nl158-np7-rf0 (query)                          409.37       138.83       548.20       0.1023          1.7129            1.7533        13.85
IVF-TQ-b4-nl158-np12-rf0 (query)                         409.37       166.57       575.94       0.1023          1.7129            1.7533        13.85
IVF-TQ-b4-nl158-np17-rf0 (query)                         409.37       195.73       605.10       0.1023          1.7130            1.7533        13.85
IVF-TQ-b4-nl158-np7-rf10 (query)                         409.37       331.69       741.06       0.3201          1.1873            1.1952        13.85
IVF-TQ-b4-nl158-np7-rf20 (query)                         409.37       623.00     1_032.37       0.4480          1.1142            1.1029        13.85
IVF-TQ-b4-nl158-np12-rf10 (query)                        409.37       357.69       767.06       0.3201          1.1873            1.1952        13.85
IVF-TQ-b4-nl158-np12-rf20 (query)                        409.37       671.96     1_081.33       0.4480          1.1142            1.1029        13.85
IVF-TQ-b4-nl158-np17-rf10 (query)                        409.37       392.83       802.20       0.3201          1.1873            1.1952        13.85
IVF-TQ-b4-nl158-np17-rf20 (query)                        409.37       722.40     1_131.77       0.4480          1.1142            1.1029        13.85
IVF-TQ-b4-nl158 (self)                                   409.37     1_119.82     1_529.19       0.4462          1.1397            1.1285        13.85
IVF-TQ-b4-nl223-np11-rf0 (query)                         364.80       148.98       513.78       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np14-rf0 (query)                         364.80       162.17       526.97       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np21-rf0 (query)                         364.80       203.12       567.92       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np11-rf10 (query)                        364.80       342.29       707.09       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np11-rf20 (query)                        364.80       605.46       970.26       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223-np14-rf10 (query)                        364.80       365.13       729.93       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np14-rf20 (query)                        364.80       621.79       986.59       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223-np21-rf10 (query)                        364.80       397.33       762.14       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np21-rf20 (query)                        364.80       698.13     1_062.93       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223 (self)                                   364.80     1_156.89     1_521.69       0.4462          1.1397            1.1285        14.05
IVF-TQ-b4-nl316-np15-rf0 (query)                         358.54       156.52       515.06       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np17-rf0 (query)                         358.54       172.02       530.56       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np25-rf0 (query)                         358.54       195.70       554.24       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np15-rf10 (query)                        358.54       360.62       719.16       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np15-rf20 (query)                        358.54       584.16       942.70       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316-np17-rf10 (query)                        358.54       337.93       696.47       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np17-rf20 (query)                        358.54       593.12       951.66       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316-np25-rf10 (query)                        358.54       380.03       738.57       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np25-rf20 (query)                        358.54       642.91     1_001.45       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316 (self)                                   358.54     1_144.70     1_503.24       0.4462          1.1397            1.1286        14.32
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
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.95     1_379.85     1_448.80       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.95     4_623.76     4_692.71       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              380.58       687.15     1_067.73       0.0844          1.6537            1.5906        13.97
ExhaustiveTQ-b2-rf5 (query)                              380.58       745.66     1_126.24       0.2173          1.2230            1.2550        13.97
ExhaustiveTQ-b2-rf10 (query)                             380.58       911.65     1_292.24       0.2887          1.1550            1.1707        13.97
ExhaustiveTQ-b2-rf20 (query)                             380.58     1_295.35     1_675.93       0.4020          1.0974            1.0847        13.97
ExhaustiveTQ-b2 (self)                                   380.58     4_243.63     4_624.22       0.4025          1.1135            1.0971        13.97
ExhaustiveTQ-b4-rf0 (query)                              454.13     1_160.10     1_614.23       0.1045          1.5026            1.5346        26.18
ExhaustiveTQ-b4-rf5 (query)                              454.13     1_344.36     1_798.49       0.2294          1.2109            1.2410        26.18
ExhaustiveTQ-b4-rf10 (query)                             454.13     1_402.06     1_856.19       0.2943          1.1499            1.1675        26.18
ExhaustiveTQ-b4-rf20 (query)                             454.13     1_783.11     2_237.24       0.4029          1.0975            1.0930        26.18
ExhaustiveTQ-b4 (self)                                   454.13     5_938.54     6_392.67       0.4037          1.1130            1.1087        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          657.16       192.06       849.22       0.0844          1.6537            1.5906        14.76
IVF-TQ-b2-nl158-np12-rf0 (query)                         657.16       209.54       866.70       0.0844          1.6537            1.5906        14.76
IVF-TQ-b2-nl158-np17-rf0 (query)                         657.16       266.09       923.25       0.0844          1.6537            1.5905        14.76
IVF-TQ-b2-nl158-np7-rf10 (query)                         657.16       421.24     1_078.40       0.2887          1.1550            1.1707        14.76
IVF-TQ-b2-nl158-np7-rf20 (query)                         657.16       751.73     1_408.89       0.4020          1.0974            1.0847        14.76
IVF-TQ-b2-nl158-np12-rf10 (query)                        657.16       456.87     1_114.03       0.2887          1.1550            1.1707        14.76
IVF-TQ-b2-nl158-np12-rf20 (query)                        657.16       788.75     1_445.91       0.4020          1.0974            1.0847        14.76
IVF-TQ-b2-nl158-np17-rf10 (query)                        657.16       468.37     1_125.53       0.2887          1.1550            1.1707        14.76
IVF-TQ-b2-nl158-np17-rf20 (query)                        657.16       827.30     1_484.46       0.4020          1.0974            1.0847        14.76
IVF-TQ-b2-nl158 (self)                                   657.16     1_455.84     2_113.00       0.4025          1.1135            1.0971        14.76
IVF-TQ-b2-nl223-np11-rf0 (query)                         552.17       198.46       750.63       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np14-rf0 (query)                         552.17       210.34       762.51       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np21-rf0 (query)                         552.17       232.76       784.93       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np11-rf10 (query)                        552.17       414.06       966.23       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np11-rf20 (query)                        552.17       717.64     1_269.81       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223-np14-rf10 (query)                        552.17       427.35       979.52       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np14-rf20 (query)                        552.17       732.78     1_284.95       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223-np21-rf10 (query)                        552.17       449.48     1_001.65       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np21-rf20 (query)                        552.17       787.59     1_339.76       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223 (self)                                   552.17     1_455.37     2_007.54       0.4025          1.1135            1.0971        14.99
IVF-TQ-b2-nl316-np15-rf0 (query)                         655.36       213.19       868.55       0.0844          1.6537            1.5906        15.33
IVF-TQ-b2-nl316-np17-rf0 (query)                         655.36       216.77       872.13       0.0844          1.6537            1.5906        15.33
IVF-TQ-b2-nl316-np25-rf0 (query)                         655.36       238.62       893.98       0.0844          1.6537            1.5905        15.33
IVF-TQ-b2-nl316-np15-rf10 (query)                        655.36       414.71     1_070.08       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np15-rf20 (query)                        655.36       678.07     1_333.43       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316-np17-rf10 (query)                        655.36       419.55     1_074.91       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np17-rf20 (query)                        655.36       694.13     1_349.50       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316-np25-rf10 (query)                        655.36       445.28     1_100.65       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np25-rf20 (query)                        655.36       733.85     1_389.21       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316 (self)                                   655.36     1_479.25     2_134.61       0.4025          1.1135            1.0971        15.33
IVF-TQ-b4-nl158-np7-rf0 (query)                          823.36       262.72     1_086.08       0.1045          1.5026            1.5346        27.26
IVF-TQ-b4-nl158-np12-rf0 (query)                         823.36       297.42     1_120.78       0.1045          1.5026            1.5346        27.26
IVF-TQ-b4-nl158-np17-rf0 (query)                         823.36       341.04     1_164.40       0.1045          1.5026            1.5346        27.26
IVF-TQ-b4-nl158-np7-rf10 (query)                         823.36       498.41     1_321.77       0.2943          1.1499            1.1675        27.26
IVF-TQ-b4-nl158-np7-rf20 (query)                         823.36       838.82     1_662.18       0.4029          1.0975            1.0930        27.26
IVF-TQ-b4-nl158-np12-rf10 (query)                        823.36       532.98     1_356.34       0.2943          1.1499            1.1675        27.26
IVF-TQ-b4-nl158-np12-rf20 (query)                        823.36       895.32     1_718.68       0.4029          1.0975            1.0930        27.26
IVF-TQ-b4-nl158-np17-rf10 (query)                        823.36       577.88     1_401.24       0.2943          1.1499            1.1675        27.26
IVF-TQ-b4-nl158-np17-rf20 (query)                        823.36       951.40     1_774.76       0.4029          1.0975            1.0930        27.26
IVF-TQ-b4-nl158 (self)                                   823.36     1_644.48     2_467.84       0.4037          1.1130            1.1087        27.26
IVF-TQ-b4-nl223-np11-rf0 (query)                         686.79       282.80       969.60       0.1045          1.5027            1.5346        27.58
IVF-TQ-b4-nl223-np14-rf0 (query)                         686.79       297.33       984.12       0.1045          1.5027            1.5346        27.58
IVF-TQ-b4-nl223-np21-rf0 (query)                         686.79       359.38     1_046.17       0.1045          1.5026            1.5346        27.58
IVF-TQ-b4-nl223-np11-rf10 (query)                        686.79       505.97     1_192.76       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np11-rf20 (query)                        686.79       872.24     1_559.04       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223-np14-rf10 (query)                        686.79       522.59     1_209.38       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np14-rf20 (query)                        686.79       844.11     1_530.90       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223-np21-rf10 (query)                        686.79       569.20     1_255.99       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np21-rf20 (query)                        686.79       911.35     1_598.14       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223 (self)                                   686.79     1_661.63     2_348.43       0.4037          1.1130            1.1087        27.58
IVF-TQ-b4-nl316-np15-rf0 (query)                         727.55       297.49     1_025.04       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np17-rf0 (query)                         727.55       305.35     1_032.89       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np25-rf0 (query)                         727.55       345.59     1_073.13       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np15-rf10 (query)                        727.55       507.53     1_235.08       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np15-rf20 (query)                        727.55       795.84     1_523.39       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316-np17-rf10 (query)                        727.55       515.18     1_242.73       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np17-rf20 (query)                        727.55       800.52     1_528.07       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316-np25-rf10 (query)                        727.55       573.39     1_300.94       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np25-rf20 (query)                        727.55       853.59     1_581.14       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316 (self)                                   727.55     1_712.96     2_440.50       0.4037          1.1130            1.1087        28.09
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
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.81     1_955.06     2_055.87       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.81     6_544.80     6_645.62       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              609.87       981.57     1_591.44       0.0841          1.5107            1.4226        21.33
ExhaustiveTQ-b2-rf5 (query)                              609.87     1_058.44     1_668.30       0.2144          1.1739            1.2057        21.33
ExhaustiveTQ-b2-rf10 (query)                             609.87     1_222.29     1_832.15       0.2771          1.1266            1.1512        21.33
ExhaustiveTQ-b2-rf20 (query)                             609.87     1_625.92     2_235.79       0.3769          1.0843            1.0725        21.33
ExhaustiveTQ-b2 (self)                                   609.87     5_347.83     5_957.70       0.3767          1.0935            1.0803        21.33
ExhaustiveTQ-b4-rf0 (query)                              762.46     1_783.55     2_546.01       0.0985          1.4232            1.4110        39.64
ExhaustiveTQ-b4-rf5 (query)                              762.46     1_882.97     2_645.43       0.2167          1.1746            1.2047        39.64
ExhaustiveTQ-b4-rf10 (query)                             762.46     2_019.02     2_781.48       0.2692          1.1311            1.1558        39.64
ExhaustiveTQ-b4-rf20 (query)                             762.46     2_404.97     3_167.42       0.3604          1.0923            1.1071        39.64
ExhaustiveTQ-b4 (self)                                   762.46     8_069.01     8_831.47       0.3608          1.1024            1.1182        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_043.53       291.16     1_334.69       0.0841          1.5107            1.4226        22.43
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_043.53       314.83     1_358.36       0.0841          1.5107            1.4226        22.43
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_043.53       354.96     1_398.49       0.0841          1.5107            1.4226        22.43
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_043.53       528.26     1_571.79       0.2771          1.1266            1.1512        22.43
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_043.53       891.13     1_934.66       0.3770          1.0843            1.0725        22.43
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_043.53       569.20     1_612.73       0.2771          1.1266            1.1512        22.43
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_043.53       931.74     1_975.27       0.3770          1.0843            1.0725        22.43
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_043.53       646.41     1_689.94       0.2771          1.1266            1.1512        22.43
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_043.53     1_000.57     2_044.10       0.3770          1.0843            1.0725        22.43
IVF-TQ-b2-nl158 (self)                                 1_043.53     1_879.46     2_922.99       0.3767          1.0935            1.0803        22.43
IVF-TQ-b2-nl223-np11-rf0 (query)                         853.82       300.93     1_154.75       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np14-rf0 (query)                         853.82       317.08     1_170.89       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np21-rf0 (query)                         853.82       344.89     1_198.70       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np11-rf10 (query)                        853.82       541.75     1_395.57       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np11-rf20 (query)                        853.82       890.13     1_743.95       0.3770          1.0843            1.0725        22.78
IVF-TQ-b2-nl223-np14-rf10 (query)                        853.82       554.28     1_408.10       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np14-rf20 (query)                        853.82       893.09     1_746.91       0.3770          1.0843            1.0725        22.78
IVF-TQ-b2-nl223-np21-rf10 (query)                        853.82       592.99     1_446.81       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np21-rf20 (query)                        853.82       965.83     1_819.64       0.3769          1.0843            1.0725        22.78
IVF-TQ-b2-nl223 (self)                                   853.82     1_912.48     2_766.30       0.3767          1.0935            1.0803        22.78
IVF-TQ-b2-nl316-np15-rf0 (query)                         919.07       314.79     1_233.86       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np17-rf0 (query)                         919.07       321.02     1_240.09       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np25-rf0 (query)                         919.07       348.79     1_267.86       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np15-rf10 (query)                        919.07       541.30     1_460.37       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np15-rf20 (query)                        919.07       844.61     1_763.67       0.3770          1.0843            1.0724        23.35
IVF-TQ-b2-nl316-np17-rf10 (query)                        919.07       550.96     1_470.03       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np17-rf20 (query)                        919.07       870.12     1_789.19       0.3770          1.0843            1.0724        23.35
IVF-TQ-b2-nl316-np25-rf10 (query)                        919.07       582.43     1_501.50       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np25-rf20 (query)                        919.07       903.89     1_822.96       0.3770          1.0843            1.0725        23.35
IVF-TQ-b2-nl316 (self)                                   919.07     1_952.61     2_871.68       0.3767          1.0935            1.0803        23.35
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_205.82       404.18     1_610.00       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_205.82       456.92     1_662.75       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_205.82       516.19     1_722.01       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_205.82       663.37     1_869.20       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_205.82     1_042.54     2_248.36       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_205.82       715.85     1_921.67       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_205.82     1_095.70     2_301.52       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_205.82       789.28     1_995.10       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_205.82     1_188.85     2_394.67       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158 (self)                                 1_205.82     2_250.97     3_456.79       0.3608          1.1024            1.1182        41.20
IVF-TQ-b4-nl223-np11-rf0 (query)                       1_029.16       432.74     1_461.91       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np14-rf0 (query)                       1_029.16       486.83     1_516.00       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np21-rf0 (query)                       1_029.16       514.38     1_543.54       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np11-rf10 (query)                      1_029.16       690.35     1_719.52       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np11-rf20 (query)                      1_029.16     1_016.70     2_045.87       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223-np14-rf10 (query)                      1_029.16       711.21     1_740.37       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np14-rf20 (query)                      1_029.16     1_051.42     2_080.58       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223-np21-rf10 (query)                      1_029.16       779.42     1_808.59       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np21-rf20 (query)                      1_029.16     1_211.30     2_240.47       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223 (self)                                 1_029.16     2_258.30     3_287.47       0.3608          1.1024            1.1182        41.69
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_208.64       460.08     1_668.72       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_208.64       475.18     1_683.82       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_208.64       529.33     1_737.97       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_208.64       697.02     1_905.66       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_208.64       998.62     2_207.26       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_208.64       734.46     1_943.09       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_208.64     1_014.78     2_223.41       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_208.64       761.20     1_969.84       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_208.64     1_086.41     2_295.05       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316 (self)                                 1_208.64     2_318.10     3_526.74       0.3608          1.1024            1.1182        42.56
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.45       772.94       806.40       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.45     2_533.40     2_566.85       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              147.79       377.16       524.95       0.7918          1.0898            1.0632         7.12
ExhaustiveTQ-b2-rf5 (query)                              147.79       461.45       609.24       0.9995          1.0000            1.0000         7.12
ExhaustiveTQ-b2-rf10 (query)                             147.79       597.20       744.98       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b2-rf20 (query)                             147.79       986.72     1_134.51       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b2 (self)                                   147.79     3_237.54     3_385.33       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b4-rf0 (query)                              248.33       661.46       909.80       0.8727          1.0322            1.0183        13.22
ExhaustiveTQ-b4-rf5 (query)                              248.33       714.31       962.64       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4-rf10 (query)                             248.33       824.96     1_073.30       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4-rf20 (query)                             248.33     1_212.65     1_460.98       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4 (self)                                   248.33     3_959.62     4_207.96       1.0000          1.0000            1.0000        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          326.00       121.36       447.37       0.7916          1.0896            1.0636         7.61
IVF-TQ-b2-nl158-np12-rf0 (query)                         326.00       163.93       489.93       0.7919          1.0897            1.0632         7.61
IVF-TQ-b2-nl158-np17-rf0 (query)                         326.00       199.22       525.23       0.7918          1.0898            1.0632         7.61
IVF-TQ-b2-nl158-np7-rf10 (query)                         326.00       328.32       654.32       0.9975          1.0006            1.0000         7.61
IVF-TQ-b2-nl158-np7-rf20 (query)                         326.00       617.98       943.98       0.9975          1.0006            1.0000         7.61
IVF-TQ-b2-nl158-np12-rf10 (query)                        326.00       392.30       718.30       0.9999          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np12-rf20 (query)                        326.00       728.42     1_054.43       0.9999          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np17-rf10 (query)                        326.00       449.42       775.42       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np17-rf20 (query)                        326.00       790.22     1_116.22       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl158 (self)                                   326.00     1_167.12     1_493.12       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl223-np11-rf0 (query)                         251.97       132.30       384.27       0.7919          1.0895            1.0632         7.75
IVF-TQ-b2-nl223-np14-rf0 (query)                         251.97       146.47       398.44       0.7919          1.0897            1.0632         7.75
IVF-TQ-b2-nl223-np21-rf0 (query)                         251.97       186.47       438.44       0.7918          1.0898            1.0632         7.75
IVF-TQ-b2-nl223-np11-rf10 (query)                        251.97       320.58       572.55       0.9995          1.0001            1.0000         7.75
IVF-TQ-b2-nl223-np11-rf20 (query)                        251.97       593.66       845.63       0.9995          1.0001            1.0000         7.75
IVF-TQ-b2-nl223-np14-rf10 (query)                        251.97       347.08       599.06       0.9999          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np14-rf20 (query)                        251.97       640.15       892.13       0.9999          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np21-rf10 (query)                        251.97       402.80       654.78       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np21-rf20 (query)                        251.97       723.34       975.31       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl223 (self)                                   251.97     1_079.47     1_331.45       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl316-np15-rf0 (query)                         272.29       134.87       407.16       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np17-rf0 (query)                         272.29       143.65       415.94       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np25-rf0 (query)                         272.29       175.28       447.57       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np15-rf10 (query)                        272.29       316.05       588.34       0.9996          1.0001            1.0000         7.93
IVF-TQ-b2-nl316-np15-rf20 (query)                        272.29       580.76       853.05       0.9996          1.0001            1.0000         7.93
IVF-TQ-b2-nl316-np17-rf10 (query)                        272.29       327.12       599.41       0.9999          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np17-rf20 (query)                        272.29       601.27       873.56       0.9999          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np25-rf10 (query)                        272.29       374.56       646.85       1.0000          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np25-rf20 (query)                        272.29       676.11       948.40       1.0000          1.0000            1.0000         7.93
IVF-TQ-b2-nl316 (self)                                   272.29     1_009.10     1_281.39       1.0000          1.0000            1.0000         7.93
IVF-TQ-b4-nl158-np7-rf0 (query)                          405.74       169.67       575.40       0.8719          1.0326            1.0188        13.87
IVF-TQ-b4-nl158-np12-rf0 (query)                         405.74       244.99       650.72       0.8727          1.0322            1.0183        13.87
IVF-TQ-b4-nl158-np17-rf0 (query)                         405.74       299.96       705.70       0.8727          1.0322            1.0183        13.87
IVF-TQ-b4-nl158-np7-rf10 (query)                         405.74       392.30       798.04       0.9975          1.0006            1.0000        13.87
IVF-TQ-b4-nl158-np7-rf20 (query)                         405.74       667.81     1_073.54       0.9975          1.0006            1.0000        13.87
IVF-TQ-b4-nl158-np12-rf10 (query)                        405.74       478.94       884.68       0.9999          1.0000            1.0000        13.87
IVF-TQ-b4-nl158-np12-rf20 (query)                        405.74       802.02     1_207.76       0.9999          1.0000            1.0000        13.87
IVF-TQ-b4-nl158-np17-rf10 (query)                        405.74       541.06       946.80       1.0000          1.0000            1.0000        13.87
IVF-TQ-b4-nl158-np17-rf20 (query)                        405.74       893.19     1_298.93       1.0000          1.0000            1.0000        13.87
IVF-TQ-b4-nl158 (self)                                   405.74     1_219.36     1_625.09       1.0000          1.0000            1.0000        13.87
IVF-TQ-b4-nl223-np11-rf0 (query)                         353.95       183.22       537.16       0.8727          1.0322            1.0184        14.07
IVF-TQ-b4-nl223-np14-rf0 (query)                         353.95       215.49       569.43       0.8727          1.0322            1.0183        14.07
IVF-TQ-b4-nl223-np21-rf0 (query)                         353.95       290.11       644.05       0.8727          1.0322            1.0183        14.07
IVF-TQ-b4-nl223-np11-rf10 (query)                        353.95       380.00       733.95       0.9995          1.0001            1.0000        14.07
IVF-TQ-b4-nl223-np11-rf20 (query)                        353.95       650.75     1_004.70       0.9995          1.0001            1.0000        14.07
IVF-TQ-b4-nl223-np14-rf10 (query)                        353.95       415.77       769.71       0.9999          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np14-rf20 (query)                        353.95       704.77     1_058.72       0.9999          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np21-rf10 (query)                        353.95       497.96       851.90       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np21-rf20 (query)                        353.95       826.50     1_180.44       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl223 (self)                                   353.95     1_161.10     1_515.05       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl316-np15-rf0 (query)                         428.96       183.93       612.89       0.8726          1.0322            1.0184        14.35
IVF-TQ-b4-nl316-np17-rf0 (query)                         428.96       201.85       630.81       0.8727          1.0322            1.0184        14.35
IVF-TQ-b4-nl316-np25-rf0 (query)                         428.96       258.48       687.44       0.8727          1.0322            1.0183        14.35
IVF-TQ-b4-nl316-np15-rf10 (query)                        428.96       373.41       802.37       0.9996          1.0001            1.0000        14.35
IVF-TQ-b4-nl316-np15-rf20 (query)                        428.96       657.33     1_086.29       0.9996          1.0001            1.0000        14.35
IVF-TQ-b4-nl316-np17-rf10 (query)                        428.96       388.50       817.46       0.9999          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np17-rf20 (query)                        428.96       673.03     1_101.99       0.9999          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np25-rf10 (query)                        428.96       462.66       891.62       1.0000          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np25-rf20 (query)                        428.96       760.22     1_189.18       1.0000          1.0000            1.0000        14.35
IVF-TQ-b4-nl316 (self)                                   428.96     1_080.38     1_509.34       1.0000          1.0000            1.0000        14.35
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
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.52     1_390.01     1_458.53       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.52     4_633.81     4_702.32       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              341.07       677.43     1_018.50       0.8424          1.0447            1.0331        13.97
ExhaustiveTQ-b2-rf5 (query)                              341.07       749.42     1_090.49       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2-rf10 (query)                             341.07       904.15     1_245.22       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2-rf20 (query)                             341.07     1_293.91     1_634.97       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2 (self)                                   341.07     4_247.14     4_588.21       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b4-rf0 (query)                              449.19     1_145.91     1_595.10       0.8985          1.0191            1.0110        26.18
ExhaustiveTQ-b4-rf5 (query)                              449.19     1_248.20     1_697.39       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4-rf10 (query)                             449.19     1_387.48     1_836.66       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4-rf20 (query)                             449.19     1_784.07     2_233.26       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4 (self)                                   449.19     5_873.37     6_322.56       1.0000          1.0000            1.0000        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          646.95       218.50       865.45       0.8421          1.0449            1.0333        14.80
IVF-TQ-b2-nl158-np12-rf0 (query)                         646.95       292.00       938.95       0.8424          1.0447            1.0331        14.80
IVF-TQ-b2-nl158-np17-rf0 (query)                         646.95       342.97       989.92       0.8424          1.0447            1.0331        14.80
IVF-TQ-b2-nl158-np7-rf10 (query)                         646.95       446.40     1_093.35       0.9987          1.0003            1.0000        14.80
IVF-TQ-b2-nl158-np7-rf20 (query)                         646.95       756.58     1_403.53       0.9987          1.0003            1.0000        14.80
IVF-TQ-b2-nl158-np12-rf10 (query)                        646.95       533.60     1_180.55       0.9999          1.0000            1.0000        14.80
IVF-TQ-b2-nl158-np12-rf20 (query)                        646.95       880.29     1_527.24       0.9999          1.0000            1.0000        14.80
IVF-TQ-b2-nl158-np17-rf10 (query)                        646.95       617.94     1_264.90       1.0000          1.0000            1.0000        14.80
IVF-TQ-b2-nl158-np17-rf20 (query)                        646.95       979.96     1_626.92       1.0000          1.0000            1.0000        14.80
IVF-TQ-b2-nl158 (self)                                   646.95     1_547.17     2_194.12       1.0000          1.0000            1.0000        14.80
IVF-TQ-b2-nl223-np11-rf0 (query)                         528.33       232.58       760.91       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np14-rf0 (query)                         528.33       266.14       794.47       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np21-rf0 (query)                         528.33       322.48       850.80       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np11-rf10 (query)                        528.33       455.15       983.48       0.9997          1.0001            1.0000        15.03
IVF-TQ-b2-nl223-np11-rf20 (query)                        528.33       748.87     1_277.20       0.9997          1.0001            1.0000        15.03
IVF-TQ-b2-nl223-np14-rf10 (query)                        528.33       484.93     1_013.26       0.9999          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np14-rf20 (query)                        528.33       799.08     1_327.41       0.9999          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np21-rf10 (query)                        528.33       556.50     1_084.82       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np21-rf20 (query)                        528.33       897.46     1_425.79       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl223 (self)                                   528.33     1_465.47     1_993.80       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl316-np15-rf0 (query)                         576.69       238.53       815.23       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np17-rf0 (query)                         576.69       252.40       829.09       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np25-rf0 (query)                         576.69       307.56       884.25       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np15-rf10 (query)                        576.69       449.25     1_025.94       0.9999          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np15-rf20 (query)                        576.69       756.95     1_333.64       0.9999          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np17-rf10 (query)                        576.69       466.19     1_042.88       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np17-rf20 (query)                        576.69       786.96     1_363.65       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np25-rf10 (query)                        576.69       532.89     1_109.59       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np25-rf20 (query)                        576.69       862.37     1_439.06       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316 (self)                                   576.69     1_413.23     1_989.92       1.0000          1.0000            1.0000        15.39
IVF-TQ-b4-nl158-np7-rf0 (query)                          759.97       315.66     1_075.62       0.8979          1.0193            1.0112        27.33
IVF-TQ-b4-nl158-np12-rf0 (query)                         759.97       441.39     1_201.35       0.8985          1.0191            1.0110        27.33
IVF-TQ-b4-nl158-np17-rf0 (query)                         759.97       551.64     1_311.60       0.8985          1.0191            1.0110        27.33
IVF-TQ-b4-nl158-np7-rf10 (query)                         759.97       549.39     1_309.36       0.9987          1.0003            1.0000        27.33
IVF-TQ-b4-nl158-np7-rf20 (query)                         759.97       860.23     1_620.19       0.9987          1.0003            1.0000        27.33
IVF-TQ-b4-nl158-np12-rf10 (query)                        759.97       687.92     1_447.89       0.9999          1.0000            1.0000        27.33
IVF-TQ-b4-nl158-np12-rf20 (query)                        759.97     1_034.72     1_794.69       0.9999          1.0000            1.0000        27.33
IVF-TQ-b4-nl158-np17-rf10 (query)                        759.97       825.44     1_585.41       1.0000          1.0000            1.0000        27.33
IVF-TQ-b4-nl158-np17-rf20 (query)                        759.97     1_205.74     1_965.71       1.0000          1.0000            1.0000        27.33
IVF-TQ-b4-nl158 (self)                                   759.97     1_808.10     2_568.06       1.0000          1.0000            1.0000        27.33
IVF-TQ-b4-nl223-np11-rf0 (query)                         681.74       342.38     1_024.12       0.8984          1.0192            1.0111        27.66
IVF-TQ-b4-nl223-np14-rf0 (query)                         681.74       394.95     1_076.68       0.8985          1.0191            1.0110        27.66
IVF-TQ-b4-nl223-np21-rf0 (query)                         681.74       512.58     1_194.32       0.8985          1.0191            1.0110        27.66
IVF-TQ-b4-nl223-np11-rf10 (query)                        681.74       562.00     1_243.74       0.9997          1.0001            1.0000        27.66
IVF-TQ-b4-nl223-np11-rf20 (query)                        681.74       879.82     1_561.56       0.9997          1.0001            1.0000        27.66
IVF-TQ-b4-nl223-np14-rf10 (query)                        681.74       618.61     1_300.34       0.9999          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np14-rf20 (query)                        681.74       938.14     1_619.87       0.9999          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np21-rf10 (query)                        681.74       738.15     1_419.89       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np21-rf20 (query)                        681.74     1_082.02     1_763.75       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl223 (self)                                   681.74     1_738.78     2_420.52       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl316-np15-rf0 (query)                         711.00       349.23     1_060.23       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np17-rf0 (query)                         711.00       376.60     1_087.59       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np25-rf0 (query)                         711.00       474.52     1_185.52       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np15-rf10 (query)                        711.00       559.36     1_270.35       0.9999          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np15-rf20 (query)                        711.00       873.34     1_584.34       0.9999          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np17-rf10 (query)                        711.00       590.12     1_301.11       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np17-rf20 (query)                        711.00       912.34     1_623.33       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np25-rf10 (query)                        711.00       696.38     1_407.37       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np25-rf20 (query)                        711.00     1_028.37     1_739.36       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316 (self)                                   711.00     1_693.71     2_404.70       1.0000          1.0000            1.0000        28.20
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
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.27     2_014.81     2_115.09       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.27     6_732.90     6_833.18       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              617.52       999.05     1_616.57       0.8736          1.0271            1.0200        21.33
ExhaustiveTQ-b2-rf5 (query)                              617.52     1_091.62     1_709.13       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2-rf10 (query)                             617.52     1_226.85     1_844.37       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2-rf20 (query)                             617.52     1_645.39     2_262.91       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2 (self)                                   617.52     5_403.41     6_020.93       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b4-rf0 (query)                              750.98     1_777.68     2_528.66       0.9097          1.0146            1.0083        39.64
ExhaustiveTQ-b4-rf5 (query)                              750.98     1_951.91     2_702.89       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4-rf10 (query)                             750.98     2_011.82     2_762.80       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4-rf20 (query)                             750.98     2_428.40     3_179.39       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4 (self)                                   750.98     7_921.66     8_672.64       1.0000          1.0000            1.0000        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_067.52       345.68     1_413.20       0.8735          1.0272            1.0201        22.43
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_067.52       436.67     1_504.18       0.8736          1.0271            1.0200        22.43
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_067.52       517.93     1_585.44       0.8736          1.0271            1.0200        22.43
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_067.52       592.80     1_660.32       0.9994          1.0001            1.0000        22.43
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_067.52       918.64     1_986.15       0.9994          1.0001            1.0000        22.43
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_067.52       724.96     1_792.47       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_067.52     1_065.16     2_132.67       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_067.52       797.58     1_865.10       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_067.52     1_165.30     2_232.81       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl158 (self)                                 1_067.52     2_038.79     3_106.31       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl223-np11-rf0 (query)                         863.21       350.33     1_213.54       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np14-rf0 (query)                         863.21       391.91     1_255.12       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np21-rf0 (query)                         863.21       475.01     1_338.22       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np11-rf10 (query)                        863.21       598.36     1_461.57       0.9999          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np11-rf20 (query)                        863.21       915.95     1_779.16       0.9999          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np14-rf10 (query)                        863.21       640.29     1_503.50       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np14-rf20 (query)                        863.21       990.10     1_853.31       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np21-rf10 (query)                        863.21       734.85     1_598.06       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np21-rf20 (query)                        863.21     1_103.69     1_966.90       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223 (self)                                   863.21     1_986.06     2_849.27       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl316-np15-rf0 (query)                         942.88       358.94     1_301.82       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np17-rf0 (query)                         942.88       378.61     1_321.49       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np25-rf0 (query)                         942.88       475.98     1_418.86       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np15-rf10 (query)                        942.88       600.38     1_543.25       0.9999          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np15-rf20 (query)                        942.88       926.38     1_869.26       0.9999          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np17-rf10 (query)                        942.88       634.81     1_577.69       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np17-rf20 (query)                        942.88       964.03     1_906.91       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np25-rf10 (query)                        942.88       709.40     1_652.28       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np25-rf20 (query)                        942.88     1_072.62     2_015.50       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316 (self)                                   942.88     1_975.87     2_918.75       1.0000          1.0000            1.0000        23.34
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_171.46       492.05     1_663.51       0.9094          1.0147            1.0084        41.20
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_171.46       665.21     1_836.67       0.9097          1.0146            1.0083        41.20
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_171.46       812.50     1_983.96       0.9097          1.0146            1.0083        41.20
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_171.46       754.49     1_925.95       0.9994          1.0001            1.0000        41.20
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_171.46     1_086.41     2_257.87       0.9994          1.0001            1.0000        41.20
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_171.46     1_005.64     2_177.10       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_171.46     1_307.35     2_478.81       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_171.46     1_096.99     2_268.45       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_171.46     1_475.46     2_646.92       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl158 (self)                                 1_171.46     2_652.48     3_823.94       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl223-np11-rf0 (query)                       1_042.86       529.58     1_572.44       0.9096          1.0146            1.0084        41.68
IVF-TQ-b4-nl223-np14-rf0 (query)                       1_042.86       604.70     1_647.56       0.9097          1.0146            1.0083        41.68
IVF-TQ-b4-nl223-np21-rf0 (query)                       1_042.86       768.25     1_811.11       0.9097          1.0146            1.0083        41.68
IVF-TQ-b4-nl223-np11-rf10 (query)                      1_042.86       765.30     1_808.16       0.9999          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np11-rf20 (query)                      1_042.86     1_092.87     2_135.73       0.9999          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np14-rf10 (query)                      1_042.86       848.38     1_891.23       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np14-rf20 (query)                      1_042.86     1_205.78     2_248.64       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np21-rf10 (query)                      1_042.86     1_041.90     2_084.76       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np21-rf20 (query)                      1_042.86     1_389.50     2_432.35       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223 (self)                                 1_042.86     2_465.85     3_508.71       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_063.21       555.78     1_618.99       0.9097          1.0146            1.0084        42.54
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_063.21       569.93     1_633.14       0.9097          1.0146            1.0083        42.54
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_063.21       713.88     1_777.09       0.9097          1.0146            1.0083        42.54
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_063.21       763.56     1_826.76       0.9999          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_063.21     1_070.47     2_133.68       0.9999          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_063.21       819.01     1_882.22       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_063.21     1_131.03     2_194.24       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_063.21       947.32     2_010.53       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_063.21     1_285.06     2_348.27       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316 (self)                                 1_063.21     2_384.86     3_448.07       1.0000          1.0000            1.0000        42.54
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### <u>SAQ (exhaustive, IVF and HNSW-SAQ)</u>

[SAQ](https://arxiv.org/abs/2509.12086) (Li et al., SIGMOD 2026) rotates the
data into its principal components, splits them into contiguous segments and
gives each segment its own code width, planned by a dynamic programme over the
per-dimension variance: more bits for the leading components, fewer or none
for the tail. Each segment is randomly rotated and coded with CAQ, a uniform
scalar grid whose codes are then nudged one level at a time to maximise the
cosine between the vector and its reconstruction. The bit budget is an
*average* per dimension, so `bits = 4` on a 512-dim vector is 256 bytes of
codes however the plan splits them.

All three indices run from one example:

```bash
cargo run --example gridsearch_saq --release --features binary,quantised -- --data embedding --n-samples 50000 --dim 512
```

- **Exhaustive-SAQ** codes every vector against the PCA mean and scans all of
  them, block by block: a variance-only lower bound, then a one-bit fast-scan
  estimate, then the full-width estimate, each stage dropping what cannot beat
  the current `k`-th distance.
- **IVF-SAQ** codes the residual to the nearest k-means centroid and runs the
  same scan over the probed cells only.
- **HNSW-SAQ** links an HNSW graph on exact distances and then drops the float
  vectors, like HNSW-RaBitQ. Each vertex keeps its residual to one of `nlist`
  k-means centroids as a single contiguous row of codes, so a graph step reads
  one row.

The exhaustive and IVF indices keep an optional `VecStore` for re-ranking;
HNSW-SAQ answers from the codes alone. Euclidean and cosine only, no
Manhattan.

**Tunable parameters:**

- *bits (b)*: Average bits per dimension, `(0, 13]`. The grid runs `2`, `4`
  and `8`.
- *rerank_factor (rf)*: Exhaustive and IVF only. Re-rank the best `rf * k`
  estimates on exact distances from the `VecStore`; `rf0` is the estimate
  alone.
- *nlist (nl)* and *nprobe (np)*: IVF only. `nlist` is `sqrt(n)`; `nprobe`
  runs `sqrt(nlist)`, `sqrt(2 * nlist)` and `5%` of `nlist`.
- *m* and *ef_search (ef)*: HNSW-SAQ only, as for HNSW-RaBitQ. `m` runs `16`
  and `32`, `ef_construction` is fixed at `200`, `ef_search` runs `k`, `2k`,
  `4k` and `8k`. The codes are taken against `sqrt(n)` centroids.

Self queries re-rank with `rf = 10` for the exhaustive and IVF indices and run
at `ef_search = 4k` for HNSW-SAQ.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.42       670.49       702.90       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.42     2_222.90     2_255.32       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             112.96       345.99       458.95       0.2548          1.4608            1.4085         4.41
ExhaustiveSAQ-b2-rf10 (query)                            112.96       642.34       755.31       0.4535          1.2248            1.1382         4.41
ExhaustiveSAQ-b2-rf20 (query)                            112.96       921.52     1_034.49       0.5332          1.1953            1.0711         4.41
ExhaustiveSAQ-b2 (self)                                  112.96     2_056.14     2_169.11       0.4552          1.2142            1.1385         4.41
ExhaustiveSAQ-b4-rf0 (query)                             123.39       422.04       545.42       0.3182          1.4495            1.4071         7.28
ExhaustiveSAQ-b4-rf10 (query)                            123.39       812.58       935.97       0.4797          1.2245            1.1382         7.28
ExhaustiveSAQ-b4-rf20 (query)                            123.39     1_170.02     1_293.40       0.5404          1.1951            1.0710         7.28
ExhaustiveSAQ-b4 (self)                                  123.39     2_629.76     2_753.15       0.4810          1.2137            1.1385         7.28
ExhaustiveSAQ-b8-rf0 (query)                             132.05       443.58       575.63       0.4161          1.4437            1.4061        13.38
ExhaustiveSAQ-b8-rf10 (query)                            132.05       904.03     1_036.08       0.4804          1.2245            1.1382        13.38
ExhaustiveSAQ-b8-rf20 (query)                            132.05     1_361.16     1_493.20       0.5404          1.1951            1.0710        13.38
ExhaustiveSAQ-b8 (self)                                  132.05     2_969.85     3_101.90       0.4817          1.2137            1.1385        13.38
IVF-SAQ-nl223-b2-np11-rf0 (query)                        214.61       181.47       396.08       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       214.61       263.42       478.03       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       214.61       332.83       547.45       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        214.61       158.70       373.31       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       214.61       244.35       458.96       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       214.61       333.18       547.80       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        214.61       160.56       375.18       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       214.61       254.03       468.65       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       214.61       337.68       552.29       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  214.61       794.87     1_009.48       0.9688          1.0009            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        222.07       133.64       355.71       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np11-rf10 (query)                       222.07       266.45       488.52       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf20 (query)                       222.07       379.81       601.88       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf0 (query)                        222.07       134.38       356.46       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np14-rf10 (query)                       222.07       267.88       489.95       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf20 (query)                       222.07       364.75       586.83       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf0 (query)                        222.07       137.77       359.85       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np21-rf10 (query)                       222.07       270.50       492.58       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf20 (query)                       222.07       369.86       591.93       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4 (self)                                  222.07       900.71     1_122.78       0.9985          1.0000            1.0000         8.82
IVF-SAQ-nl223-b8-np11-rf0 (query)                        236.44       170.71       407.15       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf10 (query)                       236.44       325.40       561.84       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf20 (query)                       236.44       436.08       672.52       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf0 (query)                        236.44       161.65       398.09       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf10 (query)                       236.44       332.52       568.96       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf20 (query)                       236.44       434.38       670.82       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf0 (query)                        236.44       165.86       402.30       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf10 (query)                       236.44       332.09       568.53       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf20 (query)                       236.44       449.81       686.25       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8 (self)                                  236.44     1_045.83     1_282.27       0.9999          1.0000            1.0000        14.92
HnswSAQ-m16-b2-ef15 (query)                            1_031.13        48.80     1_079.93       0.5522          1.0626            1.0391        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_031.13        61.01     1_092.14       0.5527          1.0431            1.0390        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_031.13        81.19     1_112.32       0.5534          1.0375            1.0390        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_031.13       113.61     1_144.74       0.5536          1.0371            1.0389        11.15
HnswSAQ-m16-b2 (self)                                  1_031.13     2_291.03     3_322.16       0.5562          1.0375            1.0386        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_068.79        75.84     1_144.63       0.6904          2.3334            1.0159        14.33
HnswSAQ-m16-b4-ef30 (query)                            1_068.79        95.60     1_164.39       0.6925          1.9879            1.0162        14.33
HnswSAQ-m16-b4-ef60 (query)                            1_068.79       129.10     1_197.89       0.6941          1.0168            1.0164        14.33
HnswSAQ-m16-b4-ef120 (query)                           1_068.79       182.54     1_251.33       0.6933          1.0164            1.0166        14.33
HnswSAQ-m16-b4 (self)                                  1_068.79     5_921.98     6_990.77       0.5702          1.0355            1.0365        14.33
HnswSAQ-m16-b8-ef15 (query)                            1_067.30        81.14     1_148.44       0.9423          1.0689            1.0000        20.44
HnswSAQ-m16-b8-ef30 (query)                            1_067.30       105.81     1_173.12       0.9709          1.0040            1.0000        20.44
HnswSAQ-m16-b8-ef60 (query)                            1_067.30       144.57     1_211.87       0.9816          1.0010            1.0000        20.44
HnswSAQ-m16-b8-ef120 (query)                           1_067.30       202.25     1_269.55       0.9842          1.0003            1.0000        20.44
HnswSAQ-m16-b8 (self)                                  1_067.30     8_470.87     9_538.17       0.9767          1.0013            1.0000        20.44
HnswSAQ-m32-b2-ef15 (query)                            1_072.69        55.12     1_127.81       0.5540          1.0471            1.0388        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_072.69        68.21     1_140.91       0.5533          1.0381            1.0389        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_072.69        93.25     1_165.94       0.5535          1.0372            1.0389        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_072.69       125.21     1_197.91       0.5537          1.0371            1.0389        17.25
HnswSAQ-m32-b2 (self)                                  1_072.69     2_945.59     4_018.28       0.5564          1.0370            1.0386        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_107.27        86.37     1_193.64       0.6979          1.0206            1.0158        20.44
HnswSAQ-m32-b4-ef30 (query)                            1_107.27       110.25     1_217.53       0.6955          1.0164            1.0162        20.44
HnswSAQ-m32-b4-ef60 (query)                            1_107.27       150.79     1_258.07       0.6937          1.0164            1.0165        20.44
HnswSAQ-m32-b4-ef120 (query)                           1_107.27       197.55     1_304.82       0.6932          1.0163            1.0166        20.44
HnswSAQ-m32-b4 (self)                                  1_107.27     7_250.69     8_357.96       0.5685          1.0352            1.0368        20.44
HnswSAQ-m32-b8-ef15 (query)                            1_111.65        99.12     1_210.77       0.9655          1.0031            1.0000        26.54
HnswSAQ-m32-b8-ef30 (query)                            1_111.65       129.57     1_241.21       0.9794          1.0015            1.0000        26.54
HnswSAQ-m32-b8-ef60 (query)                            1_111.65       167.11     1_278.75       0.9837          1.0004            1.0000        26.54
HnswSAQ-m32-b8-ef120 (query)                           1_111.65       224.03     1_335.68       0.9846          1.0001            1.0000        26.54
HnswSAQ-m32-b8 (self)                                  1_111.65    10_487.06    11_598.71       0.9788          1.0003            1.0000        26.54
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
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.60     1_303.77     1_371.37       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.60     4_379.45     4_447.05       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             311.40       453.68       765.08       0.2165          1.6192            1.3023         8.72
ExhaustiveSAQ-b2-rf10 (query)                            311.40       818.64     1_130.04       0.3522          1.3369            1.1337         8.72
ExhaustiveSAQ-b2-rf20 (query)                            311.40     1_198.52     1_509.92       0.4225          1.3122            1.1041         8.72
ExhaustiveSAQ-b2 (self)                                  311.40     2_643.73     2_955.13       0.3510          1.3580            1.1343         8.72
ExhaustiveSAQ-b4-rf0 (query)                             368.45       564.26       932.72       0.2673          1.6146            1.3020        14.57
ExhaustiveSAQ-b4-rf10 (query)                            368.45     1_082.44     1_450.90       0.3575          1.3368            1.1337        14.57
ExhaustiveSAQ-b4-rf20 (query)                            368.45     1_630.47     1_998.92       0.4233          1.3122            1.1041        14.57
ExhaustiveSAQ-b4 (self)                                  368.45     3_537.87     3_906.32       0.3561          1.3579            1.1343        14.57
ExhaustiveSAQ-b8-rf0 (query)                             392.33       505.20       897.54       0.2871          1.6150            1.3018        26.58
ExhaustiveSAQ-b8-rf10 (query)                            392.33     1_087.76     1_480.09       0.3575          1.3368            1.1337        26.58
ExhaustiveSAQ-b8-rf20 (query)                            392.33     1_629.98     2_022.31       0.4233          1.3123            1.1041        26.58
ExhaustiveSAQ-b8 (self)                                  392.33     3_441.81     3_834.15       0.3560          1.3581            1.1343        26.58
IVF-SAQ-nl223-b2-np11-rf0 (query)                        493.04       315.28       808.32       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np11-rf10 (query)                       493.04       447.81       940.85       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf20 (query)                       493.04       558.45     1_051.49       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf0 (query)                        493.04       308.79       801.83       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np14-rf10 (query)                       493.04       460.41       953.45       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf20 (query)                       493.04       569.71     1_062.75       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf0 (query)                        493.04       316.32       809.36       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np21-rf10 (query)                       493.04       439.58       932.62       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf20 (query)                       493.04       568.79     1_061.84       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2 (self)                                  493.04     1_393.85     1_886.89       0.9576          1.0007            1.0000        10.71
IVF-SAQ-nl223-b4-np11-rf0 (query)                        556.12       303.29       859.41       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np11-rf10 (query)                       556.12       536.31     1_092.43       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf20 (query)                       556.12       686.20     1_242.31       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf0 (query)                        556.12       316.30       872.42       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np14-rf10 (query)                       556.12       529.88     1_086.00       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf20 (query)                       556.12       692.59     1_248.71       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf0 (query)                        556.12       310.72       866.84       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np21-rf10 (query)                       556.12       552.51     1_108.63       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf20 (query)                       556.12       691.73     1_247.85       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4 (self)                                  556.12     1_731.82     2_287.94       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b8-np11-rf0 (query)                        569.91       308.14       878.05       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf10 (query)                       569.91       537.12     1_107.03       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf20 (query)                       569.91       734.78     1_304.69       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf0 (query)                        569.91       299.83       869.75       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf10 (query)                       569.91       549.53     1_119.45       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf20 (query)                       569.91       712.92     1_282.83       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf0 (query)                        569.91       303.74       873.66       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf10 (query)                       569.91       543.29     1_113.20       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf20 (query)                       569.91       718.22     1_288.13       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8 (self)                                  569.91     1_751.05     2_320.97       0.9998          1.0001            1.0000        28.70
HnswSAQ-m16-b2-ef15 (query)                            2_015.80       133.50     2_149.31       0.5384          1.0749            1.0285        15.16
HnswSAQ-m16-b2-ef30 (query)                            2_015.80       138.84     2_154.65       0.5366          1.0366            1.0290        15.16
HnswSAQ-m16-b2-ef60 (query)                            2_015.80       170.14     2_185.95       0.5368          1.0293            1.0291        15.16
HnswSAQ-m16-b2-ef120 (query)                           2_015.80       218.92     2_234.72       0.5368          1.0273            1.0292        15.16
HnswSAQ-m16-b2 (self)                                  2_015.80     5_513.50     7_529.30       0.4872          1.0367            1.0376        15.16
HnswSAQ-m16-b4-ef15 (query)                            2_254.89       159.61     2_414.50       0.8256          1.0711            1.0028        21.72
HnswSAQ-m16-b4-ef30 (query)                            2_254.89       195.26     2_450.15       0.8396          1.0147            1.0024        21.72
HnswSAQ-m16-b4-ef60 (query)                            2_254.89       245.99     2_500.87       0.8447          1.0034            1.0023        21.72
HnswSAQ-m16-b4-ef120 (query)                           2_254.89       319.06     2_573.94       0.8463          1.0027            1.0023        21.72
HnswSAQ-m16-b4 (self)                                  2_254.89    12_223.29    14_478.18       0.7851          1.0059            1.0049        21.72
HnswSAQ-m16-b8-ef15 (query)                            2_187.93       186.03     2_373.97       0.9304          1.0861            1.0000        34.11
HnswSAQ-m16-b8-ef30 (query)                            2_187.93       221.18     2_409.11       0.9676          1.0134            1.0000        34.11
HnswSAQ-m16-b8-ef60 (query)                            2_187.93       278.87     2_466.80       0.9842          1.0059            1.0000        34.11
HnswSAQ-m16-b8-ef120 (query)                           2_187.93       353.37     2_541.30       0.9889          1.0016            1.0000        34.11
HnswSAQ-m16-b8 (self)                                  2_187.93    18_052.60    20_240.53       0.9810          1.0049            1.0000        34.11
HnswSAQ-m32-b2-ef15 (query)                            2_111.56       130.48     2_242.04       0.5409          1.0321            1.0284        21.27
HnswSAQ-m32-b2-ef30 (query)                            2_111.56       155.24     2_266.80       0.5375          1.0278            1.0290        21.27
HnswSAQ-m32-b2-ef60 (query)                            2_111.56       188.52     2_300.07       0.5367          1.0273            1.0292        21.27
HnswSAQ-m32-b2-ef120 (query)                           2_111.56       237.11     2_348.67       0.5369          1.0270            1.0291        21.27
HnswSAQ-m32-b2 (self)                                  2_111.56     6_875.43     8_986.99       0.4872          1.0349            1.0376        21.27
HnswSAQ-m32-b4-ef15 (query)                            2_216.97       186.18     2_403.15       0.8378          1.0145            1.0024        27.82
HnswSAQ-m32-b4-ef30 (query)                            2_216.97       231.18     2_448.15       0.8440          1.0046            1.0023        27.82
HnswSAQ-m32-b4-ef60 (query)                            2_216.97       279.95     2_496.92       0.8461          1.0027            1.0023        27.82
HnswSAQ-m32-b4-ef120 (query)                           2_216.97       357.68     2_574.65       0.8466          1.0026            1.0023        27.82
HnswSAQ-m32-b4 (self)                                  2_216.97    15_280.30    17_497.26       0.7860          1.0051            1.0049        27.82
HnswSAQ-m32-b8-ef15 (query)                            2_267.13       214.32     2_481.46       0.9619          1.1579            1.0000        40.21
HnswSAQ-m32-b8-ef30 (query)                            2_267.13       255.89     2_523.03       0.9822          1.0039            1.0000        40.21
HnswSAQ-m32-b8-ef60 (query)                            2_267.13       317.70     2_584.83       0.9887          1.0002            1.0000        40.21
HnswSAQ-m32-b8-ef120 (query)                           2_267.13       392.61     2_659.74       0.9900          1.0001            1.0000        40.21
HnswSAQ-m32-b8 (self)                                  2_267.13    22_667.16    24_934.29       0.9851          1.0003            1.0000        40.21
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
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.73     1_875.38     1_975.12       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.73     6_405.42     6_505.15       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             735.52       587.68     1_323.20       0.2006          1.3059            1.2661        14.15
ExhaustiveSAQ-b2-rf10 (query)                            735.52     1_043.47     1_778.99       0.3021          1.1668            1.1248        14.15
ExhaustiveSAQ-b2-rf20 (query)                            735.52     1_515.60     2_251.12       0.3789          1.1451            1.1021        14.15
ExhaustiveSAQ-b2 (self)                                  735.52     3_382.36     4_117.88       0.2999          1.1662            1.1253        14.15
ExhaustiveSAQ-b4-rf0 (query)                             873.99       592.51     1_466.49       0.2242          1.3047            1.2658        22.86
ExhaustiveSAQ-b4-rf10 (query)                            873.99     1_188.25     2_062.24       0.3028          1.1668            1.1248        22.86
ExhaustiveSAQ-b4-rf20 (query)                            873.99     1_784.32     2_658.30       0.3789          1.1451            1.1021        22.86
ExhaustiveSAQ-b4 (self)                                  873.99     3_813.22     4_687.21       0.3006          1.1662            1.1253        22.86
ExhaustiveSAQ-b8-rf0 (query)                             815.46       599.31     1_414.77       0.2327          1.3046            1.2658        39.64
ExhaustiveSAQ-b8-rf10 (query)                            815.46     1_269.11     2_084.57       0.3028          1.1668            1.1248        39.64
ExhaustiveSAQ-b8-rf20 (query)                            815.46     1_964.89     2_780.35       0.3789          1.1451            1.1021        39.64
ExhaustiveSAQ-b8 (self)                                  815.46     4_051.61     4_867.07       0.3006          1.1662            1.1253        39.64
IVF-SAQ-nl223-b2-np11-rf0 (query)                        990.84       465.65     1_456.49       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np11-rf10 (query)                       990.84       710.71     1_701.55       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf20 (query)                       990.84       853.04     1_843.88       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf0 (query)                        990.84       473.89     1_464.73       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np14-rf10 (query)                       990.84       688.41     1_679.26       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf20 (query)                       990.84       847.01     1_837.85       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf0 (query)                        990.84       472.18     1_463.02       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np21-rf10 (query)                       990.84       690.81     1_681.65       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf20 (query)                       990.84       851.82     1_842.66       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2 (self)                                  990.84     2_199.86     3_190.70       0.9899          1.0003            1.0000        16.81
IVF-SAQ-nl223-b4-np11-rf0 (query)                      1_137.72       467.73     1_605.46       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np11-rf10 (query)                     1_137.72       771.17     1_908.90       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf20 (query)                     1_137.72     1_024.59     2_162.31       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf0 (query)                      1_137.72       565.73     1_703.45       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np14-rf10 (query)                     1_137.72       785.04     1_922.76       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf20 (query)                     1_137.72       986.68     2_124.40       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf0 (query)                      1_137.72       487.95     1_625.67       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np21-rf10 (query)                     1_137.72       797.56     1_935.28       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf20 (query)                     1_137.72     1_018.94     2_156.66       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4 (self)                                1_137.72     2_602.59     3_740.31       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b8-np11-rf0 (query)                      1_186.43       497.88     1_684.31       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np11-rf10 (query)                     1_186.43       833.16     2_019.59       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np11-rf20 (query)                     1_186.43     1_051.79     2_238.22       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf0 (query)                      1_186.43       496.54     1_682.97       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf10 (query)                     1_186.43       827.64     2_014.08       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf20 (query)                     1_186.43     1_041.88     2_228.31       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf0 (query)                      1_186.43       496.05     1_682.48       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf10 (query)                     1_186.43       834.64     2_021.07       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf20 (query)                     1_186.43     1_056.18     2_242.61       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8 (self)                                1_186.43     2_641.89     3_828.33       0.9995          1.0002            1.0000        42.32
HnswSAQ-m16-b2-ef15 (query)                            3_285.31       305.94     3_591.26       0.6314          1.0308            1.0132        21.68
HnswSAQ-m16-b2-ef30 (query)                            3_285.31       338.05     3_623.36       0.6301          1.0177            1.0135        21.68
HnswSAQ-m16-b2-ef60 (query)                            3_285.31       393.23     3_678.55       0.6265          1.0143            1.0138        21.68
HnswSAQ-m16-b2-ef120 (query)                           3_285.31       479.29     3_764.60       0.6249          1.0136            1.0140        21.68
HnswSAQ-m16-b2 (self)                                  3_285.31    14_124.80    17_410.11       0.5047          1.0274            1.0273        21.68
HnswSAQ-m16-b4-ef15 (query)                            3_352.57       321.82     3_674.39       0.8558          1.0339            1.0013        30.85
HnswSAQ-m16-b4-ef30 (query)                            3_352.57       355.69     3_708.26       0.8758          1.0176            1.0010        30.85
HnswSAQ-m16-b4-ef60 (query)                            3_352.57       421.92     3_774.49       0.8853          1.0048            1.0009        30.85
HnswSAQ-m16-b4-ef120 (query)                           3_352.57       509.28     3_861.85       0.8880          1.0014            1.0008        30.85
HnswSAQ-m16-b4 (self)                                  3_352.57    19_734.32    23_086.90       0.8441          1.0063            1.0018        30.85
HnswSAQ-m16-b8-ef15 (query)                            3_339.91       341.58     3_681.49       0.9246          1.2038            1.0001        47.63
HnswSAQ-m16-b8-ef30 (query)                            3_339.91       385.60     3_725.51       0.9644          1.0677            1.0000        47.63
HnswSAQ-m16-b8-ef60 (query)                            3_339.91       463.53     3_803.44       0.9833          1.0014            1.0000        47.63
HnswSAQ-m16-b8-ef120 (query)                           3_339.91       563.13     3_903.05       0.9881          1.0003            1.0000        47.63
HnswSAQ-m16-b8 (self)                                  3_339.91    27_505.95    30_845.87       0.9793          1.0031            1.0000        47.63
HnswSAQ-m32-b2-ef15 (query)                            3_335.03       334.54     3_669.57       0.6334          1.0174            1.0133        27.79
HnswSAQ-m32-b2-ef30 (query)                            3_335.03       372.74     3_707.76       0.6286          1.0148            1.0137        27.79
HnswSAQ-m32-b2-ef60 (query)                            3_335.03       457.66     3_792.69       0.6255          1.0136            1.0140        27.79
HnswSAQ-m32-b2-ef120 (query)                           3_335.03       518.11     3_853.14       0.6248          1.0134            1.0140        27.79
HnswSAQ-m32-b2 (self)                                  3_335.03    17_711.42    21_046.45       0.5027          1.0260            1.0277        27.79
HnswSAQ-m32-b4-ef15 (query)                            3_481.49       354.27     3_835.75       0.8714          1.3434            1.0010        36.95
HnswSAQ-m32-b4-ef30 (query)                            3_481.49       401.76     3_883.24       0.8814          1.2594            1.0009        36.95
HnswSAQ-m32-b4-ef60 (query)                            3_481.49       474.34     3_955.82       0.8877          1.0105            1.0008        36.95
HnswSAQ-m32-b4-ef120 (query)                           3_481.49       561.25     4_042.74       0.8887          1.0010            1.0008        36.95
HnswSAQ-m32-b4 (self)                                  3_481.49    25_303.12    28_784.61       0.8461          1.0158            1.0018        36.95
HnswSAQ-m32-b8-ef15 (query)                            3_384.92       383.01     3_767.93       0.9600          1.0436            1.0000        53.74
HnswSAQ-m32-b8-ef30 (query)                            3_384.92       434.44     3_819.37       0.9808          1.0099            1.0000        53.74
HnswSAQ-m32-b8-ef60 (query)                            3_384.92       515.92     3_900.84       0.9875          1.0002            1.0000        53.74
HnswSAQ-m32-b8-ef120 (query)                           3_384.92       616.26     4_001.18       0.9890          1.0001            1.0000        53.74
HnswSAQ-m32-b8 (self)                                  3_384.92    37_170.94    40_555.86       0.9835          1.0003            1.0000        53.74
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.49       699.48       731.96       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.49     2_328.63     2_361.12       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             113.63       748.64       862.27       0.8572          1.0068            1.0056         4.41
ExhaustiveSAQ-b2-rf10 (query)                            113.63       952.65     1_066.27       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf20 (query)                            113.63     1_172.00     1_285.63       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2 (self)                                  113.63     3_156.26     3_269.89       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b4-rf0 (query)                             106.64       823.48       930.11       0.9818          1.0001            1.0000         6.32
ExhaustiveSAQ-b4-rf10 (query)                            106.64     1_053.51     1_160.15       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b4-rf20 (query)                            106.64     1_297.48     1_404.12       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b4 (self)                                  106.64     3_501.04     3_607.68       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b8-rf0 (query)                             132.74     1_070.35     1_203.10       0.9937          1.0000            1.0000        11.09
ExhaustiveSAQ-b8-rf10 (query)                            132.74     1_442.16     1_574.90       1.0000          1.0000            1.0000        11.09
ExhaustiveSAQ-b8-rf20 (query)                            132.74     1_742.76     1_875.51       1.0000          1.0000            1.0000        11.09
ExhaustiveSAQ-b8 (self)                                  132.74     4_711.36     4_844.11       1.0000          1.0000            1.0000        11.09
IVF-SAQ-nl223-b2-np11-rf0 (query)                        209.41       108.60       318.01       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       209.41       232.70       442.12       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       209.41       319.92       529.33       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        209.41       106.13       315.54       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       209.41       234.55       443.96       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       209.41       331.61       541.02       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        209.41       111.50       320.92       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       209.41       237.63       447.04       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       209.41       327.06       536.47       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  209.41       734.97       944.38       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        211.53       111.19       322.72       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np11-rf10 (query)                       211.53       235.91       447.44       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np11-rf20 (query)                       211.53       331.98       543.51       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf0 (query)                        211.53       107.90       319.43       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf10 (query)                       211.53       236.64       448.17       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf20 (query)                       211.53       344.05       555.58       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf0 (query)                        211.53       118.25       329.78       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf10 (query)                       211.53       243.29       454.82       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf20 (query)                       211.53       356.33       567.86       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4 (self)                                  211.53       766.97       978.49       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b8-np11-rf0 (query)                        231.92       126.48       358.39       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np11-rf10 (query)                       231.92       286.73       518.65       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np11-rf20 (query)                       231.92       414.93       646.84       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf0 (query)                        231.92       128.60       360.52       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf10 (query)                       231.92       286.59       518.51       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf20 (query)                       231.92       408.39       640.31       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf0 (query)                        231.92       134.61       366.52       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf10 (query)                       231.92       297.49       529.41       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf20 (query)                       231.92       425.37       657.28       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8 (self)                                  231.92       965.22     1_197.13       1.0000          1.0000            1.0000        12.63
HnswSAQ-m16-b2-ef15 (query)                            1_082.07        48.86     1_130.93       0.9444          1.0025            1.0002        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_082.07        64.07     1_146.14       0.9723          1.0007            1.0000        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_082.07        88.08     1_170.15       0.9804          1.0002            1.0000        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_082.07       132.98     1_215.05       0.9815          1.0001            1.0000        11.15
HnswSAQ-m16-b2 (self)                                  1_082.07     2_737.24     3_819.30       0.9909          1.0001            1.0000        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_084.32        54.03     1_138.35       0.9446          1.0025            1.0002        13.05
HnswSAQ-m16-b4-ef30 (query)                            1_084.32        73.25     1_157.57       0.9732          1.0006            1.0000        13.05
HnswSAQ-m16-b4-ef60 (query)                            1_084.32       100.82     1_185.13       0.9811          1.0002            1.0000        13.05
HnswSAQ-m16-b4-ef120 (query)                           1_084.32       144.48     1_228.80       0.9824          1.0001            1.0000        13.05
HnswSAQ-m16-b4 (self)                                  1_084.32     3_692.89     4_777.21       0.9948          1.0001            1.0000        13.05
HnswSAQ-m16-b8-ef15 (query)                            1_144.23        76.13     1_220.36       0.9528          1.0025            1.0000        18.15
HnswSAQ-m16-b8-ef30 (query)                            1_144.23       100.20     1_244.43       0.9862          1.0006            1.0000        18.15
HnswSAQ-m16-b8-ef60 (query)                            1_144.23       139.75     1_283.98       0.9962          1.0001            1.0000        18.15
HnswSAQ-m16-b8-ef120 (query)                           1_144.23       196.54     1_340.77       0.9976          1.0001            1.0000        18.15
HnswSAQ-m16-b8 (self)                                  1_144.23     9_176.37    10_320.61       0.9978          1.0001            1.0000        18.15
HnswSAQ-m32-b2-ef15 (query)                            1_146.52        53.94     1_200.46       0.9625          1.0012            1.0000        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_146.52        70.20     1_216.72       0.9782          1.0003            1.0000        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_146.52        96.38     1_242.90       0.9812          1.0001            1.0000        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_146.52       135.34     1_281.86       0.9816          1.0001            1.0000        17.25
HnswSAQ-m32-b2 (self)                                  1_146.52     3_339.05     4_485.57       0.9916          1.0000            1.0000        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_114.26        62.27     1_176.54       0.9631          1.0012            1.0000        19.16
HnswSAQ-m32-b4-ef30 (query)                            1_114.26        82.65     1_196.91       0.9788          1.0003            1.0000        19.16
HnswSAQ-m32-b4-ef60 (query)                            1_114.26       112.36     1_226.62       0.9820          1.0001            1.0000        19.16
HnswSAQ-m32-b4-ef120 (query)                           1_114.26       156.00     1_270.26       0.9825          1.0001            1.0000        19.16
HnswSAQ-m32-b4 (self)                                  1_114.26     4_372.26     5_486.52       0.9957          1.0000            1.0000        19.16
HnswSAQ-m32-b8-ef15 (query)                            1_159.99        87.64     1_247.63       0.9742          1.0012            1.0000        24.25
HnswSAQ-m32-b8-ef30 (query)                            1_159.99       115.42     1_275.41       0.9932          1.0002            1.0000        24.25
HnswSAQ-m32-b8-ef60 (query)                            1_159.99       157.26     1_317.26       0.9973          1.0000            1.0000        24.25
HnswSAQ-m32-b8-ef120 (query)                           1_159.99       214.45     1_374.44       0.9978          1.0000            1.0000        24.25
HnswSAQ-m32-b8 (self)                                  1_159.99    11_050.76    12_210.76       0.9989          1.0000            1.0000        24.25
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
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.89     1_355.59     1_423.48       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.89     4_339.13     4_407.02       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             352.96       857.62     1_210.58       0.9801          1.0001            1.0000         7.70
ExhaustiveSAQ-b2-rf10 (query)                            352.96     1_151.84     1_504.80       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b2-rf20 (query)                            352.96     1_418.83     1_771.79       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b2 (self)                                  352.96     3_751.98     4_104.94       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b4-rf0 (query)                             374.23     1_189.33     1_563.55       0.9836          1.0000            1.0000        10.56
ExhaustiveSAQ-b4-rf10 (query)                            374.23     1_577.35     1_951.57       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b4-rf20 (query)                            374.23     1_914.54     2_288.77       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b4 (self)                                  374.23     5_174.03     5_548.26       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b8-rf0 (query)                             422.72     1_222.79     1_645.52       0.9887          1.0000            1.0000        15.90
ExhaustiveSAQ-b8-rf10 (query)                            422.72     1_749.51     2_172.23       1.0000          1.0000            1.0000        15.90
ExhaustiveSAQ-b8-rf20 (query)                            422.72     2_193.43     2_616.15       1.0000          1.0000            1.0000        15.90
ExhaustiveSAQ-b8 (self)                                  422.72     5_800.47     6_223.19       1.0000          1.0000            1.0000        15.90
IVF-SAQ-nl223-b2-np11-rf0 (query)                        526.34       222.01       748.35       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np11-rf10 (query)                       526.34       389.44       915.78       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np11-rf20 (query)                       526.34       498.40     1_024.74       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf0 (query)                        526.34       217.71       744.05       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf10 (query)                       526.34       373.97       900.30       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf20 (query)                       526.34       516.22     1_042.56       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf0 (query)                        526.34       223.61       749.95       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf10 (query)                       526.34       378.29       904.63       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf20 (query)                       526.34       510.01     1_036.35       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2 (self)                                  526.34     1_193.37     1_719.71       0.9995          1.0000            1.0000         9.24
IVF-SAQ-nl223-b4-np11-rf0 (query)                        552.22       243.12       795.34       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np11-rf10 (query)                       552.22       435.83       988.05       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np11-rf20 (query)                       552.22       599.97     1_152.19       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf0 (query)                        552.22       243.55       795.77       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf10 (query)                       552.22       428.61       980.83       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf20 (query)                       552.22       596.50     1_148.72       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf0 (query)                        552.22       265.29       817.51       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf10 (query)                       552.22       437.44       989.66       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf20 (query)                       552.22       591.38     1_143.60       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4 (self)                                  552.22     1_393.09     1_945.31       0.9995          1.0000            1.0000        12.67
IVF-SAQ-nl223-b8-np11-rf0 (query)                        611.50       252.71       864.20       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np11-rf10 (query)                       611.50       481.16     1_092.65       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np11-rf20 (query)                       611.50       653.58     1_265.08       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf0 (query)                        611.50       254.51       866.01       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf10 (query)                       611.50       484.45     1_095.95       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf20 (query)                       611.50       657.68     1_269.18       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf0 (query)                        611.50       261.70       873.19       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf10 (query)                       611.50       481.36     1_092.86       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf20 (query)                       611.50       666.14     1_277.63       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8 (self)                                  611.50     1_539.18     2_150.67       0.9995          1.0000            1.0000        18.01
HnswSAQ-m16-b2-ef15 (query)                            2_115.00       103.79     2_218.78       0.9237          1.0034            1.0006        14.02
HnswSAQ-m16-b2-ef30 (query)                            2_115.00       121.51     2_236.51       0.9646          1.0010            1.0000        14.02
HnswSAQ-m16-b2-ef60 (query)                            2_115.00       151.04     2_266.04       0.9797          1.0003            1.0000        14.02
HnswSAQ-m16-b2-ef120 (query)                           2_115.00       197.22     2_312.21       0.9826          1.0002            1.0000        14.02
HnswSAQ-m16-b2 (self)                                  2_115.00     4_004.82     6_119.81       0.9925          1.0003            1.0000        14.02
HnswSAQ-m16-b4-ef15 (query)                            2_275.62       176.35     2_451.97       0.9263          1.0032            1.0006        18.09
HnswSAQ-m16-b4-ef30 (query)                            2_275.62       211.42     2_487.04       0.9680          1.0010            1.0000        18.09
HnswSAQ-m16-b4-ef60 (query)                            2_275.62       267.97     2_543.59       0.9833          1.0003            1.0000        18.09
HnswSAQ-m16-b4-ef120 (query)                           2_275.62       346.60     2_622.22       0.9863          1.0002            1.0000        18.09
HnswSAQ-m16-b4 (self)                                  2_275.62    12_141.05    14_416.67       0.9917          1.0003            1.0000        18.09
HnswSAQ-m16-b8-ef15 (query)                            2_316.79       177.42     2_494.21       0.9277          1.0038            1.0006        23.43
HnswSAQ-m16-b8-ef30 (query)                            2_316.79       212.65     2_529.44       0.9738          1.0011            1.0000        23.43
HnswSAQ-m16-b8-ef60 (query)                            2_316.79       271.68     2_588.47       0.9921          1.0003            1.0000        23.43
HnswSAQ-m16-b8-ef120 (query)                           2_316.79       350.11     2_666.90       0.9958          1.0002            1.0000        23.43
HnswSAQ-m16-b8 (self)                                  2_316.79    16_454.01    18_770.81       0.9946          1.0003            1.0000        23.43
HnswSAQ-m32-b2-ef15 (query)                            2_196.19       112.46     2_308.65       0.9554          1.0014            1.0000        20.12
HnswSAQ-m32-b2-ef30 (query)                            2_196.19       133.48     2_329.67       0.9769          1.0003            1.0000        20.12
HnswSAQ-m32-b2-ef60 (query)                            2_196.19       165.39     2_361.59       0.9823          1.0001            1.0000        20.12
HnswSAQ-m32-b2-ef120 (query)                           2_196.19       212.24     2_408.43       0.9830          1.0001            1.0000        20.12
HnswSAQ-m32-b2 (self)                                  2_196.19     4_992.14     7_188.34       0.9956          1.0001            1.0000        20.12
HnswSAQ-m32-b4-ef15 (query)                            2_303.99       204.23     2_508.22       0.9581          1.0014            1.0000        24.19
HnswSAQ-m32-b4-ef30 (query)                            2_303.99       243.81     2_547.80       0.9805          1.0003            1.0000        24.19
HnswSAQ-m32-b4-ef60 (query)                            2_303.99       307.22     2_611.20       0.9862          1.0001            1.0000        24.19
HnswSAQ-m32-b4-ef120 (query)                           2_303.99       379.73     2_683.72       0.9869          1.0001            1.0000        24.19
HnswSAQ-m32-b4 (self)                                  2_303.99    15_172.80    17_476.79       0.9948          1.0001            1.0000        24.19
HnswSAQ-m32-b8-ef15 (query)                            2_386.22       203.67     2_589.89       0.9640          1.0014            1.0000        29.53
HnswSAQ-m32-b8-ef30 (query)                            2_386.22       247.35     2_633.57       0.9891          1.0003            1.0000        29.53
HnswSAQ-m32-b8-ef60 (query)                            2_386.22       312.71     2_698.93       0.9955          1.0001            1.0000        29.53
HnswSAQ-m32-b8-ef120 (query)                           2_386.22       384.78     2_771.00       0.9964          1.0000            1.0000        29.53
HnswSAQ-m32-b8 (self)                                  2_386.22    19_563.92    21_950.14       0.9979          1.0001            1.0000        29.53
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
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       102.92     1_810.65     1_913.57       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        102.92     6_168.42     6_271.34       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             703.00     1_139.69     1_842.69       0.9792          1.0001            1.0000        13.77
ExhaustiveSAQ-b2-rf10 (query)                            703.00     1_588.86     2_291.86       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b2-rf20 (query)                            703.00     1_927.19     2_630.19       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b2 (self)                                  703.00     5_155.84     5_858.84       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b4-rf0 (query)                             699.80     1_019.56     1_719.36       0.9794          1.0000            1.0000        14.75
ExhaustiveSAQ-b4-rf10 (query)                            699.80     1_464.06     2_163.86       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b4-rf20 (query)                            699.80     1_830.72     2_530.53       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b4 (self)                                  699.80     4_764.84     5_464.64       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b8-rf0 (query)                             813.34     1_555.24     2_368.58       0.9833          1.0000            1.0000        26.39
ExhaustiveSAQ-b8-rf10 (query)                            813.34     2_225.89     3_039.23       1.0000          1.0000            1.0000        26.39
ExhaustiveSAQ-b8-rf20 (query)                            813.34     2_823.91     3_637.25       1.0000          1.0000            1.0000        26.39
ExhaustiveSAQ-b8 (self)                                  813.34     7_282.13     8_095.47       1.0000          1.0000            1.0000        26.39
IVF-SAQ-nl223-b2-np11-rf0 (query)                        974.43       413.17     1_387.60       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np11-rf10 (query)                       974.43       611.61     1_586.04       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np11-rf20 (query)                       974.43       770.90     1_745.32       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf0 (query)                        974.43       414.20     1_388.63       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf10 (query)                       974.43       612.52     1_586.95       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf20 (query)                       974.43       754.24     1_728.67       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf0 (query)                        974.43       409.53     1_383.96       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf10 (query)                       974.43       602.98     1_577.41       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf20 (query)                       974.43       755.39     1_729.82       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2 (self)                                  974.43     1_934.57     2_909.00       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b4-np11-rf0 (query)                        974.31       377.55     1_351.86       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np11-rf10 (query)                       974.31       566.03     1_540.34       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np11-rf20 (query)                       974.31       743.45     1_717.76       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf0 (query)                        974.31       381.03     1_355.34       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf10 (query)                       974.31       567.91     1_542.22       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf20 (query)                       974.31       724.75     1_699.06       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf0 (query)                        974.31       384.60     1_358.91       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf10 (query)                       974.31       576.31     1_550.62       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf20 (query)                       974.31       745.39     1_719.70       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4 (self)                                  974.31     1_818.47     2_792.78       0.9973          1.0001            1.0000        16.79
IVF-SAQ-nl223-b8-np11-rf0 (query)                      1_104.90       430.57     1_535.46       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np11-rf10 (query)                     1_104.90       748.38     1_853.28       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np11-rf20 (query)                     1_104.90       938.58     2_043.48       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf0 (query)                      1_104.90       436.22     1_541.12       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf10 (query)                     1_104.90       723.74     1_828.64       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf20 (query)                     1_104.90       938.06     2_042.95       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf0 (query)                      1_104.90       445.25     1_550.15       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf10 (query)                     1_104.90       727.02     1_831.91       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf20 (query)                     1_104.90       947.21     2_052.11       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8 (self)                                1_104.90     2_328.84     3_433.74       0.9973          1.0001            1.0000        29.08
HnswSAQ-m16-b2-ef15 (query)                            3_094.53       184.07     3_278.60       0.9031          1.0063            1.0010        19.19
HnswSAQ-m16-b2-ef30 (query)                            3_094.53       204.97     3_299.50       0.9540          1.0024            1.0000        19.19
HnswSAQ-m16-b2-ef60 (query)                            3_094.53       246.20     3_340.73       0.9782          1.0007            1.0000        19.19
HnswSAQ-m16-b2-ef120 (query)                           3_094.53       301.31     3_395.84       0.9847          1.0004            1.0000        19.19
HnswSAQ-m16-b2 (self)                                  3_094.53     7_230.73    10_325.26       0.9874          1.0007            1.0000        19.19
HnswSAQ-m16-b4-ef15 (query)                            3_134.85       187.71     3_322.56       0.8607        182.4300            1.0012        20.56
HnswSAQ-m16-b4-ef30 (query)                            3_134.85       205.05     3_339.90       0.9132        180.7167            1.0000        20.56
HnswSAQ-m16-b4-ef60 (query)                            3_134.85       246.62     3_381.47       0.9660         66.4059            1.0000        20.56
HnswSAQ-m16-b4-ef120 (query)                           3_134.85       326.54     3_461.39       0.9850          1.0003            1.0000        20.56
HnswSAQ-m16-b4 (self)                                  3_134.85     8_380.05    11_514.89       0.9764         73.2610            1.0000        20.56
HnswSAQ-m16-b8-ef15 (query)                            3_424.63       322.28     3_746.91       0.9058          1.0410            1.0010        34.38
HnswSAQ-m16-b8-ef30 (query)                            3_424.63       378.55     3_803.18       0.9612          1.0358            1.0000        34.38
HnswSAQ-m16-b8-ef60 (query)                            3_424.63       464.56     3_889.19       0.9882          1.0007            1.0000        34.38
HnswSAQ-m16-b8-ef120 (query)                           3_424.63       572.72     3_997.34       0.9956          1.0003            1.0000        34.38
HnswSAQ-m16-b8 (self)                                  3_424.63    24_881.08    28_305.71       0.9905          1.0006            1.0000        34.38
HnswSAQ-m32-b2-ef15 (query)                            3_136.78       202.52     3_339.30       0.9464          2.4789            1.0000        25.30
HnswSAQ-m32-b2-ef30 (query)                            3_136.78       227.85     3_364.63       0.9750          1.1193            1.0000        25.30
HnswSAQ-m32-b2-ef60 (query)                            3_136.78       269.47     3_406.25       0.9844          1.0002            1.0000        25.30
HnswSAQ-m32-b2-ef120 (query)                           3_136.78       325.90     3_462.69       0.9860          1.0001            1.0000        25.30
HnswSAQ-m32-b2 (self)                                  3_136.78     9_664.13    12_800.91       0.9937          1.0002            1.0000        25.30
HnswSAQ-m32-b4-ef15 (query)                            3_099.61       200.31     3_299.92       0.9478          1.0025            1.0000        26.66
HnswSAQ-m32-b4-ef30 (query)                            3_099.61       225.48     3_325.10       0.9758          1.0006            1.0000        26.66
HnswSAQ-m32-b4-ef60 (query)                            3_099.61       267.99     3_367.61       0.9846          1.0002            1.0000        26.66
HnswSAQ-m32-b4-ef120 (query)                           3_099.61       319.88     3_419.50       0.9862          1.0001            1.0000        26.66
HnswSAQ-m32-b4 (self)                                  3_099.61    10_320.00    13_419.62       0.9949          1.0002            1.0000        26.66
HnswSAQ-m32-b8-ef15 (query)                            3_473.95       388.72     3_862.67       0.9519          1.0033            1.0000        40.48
HnswSAQ-m32-b8-ef30 (query)                            3_473.95       449.51     3_923.46       0.9842          1.0007            1.0000        40.48
HnswSAQ-m32-b8-ef60 (query)                            3_473.95       545.12     4_019.08       0.9948          1.0002            1.0000        40.48
HnswSAQ-m32-b8-ef120 (query)                           3_473.95       628.73     4_102.68       0.9967          1.0001            1.0000        40.48
HnswSAQ-m32-b8 (self)                                  3_473.95    31_551.99    35_025.94       0.9968          1.0002            1.0000        40.48
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.89       701.35       734.25       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.89     2_362.54     2_395.43       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             115.85       512.35       628.21       0.9940          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf10 (query)                            115.85       794.69       910.54       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf20 (query)                            115.85     1_057.42     1_173.27       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2 (self)                                  115.85     2_652.00     2_767.85       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b4-rf0 (query)                             119.02       700.54       819.56       0.9992          1.0000            1.0000         7.28
ExhaustiveSAQ-b4-rf10 (query)                            119.02     1_112.53     1_231.55       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b4-rf20 (query)                            119.02     1_447.31     1_566.33       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b4 (self)                                  119.02     3_676.30     3_795.32       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b8-rf0 (query)                             126.52       719.11       845.63       0.9998          1.0000            1.0000        13.38
ExhaustiveSAQ-b8-rf10 (query)                            126.52     1_269.70     1_396.22       1.0000          1.0000            1.0000        13.38
ExhaustiveSAQ-b8-rf20 (query)                            126.52     1_694.34     1_820.86       1.0000          1.0000            1.0000        13.38
ExhaustiveSAQ-b8 (self)                                  126.52     4_219.05     4_345.57       1.0000          1.0000            1.0000        13.38
IVF-SAQ-nl223-b2-np11-rf0 (query)                        218.15       106.81       324.97       0.9967          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       218.15       230.31       448.46       0.9995          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       218.15       327.90       546.05       0.9995          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        218.15       106.01       324.16       0.9970          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       218.15       243.70       461.86       0.9999          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       218.15       336.07       554.22       0.9999          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        218.15       125.13       343.29       0.9971          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       218.15       280.56       498.72       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       218.15       381.55       599.70       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  218.15       774.95       993.10       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        229.62       123.76       353.38       0.9988          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf10 (query)                       229.62       269.46       499.08       0.9995          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf20 (query)                       229.62       392.84       622.46       0.9995          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf0 (query)                        229.62       128.40       358.02       0.9992          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf10 (query)                       229.62       333.29       562.91       0.9999          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf20 (query)                       229.62       408.98       638.59       0.9999          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf0 (query)                        229.62       153.26       382.88       0.9993          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf10 (query)                       229.62       296.09       525.70       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf20 (query)                       229.62       422.31       651.93       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4 (self)                                  229.62       955.00     1_184.61       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b8-np11-rf0 (query)                        240.05       123.29       363.33       0.9994          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf10 (query)                       240.05       302.41       542.45       0.9995          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf20 (query)                       240.05       435.24       675.28       0.9995          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf0 (query)                        240.05       128.12       368.16       0.9998          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf10 (query)                       240.05       315.20       555.25       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf20 (query)                       240.05       461.30       701.35       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf0 (query)                        240.05       147.80       387.85       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf10 (query)                       240.05       338.70       578.74       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf20 (query)                       240.05       487.02       727.07       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8 (self)                                  240.05     1_140.95     1_381.00       1.0000          1.0000            1.0000        14.92
HnswSAQ-m16-b2-ef15 (query)                            1_148.31        42.88     1_191.19       0.9940          1.0026            1.0000        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_148.31        51.74     1_200.05       0.9965          1.0017            1.0000        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_148.31        69.64     1_217.95       0.9968          1.0011            1.0000        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_148.31       103.01     1_251.33       0.9969          1.0008            1.0000        11.15
HnswSAQ-m16-b2 (self)                                  1_148.31     1_729.20     2_877.52       0.9958          1.0017            1.0000        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_125.23        65.89     1_191.12       0.9940          1.0174            1.0000        14.33
HnswSAQ-m16-b4-ef30 (query)                            1_125.23        79.01     1_204.24       0.9971          1.0139            1.0000        14.33
HnswSAQ-m16-b4-ef60 (query)                            1_125.23       105.33     1_230.56       0.9981          1.0064            1.0000        14.33
HnswSAQ-m16-b4-ef120 (query)                           1_125.23       155.03     1_280.26       0.9988          1.0029            1.0000        14.33
HnswSAQ-m16-b4 (self)                                  1_125.23     4_218.25     5_343.48       0.9976          1.0073            1.0000        14.33
HnswSAQ-m16-b8-ef15 (query)                            1_144.65        68.34     1_212.99       0.9958          1.0074            1.0000        20.44
HnswSAQ-m16-b8-ef30 (query)                            1_144.65        85.74     1_230.39       0.9985          1.0057            1.0000        20.44
HnswSAQ-m16-b8-ef60 (query)                            1_144.65       117.99     1_262.64       0.9992          1.0032            1.0000        20.44
HnswSAQ-m16-b8-ef120 (query)                           1_144.65       178.25     1_322.90       0.9995          1.0011            1.0000        20.44
HnswSAQ-m16-b8 (self)                                  1_144.65     6_183.04     7_327.69       0.9991          1.0034            1.0000        20.44
HnswSAQ-m32-b2-ef15 (query)                            1_162.82        46.62     1_209.44       0.9949          1.0037            1.0000        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_162.82        55.70     1_218.52       0.9965          1.0033            1.0000        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_162.82        74.86     1_237.68       0.9968          1.0021            1.0000        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_162.82       108.38     1_271.19       0.9970          1.0008            1.0000        17.25
HnswSAQ-m32-b2 (self)                                  1_162.82     1_942.57     3_105.38       0.9962          1.0014            1.0000        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_185.04        69.05     1_254.09       0.9968          1.0038            1.0000        20.44
HnswSAQ-m32-b4-ef30 (query)                            1_185.04        84.60     1_269.64       0.9987          1.0032            1.0000        20.44
HnswSAQ-m32-b4-ef60 (query)                            1_185.04       116.71     1_301.76       0.9991          1.0018            1.0000        20.44
HnswSAQ-m32-b4-ef120 (query)                           1_185.04       184.75     1_369.79       0.9992          1.0014            1.0000        20.44
HnswSAQ-m32-b4 (self)                                  1_185.04     4_866.25     6_051.29       0.9984          1.0029            1.0000        20.44
HnswSAQ-m32-b8-ef15 (query)                            1_190.71        76.80     1_267.51       0.9973          1.0046            1.0000        26.54
HnswSAQ-m32-b8-ef30 (query)                            1_190.71        95.15     1_285.86       0.9991          1.0038            1.0000        26.54
HnswSAQ-m32-b8-ef60 (query)                            1_190.71       128.57     1_319.27       0.9994          1.0028            1.0000        26.54
HnswSAQ-m32-b8-ef120 (query)                           1_190.71       187.41     1_378.12       0.9998          1.0005            1.0000        26.54
HnswSAQ-m32-b8 (self)                                  1_190.71     7_152.53     8_343.23       0.9991          1.0037            1.0000        26.54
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
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.58     1_297.91     1_365.49       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.58     4_372.99     4_440.57       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             329.57       841.49     1_171.06       0.9992          1.0000            1.0000         8.72
ExhaustiveSAQ-b2-rf10 (query)                            329.57     1_434.81     1_764.37       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b2-rf20 (query)                            329.57     1_584.60     1_914.17       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b2 (self)                                  329.57     4_054.00     4_383.57       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b4-rf0 (query)                             364.71     1_015.79     1_380.49       0.9996          1.0000            1.0000        14.57
ExhaustiveSAQ-b4-rf10 (query)                            364.71     1_794.31     2_159.02       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b4-rf20 (query)                            364.71     2_324.40     2_689.11       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b4 (self)                                  364.71     5_822.53     6_187.24       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b8-rf0 (query)                             396.78       919.98     1_316.76       0.9997          1.0000            1.0000        26.58
ExhaustiveSAQ-b8-rf10 (query)                            396.78     1_690.54     2_087.32       1.0000          1.0000            1.0000        26.58
ExhaustiveSAQ-b8-rf20 (query)                            396.78     2_282.85     2_679.63       1.0000          1.0000            1.0000        26.58
ExhaustiveSAQ-b8 (self)                                  396.78     5_517.60     5_914.38       1.0000          1.0000            1.0000        26.58
IVF-SAQ-nl223-b2-np11-rf0 (query)                        490.20       217.08       707.27       0.9989          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf10 (query)                       490.20       380.34       870.53       0.9997          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf20 (query)                       490.20       520.30     1_010.49       0.9997          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf0 (query)                        490.20       213.07       703.26       0.9991          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf10 (query)                       490.20       383.55       873.75       0.9999          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf20 (query)                       490.20       577.77     1_067.97       0.9999          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf0 (query)                        490.20       235.44       725.64       0.9992          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf10 (query)                       490.20       396.04       886.23       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf20 (query)                       490.20       552.86     1_043.05       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2 (self)                                  490.20     1_278.41     1_768.61       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b4-np11-rf0 (query)                        544.77       237.50       782.26       0.9994          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf10 (query)                       544.77       493.95     1_038.72       0.9997          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf20 (query)                       544.77       651.61     1_196.38       0.9997          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf0 (query)                        544.77       242.39       787.16       0.9996          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf10 (query)                       544.77       474.05     1_018.82       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf20 (query)                       544.77       675.86     1_220.63       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf0 (query)                        544.77       255.83       800.60       0.9997          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf10 (query)                       544.77       490.80     1_035.57       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf20 (query)                       544.77       717.01     1_261.78       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4 (self)                                  544.77     1_586.93     2_131.69       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b8-np11-rf0 (query)                        583.06       235.11       818.17       0.9996          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf10 (query)                       583.06       472.50     1_055.56       0.9997          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf20 (query)                       583.06       677.83     1_260.88       0.9997          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf0 (query)                        583.06       241.45       824.50       0.9998          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf10 (query)                       583.06       480.24     1_063.30       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf20 (query)                       583.06       704.13     1_287.19       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf0 (query)                        583.06       251.75       834.81       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf10 (query)                       583.06       516.82     1_099.88       1.0000          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf20 (query)                       583.06       719.46     1_302.52       1.0000          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8 (self)                                  583.06     1_599.89     2_182.95       1.0000          1.0000            1.0000        28.70
HnswSAQ-m16-b2-ef15 (query)                            2_077.90       104.20     2_182.10       0.9898          1.0782            1.0000        15.16
HnswSAQ-m16-b2-ef30 (query)                            2_077.90       113.39     2_191.29       0.9936          1.0568            1.0000        15.16
HnswSAQ-m16-b2-ef60 (query)                            2_077.90       136.18     2_214.08       0.9952          1.0406            1.0000        15.16
HnswSAQ-m16-b2-ef120 (query)                           2_077.90       177.95     2_255.85       0.9968          1.0187            1.0000        15.16
HnswSAQ-m16-b2 (self)                                  2_077.90     3_379.20     5_457.10       0.9947          1.0398            1.0000        15.16
HnswSAQ-m16-b4-ef15 (query)                            2_213.37       136.31     2_349.68       0.9920          1.0596            1.0000        21.72
HnswSAQ-m16-b4-ef30 (query)                            2_213.37       151.31     2_364.68       0.9956          1.0406            1.0000        21.72
HnswSAQ-m16-b4-ef60 (query)                            2_213.37       187.78     2_401.15       0.9965          1.0277            1.0000        21.72
HnswSAQ-m16-b4-ef120 (query)                           2_213.37       249.35     2_462.71       0.9979          1.0123            1.0000        21.72
HnswSAQ-m16-b4 (self)                                  2_213.37     7_630.16     9_843.53       0.9962          1.0312            1.0000        21.72
HnswSAQ-m16-b8-ef15 (query)                            2_213.13       158.29     2_371.42       0.9922          1.0674            1.0000        34.11
HnswSAQ-m16-b8-ef30 (query)                            2_213.13       175.08     2_388.21       0.9958          1.0443            1.0000        34.11
HnswSAQ-m16-b8-ef60 (query)                            2_213.13       213.22     2_426.34       0.9974          1.0273            1.0000        34.11
HnswSAQ-m16-b8-ef120 (query)                           2_213.13       279.98     2_493.11       0.9985          1.0142            1.0000        34.11
HnswSAQ-m16-b8 (self)                                  2_213.13    10_908.13    13_121.25       0.9975          1.0231            1.0000        34.11
HnswSAQ-m32-b2-ef15 (query)                            2_160.09       107.74     2_267.83       0.9973          1.0015            1.0000        21.27
HnswSAQ-m32-b2-ef30 (query)                            2_160.09       119.75     2_279.84       0.9988          1.0014            1.0000        21.27
HnswSAQ-m32-b2-ef60 (query)                            2_160.09       143.23     2_303.32       0.9990          1.0008            1.0000        21.27
HnswSAQ-m32-b2-ef120 (query)                           2_160.09       191.71     2_351.80       0.9991          1.0002            1.0000        21.27
HnswSAQ-m32-b2 (self)                                  2_160.09     3_825.87     5_985.96       0.9987          1.0005            1.0000        21.27
HnswSAQ-m32-b4-ef15 (query)                            2_272.15       142.80     2_414.95       0.9978          1.0014            1.0000        27.82
HnswSAQ-m32-b4-ef30 (query)                            2_272.15       163.26     2_435.41       0.9995          1.0012            1.0000        27.82
HnswSAQ-m32-b4-ef60 (query)                            2_272.15       198.99     2_471.14       0.9997          1.0000            1.0000        27.82
HnswSAQ-m32-b4-ef120 (query)                           2_272.15       264.69     2_536.84       0.9997          1.0000            1.0000        27.82
HnswSAQ-m32-b4 (self)                                  2_272.15     8_481.52    10_753.67       0.9994          1.0006            1.0000        27.82
HnswSAQ-m32-b8-ef15 (query)                            2_294.38       169.51     2_463.89       0.9981          1.0003            1.0000        40.21
HnswSAQ-m32-b8-ef30 (query)                            2_294.38       187.63     2_482.02       0.9998          1.0001            1.0000        40.21
HnswSAQ-m32-b8-ef60 (query)                            2_294.38       227.02     2_521.40       0.9999          1.0000            1.0000        40.21
HnswSAQ-m32-b8-ef120 (query)                           2_294.38       298.76     2_593.15       0.9999          1.0000            1.0000        40.21
HnswSAQ-m32-b8 (self)                                  2_294.38    12_498.40    14_792.79       0.9998          1.0003            1.0000        40.21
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
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.10     1_867.44     1_968.54       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.10     6_392.77     6_493.87       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             738.37     1_092.43     1_830.80       0.9991          1.0000            1.0000        14.15
ExhaustiveSAQ-b2-rf10 (query)                            738.37     1_708.88     2_447.25       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b2-rf20 (query)                            738.37     2_165.25     2_903.62       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b2 (self)                                  738.37     5_616.78     6_355.15       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b4-rf0 (query)                             875.72     1_148.77     2_024.49       0.9996          1.0000            1.0000        22.86
ExhaustiveSAQ-b4-rf10 (query)                            875.72     1_972.87     2_848.59       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b4-rf20 (query)                            875.72     2_616.90     3_492.62       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b4 (self)                                  875.72     6_509.07     7_384.79       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b8-rf0 (query)                             719.92     1_301.15     2_021.08       0.9998          1.0000            1.0000        40.61
ExhaustiveSAQ-b8-rf10 (query)                            719.92     2_331.23     3_051.15       1.0000          1.0000            1.0000        40.61
ExhaustiveSAQ-b8-rf20 (query)                            719.92     3_114.56     3_834.49       1.0000          1.0000            1.0000        40.61
ExhaustiveSAQ-b8 (self)                                  719.92     7_704.12     8_424.04       1.0000          1.0000            1.0000        40.61
IVF-SAQ-nl223-b2-np11-rf0 (query)                      1_016.72       389.49     1_406.22       0.9991          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf10 (query)                     1_016.72       593.44     1_610.16       0.9999          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf20 (query)                     1_016.72       777.29     1_794.02       0.9999          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf0 (query)                      1_016.72       383.14     1_399.86       0.9992          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf10 (query)                     1_016.72       600.64     1_617.36       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf20 (query)                     1_016.72       786.29     1_803.01       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf0 (query)                      1_016.72       404.99     1_421.72       0.9992          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf10 (query)                     1_016.72       609.74     1_626.46       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf20 (query)                     1_016.72       808.48     1_825.21       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2 (self)                                1_016.72     1_956.63     2_973.35       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b4-np11-rf0 (query)                      1_154.81       394.78     1_549.60       0.9996          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf10 (query)                     1_154.81       660.43     1_815.24       0.9999          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf20 (query)                     1_154.81       870.86     2_025.67       0.9999          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf0 (query)                      1_154.81       393.82     1_548.63       0.9997          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf10 (query)                     1_154.81       668.83     1_823.64       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf20 (query)                     1_154.81       890.33     2_045.14       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf0 (query)                      1_154.81       412.91     1_567.72       0.9997          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf10 (query)                     1_154.81       675.21     1_830.02       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf20 (query)                     1_154.81       907.09     2_061.90       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4 (self)                                1_154.81     2_173.82     3_328.63       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b8-np11-rf0 (query)                        998.29       408.56     1_406.85       0.9998          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np11-rf10 (query)                       998.29       702.80     1_701.09       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np11-rf20 (query)                       998.29       937.71     1_936.00       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf0 (query)                        998.29       409.07     1_407.36       0.9998          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf10 (query)                       998.29       724.12     1_722.41       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf20 (query)                       998.29       959.93     1_958.22       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf0 (query)                        998.29       419.78     1_418.07       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf10 (query)                       998.29       728.56     1_726.85       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf20 (query)                       998.29       989.20     1_987.50       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8 (self)                                  998.29     2_355.48     3_353.77       1.0000          1.0000            1.0000        43.68
HnswSAQ-m16-b2-ef15 (query)                            3_079.49       253.52     3_333.01       0.9956          1.0098            1.0000        21.68
HnswSAQ-m16-b2-ef30 (query)                            3_079.49       285.23     3_364.71       0.9979          1.0094            1.0000        21.68
HnswSAQ-m16-b2-ef60 (query)                            3_079.49       317.03     3_396.52       0.9982          1.0074            1.0000        21.68
HnswSAQ-m16-b2-ef120 (query)                           3_079.49       378.15     3_457.63       0.9982          1.0060            1.0000        21.68
HnswSAQ-m16-b2 (self)                                  3_079.49     7_703.40    10_782.89       0.9976          1.0090            1.0000        21.68
HnswSAQ-m16-b4-ef15 (query)                            3_243.24       278.68     3_521.92       0.9968          1.0031            1.0000        30.85
HnswSAQ-m16-b4-ef30 (query)                            3_243.24       296.46     3_539.70       0.9992          1.0027            1.0000        30.85
HnswSAQ-m16-b4-ef60 (query)                            3_243.24       333.82     3_577.06       0.9993          1.0026            1.0000        30.85
HnswSAQ-m16-b4-ef120 (query)                           3_243.24       405.21     3_648.46       0.9993          1.0025            1.0000        30.85
HnswSAQ-m16-b4 (self)                                  3_243.24    10_884.37    14_127.62       0.9993          1.0025            1.0000        30.85
HnswSAQ-m16-b8-ef15 (query)                            3_050.83       256.99     3_307.82       0.9960          1.0144            1.0000        48.22
HnswSAQ-m16-b8-ef30 (query)                            3_050.83       278.77     3_329.61       0.9985          1.0118            1.0000        48.22
HnswSAQ-m16-b8-ef60 (query)                            3_050.83       326.70     3_377.53       0.9988          1.0104            1.0000        48.22
HnswSAQ-m16-b8-ef120 (query)                           3_050.83       412.86     3_463.69       0.9990          1.0082            1.0000        48.22
HnswSAQ-m16-b8 (self)                                  3_050.83    15_004.79    18_055.62       0.9992          1.0059            1.0000        48.22
HnswSAQ-m32-b2-ef15 (query)                            3_347.86       275.99     3_623.86       0.9976          1.0002            1.0000        27.79
HnswSAQ-m32-b2-ef30 (query)                            3_347.86       303.63     3_651.49       0.9992          1.0000            1.0000        27.79
HnswSAQ-m32-b2-ef60 (query)                            3_347.86       339.20     3_687.07       0.9992          1.0000            1.0000        27.79
HnswSAQ-m32-b2-ef120 (query)                           3_347.86       398.12     3_745.98       0.9992          1.0000            1.0000        27.79
HnswSAQ-m32-b2 (self)                                  3_347.86     8_891.68    12_239.54       0.9987          1.0001            1.0000        27.79
HnswSAQ-m32-b4-ef15 (query)                            3_348.30       294.98     3_643.27       0.9976          1.0011            1.0000        36.95
HnswSAQ-m32-b4-ef30 (query)                            3_348.30       310.77     3_659.07       0.9994          1.0010            1.0000        36.95
HnswSAQ-m32-b4-ef60 (query)                            3_348.30       356.97     3_705.27       0.9996          1.0010            1.0000        36.95
HnswSAQ-m32-b4-ef120 (query)                           3_348.30       429.41     3_777.70       0.9996          1.0009            1.0000        36.95
HnswSAQ-m32-b4 (self)                                  3_348.30    12_691.61    16_039.91       0.9996          1.0004            1.0000        36.95
HnswSAQ-m32-b8-ef15 (query)                            3_283.75       276.28     3_560.03       0.9979          1.0011            1.0000        54.32
HnswSAQ-m32-b8-ef30 (query)                            3_283.75       299.25     3_583.00       0.9996          1.0009            1.0000        54.32
HnswSAQ-m32-b8-ef60 (query)                            3_283.75       349.45     3_633.20       0.9997          1.0008            1.0000        54.32
HnswSAQ-m32-b8-ef120 (query)                           3_283.75       440.37     3_724.13       0.9997          1.0007            1.0000        54.32
HnswSAQ-m32-b8 (self)                                  3_283.75    17_423.79    20_707.54       0.9998          1.0004            1.0000        54.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>


### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
