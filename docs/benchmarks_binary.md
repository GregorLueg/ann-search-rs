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
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.53       695.22       727.74       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.53     2_248.34     2_280.86       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 91.13       238.24       329.38       0.1199          1.4617            1.4199         1.78
ExhaustiveBinary-256-random-rf10 (query)                  91.13       340.32       431.46       0.3411          1.0941            1.0814         1.78
ExhaustiveBinary-256-random-rf20 (query)                  91.13       441.17       532.31       0.4467          1.0571            1.0475         1.78
ExhaustiveBinary-256-random (self)                        91.13     1_106.04     1_197.17       0.3454          1.0895            1.0798         1.78
ExhaustiveBinary-256-pca_no_rr (query)                   134.12       237.11       371.23       0.1153          1.4748            1.4212         1.78
ExhaustiveBinary-256-pca-rf10 (query)                    134.12       337.56       471.68       0.3323          1.1029            1.0834         1.78
ExhaustiveBinary-256-pca-rf20 (query)                    134.12       440.61       574.73       0.4387          1.0631            1.0485         1.78
ExhaustiveBinary-256-pca (self)                          134.12     1_102.43     1_236.55       0.3391          1.0957            1.0813         1.78
ExhaustiveBinary-512-random_no_rr (query)                112.44       345.50       457.93       0.1588          1.3547            1.3300         3.55
ExhaustiveBinary-512-random-rf10 (query)                 112.44       464.54       576.98       0.3786          1.0692            1.0677         3.55
ExhaustiveBinary-512-random-rf20 (query)                 112.44       563.28       675.72       0.4874          1.0424            1.0395         3.55
ExhaustiveBinary-512-random (self)                       112.44     1_500.80     1_613.24       0.3805          1.0675            1.0675         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   144.32       349.18       493.50       0.1564          1.3535            1.3265         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    144.32       457.64       601.96       0.3789          1.0710            1.0663         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    144.32       575.37       719.69       0.4903          1.0433            1.0387         3.55
ExhaustiveBinary-512-pca (self)                          144.32     1_487.31     1_631.63       0.3823          1.0678            1.0665         3.55
ExhaustiveBinary-1024-random_no_rr (query)               139.32       497.48       636.80       0.1929          1.2764            1.2696         7.10
ExhaustiveBinary-1024-random-rf10 (query)                139.32       614.48       753.80       0.4214          1.0550            1.0552         7.10
ExhaustiveBinary-1024-random-rf20 (query)                139.32       724.66       863.98       0.5434          1.0327            1.0308         7.10
ExhaustiveBinary-1024-random (self)                      139.32     2_007.83     2_147.15       0.4232          1.0547            1.0552         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  178.60       513.45       692.05       0.1921          1.2733            1.2652         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   178.60       611.29       789.89       0.4226          1.0546            1.0544         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   178.60       731.61       910.20       0.5443          1.0326            1.0305         7.10
ExhaustiveBinary-1024-pca (self)                         178.60     2_009.93     2_188.53       0.4236          1.0546            1.0548         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   41.41       418.90       460.31       0.1211          1.4987            1.4523         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    41.41       451.82       493.23       0.3284          1.1039            1.0884         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    41.41       678.65       720.06       0.4385          1.0624            1.0494         1.53
ExhaustiveBinary-256-sign (self)                          41.41     1_487.95     1_529.36       0.3334          1.0988            1.0859         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              236.93        49.18       286.10       0.1295          1.4040            1.3634         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             236.93        59.85       296.78       0.1295          1.4040            1.3634         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             236.93        56.21       293.13       0.1295          1.4040            1.3634         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             236.93        98.24       335.17       0.3669          1.0780            1.0703         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             236.93       147.19       384.12       0.4763          1.0477            1.0412         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            236.93        96.70       333.62       0.3669          1.0780            1.0703         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            236.93       147.48       384.41       0.4763          1.0477            1.0412         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            236.93        97.47       334.40       0.3669          1.0780            1.0703         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            236.93       151.15       388.08       0.4763          1.0477            1.0412         1.93
IVF-Binary-256-nl158-random (self)                       236.93       209.64       446.57       0.3716          1.0736            1.0691         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             170.63        49.15       219.79       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             170.63        45.69       216.32       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             170.63        48.01       218.64       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            170.63        98.38       269.01       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            170.63       147.66       318.29       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            170.63        95.57       266.20       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            170.63       150.00       320.63       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            170.63       100.79       271.42       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            170.63       151.28       321.92       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-random (self)                       170.63       216.26       386.90       0.3927          1.0646            1.0619         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             221.72        47.80       269.52       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             221.72        48.44       270.16       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             221.72        51.06       272.78       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            221.72        99.56       321.28       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            221.72       149.08       370.80       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            221.72        98.00       319.71       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            221.72       150.87       372.59       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            221.72       101.00       322.71       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            221.72       152.97       374.69       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-random (self)                       221.72       230.55       452.27       0.4082          1.0595            1.0572         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 270.92        40.42       311.33       0.1257          1.4100            1.3677         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                270.92        41.72       312.63       0.1257          1.4100            1.3677         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                270.92        43.82       314.73       0.1257          1.4100            1.3677         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                270.92        91.14       362.06       0.3611          1.0855            1.0711         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                270.92       143.57       414.49       0.4750          1.0512            1.0412         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               270.92        92.10       363.02       0.3611          1.0855            1.0711         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               270.92       145.66       416.58       0.4750          1.0512            1.0412         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               270.92        94.36       365.27       0.3611          1.0855            1.0711         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               270.92       147.16       418.08       0.4750          1.0512            1.0412         1.93
IVF-Binary-256-nl158-pca (self)                          270.92       212.17       483.08       0.3675          1.0789            1.0698         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                236.42        43.82       280.23       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                236.42        44.33       280.75       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                236.42        46.98       283.39       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               236.42        94.47       330.89       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               236.42       146.18       382.60       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               236.42        94.94       331.36       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               236.42       146.61       383.03       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               236.42        97.96       334.38       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               236.42       159.79       396.20       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-pca (self)                          236.42       214.91       451.32       0.3882          1.0696            1.0628         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                253.96        48.51       302.47       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                253.96        47.57       301.52       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                253.96        49.69       303.65       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               253.96        98.22       352.18       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               253.96       147.56       401.51       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               253.96        96.52       350.48       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               253.96       148.68       402.64       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               253.96       109.40       363.36       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               253.96       151.42       405.38       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-pca (self)                          253.96       220.21       474.16       0.4073          1.0624            1.0573         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              286.72        58.25       344.98       0.1648          1.3234            1.3029         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             286.72        62.83       349.55       0.1648          1.3234            1.3029         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             286.72        64.70       351.42       0.1648          1.3234            1.3029         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             286.72       114.44       401.17       0.3925          1.0635            1.0625         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             286.72       168.44       455.16       0.5048          1.0390            1.0365         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            286.72       119.42       406.14       0.3925          1.0635            1.0625         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            286.72       177.74       464.47       0.5048          1.0390            1.0365         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            286.72       118.58       405.30       0.3925          1.0635            1.0625         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            286.72       173.79       460.52       0.5048          1.0390            1.0365         3.71
IVF-Binary-512-nl158-random (self)                       286.72       290.81       577.53       0.3950          1.0620            1.0624         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             236.22        62.36       298.58       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             236.22        63.96       300.18       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             236.22        67.99       304.21       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            236.22       121.24       357.46       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            236.22       170.03       406.25       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            236.22       117.12       353.34       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            236.22       172.86       409.08       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            236.22       120.65       356.87       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            236.22       174.41       410.63       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-random (self)                       236.22       294.62       530.84       0.4038          1.0593            1.0592         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             251.98        67.86       319.84       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             251.98        70.56       322.54       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             251.98        71.55       323.54       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            251.98       131.36       383.35       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            251.98       171.52       423.50       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            251.98       127.88       379.87       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            251.98       175.14       427.13       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            251.98       122.25       374.23       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            251.98       180.08       432.07       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-random (self)                       251.98       311.22       563.20       0.4103          1.0578            1.0576         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 285.87        58.21       344.08       0.1636          1.3225            1.2970         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                285.87        61.69       347.56       0.1636          1.3225            1.2970         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                285.87        64.24       350.11       0.1636          1.3225            1.2970         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                285.87       112.50       398.37       0.3947          1.0651            1.0609         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                285.87       171.22       457.09       0.5095          1.0396            1.0354         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               285.87       115.41       401.28       0.3947          1.0651            1.0609         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               285.87       171.16       457.03       0.5095          1.0396            1.0354         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               285.87       123.78       409.65       0.3947          1.0651            1.0609         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               285.87       173.93       459.80       0.5095          1.0396            1.0354         3.71
IVF-Binary-512-nl158-pca (self)                          285.87       289.27       575.14       0.3976          1.0625            1.0612         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                246.10        62.17       308.27       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                246.10        64.00       310.10       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                246.10        68.05       314.15       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               246.10       118.19       364.29       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               246.10       168.29       414.39       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               246.10       125.10       371.20       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               246.10       173.14       419.24       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               246.10       120.21       366.31       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               246.10       181.56       427.66       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-pca (self)                          246.10       291.72       537.82       0.4068          1.0596            1.0581         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                242.68        68.32       311.00       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                242.68        66.85       309.53       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                242.68        69.90       312.59       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               242.68       127.70       370.39       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               242.68       171.41       414.09       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               242.68       118.49       361.17       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               242.68       172.70       415.38       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               242.68       123.41       366.09       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               242.68       175.46       418.14       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-pca (self)                          242.68       305.50       548.18       0.4141          1.0578            1.0561         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             292.19        93.17       385.36       0.1957          1.2639            1.2577         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            292.19        94.73       386.92       0.1957          1.2639            1.2577         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            292.19        99.03       391.23       0.1957          1.2639            1.2577         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            292.19       148.63       440.82       0.4295          1.0528            1.0529         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            292.19       203.69       495.88       0.5527          1.0314            1.0294         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           292.19       156.20       448.39       0.4295          1.0528            1.0529         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           292.19       208.01       500.20       0.5527          1.0314            1.0294         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           292.19       155.70       447.89       0.4295          1.0528            1.0529         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           292.19       215.40       507.59       0.5527          1.0314            1.0294         7.26
IVF-Binary-1024-nl158-random (self)                      292.19       408.53       700.73       0.4313          1.0525            1.0529         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            229.06        94.35       323.42       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            229.06       100.56       329.62       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            229.06       102.41       331.47       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           229.06       154.17       383.23       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           229.06       206.41       435.47       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           229.06       163.34       392.41       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           229.06       212.62       441.69       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           229.06       157.77       386.84       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           229.06       216.05       445.12       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-random (self)                      229.06       411.82       640.88       0.4356          1.0515            1.0517         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            253.20        96.61       349.81       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            253.20       103.52       356.72       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            253.20       104.84       358.04       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           253.20       154.33       407.53       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           253.20       210.71       463.91       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           253.20       156.07       409.28       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           253.20       212.14       465.34       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           253.20       161.12       414.32       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           253.20       216.68       469.88       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-random (self)                      253.20       424.73       677.93       0.4392          1.0507            1.0509         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                320.27        91.28       411.55       0.1950          1.2612            1.2537         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               320.27        93.38       413.65       0.1950          1.2612            1.2537         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               320.27       100.39       420.66       0.1950          1.2612            1.2537         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               320.27       146.85       467.12       0.4314          1.0521            1.0517         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               320.27       202.64       522.91       0.5548          1.0311            1.0288         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              320.27       160.59       480.86       0.4314          1.0521            1.0517         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              320.27       209.04       529.31       0.5548          1.0311            1.0288         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              320.27       155.99       476.26       0.4314          1.0521            1.0517         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              320.27       213.15       533.42       0.5548          1.0311            1.0288         7.26
IVF-Binary-1024-nl158-pca (self)                         320.27       406.21       726.48       0.4322          1.0522            1.0524         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               260.56        93.79       354.35       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               260.56        96.20       356.76       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               260.56       101.59       362.15       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              260.56       150.48       411.05       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              260.56       212.12       472.68       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              260.56       152.14       412.71       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              260.56       209.02       469.58       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              260.56       157.01       417.57       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              260.56       213.72       474.28       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-pca (self)                         260.56       419.75       680.32       0.4366          1.0511            1.0511         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               288.18        96.38       384.56       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               288.18        97.48       385.66       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               288.18       102.58       390.76       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              288.18       153.17       441.35       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              288.18       208.34       496.52       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              288.18       156.13       444.31       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              288.18       220.13       508.31       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              288.18       158.63       446.81       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              288.18       216.53       504.71       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-pca (self)                         288.18       412.16       700.35       0.4409          1.0502            1.0503         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                213.37       130.31       343.67       0.1215          1.4891            1.4318         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               213.37       137.88       351.24       0.1215          1.4891            1.4318         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               213.37       142.31       355.67       0.1215          1.4891            1.4318         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               213.37       165.36       378.73       0.3438          1.0943            1.0804         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               213.37       282.91       496.28       0.4524          1.0579            1.0456         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              213.37       167.10       380.46       0.3438          1.0943            1.0804         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              213.37       289.59       502.96       0.4524          1.0579            1.0456         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              213.37       175.77       389.14       0.3438          1.0943            1.0804         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              213.37       294.70       508.07       0.4524          1.0579            1.0456         1.68
IVF-Binary-256-nl158-sign (self)                         213.37       448.28       661.65       0.3486          1.0893            1.0789         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               163.44       130.85       294.29       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               163.44       131.69       295.13       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               163.44       137.37       300.81       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              163.44       168.41       331.85       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              163.44       291.96       455.40       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              163.44       184.11       347.55       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              163.44       294.64       458.08       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              163.44       171.92       335.36       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              163.44       295.08       458.52       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-sign (self)                         163.44       454.59       618.03       0.3631          1.0837            1.0727         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               179.51       143.17       322.68       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               179.51       133.76       313.26       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               179.51       135.69       315.20       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              179.51       179.21       358.71       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              179.51       290.09       469.60       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              179.51       170.20       349.71       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              179.51       289.43       468.93       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              179.51       175.66       355.16       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              179.51       294.55       474.05       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-sign (self)                         179.51       454.89       634.39       0.3649          1.0824            1.0718         1.84
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.69     1_346.19     1_415.88       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.69     4_519.58     4_589.27       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                138.98       265.54       404.52       0.1109          1.3512            1.3092         2.03
ExhaustiveBinary-256-random-rf10 (query)                 138.98       387.47       526.45       0.3143          1.0825            1.0613         2.03
ExhaustiveBinary-256-random-rf20 (query)                 138.98       520.78       659.76       0.4100          1.0523            1.0368         2.03
ExhaustiveBinary-256-random (self)                       138.98     1_235.17     1_374.14       0.3161          1.0784            1.0600         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   232.17       265.10       497.27       0.1167          1.3480            1.2981         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    232.17       389.78       621.95       0.3159          1.0791            1.0596         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    232.17       518.67       750.84       0.4121          1.0505            1.0362         2.03
ExhaustiveBinary-256-pca (self)                          232.17     1_231.93     1_464.10       0.3171          1.0782            1.0588         2.03
ExhaustiveBinary-512-random_no_rr (query)                210.97       387.33       598.30       0.1528          1.2601            1.2299         4.05
ExhaustiveBinary-512-random-rf10 (query)                 210.97       527.39       738.36       0.3465          1.0565            1.0514         4.05
ExhaustiveBinary-512-random-rf20 (query)                 210.97       653.11       864.08       0.4452          1.0358            1.0312         4.05
ExhaustiveBinary-512-random (self)                       210.97     1_661.45     1_872.42       0.3476          1.0547            1.0512         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   302.03       379.54       681.57       0.1558          1.2535            1.2254         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    302.03       519.32       821.35       0.3512          1.0523            1.0507         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    302.03       656.99       959.02       0.4484          1.0329            1.0309         4.05
ExhaustiveBinary-512-pca (self)                          302.03     1_668.51     1_970.54       0.3515          1.0522            1.0505         4.05
ExhaustiveBinary-1024-random_no_rr (query)               258.16       578.17       836.33       0.1816          1.2043            1.1936         8.11
ExhaustiveBinary-1024-random-rf10 (query)                258.16       725.06       983.21       0.3747          1.0447            1.0452         8.11
ExhaustiveBinary-1024-random-rf20 (query)                258.16       860.24     1_118.40       0.4789          1.0282            1.0270         8.11
ExhaustiveBinary-1024-random (self)                      258.16     2_358.86     2_617.02       0.3754          1.0447            1.0451         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  355.78       577.33       933.12       0.1832          1.2013            1.1905         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   355.78       721.32     1_077.11       0.3798          1.0434            1.0443         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   355.78       871.48     1_227.26       0.4867          1.0272            1.0261         8.11
ExhaustiveBinary-1024-pca (self)                         355.78     2_379.08     2_734.86       0.3787          1.0436            1.0444         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   84.88       646.12       731.00       0.1518          1.2701            1.2528         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    84.88       704.21       789.09       0.3399          1.0607            1.0535         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    84.88     1_068.29     1_153.17       0.4406          1.0369            1.0319         3.05
ExhaustiveBinary-512-sign (self)                          84.88     2_276.01     2_360.89       0.3409          1.0595            1.0531         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              442.20        76.59       518.79       0.1197          1.3113            1.2724         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             442.20        78.71       520.92       0.1197          1.3113            1.2724         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             442.20        81.86       524.06       0.1197          1.3113            1.2724         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             442.20       157.77       599.97       0.3417          1.0668            1.0524         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             442.20       247.74       689.94       0.4430          1.0412            1.0314         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            442.20       160.66       602.86       0.3417          1.0668            1.0524         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            442.20       258.77       700.97       0.4430          1.0412            1.0314         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            442.20       158.73       600.93       0.3417          1.0668            1.0524         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            442.20       255.64       697.84       0.4430          1.0412            1.0314         2.34
IVF-Binary-256-nl158-random (self)                       442.20       302.60       744.80       0.3436          1.0628            1.0515         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             335.60        71.71       407.30       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             335.60        72.80       408.39       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             335.60        76.03       411.62       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            335.60       161.00       496.59       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            335.60       251.49       587.08       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            335.60       158.71       494.31       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            335.60       253.13       588.72       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            335.60       161.57       497.17       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            335.60       257.50       593.10       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-random (self)                       335.60       312.60       648.19       0.3719          1.0512            1.0446         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             367.22        77.35       444.57       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             367.22        79.67       446.88       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             367.22        81.36       448.57       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            367.22       164.81       532.02       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            367.22       257.13       624.35       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            367.22       165.44       532.66       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            367.22       256.87       624.09       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            367.22       166.58       533.80       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            367.22       262.60       629.82       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-random (self)                       367.22       344.08       711.29       0.3830          1.0473            1.0420         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 529.61        66.27       595.88       0.1256          1.3082            1.2639         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                529.61        68.30       597.91       0.1256          1.3083            1.2639         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                529.61        69.27       598.88       0.1256          1.3083            1.2639         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                529.61       152.87       682.48       0.3406          1.0646            1.0521         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                529.61       248.01       777.62       0.4427          1.0398            1.0314         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               529.61       151.68       681.29       0.3406          1.0646            1.0521         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               529.61       248.84       778.45       0.4427          1.0398            1.0314         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               529.61       155.89       685.50       0.3406          1.0646            1.0521         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               529.61       249.25       778.86       0.4427          1.0398            1.0314         2.34
IVF-Binary-256-nl158-pca (self)                          529.61       306.52       836.13       0.3421          1.0637            1.0516         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                413.17        79.08       492.25       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                413.17        77.48       490.66       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                413.17        86.87       500.04       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               413.17       158.74       571.91       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               413.17       255.10       668.27       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               413.17       159.43       572.60       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               413.17       252.73       665.90       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               413.17       165.55       578.72       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               413.17       255.08       668.25       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-pca (self)                          413.17       321.93       735.10       0.3695          1.0523            1.0446         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                467.39        77.57       544.96       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                467.39        78.89       546.28       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                467.39        82.80       550.19       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               467.39       170.73       638.12       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               467.39       276.52       743.91       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               467.39       163.65       631.04       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               467.39       256.83       724.22       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               467.39       166.40       633.79       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               467.39       259.47       726.86       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-pca (self)                          467.39       349.80       817.19       0.3797          1.0486            1.0422         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              515.51       104.04       619.55       0.1585          1.2385            1.2123         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             515.51       108.73       624.24       0.1585          1.2385            1.2123         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             515.51       111.53       627.04       0.1585          1.2385            1.2123         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             515.51       189.78       705.29       0.3600          1.0509            1.0475         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             515.51       280.91       796.42       0.4602          1.0328            1.0290         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            515.51       197.43       712.94       0.3600          1.0509            1.0475         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            515.51       279.94       795.45       0.4602          1.0328            1.0290         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            515.51       196.78       712.29       0.3600          1.0509            1.0475         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            515.51       291.66       807.17       0.4602          1.0328            1.0290         4.36
IVF-Binary-512-nl158-random (self)                       515.51       428.05       943.56       0.3609          1.0495            1.0474         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             407.40        97.82       505.22       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             407.40       100.17       507.56       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             407.40       103.30       510.70       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            407.40       190.69       598.09       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            407.40       279.97       687.37       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            407.40       188.63       596.02       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            407.40       282.73       690.13       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            407.40       194.76       602.16       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            407.40       284.79       692.19       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-random (self)                       407.40       432.32       839.71       0.3718          1.0466            1.0447         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             451.20       104.80       556.01       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             451.20       106.31       557.51       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             451.20       109.60       560.80       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            451.20       195.10       646.31       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            451.20       285.14       736.34       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            451.20       193.45       644.65       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            451.20       288.47       739.68       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            451.20       196.65       647.85       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            451.20       290.24       741.45       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-random (self)                       451.20       458.33       909.53       0.3752          1.0456            1.0439         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 593.31        91.75       685.06       0.1616          1.2328            1.2085         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                593.31        98.72       692.03       0.1616          1.2328            1.2085         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                593.31        98.88       692.19       0.1616          1.2328            1.2085         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                593.31       183.69       777.00       0.3633          1.0479            1.0472         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                593.31       272.52       865.83       0.4636          1.0303            1.0286         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               593.31       193.01       786.33       0.3633          1.0479            1.0472         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               593.31       287.34       880.65       0.4636          1.0303            1.0286         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               593.31       188.52       781.84       0.3633          1.0479            1.0472         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               593.31       278.78       872.10       0.4636          1.0303            1.0286         4.36
IVF-Binary-512-nl158-pca (self)                          593.31       425.40     1_018.71       0.3635          1.0480            1.0470         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                489.16        97.90       587.06       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                489.16        99.23       588.39       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                489.16       102.87       592.03       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               489.16       187.43       676.59       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               489.16       280.81       769.97       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               489.16       189.11       678.28       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               489.16       281.07       770.23       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               489.16       195.31       684.48       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               489.16       283.40       772.56       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-pca (self)                          489.16       441.22       930.38       0.3737          1.0457            1.0445         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                538.14       105.00       643.15       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                538.14       105.91       644.06       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                538.14       109.45       647.60       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               538.14       196.04       734.18       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               538.14       321.76       859.91       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               538.14       194.05       732.19       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               538.14       303.72       841.86       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               538.14       197.65       735.80       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               538.14       294.33       832.48       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-pca (self)                          538.14       466.41     1_004.55       0.3771          1.0448            1.0438         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             574.17       143.24       717.41       0.1839          1.1956            1.1862         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            574.17       147.02       721.19       0.1839          1.1956            1.1862         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            574.17       153.03       727.19       0.1839          1.1956            1.1862         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            574.17       241.84       816.01       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            574.17       336.40       910.57       0.4874          1.0271            1.0258         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           574.17       248.02       822.18       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           574.17       343.09       917.26       0.4874          1.0271            1.0258         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           574.17       250.82       824.99       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           574.17       348.54       922.71       0.4874          1.0271            1.0258         8.42
IVF-Binary-1024-nl158-random (self)                      574.17       628.46     1_202.63       0.3822          1.0430            1.0433         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            462.61       151.13       613.74       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            462.61       152.03       614.64       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            462.61       156.11       618.71       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           462.61       245.35       707.95       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           462.61       355.23       817.83       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           462.61       245.83       708.44       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           462.61       352.41       815.02       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           462.61       258.07       720.68       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           462.61       369.85       832.45       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-random (self)                      462.61       652.60     1_115.21       0.3883          1.0417            1.0420         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            504.18       158.91       663.09       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            504.18       158.25       662.44       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            504.18       164.38       668.56       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           504.18       254.11       758.30       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           504.18       358.44       862.63       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           504.18       250.67       754.85       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           504.18       355.80       859.98       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           504.18       276.14       780.32       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           504.18       363.31       867.50       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-random (self)                      504.18       672.06     1_176.24       0.3898          1.0413            1.0417         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                660.40       150.34       810.74       0.1854          1.1929            1.1838         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               660.40       149.85       810.25       0.1854          1.1929            1.1838         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               660.40       174.16       834.56       0.1854          1.1929            1.1838         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               660.40       259.96       920.35       0.3869          1.0417            1.0427         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               660.40       370.85     1_031.25       0.4952          1.0260            1.0250         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              660.40       276.90       937.30       0.3869          1.0417            1.0427         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              660.40       360.65     1_021.05       0.4952          1.0260            1.0250         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              660.40       371.80     1_032.19       0.3869          1.0417            1.0427         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              660.40       358.57     1_018.97       0.4952          1.0260            1.0250         8.42
IVF-Binary-1024-nl158-pca (self)                         660.40       654.92     1_315.32       0.3858          1.0418            1.0427         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               594.75       162.37       757.12       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               594.75       152.60       747.35       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               594.75       155.80       750.54       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              594.75       237.02       831.77       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              594.75       337.07       931.82       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              594.75       237.76       832.51       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              594.75       365.42       960.17       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              594.75       247.77       842.51       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              594.75       348.62       943.37       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-pca (self)                         594.75       640.95     1_235.70       0.3913          1.0407            1.0414         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               588.15       158.72       746.87       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               588.15       156.92       745.07       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               588.15       162.12       750.26       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              588.15       254.05       842.20       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              588.15       346.62       934.76       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              588.15       250.95       839.09       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              588.15       345.25       933.39       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              588.15       259.38       847.53       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              588.15       352.64       940.79       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-pca (self)                         588.15       657.16     1_245.30       0.3927          1.0405            1.0411         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                383.86       253.19       637.04       0.1520          1.2666            1.2502         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               383.86       257.54       641.39       0.1520          1.2666            1.2502         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               383.86       256.28       640.13       0.1520          1.2666            1.2502         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               383.86       317.79       701.65       0.3458          1.0574            1.0515         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               383.86       566.58       950.44       0.4446          1.0360            1.0312         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              383.86       316.92       700.77       0.3458          1.0574            1.0515         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              383.86       564.23       948.08       0.4446          1.0360            1.0312         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              383.86       326.91       710.77       0.3458          1.0574            1.0515         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              383.86       567.15       951.00       0.4446          1.0360            1.0312         3.36
IVF-Binary-512-nl158-sign (self)                         383.86       859.61     1_243.46       0.3470          1.0564            1.0511         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               275.32       256.98       532.30       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               275.32       255.63       530.95       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               275.32       260.66       535.98       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              275.32       319.67       594.98       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              275.32       563.33       838.65       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              275.32       321.75       597.07       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              275.32       562.88       838.19       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              275.32       333.72       609.04       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              275.32       573.87       849.19       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-sign (self)                         275.32       876.12     1_151.43       0.3526          1.0544            1.0494         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               314.74       260.68       575.41       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               314.74       260.09       574.83       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               314.74       269.91       584.65       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              314.74       336.07       650.80       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              314.74       570.30       885.03       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              314.74       325.53       640.27       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              314.74       582.01       896.74       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              314.74       331.40       646.13       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              314.74       575.98       890.71       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-sign (self)                         314.74       896.69     1_211.43       0.3536          1.0540            1.0493         3.67
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.50     1_891.40     1_991.90       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.50     6_419.16     6_519.66       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                194.44       286.46       480.90       0.1140          1.2809            1.2433         2.28
ExhaustiveBinary-256-random-rf10 (query)                 194.44       421.02       615.45       0.3148          1.0656            1.0476         2.28
ExhaustiveBinary-256-random-rf20 (query)                 194.44       571.81       766.25       0.4075          1.0420            1.0293         2.28
ExhaustiveBinary-256-random (self)                       194.44     1_303.05     1_497.49       0.3168          1.0618            1.0471         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   404.76       285.49       690.26       0.1054          1.3026            1.2617         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    404.76       420.94       825.70       0.3012          1.0735            1.0517         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    404.76       568.87       973.63       0.3931          1.0471            1.0315         2.28
ExhaustiveBinary-256-pca (self)                          404.76     1_276.17     1_680.94       0.3048          1.0710            1.0504         2.28
ExhaustiveBinary-512-random_no_rr (query)                298.56       398.58       697.14       0.1506          1.2094            1.1809         4.55
ExhaustiveBinary-512-random-rf10 (query)                 298.56       549.29       847.85       0.3395          1.0453            1.0426         4.55
ExhaustiveBinary-512-random-rf20 (query)                 298.56       712.72     1_011.28       0.4326          1.0293            1.0264         4.55
ExhaustiveBinary-512-random (self)                       298.56     1_768.74     2_067.29       0.3401          1.0435            1.0423         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   500.04       404.47       904.51       0.1459          1.2162            1.1914         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    500.04       577.24     1_077.28       0.3341          1.0468            1.0435         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    500.04       708.79     1_208.83       0.4278          1.0295            1.0269         4.55
ExhaustiveBinary-512-pca (self)                          500.04     1_765.57     2_265.61       0.3355          1.0454            1.0433         4.55
ExhaustiveBinary-1024-random_no_rr (query)               498.23       619.40     1_117.63       0.1761          1.1673            1.1571         9.11
ExhaustiveBinary-1024-random-rf10 (query)                498.23       787.69     1_285.92       0.3603          1.0383            1.0383         9.11
ExhaustiveBinary-1024-random-rf20 (query)                498.23       953.32     1_451.55       0.4618          1.0244            1.0230         9.11
ExhaustiveBinary-1024-random (self)                      498.23     2_584.07     3_082.30       0.3602          1.0377            1.0383         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  696.07       619.67     1_315.74       0.1756          1.1686            1.1586         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   696.07       841.40     1_537.46       0.3594          1.0382            1.0385         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   696.07       955.27     1_651.34       0.4576          1.0246            1.0237         9.11
ExhaustiveBinary-1024-pca (self)                         696.07     2_569.00     3_265.07       0.3584          1.0383            1.0389         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  137.87       816.31       954.18       0.1691          1.1871            1.1718         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   137.87       889.26     1_027.13       0.3431          1.0433            1.0415         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   137.87     1_375.70     1_513.56       0.4437          1.0266            1.0250         4.58
ExhaustiveBinary-768-sign (self)                         137.87     2_875.16     3_013.03       0.3438          1.0424            1.0413         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              615.93        94.54       710.47       0.1208          1.2561            1.2248         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             615.93        98.42       714.35       0.1208          1.2561            1.2248         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             615.93        99.96       715.89       0.1208          1.2561            1.2248         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             615.93       196.03       811.96       0.3292          1.0572            1.0437         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             615.93       318.05       933.98       0.4271          1.0368            1.0267         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            615.93       195.77       811.70       0.3292          1.0572            1.0437         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            615.93       321.97       937.90       0.4271          1.0368            1.0267         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            615.93       196.20       812.13       0.3292          1.0572            1.0437         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            615.93       320.23       936.16       0.4271          1.0368            1.0267         2.74
IVF-Binary-256-nl158-random (self)                       615.93       395.39     1_011.32       0.3307          1.0538            1.0434         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             454.59        91.93       546.52       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             454.59        93.60       548.18       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             454.59        98.24       552.83       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            454.59       200.60       655.19       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            454.59       307.91       762.49       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            454.59       210.98       665.57       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            454.59       310.69       765.28       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            454.59       200.54       655.13       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            454.59       314.45       769.04       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-random (self)                       454.59       446.45       901.04       0.3526          1.0462            1.0387         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             518.67       102.71       621.38       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             518.67       103.99       622.66       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             518.67       105.97       624.64       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            518.67       208.06       726.73       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            518.67       322.15       840.82       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            518.67       205.63       724.30       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            518.67       330.14       848.82       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            518.67       211.07       729.75       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            518.67       327.10       845.77       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-random (self)                       518.67       458.67       977.34       0.3652          1.0415            1.0361         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 817.93        83.75       901.67       0.1127          1.2726            1.2404         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                817.93        85.57       903.50       0.1127          1.2726            1.2404         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                817.93        92.50       910.43       0.1127          1.2726            1.2404         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                817.93       190.32     1_008.24       0.3191          1.0634            1.0465         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                817.93       298.15     1_116.08       0.4160          1.0396            1.0281         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               817.93       184.03     1_001.96       0.3191          1.0634            1.0465         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               817.93       299.87     1_117.80       0.4160          1.0396            1.0281         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               817.93       185.66     1_003.58       0.3191          1.0634            1.0465         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               817.93       313.18     1_131.11       0.4160          1.0396            1.0281         2.74
IVF-Binary-256-nl158-pca (self)                          817.93       389.37     1_207.30       0.3223          1.0605            1.0455         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                652.75        90.81       743.56       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                652.75        92.17       744.92       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                652.75       105.91       758.66       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               652.75       193.85       846.60       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               652.75       308.14       960.89       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               652.75       191.80       844.55       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               652.75       338.73       991.48       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               652.75       195.03       847.78       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               652.75       311.32       964.07       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-pca (self)                          652.75       395.30     1_048.05       0.3497          1.0507            1.0393         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                716.24       101.39       817.63       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                716.24       100.33       816.56       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                716.24       103.60       819.83       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               716.24       204.65       920.88       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               716.24       320.95     1_037.19       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               716.24       203.20       919.44       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               716.24       316.42     1_032.66       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               716.24       204.67       920.91       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               716.24       324.67     1_040.91       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-pca (self)                          716.24       433.03     1_149.27       0.3727          1.0425            1.0352         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              714.45       122.96       837.41       0.1546          1.1976            1.1715         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             714.45       123.25       837.70       0.1546          1.1976            1.1715         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             714.45       128.40       842.86       0.1546          1.1976            1.1715         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             714.45       226.75       941.20       0.3469          1.0430            1.0407         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             714.45       339.76     1_054.22       0.4426          1.0279            1.0250         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            714.45       237.80       952.26       0.3469          1.0430            1.0407         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            714.45       344.61     1_059.07       0.4426          1.0279            1.0250         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            714.45       230.55       945.01       0.3469          1.0430            1.0407         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            714.45       348.28     1_062.73       0.4426          1.0279            1.0250         5.02
IVF-Binary-512-nl158-random (self)                       714.45       548.46     1_262.92       0.3471          1.0415            1.0405         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             564.07       128.28       692.36       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             564.07       137.54       701.61       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             564.07       131.61       695.69       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            564.07       232.75       796.83       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            564.07       351.82       915.89       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            564.07       238.37       802.44       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            564.07       350.83       914.90       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            564.07       237.22       801.29       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            564.07       354.05       918.12       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-random (self)                       564.07       577.53     1_141.60       0.3569          1.0390            1.0383         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             629.73       136.96       766.69       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             629.73       148.40       778.13       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             629.73       140.64       770.38       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            629.73       243.56       873.29       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            629.73       363.64       993.37       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            629.73       253.29       883.02       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            629.73       376.04     1_005.77       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            629.73       251.22       880.95       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            629.73       368.66       998.39       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-random (self)                       629.73       601.60     1_231.34       0.3618          1.0380            1.0373         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)                 912.68       122.47     1_035.15       0.1500          1.2030            1.1794         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)                912.68       122.87     1_035.55       0.1500          1.2030            1.1794         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)                912.68       124.78     1_037.46       0.1500          1.2030            1.1794         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)                912.68       225.81     1_138.49       0.3425          1.0437            1.0412         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)                912.68       339.88     1_252.56       0.4393          1.0279            1.0255         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)               912.68       227.31     1_139.99       0.3425          1.0437            1.0412         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)               912.68       345.23     1_257.91       0.4393          1.0279            1.0255         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)               912.68       231.52     1_144.20       0.3425          1.0437            1.0412         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)               912.68       361.29     1_273.97       0.4393          1.0279            1.0255         5.02
IVF-Binary-512-nl158-pca (self)                          912.68       541.34     1_454.02       0.3438          1.0428            1.0411         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                758.25       136.64       894.89       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                758.25       128.58       886.83       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                758.25       135.05       893.30       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               758.25       234.69       992.94       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               758.25       350.80     1_109.05       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               758.25       233.84       992.09       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               758.25       353.48     1_111.73       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               758.25       236.77       995.01       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               758.25       360.43     1_118.68       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-pca (self)                          758.25       565.42     1_323.67       0.3565          1.0396            1.0384         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                830.75       137.81       968.56       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                830.75       137.91       968.66       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                830.75       141.26       972.01       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               830.75       245.35     1_076.11       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               830.75       371.88     1_202.63       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               830.75       242.10     1_072.85       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               830.75       363.78     1_194.53       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               830.75       248.35     1_079.10       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               830.75       377.51     1_208.26       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-pca (self)                          830.75       601.65     1_432.40       0.3629          1.0383            1.0371         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)             926.41       191.11     1_117.52       0.1776          1.1627            1.1532         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)            926.41       196.92     1_123.33       0.1776          1.1627            1.1532         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)            926.41       197.35     1_123.76       0.1776          1.1627            1.1532         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)            926.41       321.02     1_247.43       0.3646          1.0374            1.0373         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)            926.41       454.09     1_380.49       0.4669          1.0238            1.0224         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)           926.41       315.47     1_241.88       0.3646          1.0374            1.0373         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)           926.41       481.51     1_407.92       0.4669          1.0238            1.0224         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)           926.41       319.46     1_245.87       0.3646          1.0374            1.0373         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)           926.41       454.51     1_380.92       0.4669          1.0238            1.0224         9.57
IVF-Binary-1024-nl158-random (self)                      926.41       840.08     1_766.48       0.3645          1.0367            1.0373         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            761.47       202.39       963.86       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            761.47       204.21       965.68       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            761.47       204.65       966.12       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           761.47       313.74     1_075.21       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           761.47       445.37     1_206.84       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           761.47       319.87     1_081.34       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           761.47       452.71     1_214.18       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           761.47       330.48     1_091.96       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           761.47       472.94     1_234.41       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-random (self)                      761.47       854.08     1_615.55       0.3699          1.0357            1.0362         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            827.29       214.62     1_041.91       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            827.29       212.72     1_040.02       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            827.29       215.11     1_042.41       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           827.29       330.46     1_157.75       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           827.29       468.80     1_296.09       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           827.29       332.24     1_159.53       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           827.29       461.19     1_288.48       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           827.29       340.90     1_168.19       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           827.29       471.05     1_298.34       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-random (self)                      827.29       913.76     1_741.05       0.3729          1.0352            1.0358        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_130.05       195.93     1_325.98       0.1773          1.1632            1.1536         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_130.05       198.59     1_328.65       0.1773          1.1632            1.1536         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_130.05       198.38     1_328.43       0.1773          1.1632            1.1536         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_130.05       313.25     1_443.30       0.3643          1.0372            1.0375         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_130.05       429.47     1_559.52       0.4640          1.0239            1.0230         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_130.05       308.49     1_438.54       0.3643          1.0372            1.0375         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_130.05       449.36     1_579.41       0.4640          1.0239            1.0230         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_130.05       316.97     1_447.02       0.3643          1.0372            1.0375         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_130.05       444.46     1_574.52       0.4640          1.0239            1.0230         9.57
IVF-Binary-1024-nl158-pca (self)                       1_130.05       866.09     1_996.15       0.3633          1.0373            1.0378         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               969.41       208.03     1_177.43       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               969.41       202.42     1_171.83       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               969.41       206.26     1_175.66       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              969.41       313.52     1_282.93       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              969.41       454.54     1_423.95       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              969.41       317.57     1_286.97       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              969.41       451.87     1_421.27       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              969.41       333.03     1_302.43       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              969.41       461.29     1_430.70       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-pca (self)                         969.41       856.68     1_826.08       0.3689          1.0362            1.0366         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_044.07       214.65     1_258.71       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_044.07       232.19     1_276.25       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_044.07       224.11     1_268.17       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_044.07       329.43     1_373.50       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_044.07       462.80     1_506.87       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_044.07       332.27     1_376.33       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_044.07       461.53     1_505.59       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_044.07       344.57     1_388.63       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_044.07       480.27     1_524.34       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-pca (self)                       1_044.07       927.85     1_971.92       0.3717          1.0357            1.0362        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                557.98       375.39       933.37       0.1693          1.1870            1.1718         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               557.98       377.51       935.49       0.1693          1.1870            1.1718         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               557.98       389.27       947.25       0.1693          1.1870            1.1718         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               557.98       452.71     1_010.69       0.3461          1.0423            1.0408         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               557.98       816.51     1_374.49       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              557.98       463.19     1_021.17       0.3461          1.0423            1.0408         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              557.98       827.65     1_385.63       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              557.98       473.46     1_031.44       0.3461          1.0423            1.0408         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              557.98       832.61     1_390.59       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-sign (self)                         557.98     1_295.20     1_853.18       0.3467          1.0415            1.0406         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               396.83       381.13       777.96       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               396.83       380.87       777.69       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               396.83       386.55       783.38       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              396.83       463.41       860.24       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              396.83       819.25     1_216.08       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              396.83       461.06       857.89       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              396.83       840.24     1_237.07       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              396.83       467.92       864.74       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              396.83       841.79     1_238.62       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-sign (self)                         396.83     1_303.75     1_700.58       0.3488          1.0409            1.0401         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               459.62       388.51       848.13       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               459.62       388.13       847.75       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               459.62       394.07       853.69       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              459.62       493.49       953.11       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              459.62       844.40     1_304.02       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              459.62       471.97       931.59       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              459.62       844.62     1_304.24       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              459.62       478.02       937.64       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              459.62       846.45     1_306.07       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-sign (self)                         459.62     1_335.92     1_795.54       0.3502          1.0406            1.0398         5.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.93       689.85       722.79       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.93     2_298.85     2_331.78       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 70.75       239.81       310.57       0.0970          1.6334            1.6378         1.78
ExhaustiveBinary-256-random-rf10 (query)                  70.75       345.24       415.99       0.3643          1.1391            1.1302         1.78
ExhaustiveBinary-256-random-rf20 (query)                  70.75       456.67       527.42       0.5087          1.0798            1.0701         1.78
ExhaustiveBinary-256-random (self)                        70.75     1_123.71     1_194.47       0.3862          1.1443            1.1409         1.78
ExhaustiveBinary-256-pca_no_rr (query)                    97.75       239.07       336.82       0.0922          1.6524            1.6606         1.78
ExhaustiveBinary-256-pca-rf10 (query)                     97.75       354.23       451.98       0.3517          1.1465            1.1384         1.78
ExhaustiveBinary-256-pca-rf20 (query)                     97.75       448.13       545.88       0.4943          1.0846            1.0744         1.78
ExhaustiveBinary-256-pca (self)                           97.75     1_123.38     1_221.13       0.3764          1.1502            1.1477         1.78
ExhaustiveBinary-512-random_no_rr (query)                 84.74       351.21       435.94       0.1464          1.5035            1.5085         3.55
ExhaustiveBinary-512-random-rf10 (query)                  84.74       460.48       545.22       0.4596          1.0936            1.0901         3.55
ExhaustiveBinary-512-random-rf20 (query)                  84.74       591.72       676.46       0.6085          1.0504            1.0459         3.55
ExhaustiveBinary-512-random (self)                        84.74     1_508.73     1_593.47       0.4800          1.0996            1.0995         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   108.02       355.50       463.52       0.1458          1.5041            1.5097         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    108.02       471.83       579.86       0.4543          1.0952            1.0911         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    108.02       570.42       678.44       0.6037          1.0513            1.0464         3.55
ExhaustiveBinary-512-pca (self)                          108.02     1_516.23     1_624.25       0.4777          1.1003            1.0997         3.55
ExhaustiveBinary-1024-random_no_rr (query)               155.89       574.02       729.90       0.2155          1.3655            1.3721         7.10
ExhaustiveBinary-1024-random-rf10 (query)                155.89       620.51       776.39       0.5869          1.0540            1.0515         7.10
ExhaustiveBinary-1024-random-rf20 (query)                155.89       749.26       905.15       0.7380          1.0260            1.0224         7.10
ExhaustiveBinary-1024-random (self)                      155.89     2_046.66     2_202.55       0.6118          1.0576            1.0546         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  141.53       500.56       642.10       0.2122          1.3735            1.3798         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   141.53       627.24       768.77       0.5776          1.0560            1.0532         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   141.53       727.28       868.82       0.7291          1.0273            1.0232         7.10
ExhaustiveBinary-1024-pca (self)                         141.53     2_051.98     2_193.51       0.6017          1.0602            1.0571         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   41.01       431.08       472.09       0.1044          1.6421            1.6499         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    41.01       472.42       513.43       0.3737          1.1368            1.1275         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    41.01       698.26       739.27       0.5265          1.0745            1.0646         1.53
ExhaustiveBinary-256-sign (self)                          41.01     1_518.98     1_559.99       0.3940          1.1439            1.1394         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              239.64        49.76       289.39       0.1070          1.6028            1.6092         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             239.64        52.25       291.89       0.1070          1.6028            1.6092         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             239.64        56.19       295.83       0.1070          1.6028            1.6092         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             239.64        99.82       339.46       0.3847          1.1274            1.1207         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             239.64       151.32       390.96       0.5298          1.0724            1.0649         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            239.64        97.97       337.61       0.3844          1.1275            1.1207         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            239.64       154.58       394.22       0.5294          1.0725            1.0649         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            239.64       101.99       341.63       0.3844          1.1275            1.1207         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            239.64       157.05       396.69       0.5294          1.0725            1.0649         1.93
IVF-Binary-256-nl158-random (self)                       239.64       223.73       463.37       0.4061          1.1324            1.1316         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             203.87        44.38       248.25       0.1131          1.5832            1.5861         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             203.87        46.56       250.43       0.1131          1.5833            1.5862         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             203.87        49.66       253.53       0.1131          1.5833            1.5862         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            203.87       102.70       306.57       0.3976          1.1211            1.1139         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            203.87       149.43       353.30       0.5393          1.0695            1.0619         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            203.87        99.10       302.97       0.3975          1.1212            1.1139         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            203.87       150.91       354.77       0.5392          1.0695            1.0619         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            203.87       103.54       307.40       0.3975          1.1212            1.1139         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            203.87       156.11       359.97       0.5391          1.0695            1.0619         2.00
IVF-Binary-256-nl223-random (self)                       203.87       226.64       430.50       0.4179          1.1260            1.1253         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             193.32        47.48       240.80       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             193.32        49.08       242.40       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             193.32        52.00       245.32       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            193.32       102.43       295.76       0.4042          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            193.32       152.94       346.26       0.5466          1.0673            1.0605         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            193.32       101.64       294.97       0.4041          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            193.32       152.35       345.67       0.5465          1.0674            1.0605         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            193.32       104.62       297.94       0.4040          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            193.32       157.85       351.17       0.5464          1.0674            1.0605         2.09
IVF-Binary-256-nl316-random (self)                       193.32       238.19       431.51       0.4258          1.1212            1.1215         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 262.95        40.27       303.22       0.1021          1.6200            1.6292         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                262.95        42.65       305.60       0.1021          1.6201            1.6293         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                262.95        52.57       315.52       0.1021          1.6201            1.6293         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                262.95        94.34       357.29       0.3744          1.1333            1.1269         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                262.95       146.29       409.24       0.5167          1.0765            1.0687         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               262.95        96.73       359.68       0.3742          1.1334            1.1269         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               262.95       153.10       416.05       0.5164          1.0766            1.0687         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               262.95        98.85       361.80       0.3742          1.1334            1.1269         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               262.95       152.66       415.60       0.5163          1.0766            1.0687         1.93
IVF-Binary-256-nl158-pca (self)                          262.95       219.90       482.84       0.3986          1.1369            1.1369         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                194.81        43.53       238.34       0.1108          1.5929            1.5980         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                194.81        47.42       242.24       0.1108          1.5930            1.5981         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                194.81        49.33       244.14       0.1108          1.5930            1.5981         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               194.81        97.38       292.19       0.3884          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               194.81       148.24       343.05       0.5286          1.0726            1.0651         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               194.81        98.96       293.78       0.3883          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               194.81       151.80       346.62       0.5285          1.0726            1.0651         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               194.81       102.50       297.32       0.3883          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               194.81       155.66       350.47       0.5284          1.0726            1.0651         2.00
IVF-Binary-256-nl223-pca (self)                          194.81       224.95       419.76       0.4110          1.1294            1.1295         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                247.82        47.68       295.50       0.1162          1.5739            1.5756         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                247.82        47.63       295.44       0.1161          1.5740            1.5756         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                247.82        51.80       299.62       0.1161          1.5740            1.5756         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               247.82       103.21       351.03       0.3964          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               247.82       150.49       398.31       0.5365          1.0702            1.0629         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               247.82       101.70       349.52       0.3963          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               247.82       160.88       408.70       0.5363          1.0703            1.0629         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               247.82       103.08       350.89       0.3963          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               247.82       154.35       402.17       0.5363          1.0703            1.0629         2.09
IVF-Binary-256-nl316-pca (self)                          247.82       245.47       493.29       0.4201          1.1244            1.1253         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              259.84        57.79       317.63       0.1531          1.4876            1.4927         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             259.84        62.34       322.18       0.1531          1.4876            1.4927         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             259.84        67.83       327.68       0.1531          1.4876            1.4927         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             259.84       115.38       375.22       0.4708          1.0894            1.0869         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             259.84       167.51       427.35       0.6178          1.0482            1.0440         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            259.84       119.80       379.64       0.4707          1.0894            1.0869         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            259.84       170.97       430.81       0.6178          1.0482            1.0440         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            259.84       125.03       384.87       0.4707          1.0894            1.0869         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            259.84       180.84       440.68       0.6178          1.0482            1.0440         3.71
IVF-Binary-512-nl158-random (self)                       259.84       300.71       560.55       0.4902          1.0957            1.0954         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             186.10        61.25       247.35       0.1575          1.4765            1.4813         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             186.10        64.17       250.27       0.1575          1.4766            1.4813         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             186.10        72.24       258.34       0.1575          1.4766            1.4813         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            186.10       122.07       308.17       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            186.10       171.20       357.30       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            186.10       129.05       315.15       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            186.10       174.29       360.39       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            186.10       125.74       311.84       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            186.10       182.05       368.15       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-random (self)                       186.10       301.59       487.69       0.4964          1.0933            1.0930         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             222.95        66.58       289.53       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             222.95        65.50       288.45       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             222.95        71.46       294.41       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            222.95       144.48       367.44       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            222.95       173.05       396.00       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            222.95       121.36       344.32       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            222.95       171.73       394.69       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            222.95       125.69       348.65       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            222.95       179.51       402.47       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-random (self)                       222.95       318.57       541.53       0.4998          1.0920            1.0916         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 284.99        59.07       344.06       0.1524          1.4888            1.4941         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                284.99        66.70       351.69       0.1524          1.4888            1.4941         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                284.99        68.57       353.56       0.1524          1.4888            1.4941         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                284.99       114.36       399.36       0.4662          1.0907            1.0872         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                284.99       165.00       449.99       0.6141          1.0487            1.0443         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               284.99       118.45       403.44       0.4662          1.0908            1.0872         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               284.99       171.29       456.28       0.6140          1.0487            1.0443         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               284.99       130.93       415.92       0.4662          1.0908            1.0872         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               284.99       175.65       460.64       0.6140          1.0487            1.0443         3.71
IVF-Binary-512-nl158-pca (self)                          284.99       308.78       593.77       0.4883          1.0963            1.0960         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                221.02        64.13       285.14       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                221.02       103.75       324.77       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                221.02        71.47       292.48       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               221.02       118.36       339.37       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               221.02       168.16       389.18       0.6195          1.0476            1.0433         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               221.02       117.94       338.96       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               221.02       170.21       391.23       0.6194          1.0476            1.0433         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               221.02       126.70       347.71       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               221.02       176.96       397.97       0.6194          1.0476            1.0433         3.77
IVF-Binary-512-nl223-pca (self)                          221.02       301.11       522.13       0.4939          1.0941            1.0935         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                273.36        65.50       338.85       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                273.36        69.12       342.47       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                273.36        79.04       352.40       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               273.36       133.03       406.39       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               273.36       187.30       460.66       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               273.36       139.08       412.43       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               273.36       191.55       464.90       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               273.36       140.55       413.90       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               273.36       197.98       471.34       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-pca (self)                          273.36       333.42       606.78       0.4983          1.0925            1.0920         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             325.79        94.35       420.14       0.2185          1.3602            1.3674         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            325.79       108.37       434.16       0.2185          1.3602            1.3674         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            325.79       109.68       435.47       0.2185          1.3602            1.3674         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            325.79       165.32       491.11       0.5915          1.0528            1.0505         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            325.79       239.74       565.54       0.7424          1.0253            1.0217         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           325.79       171.98       497.77       0.5915          1.0528            1.0505         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           325.79       230.87       556.67       0.7424          1.0253            1.0217         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           325.79       176.90       502.69       0.5915          1.0528            1.0505         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           325.79       231.74       557.53       0.7424          1.0253            1.0217         7.26
IVF-Binary-1024-nl158-random (self)                      325.79       425.92       751.72       0.6168          1.0562            1.0534         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            255.67        92.65       348.31       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            255.67        95.20       350.87       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            255.67       103.52       359.18       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           255.67       151.89       407.55       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           255.67       204.56       460.22       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           255.67       163.31       418.97       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           255.67       208.50       464.17       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           255.67       164.04       419.71       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           255.67       220.07       475.74       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-random (self)                      255.67       417.50       673.17       0.6190          1.0557            1.0528         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            273.96        96.31       370.26       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            273.96       100.94       374.90       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            273.96       113.90       387.86       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           273.96       161.71       435.67       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           273.96       208.41       482.37       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           273.96       157.18       431.14       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           273.96       208.07       482.02       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           273.96       162.84       436.80       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           273.96       222.15       496.10       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-random (self)                      273.96       433.18       707.14       0.6207          1.0553            1.0525         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                374.68        90.55       465.23       0.2157          1.3673            1.3747         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               374.68        94.69       469.37       0.2157          1.3673            1.3747         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               374.68       116.76       491.44       0.2157          1.3673            1.3747         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               374.68       150.05       524.73       0.5828          1.0547            1.0519         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               374.68       203.72       578.40       0.7339          1.0265            1.0226         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              374.68       163.01       537.69       0.5828          1.0547            1.0519         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              374.68       209.08       583.76       0.7339          1.0265            1.0226         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              374.68       164.08       538.76       0.5828          1.0547            1.0519         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              374.68       215.71       590.39       0.7339          1.0265            1.0226         7.26
IVF-Binary-1024-nl158-pca (self)                         374.68       427.66       802.34       0.6069          1.0587            1.0557         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               289.54        92.83       382.37       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               289.54        99.65       389.18       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               289.54       105.80       395.34       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              289.54       156.22       445.75       0.5854          1.0540            1.0509         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              289.54       203.79       493.33       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              289.54       153.45       442.99       0.5854          1.0540            1.0510         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              289.54       206.68       496.22       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              289.54       163.69       453.23       0.5854          1.0540            1.0510         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              289.54       217.65       507.19       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-pca (self)                         289.54       428.10       717.64       0.6099          1.0580            1.0548         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               283.68        96.22       379.90       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               283.68        98.04       381.72       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               283.68       104.46       388.14       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              283.68       156.68       440.36       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              283.68       208.10       491.79       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              283.68       163.82       447.51       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              283.68       211.05       494.74       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              283.68       164.04       447.73       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              283.68       224.34       508.02       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-pca (self)                         283.68       427.01       710.69       0.6119          1.0574            1.0542         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                212.53       132.50       345.03       0.1042          1.6412            1.6488         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               212.53       143.17       355.70       0.1042          1.6413            1.6488         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               212.53       140.83       353.36       0.1042          1.6413            1.6488         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               212.53       170.72       383.25       0.3829          1.1317            1.1232         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               212.53       290.75       503.29       0.5345          1.0721            1.0635         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              212.53       173.13       385.67       0.3823          1.1318            1.1233         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              212.53       295.34       507.88       0.5338          1.0722            1.0635         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              212.53       176.66       389.19       0.3823          1.1318            1.1233         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              212.53       309.17       521.70       0.5338          1.0722            1.0635         1.68
IVF-Binary-256-nl158-sign (self)                         212.53       460.60       673.13       0.4016          1.1396            1.1359         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               158.97       133.41       292.38       0.1045          1.6388            1.6464         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               158.97       134.74       293.70       0.1045          1.6389            1.6465         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               158.97       139.05       298.02       0.1045          1.6389            1.6465         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              158.97       170.19       329.16       0.3881          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              158.97       303.31       462.27       0.5362          1.0716            1.0629         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              158.97       171.14       330.11       0.3879          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              158.97       293.71       452.68       0.5360          1.0716            1.0629         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              158.97       178.56       337.52       0.3878          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              158.97       307.23       466.20       0.5358          1.0717            1.0630         1.74
IVF-Binary-256-nl223-sign (self)                         158.97       463.66       622.63       0.4072          1.1361            1.1333         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               175.64       135.72       311.37       0.1053          1.6356            1.6439         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               175.64       136.02       311.66       0.1052          1.6357            1.6441         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               175.64       141.25       316.89       0.1052          1.6358            1.6441         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              175.64       175.31       350.96       0.3920          1.1263            1.1192         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              175.64       301.73       477.38       0.5384          1.0708            1.0621         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              175.64       175.81       351.45       0.3919          1.1264            1.1192         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              175.64       307.57       483.21       0.5382          1.0708            1.0621         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              175.64       183.47       359.12       0.3918          1.1264            1.1192         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              175.64       301.67       477.32       0.5380          1.0708            1.0622         1.84
IVF-Binary-256-nl316-sign (self)                         175.64       472.95       648.60       0.4115          1.1336            1.1313         1.84
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.70     1_315.02     1_383.72       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.70     4_397.81     4_466.51       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                132.58       261.78       394.36       0.0733          1.4884            1.4968         2.03
ExhaustiveBinary-256-random-rf10 (query)                 132.58       383.54       516.12       0.2947          1.1327            1.1260         2.03
ExhaustiveBinary-256-random-rf20 (query)                 132.58       515.93       648.51       0.4174          1.0830            1.0716         2.03
ExhaustiveBinary-256-random (self)                       132.58     1_210.83     1_343.41       0.3150          1.1321            1.1268         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   223.33       261.40       484.73       0.0722          1.4941            1.5001         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    223.33       384.90       608.23       0.2934          1.1324            1.1267         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    223.33       509.63       732.96       0.4181          1.0813            1.0715         2.03
ExhaustiveBinary-256-pca (self)                          223.33     1_205.73     1_429.06       0.3112          1.1338            1.1298         2.03
ExhaustiveBinary-512-random_no_rr (query)                203.35       377.50       580.84       0.1110          1.4064            1.4153         4.05
ExhaustiveBinary-512-random-rf10 (query)                 203.35       511.89       715.24       0.3695          1.0935            1.0919         4.05
ExhaustiveBinary-512-random-rf20 (query)                 203.35       641.39       844.73       0.4981          1.0544            1.0517         4.05
ExhaustiveBinary-512-random (self)                       203.35     1_634.52     1_837.86       0.3856          1.0953            1.0998         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   288.58       382.98       671.56       0.1063          1.4156            1.4272         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    288.58       506.74       795.32       0.3574          1.0990            1.0958         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    288.58       642.75       931.33       0.4853          1.0582            1.0544         4.05
ExhaustiveBinary-512-pca (self)                          288.58     1_638.00     1_926.57       0.3753          1.0995            1.1040         4.05
ExhaustiveBinary-1024-random_no_rr (query)               255.04       571.24       826.28       0.1593          1.3242            1.3318         8.11
ExhaustiveBinary-1024-random-rf10 (query)                255.04       721.58       976.62       0.4456          1.0660            1.0678         8.11
ExhaustiveBinary-1024-random-rf20 (query)                255.04       856.99     1_112.03       0.5824          1.0370            1.0362         8.11
ExhaustiveBinary-1024-random (self)                      255.04     2_350.04     2_605.07       0.4595          1.0714            1.0740         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  341.38       572.28       913.66       0.1599          1.3236            1.3333         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   341.38       708.94     1_050.32       0.4446          1.0658            1.0680         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   341.38       848.72     1_190.10       0.5812          1.0370            1.0362         8.11
ExhaustiveBinary-1024-pca (self)                         341.38     2_379.11     2_720.49       0.4582          1.0716            1.0746         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   84.54       642.16       726.70       0.1292          1.3815            1.3877         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    84.54       709.65       794.20       0.3927          1.0844            1.0833         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    84.54     1_054.87     1_139.41       0.5336          1.0464            1.0444         3.05
ExhaustiveBinary-512-sign (self)                          84.54     2_264.82     2_349.36       0.4063          1.0885            1.0916         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              422.65        73.84       496.49       0.0805          1.4699            1.4811         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             422.65        77.15       499.81       0.0805          1.4701            1.4812         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             422.65        79.81       502.47       0.0805          1.4701            1.4812         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             422.65       151.92       574.58       0.3103          1.1242            1.1175         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             422.65       236.94       659.60       0.4322          1.0773            1.0678         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            422.65       164.31       586.97       0.3099          1.1242            1.1175         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            422.65       238.62       661.27       0.4317          1.0774            1.0678         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            422.65       155.19       577.85       0.3098          1.1242            1.1175         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            422.65       240.32       662.97       0.4317          1.0774            1.0678         2.34
IVF-Binary-256-nl158-random (self)                       422.65       294.75       717.40       0.3292          1.1235            1.1211         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             322.51        70.47       392.98       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             322.51        72.36       394.87       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             322.51        74.53       397.04       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            322.51       154.39       476.90       0.3210          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            322.51       241.73       564.24       0.4453          1.0725            1.0641         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            322.51       157.21       479.71       0.3209          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            322.51       241.62       564.13       0.4452          1.0725            1.0641         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            322.51       155.08       477.58       0.3209          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            322.51       250.28       572.79       0.4451          1.0725            1.0641         2.46
IVF-Binary-256-nl223-random (self)                       322.51       312.69       635.20       0.3394          1.1177            1.1162         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             381.67        77.11       458.78       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             381.67        77.80       459.47       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             381.67        80.95       462.62       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            381.67       161.18       542.86       0.3359          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            381.67       251.29       632.96       0.4642          1.0651            1.0594         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            381.67       163.70       545.38       0.3358          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            381.67       250.86       632.53       0.4641          1.0651            1.0594         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            381.67       161.43       543.10       0.3358          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            381.67       254.14       635.81       0.4640          1.0651            1.0594         2.65
IVF-Binary-256-nl316-random (self)                       381.67       336.52       718.19       0.3546          1.1076            1.1101         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 510.75        64.00       574.76       0.0796          1.4739            1.4846         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                510.75        66.50       577.25       0.0796          1.4740            1.4847         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                510.75        71.19       581.94       0.0796          1.4740            1.4847         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                510.75       147.14       657.89       0.3104          1.1224            1.1176         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                510.75       235.79       746.54       0.4353          1.0745            1.0667         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               510.75       147.96       658.71       0.3100          1.1225            1.1176         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               510.75       239.68       750.43       0.4345          1.0746            1.0667         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               510.75       149.17       659.93       0.3100          1.1225            1.1176         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               510.75       242.72       753.47       0.4345          1.0746            1.0667         2.34
IVF-Binary-256-nl158-pca (self)                          510.75       290.96       801.71       0.3278          1.1228            1.1230         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                398.52        70.21       468.74       0.0856          1.4582            1.4654         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                398.52        72.65       471.17       0.0856          1.4583            1.4654         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                398.52        75.04       473.56       0.0856          1.4583            1.4654         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               398.52       157.16       555.69       0.3255          1.1136            1.1084         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               398.52       245.66       644.18       0.4490          1.0696            1.0626         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               398.52       161.45       559.97       0.3253          1.1137            1.1084         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               398.52       245.79       644.32       0.4488          1.0696            1.0626         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               398.52       158.41       556.94       0.3253          1.1137            1.1084         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               398.52       248.68       647.20       0.4488          1.0696            1.0626         2.46
IVF-Binary-256-nl223-pca (self)                          398.52       310.85       709.37       0.3435          1.1121            1.1151         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                453.30        78.14       531.44       0.0943          1.4379            1.4397         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                453.30        76.97       530.27       0.0943          1.4380            1.4397         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                453.30        80.00       533.30       0.0943          1.4380            1.4397         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               453.30       171.94       625.24       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               453.30       251.89       705.19       0.4601          1.0666            1.0601         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               453.30       166.83       620.13       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               453.30       251.69       704.99       0.4601          1.0666            1.0601         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               453.30       161.26       614.56       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               453.30       255.21       708.51       0.4600          1.0666            1.0601         2.65
IVF-Binary-256-nl316-pca (self)                          453.30       338.05       791.35       0.3564          1.1050            1.1086         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              497.00        90.45       587.45       0.1161          1.3972            1.4064         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             497.00        93.42       590.42       0.1161          1.3972            1.4064         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             497.00        97.65       594.65       0.1161          1.3972            1.4064         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             497.00       179.62       676.62       0.3762          1.0908            1.0897         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             497.00       271.14       768.13       0.5045          1.0529            1.0505         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            497.00       178.91       675.90       0.3761          1.0908            1.0897         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            497.00       271.66       768.66       0.5043          1.0529            1.0505         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            497.00       181.86       678.86       0.3761          1.0908            1.0897         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            497.00       278.09       775.08       0.5043          1.0529            1.0505         4.36
IVF-Binary-512-nl158-random (self)                       497.00       426.43       923.43       0.3916          1.0931            1.0979         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             393.37        98.01       491.38       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             393.37        98.87       492.24       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             393.37       101.76       495.13       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            393.37       186.04       579.41       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            393.37       283.27       676.64       0.5105          1.0513            1.0495         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            393.37       184.20       577.57       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            393.37       281.45       674.82       0.5104          1.0513            1.0495         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            393.37       189.34       582.70       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            393.37       284.64       678.01       0.5104          1.0513            1.0495         4.49
IVF-Binary-512-nl223-random (self)                       393.37       431.01       824.38       0.3975          1.0909            1.0956         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             443.50       103.24       546.74       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             443.50       104.17       547.68       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             443.50       107.44       550.94       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            443.50       194.35       637.85       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            443.50       283.25       726.76       0.5169          1.0501            1.0480         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            443.50       188.00       631.50       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            443.50       285.24       728.74       0.5168          1.0501            1.0480         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            443.50       192.61       636.11       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            443.50       298.03       741.53       0.5168          1.0501            1.0480         4.67
IVF-Binary-512-nl316-random (self)                       443.50       449.23       892.74       0.4038          1.0884            1.0931         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 588.53        90.63       679.16       0.1116          1.4053            1.4161         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                588.53       102.75       691.28       0.1116          1.4053            1.4161         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                588.53        97.53       686.06       0.1116          1.4053            1.4161         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                588.53       177.98       766.51       0.3652          1.0954            1.0932         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                588.53       269.13       857.67       0.4926          1.0560            1.0530         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               588.53       179.92       768.46       0.3651          1.0955            1.0932         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               588.53       269.54       858.07       0.4924          1.0561            1.0531         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               588.53       186.99       775.52       0.3651          1.0955            1.0932         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               588.53       276.27       864.80       0.4924          1.0561            1.0531         4.36
IVF-Binary-512-nl158-pca (self)                          588.53       414.88     1_003.41       0.3821          1.0965            1.1016         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                484.09        97.12       581.21       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                484.09        98.96       583.05       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                484.09       101.85       585.94       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               484.09       186.21       670.30       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               484.09       277.01       761.11       0.5003          1.0542            1.0515         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               484.09       186.14       670.24       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               484.09       286.65       770.75       0.5002          1.0542            1.0515         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               484.09       205.19       689.28       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               484.09       290.25       774.34       0.5002          1.0542            1.0515         4.49
IVF-Binary-512-nl223-pca (self)                          484.09       451.76       935.86       0.3895          1.0936            1.0987         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                523.30       102.67       625.97       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                523.30       105.02       628.32       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                523.30       107.32       630.62       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               523.30       190.82       714.12       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               523.30       288.66       811.96       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               523.30       188.46       711.76       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               523.30       283.81       807.11       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               523.30       191.93       715.22       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               523.30       287.78       811.08       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-pca (self)                          523.30       459.95       983.25       0.3954          1.0912            1.0960         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             551.57       139.46       691.03       0.1617          1.3203            1.3290         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            551.57       143.23       694.79       0.1617          1.3203            1.3290         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            551.57       153.08       704.65       0.1617          1.3203            1.3290         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            551.57       241.53       793.10       0.4487          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            551.57       327.26       878.83       0.5846          1.0366            1.0358         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           551.57       234.63       786.20       0.4487          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           551.57       336.38       887.95       0.5846          1.0366            1.0358         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           551.57       251.63       803.20       0.4487          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           551.57       360.68       912.24       0.5846          1.0366            1.0358         8.42
IVF-Binary-1024-nl158-random (self)                      551.57       609.54     1_161.10       0.4626          1.0705            1.0733         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            462.88       146.62       609.50       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            462.88       148.23       611.10       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            462.88       153.21       616.08       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           462.88       241.22       704.10       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           462.88       341.25       804.13       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           462.88       242.08       704.96       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           462.88       341.08       803.96       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           462.88       250.13       713.00       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           462.88       351.24       814.12       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-random (self)                      462.88       632.91     1_095.78       0.4664          1.0695            1.0722         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            490.22       156.72       646.94       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            490.22       154.22       644.44       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            490.22       159.43       649.65       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           490.22       247.53       737.75       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           490.22       348.91       839.13       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           490.22       247.40       737.62       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           490.22       356.35       846.57       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           490.22       253.85       744.07       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           490.22       356.91       847.13       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-random (self)                      490.22       648.72     1_138.94       0.4694          1.0686            1.0714         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                636.14       139.77       775.91       0.1623          1.3197            1.3298         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               636.14       143.33       779.47       0.1623          1.3197            1.3298         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               636.14       148.32       784.46       0.1623          1.3197            1.3298         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               636.14       233.50       869.64       0.4480          1.0648            1.0672         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               636.14       326.26       962.40       0.5842          1.0364            1.0358         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              636.14       236.02       872.16       0.4480          1.0648            1.0672         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              636.14       339.61       975.75       0.5842          1.0364            1.0358         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              636.14       241.02       877.16       0.4480          1.0648            1.0672         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              636.14       349.86       985.99       0.5842          1.0364            1.0358         8.42
IVF-Binary-1024-nl158-pca (self)                         636.14       616.02     1_252.16       0.4613          1.0707            1.0738         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               528.15       153.58       681.73       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               528.15       148.02       676.17       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               528.15       153.15       681.30       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              528.15       244.31       772.46       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              528.15       339.25       867.40       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              528.15       251.58       779.73       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              528.15       343.79       871.95       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              528.15       251.83       779.98       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              528.15       352.66       880.81       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-pca (self)                         528.15       645.55     1_173.70       0.4642          1.0699            1.0728         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               583.28       154.87       738.14       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               583.28       155.28       738.56       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               583.28       166.92       750.19       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              583.28       245.04       828.32       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              583.28       348.50       931.78       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              583.28       245.42       828.70       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              583.28       347.63       930.91       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              583.28       267.13       850.41       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              583.28       356.40       939.68       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-pca (self)                         583.28       650.20     1_233.48       0.4672          1.0690            1.0721         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                383.27       253.58       636.85       0.1292          1.3817            1.3866         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               383.27       256.71       639.98       0.1292          1.3817            1.3866         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               383.27       264.48       647.76       0.1292          1.3817            1.3866         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               383.27       319.21       702.48       0.3969          1.0827            1.0824         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               383.27       566.60       949.87       0.5361          1.0458            1.0441         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              383.27       319.73       703.00       0.3967          1.0828            1.0824         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              383.27       567.19       950.46       0.5357          1.0459            1.0442         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              383.27       330.71       713.98       0.3967          1.0828            1.0824         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              383.27       573.31       956.58       0.5357          1.0459            1.0442         3.36
IVF-Binary-512-nl158-sign (self)                         383.27       878.99     1_262.26       0.4096          1.0874            1.0907         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               274.28       260.85       535.14       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               274.28       261.90       536.18       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               274.28       263.72       538.01       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              274.28       335.58       609.86       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              274.28       577.36       851.65       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              274.28       324.15       598.44       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              274.28       580.47       854.76       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              274.28       334.34       608.62       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              274.28       578.65       852.93       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-sign (self)                         274.28       891.72     1_166.01       0.4111          1.0869            1.0902         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               316.77       263.60       580.37       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               316.77       264.60       581.37       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               316.77       278.94       595.71       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              316.77       330.64       647.41       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              316.77       573.91       890.68       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              316.77       330.12       646.90       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              316.77       577.26       894.03       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              316.77       336.73       653.50       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              316.77       586.03       902.80       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-sign (self)                         316.77       901.86     1_218.63       0.4138          1.0859            1.0894         3.67
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.43     1_827.63     1_929.06       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.43     6_231.58     6_333.00       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                197.10       283.25       480.36       0.0662          1.3769            1.3786         2.28
ExhaustiveBinary-256-random-rf10 (query)                 197.10       435.46       632.56       0.2741          1.1112            1.1017         2.28
ExhaustiveBinary-256-random-rf20 (query)                 197.10       558.34       755.44       0.3877          1.0706            1.0590         2.28
ExhaustiveBinary-256-random (self)                       197.10     1_297.23     1_494.33       0.2874          1.1077            1.0994         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   394.43       283.11       677.53       0.0653          1.3793            1.3770         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    394.43       429.44       823.87       0.2701          1.1138            1.1018         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    394.43       563.69       958.12       0.3852          1.0726            1.0585         2.28
ExhaustiveBinary-256-pca (self)                          394.43     1_297.47     1_691.90       0.2820          1.1100            1.0990         2.28
ExhaustiveBinary-512-random_no_rr (query)                294.82       395.47       690.29       0.0934          1.3249            1.3316         4.55
ExhaustiveBinary-512-random-rf10 (query)                 294.82       560.19       855.01       0.3220          1.0860            1.0806         4.55
ExhaustiveBinary-512-random-rf20 (query)                 294.82       701.35       996.17       0.4345          1.0527            1.0485         4.55
ExhaustiveBinary-512-random (self)                       294.82     1_767.76     2_062.58       0.3344          1.0826            1.0842         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   492.60       397.36       889.95       0.0951          1.3226            1.3263         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    492.60       550.78     1_043.38       0.3246          1.0847            1.0788         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    492.60       722.02     1_214.61       0.4400          1.0517            1.0468         4.55
ExhaustiveBinary-512-pca (self)                          492.60     1_756.65     2_249.25       0.3361          1.0819            1.0825         4.55
ExhaustiveBinary-1024-random_no_rr (query)               494.13       614.39     1_108.52       0.1319          1.2685            1.2723         9.11
ExhaustiveBinary-1024-random-rf10 (query)                494.13       785.99     1_280.12       0.3742          1.0644            1.0666         9.11
ExhaustiveBinary-1024-random-rf20 (query)                494.13       946.98     1_441.11       0.4906          1.0386            1.0390         9.11
ExhaustiveBinary-1024-random (self)                      494.13     2_546.83     3_040.97       0.3823          1.0666            1.0715         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  691.93       625.47     1_317.40       0.1355          1.2623            1.2651         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   691.93       785.35     1_477.28       0.3804          1.0622            1.0643         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   691.93       965.80     1_657.73       0.4993          1.0369            1.0374         9.11
ExhaustiveBinary-1024-pca (self)                         691.93     2_576.56     3_268.49       0.3870          1.0651            1.0695         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  128.24       828.65       956.89       0.1284          1.2822            1.2821         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   128.24       894.53     1_022.77       0.3618          1.0706            1.0699         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   128.24     1_381.86     1_510.10       0.4847          1.0407            1.0395         4.58
ExhaustiveBinary-768-sign (self)                         128.24     2_894.29     3_022.54       0.3694          1.0716            1.0747         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              616.25        97.68       713.94       0.0717          1.3654            1.3713         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             616.25        96.55       712.81       0.0717          1.3654            1.3713         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             616.25       100.08       716.33       0.0717          1.3654            1.3713         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             616.25       190.25       806.50       0.2882          1.1032            1.0952         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             616.25       297.83       914.08       0.4024          1.0646            1.0558         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            616.25       186.95       803.20       0.2880          1.1033            1.0952         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            616.25       302.57       918.82       0.4019          1.0646            1.0558         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            616.25       190.27       806.52       0.2880          1.1033            1.0952         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            616.25       303.79       920.05       0.4019          1.0646            1.0558         2.74
IVF-Binary-256-nl158-random (self)                       616.25       384.13     1_000.38       0.3017          1.0989            1.0947         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             454.51        92.17       546.68       0.0767          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             454.51        95.59       550.10       0.0766          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             454.51        98.22       552.73       0.0766          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            454.51       200.57       655.08       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            454.51       307.40       761.91       0.4133          1.0600            1.0531         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            454.51       199.34       653.85       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            454.51       306.81       761.32       0.4132          1.0600            1.0531         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            454.51       203.72       658.23       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            454.51       316.96       771.46       0.4132          1.0600            1.0531         2.93
IVF-Binary-256-nl223-random (self)                       454.51       411.30       865.80       0.3130          1.0920            1.0906         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             541.13       102.20       643.32       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             541.13       101.78       642.91       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             541.13       105.43       646.55       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            541.13       206.70       747.83       0.3158          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            541.13       326.89       868.02       0.4294          1.0546            1.0494         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            541.13       204.81       745.94       0.3157          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            541.13       325.63       866.75       0.4293          1.0546            1.0494         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            541.13       208.03       749.16       0.3157          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            541.13       332.20       873.32       0.4293          1.0547            1.0494         3.21
IVF-Binary-256-nl316-random (self)                       541.13       444.25       985.38       0.3296          1.0820            1.0840         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 803.43        86.98       890.41       0.0712          1.3661            1.3696         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                803.43        91.75       895.18       0.0712          1.3661            1.3696         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                803.43        87.96       891.40       0.0712          1.3661            1.3696         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                803.43       189.04       992.47       0.2836          1.1060            1.0947         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                803.43       312.49     1_115.92       0.3991          1.0670            1.0556         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               803.43       188.68       992.11       0.2834          1.1060            1.0947         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               803.43       300.39     1_103.82       0.3987          1.0670            1.0556         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               803.43       194.12       997.55       0.2834          1.1060            1.0947         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               803.43       304.99     1_108.42       0.3987          1.0670            1.0556         2.74
IVF-Binary-256-nl158-pca (self)                          803.43       405.84     1_209.28       0.2954          1.1018            1.0949         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                646.63        92.52       739.15       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                646.63        94.43       741.05       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                646.63        96.20       742.83       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               646.63       207.61       854.24       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               646.63       310.27       956.89       0.4111          1.0605            1.0529         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               646.63       195.60       842.23       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               646.63       319.93       966.56       0.4109          1.0605            1.0529         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               646.63       198.06       844.68       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               646.63       313.70       960.32       0.4109          1.0605            1.0529         2.93
IVF-Binary-256-nl223-pca (self)                          646.63       405.12     1_051.74       0.3086          1.0922            1.0903         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                799.48       101.83       901.31       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                799.48       101.56       901.04       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                799.48       103.85       903.33       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               799.48       206.16     1_005.63       0.3099          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               799.48       317.44     1_116.92       0.4237          1.0569            1.0501         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               799.48       205.36     1_004.84       0.3098          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               799.48       317.20     1_116.67       0.4237          1.0569            1.0501         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               799.48       209.88     1_009.36       0.3098          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               799.48       322.66     1_122.14       0.4236          1.0569            1.0501         3.21
IVF-Binary-256-nl316-pca (self)                          799.48       446.94     1_246.42       0.3216          1.0842            1.0848         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              723.45       120.18       843.63       0.0979          1.3172            1.3238         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             723.45       122.23       845.69       0.0979          1.3172            1.3238         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             723.45       125.27       848.72       0.0979          1.3172            1.3238         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             723.45       231.59       955.04       0.3289          1.0826            1.0789         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             723.45       340.62     1_064.07       0.4420          1.0501            1.0472         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            723.45       227.83       951.28       0.3288          1.0826            1.0789         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            723.45       341.25     1_064.70       0.4420          1.0501            1.0472         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            723.45       240.56       964.01       0.3288          1.0826            1.0789         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            723.45       348.61     1_072.06       0.4420          1.0501            1.0472         5.02
IVF-Binary-512-nl158-random (self)                       723.45       625.42     1_348.87       0.3408          1.0795            1.0827         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             570.33       129.82       700.15       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             570.33       209.24       779.57       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             570.33       134.30       704.63       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            570.33       247.47       817.80       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            570.33       356.56       926.89       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            570.33       238.17       808.50       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            570.33       361.37       931.70       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            570.33       262.52       832.85       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            570.33       363.58       933.91       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-random (self)                       570.33       568.69     1_139.02       0.3467          1.0771            1.0811         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             669.11       137.49       806.60       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             669.11       136.41       805.52       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             669.11       153.64       822.75       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            669.11       260.46       929.57       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            669.11       365.87     1_034.98       0.4550          1.0469            1.0448         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            669.11       246.89       916.00       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            669.11       361.47     1_030.58       0.4549          1.0469            1.0448         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            669.11       253.91       923.02       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            669.11       371.28     1_040.39       0.4549          1.0469            1.0448         5.48
IVF-Binary-512-nl316-random (self)                       669.11       604.46     1_273.57       0.3533          1.0738            1.0787         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)                 905.42       120.33     1_025.75       0.0991          1.3158            1.3193         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)                905.42       120.44     1_025.86       0.0991          1.3158            1.3193         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)                905.42       124.31     1_029.73       0.0991          1.3158            1.3193         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)                905.42       233.49     1_138.92       0.3315          1.0820            1.0771         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)                905.42       342.74     1_248.16       0.4459          1.0503            1.0460         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)               905.42       228.34     1_133.77       0.3314          1.0820            1.0771         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)               905.42       347.78     1_253.21       0.4458          1.0503            1.0460         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)               905.42       233.18     1_138.61       0.3314          1.0820            1.0771         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)               905.42       350.75     1_256.17       0.4458          1.0503            1.0460         5.02
IVF-Binary-512-nl158-pca (self)                          905.42       542.33     1_447.75       0.3418          1.0797            1.0813         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                757.95       129.41       887.37       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                757.95       132.98       890.93       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                757.95       132.72       890.67       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               757.95       243.85     1_001.80       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               757.95       354.11     1_112.06       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               757.95       246.09     1_004.04       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               757.95       357.24     1_115.19       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               757.95       242.28     1_000.24       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               757.95       367.38     1_125.34       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-pca (self)                          757.95       585.69     1_343.64       0.3477          1.0767            1.0799         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                819.58       136.60       956.18       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                819.58       137.35       956.93       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                819.58       143.40       962.98       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               819.58       249.52     1_069.10       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               819.58       366.31     1_185.89       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               819.58       248.39     1_067.97       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               819.58       380.24     1_199.82       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               819.58       259.53     1_079.11       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               819.58       378.70     1_198.28       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-pca (self)                          819.58       620.86     1_440.44       0.3534          1.0743            1.0778         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)             924.07       191.96     1_116.02       0.1345          1.2652            1.2700         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)            924.07       203.73     1_127.80       0.1345          1.2652            1.2700         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)            924.07       197.11     1_121.17       0.1345          1.2652            1.2700         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)            924.07       304.01     1_228.07       0.3775          1.0632            1.0658         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)            924.07       431.78     1_355.84       0.4935          1.0379            1.0386         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)           924.07       319.21     1_243.27       0.3775          1.0632            1.0658         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)           924.07       447.80     1_371.86       0.4935          1.0379            1.0386         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)           924.07       321.80     1_245.86       0.3775          1.0632            1.0658         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)           924.07       460.21     1_384.28       0.4935          1.0379            1.0386         9.57
IVF-Binary-1024-nl158-random (self)                      924.07       833.27     1_757.34       0.3852          1.0657            1.0708         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            800.14       201.44     1_001.58       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            800.14       200.87     1_001.01       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            800.14       205.57     1_005.70       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           800.14       330.69     1_130.83       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           800.14       447.02     1_247.15       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           800.14       323.07     1_123.21       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           800.14       462.45     1_262.59       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           800.14       331.97     1_132.11       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           800.14       462.02     1_262.16       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-random (self)                      800.14       866.47     1_666.60       0.3882          1.0648            1.0699         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            831.10       222.65     1_053.76       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            831.10       215.14     1_046.24       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            831.10       213.92     1_045.02       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           831.10       333.93     1_165.03       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           831.10       476.10     1_307.20       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           831.10       339.01     1_170.11       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           831.10       466.14     1_297.24       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           831.10       360.44     1_191.54       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           831.10       474.86     1_305.97       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-random (self)                      831.10       898.28     1_729.39       0.3916          1.0637            1.0688        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_121.23       193.43     1_314.67       0.1376          1.2595            1.2634         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_121.23       202.77     1_324.01       0.1376          1.2595            1.2634         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_121.23       199.48     1_320.71       0.1376          1.2595            1.2634         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_121.23       311.80     1_433.03       0.3834          1.0614            1.0637         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_121.23       442.03     1_563.26       0.5014          1.0366            1.0371         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_121.23       331.01     1_452.25       0.3834          1.0614            1.0637         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_121.23       451.29     1_572.52       0.5014          1.0366            1.0371         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_121.23       327.15     1_448.38       0.3834          1.0614            1.0637         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_121.23       469.77     1_591.00       0.5014          1.0366            1.0371         9.57
IVF-Binary-1024-nl158-pca (self)                       1_121.23       841.92     1_963.15       0.3894          1.0645            1.0690         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               981.91       205.73     1_187.64       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               981.91       201.38     1_183.29       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               981.91       206.36     1_188.27       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              981.91       320.44     1_302.34       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              981.91       448.77     1_430.68       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              981.91       321.71     1_303.61       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              981.91       463.95     1_445.86       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              981.91       333.07     1_314.98       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              981.91       462.92     1_444.83       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-pca (self)                         981.91       871.45     1_853.36       0.3926          1.0635            1.0681         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_040.60       213.92     1_254.52       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_040.60       211.26     1_251.86       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_040.60       226.96     1_267.55       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_040.60       336.16     1_376.75       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_040.60       469.30     1_509.90       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_040.60       340.48     1_381.07       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_040.60       469.62     1_510.21       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_040.60       350.30     1_390.90       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_040.60       479.52     1_520.11       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-pca (self)                       1_040.60       911.78     1_952.38       0.3956          1.0626            1.0672        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                553.69       371.22       924.91       0.1284          1.2835            1.2815         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               553.69       398.11       951.79       0.1284          1.2835            1.2815         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               553.69       380.90       934.58       0.1284          1.2835            1.2815         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               553.69       454.42     1_008.11       0.3643          1.0698            1.0695         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               553.69       871.74     1_425.42       0.4864          1.0404            1.0394         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              553.69       471.86     1_025.55       0.3642          1.0698            1.0695         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              553.69       836.45     1_390.14       0.4864          1.0404            1.0394         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              553.69       462.61     1_016.30       0.3642          1.0698            1.0695         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              553.69       840.22     1_393.91       0.4864          1.0404            1.0394         5.04
IVF-Binary-768-nl158-sign (self)                         553.69     1_282.41     1_836.09       0.3714          1.0711            1.0744         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               388.36       379.03       767.39       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               388.36       381.94       770.30       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               388.36       391.52       779.88       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              388.36       463.39       851.76       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              388.36       830.02     1_218.38       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              388.36       472.70       861.06       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              388.36       835.38     1_223.74       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              388.36       479.50       867.86       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              388.36       835.63     1_223.99       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-sign (self)                         388.36     1_311.01     1_699.37       0.3732          1.0703            1.0739         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               452.88       412.79       865.67       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               452.88       387.68       840.56       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               452.88       393.05       845.93       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              452.88       484.02       936.91       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              452.88       838.94     1_291.82       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              452.88       470.78       923.66       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              452.88       837.48     1_290.37       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              452.88       486.60       939.49       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              452.88       856.52     1_309.40       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-sign (self)                         452.88     1_457.83     1_910.71       0.3745          1.0699            1.0735         5.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.18       703.80       736.97       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.18     2_328.20     2_361.38       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 70.01       242.71       312.71       0.5519          1.8826            1.5884         1.78
ExhaustiveBinary-256-random-rf10 (query)                  70.01       369.92       439.93       0.9881          1.0022            1.0000         1.78
ExhaustiveBinary-256-random-rf20 (query)                  70.01       471.26       541.27       0.9980          1.0003            1.0000         1.78
ExhaustiveBinary-256-random (self)                        70.01     1_278.20     1_348.20       0.9881          1.0022            1.0000         1.78
ExhaustiveBinary-256-pca_no_rr (query)                   103.77       244.63       348.40       0.5930          1.6081            1.4152         1.78
ExhaustiveBinary-256-pca-rf10 (query)                    103.77       366.48       470.25       0.9919          1.0013            1.0000         1.78
ExhaustiveBinary-256-pca-rf20 (query)                    103.77       495.93       599.70       0.9988          1.0001            1.0000         1.78
ExhaustiveBinary-256-pca (self)                          103.77     1_218.25     1_322.01       0.9915          1.0014            1.0000         1.78
ExhaustiveBinary-512-random_no_rr (query)                 91.19       354.88       446.07       0.6306          1.5767            1.3633         3.55
ExhaustiveBinary-512-random-rf10 (query)                  91.19       495.03       586.22       0.9975          1.0004            1.0000         3.55
ExhaustiveBinary-512-random-rf20 (query)                  91.19       612.79       703.98       0.9998          1.0000            1.0000         3.55
ExhaustiveBinary-512-random (self)                        91.19     1_596.16     1_687.36       0.9973          1.0004            1.0000         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   112.80       352.90       465.70       0.6479          1.4884            1.3147         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    112.80       482.68       595.48       0.9983          1.0002            1.0000         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    112.80       614.48       727.28       0.9998          1.0000            1.0000         3.55
ExhaustiveBinary-512-pca (self)                          112.80     1_615.21     1_728.01       0.9981          1.0002            1.0000         3.55
ExhaustiveBinary-1024-random_no_rr (query)               125.09       570.31       695.40       0.6758          1.4452            1.2804         7.10
ExhaustiveBinary-1024-random-rf10 (query)                125.09       700.70       825.79       0.9995          1.0001            1.0000         7.10
ExhaustiveBinary-1024-random-rf20 (query)                125.09       789.78       914.87       0.9999          1.0000            1.0000         7.10
ExhaustiveBinary-1024-random (self)                      125.09     2_210.57     2_335.66       0.9993          1.0001            1.0000         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  150.58       550.65       701.23       0.6838          1.4142            1.2651         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   150.58       683.26       833.83       0.9996          1.0000            1.0000         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   150.58       785.34       935.91       1.0000          1.0000            1.0000         7.10
ExhaustiveBinary-1024-pca (self)                         150.58     2_157.94     2_308.51       0.9995          1.0001            1.0000         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   41.21       417.04       458.25       0.0376         19.4734           14.8778         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    41.21       450.66       491.87       0.1617          2.7567            2.6548         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    41.21       687.43       728.63       0.2739          1.9837            1.9249         1.53
ExhaustiveBinary-256-sign (self)                          41.21     1_470.64     1_511.85       0.1691          2.7353            2.6299         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              253.39        55.58       308.97       0.5659          1.6650            1.5101         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             253.39        63.40       316.79       0.5593          1.7235            1.5473         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             253.39        75.32       328.71       0.5573          1.7568            1.5619         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             253.39       116.75       370.14       0.9900          1.0019            1.0000         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             253.39       170.44       423.84       0.9963          1.0008            1.0000         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            253.39       126.28       379.67       0.9906          1.0017            1.0000         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            253.39       183.03       436.43       0.9986          1.0002            1.0000         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            253.39       136.87       390.26       0.9897          1.0018            1.0000         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            253.39       208.56       461.96       0.9984          1.0002            1.0000         1.93
IVF-Binary-256-nl158-random (self)                       253.39       321.46       574.85       0.9904          1.0017            1.0000         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             190.65        50.49       241.14       0.5628          1.6781            1.5260         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             190.65        53.88       244.53       0.5603          1.7037            1.5421         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             190.65        61.95       252.60       0.5576          1.7448            1.5600         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            190.65       116.84       307.49       0.9913          1.0015            1.0000         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            190.65       167.10       357.75       0.9984          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            190.65       116.77       307.42       0.9910          1.0016            1.0000         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            190.65       184.70       375.35       0.9986          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            190.65       126.27       316.92       0.9900          1.0017            1.0000         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            190.65       182.57       373.22       0.9985          1.0002            1.0000         2.00
IVF-Binary-256-nl223-random (self)                       190.65       305.52       496.17       0.9907          1.0016            1.0000         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             212.85        53.55       266.40       0.5631          1.6756            1.5249         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             212.85        54.09       266.94       0.5617          1.6898            1.5331         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             212.85        60.28       273.13       0.5587          1.7346            1.5511         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            212.85       114.24       327.09       0.9916          1.0014            1.0000         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            212.85       176.55       389.40       0.9987          1.0002            1.0000         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            212.85       114.43       327.28       0.9914          1.0014            1.0000         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            212.85       176.19       389.04       0.9988          1.0002            1.0000         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            212.85       123.25       336.10       0.9904          1.0017            1.0000         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            212.85       186.70       399.55       0.9986          1.0002            1.0000         2.09
IVF-Binary-256-nl316-random (self)                       212.85       292.68       505.53       0.9912          1.0015            1.0000         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 277.04        47.37       324.41       0.6041          1.4864            1.3741         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                277.04        57.26       334.30       0.5993          1.5196            1.3915         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                277.04        65.63       342.67       0.5977          1.5391            1.3979         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                277.04       113.58       390.62       0.9923          1.0014            1.0000         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                277.04       166.45       443.49       0.9966          1.0007            1.0000         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               277.04       121.60       398.64       0.9933          1.0010            1.0000         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               277.04       178.18       455.22       0.9990          1.0001            1.0000         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               277.04       128.98       406.02       0.9928          1.0011            1.0000         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               277.04       186.01       463.05       0.9990          1.0001            1.0000         1.93
IVF-Binary-256-nl158-pca (self)                          277.04       320.97       598.01       0.9929          1.0011            1.0000         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                203.65        49.79       253.44       0.6022          1.4952            1.3803         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                203.65        53.62       257.27       0.6001          1.5103            1.3880         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                203.65        61.90       265.55       0.5981          1.5331            1.3963         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               203.65       111.60       315.25       0.9935          1.0010            1.0000         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               203.65       164.12       367.77       0.9987          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               203.65       114.02       317.67       0.9933          1.0010            1.0000         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               203.65       169.22       372.87       0.9990          1.0001            1.0000         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               203.65       122.38       326.03       0.9928          1.0011            1.0000         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               203.65       181.03       384.68       0.9990          1.0001            1.0000         2.00
IVF-Binary-256-nl223-pca (self)                          203.65       287.02       490.66       0.9930          1.0011            1.0000         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                313.91        52.02       365.93       0.6016          1.4963            1.3821         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                313.91        53.18       367.09       0.6007          1.5047            1.3864         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                313.91        60.12       374.04       0.5987          1.5267            1.3946         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               313.91       110.96       424.87       0.9938          1.0009            1.0000         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               313.91       167.42       481.33       0.9989          1.0001            1.0000         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               313.91       112.10       426.02       0.9937          1.0010            1.0000         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               313.91       175.02       488.93       0.9991          1.0001            1.0000         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               313.91       119.85       433.77       0.9931          1.0011            1.0000         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               313.91       177.23       491.15       0.9991          1.0001            1.0000         2.09
IVF-Binary-256-nl316-pca (self)                          313.91       281.89       595.81       0.9933          1.0011            1.0000         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              263.44        66.01       329.45       0.6413          1.4450            1.3286         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             263.44        76.98       340.42       0.6358          1.4838            1.3485         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             263.44        90.15       353.59       0.6339          1.5064            1.3542         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             263.44       152.59       416.03       0.9959          1.0008            1.0000         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             263.44       191.41       454.85       0.9972          1.0007            1.0000         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            263.44       146.29       409.73       0.9980          1.0003            1.0000         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            263.44       202.26       465.70       0.9998          1.0000            1.0000         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            263.44       156.39       419.84       0.9978          1.0003            1.0000         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            263.44       217.47       480.91       0.9998          1.0000            1.0000         3.71
IVF-Binary-512-nl158-random (self)                       263.44       399.51       662.96       0.9978          1.0003            1.0000         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             225.93        69.73       295.65       0.6386          1.4543            1.3368         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             225.93        74.91       300.84       0.6363          1.4730            1.3448         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             225.93        89.87       315.80       0.6339          1.5008            1.3535         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            225.93       132.39       358.32       0.9978          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            225.93       186.94       412.87       0.9993          1.0001            1.0000         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            225.93       138.18       364.10       0.9980          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            225.93       195.04       420.97       0.9997          1.0000            1.0000         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            225.93       148.01       373.93       0.9979          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            225.93       211.82       437.75       0.9998          1.0000            1.0000         3.77
IVF-Binary-512-nl223-random (self)                       225.93       365.21       591.13       0.9978          1.0003            1.0000         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             258.69        70.68       329.37       0.6384          1.4561            1.3391         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             258.69        74.65       333.34       0.6372          1.4667            1.3435         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             258.69        83.02       341.70       0.6344          1.4971            1.3518         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            258.69       130.52       389.21       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            258.69       191.52       450.21       0.9995          1.0001            1.0000         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            258.69       132.58       391.27       0.9981          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            258.69       191.73       450.42       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            258.69       145.65       404.33       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            258.69       201.82       460.51       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-random (self)                       258.69       353.25       611.93       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 433.22        64.93       498.15       0.6577          1.3876            1.2868         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                433.22        77.61       510.83       0.6525          1.4199            1.3023         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                433.22        91.29       524.51       0.6509          1.4373            1.3074         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                433.22       129.28       562.50       0.9963          1.0008            1.0000         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                433.22       185.02       618.24       0.9971          1.0007            1.0000         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               433.22       142.53       575.75       0.9986          1.0002            1.0000         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               433.22       200.48       633.70       0.9998          1.0000            1.0000         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               433.22       165.82       599.04       0.9984          1.0002            1.0000         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               433.22       213.30       646.52       0.9999          1.0000            1.0000         3.71
IVF-Binary-512-nl158-pca (self)                          433.22       403.64       836.86       0.9985          1.0002            1.0000         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                214.20        68.61       282.81       0.6553          1.3966            1.2913         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                214.20        73.96       288.16       0.6532          1.4106            1.2977         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                214.20        86.63       300.83       0.6513          1.4322            1.3056         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               214.20       133.33       347.53       0.9983          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               214.20       202.12       416.32       0.9994          1.0001            1.0000         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               214.20       138.01       352.21       0.9985          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               214.20       194.65       408.85       0.9998          1.0000            1.0000         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               214.20       148.87       363.06       0.9984          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               214.20       208.19       422.38       0.9999          1.0000            1.0000         3.77
IVF-Binary-512-nl223-pca (self)                          214.20       375.35       589.55       0.9985          1.0002            1.0000         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                394.74        74.11       468.85       0.6548          1.3991            1.2940         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                394.74        73.57       468.31       0.6538          1.4070            1.2973         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                394.74        83.88       478.63       0.6515          1.4289            1.3052         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               394.74       133.50       528.24       0.9985          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               394.74       203.17       597.91       0.9995          1.0001            1.0000         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               394.74       136.93       531.68       0.9986          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               394.74       191.22       585.96       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               394.74       147.80       542.55       0.9985          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               394.74       206.28       601.02       0.9999          1.0000            1.0000         3.86
IVF-Binary-512-nl316-pca (self)                          394.74       355.52       750.26       0.9986          1.0002            1.0000         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             300.53        98.16       398.69       0.6850          1.3503            1.2541         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            300.53       125.64       426.17       0.6800          1.3813            1.2699         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            300.53       134.38       434.91       0.6782          1.3988            1.2746         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            300.53       167.12       467.65       0.9970          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            300.53       230.81       531.34       0.9972          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           300.53       185.23       485.76       0.9996          1.0001            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           300.53       246.57       547.10       0.9999          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           300.53       216.87       517.40       0.9996          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           300.53       302.66       603.19       0.9999          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-random (self)                      300.53       540.44       840.97       0.9994          1.0001            1.0000         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            389.15       103.57       492.73       0.6827          1.3604            1.2598         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            389.15       110.04       499.19       0.6806          1.3751            1.2657         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            389.15       128.21       517.36       0.6785          1.3958            1.2733         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           389.15       167.98       557.14       0.9991          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           389.15       232.06       621.22       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           389.15       175.16       564.31       0.9995          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           389.15       234.71       623.86       0.9998          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           389.15       197.61       586.76       0.9996          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           389.15       259.94       649.09       0.9999          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-random (self)                      389.15       507.57       896.72       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            248.50       106.00       354.50       0.6820          1.3626            1.2613         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            248.50       107.97       356.47       0.6810          1.3706            1.2646         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            248.50       122.48       370.98       0.6786          1.3927            1.2726         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           248.50       170.41       418.91       0.9993          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           248.50       227.11       475.61       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           248.50       171.41       419.90       0.9995          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           248.50       231.93       480.43       0.9998          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           248.50       185.98       434.47       0.9996          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           248.50       248.50       497.00       0.9999          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-random (self)                      248.50       485.50       734.00       0.9994          1.0001            1.0000         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                321.97        98.03       420.01       0.6928          1.3307            1.2401         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               321.97       121.02       442.99       0.6877          1.3588            1.2547         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               321.97       133.80       455.77       0.6861          1.3745            1.2595         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               321.97       164.18       486.15       0.9971          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               321.97       221.64       543.62       0.9972          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              321.97       192.06       514.03       0.9996          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              321.97       251.91       573.88       0.9999          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              321.97       204.94       526.91       0.9996          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              321.97       264.52       586.49       1.0000          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-pca (self)                         321.97       563.13       885.10       0.9996          1.0001            1.0000         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               254.35       103.20       357.55       0.6901          1.3419            1.2466         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               254.35       111.25       365.61       0.6881          1.3546            1.2524         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               254.35       131.49       385.85       0.6861          1.3743            1.2579         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              254.35       169.37       423.73       0.9992          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              254.35       225.03       479.39       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              254.35       174.70       429.05       0.9996          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              254.35       242.36       496.72       0.9998          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              254.35       195.65       450.00       0.9996          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              254.35       259.49       513.84       1.0000          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-pca (self)                         254.35       549.11       803.46       0.9995          1.0001            1.0000         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               303.08       105.53       408.61       0.6896          1.3424            1.2461         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               303.08       111.51       414.59       0.6887          1.3491            1.2492         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               303.08       132.70       435.78       0.6866          1.3683            1.2569         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              303.08       168.51       471.59       0.9994          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              303.08       226.51       529.59       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              303.08       171.21       474.29       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              303.08       232.96       536.04       0.9998          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              303.08       185.62       488.70       0.9997          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              303.08       248.35       551.43       1.0000          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-pca (self)                         303.08       488.08       791.16       0.9995          1.0001            1.0000         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                216.14       153.49       369.63       0.0702          6.5012            5.9593         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               216.14       169.48       385.62       0.0569          7.6990            7.0407         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               216.14       179.99       396.13       0.0516          8.5681            7.7948         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               216.14       192.31       408.45       0.4086          1.5860            1.5019         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               216.14       334.85       550.99       0.6588          1.2254            1.1711         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              216.14       205.31       421.46       0.3190          1.8128            1.7163         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              216.14       359.98       576.12       0.4987          1.4165            1.3496         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              216.14       217.15       433.29       0.2839          1.9440            1.8465         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              216.14       412.51       628.65       0.4258          1.5383            1.4599         1.68
IVF-Binary-256-nl158-sign (self)                         216.14       617.96       834.10       0.3247          1.8006            1.7051         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               176.34       150.21       326.55       0.0657          6.5478            6.0793         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               176.34       160.70       337.05       0.0605          7.0103            6.4875         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               176.34       175.46       351.80       0.0536          7.9113            7.3016         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              176.34       189.86       366.21       0.3689          1.6592            1.5777         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              176.34       330.09       506.44       0.5986          1.2821            1.2287         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              176.34       194.87       371.21       0.3351          1.7485            1.6627         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              176.34       350.87       527.22       0.5338          1.3563            1.2976         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              176.34       205.80       382.14       0.2928          1.8998            1.8082         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              176.34       360.56       536.90       0.4453          1.4917            1.4259         1.74
IVF-Binary-256-nl223-sign (self)                         176.34       589.03       765.37       0.3404          1.7398            1.6540         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               202.44       149.40       351.84       0.0654          6.5521            6.1037         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               202.44       152.90       355.34       0.0628          6.7792            6.3025         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               202.44       161.65       364.08       0.0562          7.5430            6.9699         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              202.44       189.37       391.81       0.3629          1.6757            1.5919         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              202.44       329.19       531.63       0.5856          1.2996            1.2410         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              202.44       190.30       392.74       0.3461          1.7205            1.6321         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              202.44       339.62       542.06       0.5530          1.3369            1.2786         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              202.44       203.29       405.73       0.3042          1.8584            1.7663         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              202.44       350.95       553.39       0.4668          1.4566            1.3918         1.84
IVF-Binary-256-nl316-sign (self)                         202.44       541.82       744.26       0.3516          1.7088            1.6228         1.84
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.17     1_325.76     1_394.93       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.17     4_380.38     4_449.56       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                138.94       266.24       405.18       0.5547          1.7646            1.5366         2.03
ExhaustiveBinary-256-random-rf10 (query)                 138.94       408.46       547.40       0.9898          1.0017            1.0000         2.03
ExhaustiveBinary-256-random-rf20 (query)                 138.94       541.59       680.53       0.9985          1.0002            1.0000         2.03
ExhaustiveBinary-256-random (self)                       138.94     1_291.52     1_430.46       0.9899          1.0016            1.0000         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   226.17       265.58       491.75       0.5767          1.6243            1.4311         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    226.17       406.39       632.56       0.9904          1.0016            1.0000         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    226.17       543.67       769.83       0.9984          1.0002            1.0000         2.03
ExhaustiveBinary-256-pca (self)                          226.17     1_295.61     1_521.78       0.9905          1.0016            1.0000         2.03
ExhaustiveBinary-512-random_no_rr (query)                204.21       375.65       579.85       0.6013          1.6760            1.4608         4.05
ExhaustiveBinary-512-random-rf10 (query)                 204.21       540.75       744.96       0.9977          1.0003            1.0000         4.05
ExhaustiveBinary-512-random-rf20 (query)                 204.21       674.25       878.46       0.9998          1.0000            1.0000         4.05
ExhaustiveBinary-512-random (self)                       204.21     1_694.84     1_899.04       0.9975          1.0003            1.0000         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   297.23       385.94       683.17       0.6443          1.4426            1.3064         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    297.23       524.04       821.28       0.9985          1.0002            1.0000         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    297.23       663.99       961.22       0.9999          1.0000            1.0000         4.05
ExhaustiveBinary-512-pca (self)                          297.23     1_699.20     1_996.44       0.9984          1.0002            1.0000         4.05
ExhaustiveBinary-1024-random_no_rr (query)               260.85       570.14       830.99       0.6624          1.4553            1.3048         8.11
ExhaustiveBinary-1024-random-rf10 (query)                260.85       720.80       981.65       0.9995          1.0001            1.0000         8.11
ExhaustiveBinary-1024-random-rf20 (query)                260.85       879.25     1_140.10       1.0000          1.0000            1.0000         8.11
ExhaustiveBinary-1024-random (self)                      260.85     2_375.46     2_636.31       0.9994          1.0001            1.0000         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  343.50       571.85       915.35       0.6865          1.3603            1.2383         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   343.50       734.57     1_078.07       0.9996          1.0001            1.0000         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   343.50       874.92     1_218.42       1.0000          1.0000            1.0000         8.11
ExhaustiveBinary-1024-pca (self)                         343.50     2_392.56     2_736.07       0.9996          1.0001            1.0000         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   83.84       665.34       749.18       0.0400         18.1511           13.6734         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    83.84       678.09       761.93       0.1821          2.5573            2.4620         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    83.84     1_029.11     1_112.96       0.3140          1.8429            1.7786         3.05
ExhaustiveBinary-512-sign (self)                          83.84     2_259.47     2_343.32       0.1897          2.5286            2.4283         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              426.43        81.06       507.50       0.5634          1.6373            1.4869         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             426.43        90.97       517.41       0.5600          1.6733            1.5065         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             426.43        99.95       526.39       0.5587          1.6948            1.5123         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             426.43       166.58       593.02       0.9915          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             426.43       257.94       684.37       0.9978          1.0004            1.0000         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            426.43       182.32       608.76       0.9913          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            426.43       270.22       696.66       0.9988          1.0001            1.0000         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            426.43       186.23       612.66       0.9906          1.0015            1.0000         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            426.43       274.37       700.81       0.9987          1.0002            1.0000         2.34
IVF-Binary-256-nl158-random (self)                       426.43       378.29       804.73       0.9915          1.0013            1.0000         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             309.83        76.68       386.51       0.5614          1.6502            1.4940         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             309.83        80.47       390.30       0.5601          1.6630            1.5026         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             309.83        87.86       397.69       0.5587          1.6842            1.5117         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            309.83       164.04       473.88       0.9922          1.0012            1.0000         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            309.83       257.37       567.21       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            309.83       166.96       476.79       0.9918          1.0013            1.0000         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            309.83       260.82       570.66       0.9989          1.0001            1.0000         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            309.83       173.68       483.52       0.9910          1.0014            1.0000         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            309.83       269.91       579.74       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-random (self)                       309.83       366.83       676.67       0.9920          1.0012            1.0000         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             361.98        81.51       443.49       0.5614          1.6495            1.4999         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             361.98        83.38       445.36       0.5610          1.6549            1.5018         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             361.98        90.63       452.61       0.5597          1.6741            1.5100         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            361.98       166.77       528.75       0.9924          1.0011            1.0000         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            361.98       266.45       628.43       0.9991          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            361.98       166.87       528.85       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            361.98       263.55       625.53       0.9990          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            361.98       176.25       538.23       0.9914          1.0013            1.0000         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            361.98       273.82       635.80       0.9988          1.0001            1.0000         2.65
IVF-Binary-256-nl316-random (self)                       361.98       375.75       737.72       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 520.06        71.24       591.29       0.5836          1.5300            1.4064         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                520.06        79.67       599.72       0.5809          1.5561            1.4172         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                520.06        86.06       606.12       0.5800          1.5725            1.4204         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                520.06       159.47       679.53       0.9915          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                520.06       260.99       781.05       0.9977          1.0004            1.0000         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               520.06       165.17       685.22       0.9915          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               520.06       271.26       791.32       0.9987          1.0002            1.0000         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               520.06       175.23       695.28       0.9911          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               520.06       271.78       791.84       0.9986          1.0002            1.0000         2.34
IVF-Binary-256-nl158-pca (self)                          520.06       385.13       905.19       0.9916          1.0014            1.0000         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                402.99        77.32       480.30       0.5829          1.5345            1.4098         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                402.99        80.72       483.71       0.5819          1.5433            1.4140         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                402.99        88.07       491.05       0.5807          1.5577            1.4197         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               402.99       164.78       567.77       0.9924          1.0012            1.0000         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               402.99       267.54       670.52       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               402.99       164.88       567.86       0.9919          1.0013            1.0000         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               402.99       270.66       673.65       0.9989          1.0001            1.0000         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               402.99       173.36       576.35       0.9913          1.0014            1.0000         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               402.99       269.73       672.71       0.9987          1.0002            1.0000         2.46
IVF-Binary-256-nl223-pca (self)                          402.99       361.04       764.03       0.9921          1.0013            1.0000         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                453.67        81.22       534.89       0.5828          1.5372            1.4101         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                453.67        83.48       537.16       0.5823          1.5411            1.4120         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                453.67        90.94       544.61       0.5813          1.5534            1.4174         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               453.67       174.35       628.03       0.9923          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               453.67       259.93       713.60       0.9989          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               453.67       166.27       619.95       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               453.67       263.72       717.40       0.9989          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               453.67       182.77       636.44       0.9915          1.0013            1.0000         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               453.67       279.84       733.51       0.9988          1.0002            1.0000         2.65
IVF-Binary-256-nl316-pca (self)                          453.67       363.68       817.35       0.9923          1.0012            1.0000         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              501.73        99.01       600.74       0.6086          1.5700            1.4226         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             501.73       117.16       618.89       0.6048          1.6057            1.4407         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             501.73       122.35       624.08       0.6035          1.6257            1.4476         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             501.73       187.33       689.06       0.9971          1.0004            1.0000         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             501.73       281.76       783.49       0.9985          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            501.73       196.64       698.37       0.9981          1.0002            1.0000         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            501.73       297.99       799.72       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            501.73       209.08       710.81       0.9979          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            501.73       309.46       811.19       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-random (self)                       501.73       492.80       994.52       0.9980          1.0003            1.0000         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             387.80       103.58       491.38       0.6070          1.5829            1.4302         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             387.80       108.49       496.30       0.6056          1.5947            1.4377         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             387.80       120.82       508.62       0.6042          1.6130            1.4461         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            387.80       192.51       580.32       0.9982          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            387.80       287.54       675.34       0.9996          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            387.80       194.22       582.03       0.9983          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            387.80       293.05       680.85       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            387.80       206.37       594.18       0.9980          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            387.80       306.42       694.22       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-random (self)                       387.80       468.43       856.23       0.9982          1.0002            1.0000         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             440.62       108.51       549.13       0.6066          1.5816            1.4306         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             440.62       117.94       558.57       0.6060          1.5872            1.4332         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             440.62       120.60       561.23       0.6046          1.6067            1.4417         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            440.62       194.03       634.66       0.9984          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            440.62       299.71       740.33       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            440.62       196.95       637.58       0.9984          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            440.62       295.00       735.62       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            440.62       205.69       646.31       0.9982          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            440.62       305.31       745.94       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-random (self)                       440.62       482.43       923.05       0.9983          1.0002            1.0000         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 588.54        97.55       686.09       0.6495          1.3870            1.2897         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                588.54       109.94       698.48       0.6469          1.4063            1.2984         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                588.54       125.84       714.38       0.6459          1.4169            1.3015         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                588.54       185.53       774.08       0.9975          1.0004            1.0000         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                588.54       284.79       873.33       0.9985          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               588.54       201.01       789.55       0.9986          1.0002            1.0000         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               588.54       296.79       885.33       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               588.54       216.82       805.36       0.9986          1.0002            1.0000         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               588.54       308.67       897.21       0.9999          1.0000            1.0000         4.36
IVF-Binary-512-nl158-pca (self)                          588.54       492.27     1_080.81       0.9986          1.0002            1.0000         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                482.31       103.97       586.28       0.6485          1.3923            1.2910         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                482.31       108.78       591.09       0.6475          1.3989            1.2951         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                482.31       128.34       610.65       0.6463          1.4102            1.2992         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               482.31       193.18       675.49       0.9986          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               482.31       293.96       776.27       0.9996          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               482.31       199.25       681.56       0.9987          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               482.31       299.08       781.39       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               482.31       206.96       689.27       0.9986          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               482.31       314.37       796.68       0.9999          1.0000            1.0000         4.49
IVF-Binary-512-nl223-pca (self)                          482.31       476.70       959.01       0.9987          1.0002            1.0000         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                527.40       108.35       635.75       0.6479          1.3962            1.2944         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                527.40       110.85       638.25       0.6475          1.3988            1.2956         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                527.40       121.77       649.17       0.6465          1.4082            1.2988         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               527.40       201.49       728.89       0.9987          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               527.40       292.88       820.28       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               527.40       196.11       723.51       0.9987          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               527.40       301.14       828.54       0.9999          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               527.40       206.28       733.68       0.9986          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               527.40       317.67       845.07       0.9999          1.0000            1.0000         4.67
IVF-Binary-512-nl316-pca (self)                          527.40       469.10       996.50       0.9987          1.0001            1.0000         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             595.31       148.56       743.88       0.6684          1.3902            1.2852         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            595.31       173.69       769.00       0.6650          1.4127            1.2951         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            595.31       180.99       776.31       0.6638          1.4277            1.2989         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            595.31       240.07       835.39       0.9982          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            595.31       340.65       935.96       0.9985          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           595.31       257.36       852.68       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           595.31       373.18       968.49       0.9999          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           595.31       276.59       871.91       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           595.31       382.98       978.29       0.9999          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-random (self)                      595.31       718.77     1_314.08       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            438.14       157.99       596.13       0.6665          1.4019            1.2893         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            438.14       165.69       603.83       0.6653          1.4101            1.2935         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            438.14       178.16       616.30       0.6639          1.4229            1.2995         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           438.14       260.07       698.21       0.9994          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           438.14       350.60       788.74       0.9997          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           438.14       256.06       694.20       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           438.14       361.21       799.34       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           438.14       281.34       719.47       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           438.14       381.12       819.26       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-random (self)                      438.14       679.43     1_117.56       0.9995          1.0001            1.0000         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            510.49       175.97       686.46       0.6661          1.4029            1.2911         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            510.49       163.90       674.39       0.6658          1.4056            1.2923         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            510.49       178.69       689.17       0.6646          1.4176            1.2976         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           510.49       250.75       761.24       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           510.49       362.88       873.37       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           510.49       253.05       763.54       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           510.49       359.35       869.84       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           510.49       271.79       782.28       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           510.49       383.44       893.93       1.0000          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-random (self)                      510.49       675.52     1_186.01       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                642.76       148.91       791.68       0.6911          1.3166            1.2268         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               642.76       165.16       807.93       0.6886          1.3332            1.2328         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               642.76       183.12       825.88       0.6877          1.3423            1.2348         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               642.76       238.99       881.75       0.9983          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               642.76       335.72       978.49       0.9985          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              642.76       257.00       899.77       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              642.76       363.81     1_006.57       0.9999          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              642.76       276.30       919.06       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              642.76       381.42     1_024.18       1.0000          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-pca (self)                         642.76       730.75     1_373.51       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               540.32       161.04       701.35       0.6899          1.3227            1.2295         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               540.32       164.52       704.84       0.6889          1.3281            1.2312         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               540.32       179.70       720.02       0.6878          1.3378            1.2349         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              540.32       247.87       788.19       0.9994          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              540.32       353.76       894.08       0.9997          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              540.32       256.09       796.41       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              540.32       358.66       898.97       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              540.32       305.80       846.12       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              540.32       381.86       922.17       1.0000          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-pca (self)                         540.32       694.63     1_234.95       0.9996          1.0000            1.0000         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               598.50       168.46       766.96       0.6894          1.3254            1.2310         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               598.50       171.76       770.26       0.6891          1.3273            1.2321         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               598.50       181.69       780.19       0.6881          1.3357            1.2348         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              598.50       256.64       855.14       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              598.50       437.70     1_036.20       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              598.50       270.94       869.43       0.9997          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              598.50       375.05       973.55       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              598.50       284.00       882.50       0.9997          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              598.50       402.18     1_000.67       1.0000          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-pca (self)                         598.50       704.61     1_303.11       0.9996          1.0000            1.0000         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                461.56       259.67       721.23       0.0599          7.8187            7.0837         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               461.56       279.17       740.72       0.0531          8.8976            7.9526         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               461.56       296.50       758.05       0.0490          9.8779            8.5677         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               461.56       331.70       793.26       0.3280          1.8159            1.7167         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               461.56       588.28     1_049.83       0.5253          1.3907            1.3172         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              461.56       343.40       804.96       0.2847          1.9641            1.8465         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              461.56       603.52     1_065.08       0.4484          1.5123            1.4339         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              461.56       375.68       837.24       0.2613          2.0647            1.9344         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              461.56       623.92     1_085.47       0.4068          1.5960            1.5104         3.36
IVF-Binary-512-nl158-sign (self)                         461.56       957.73     1_419.29       0.2912          1.9452            1.8236         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               273.77       261.67       535.44       0.0577          7.8281            7.1585         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               273.77       266.91       540.68       0.0546          8.3001            7.5057         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               273.77       288.86       562.62       0.0505          9.1439            8.1402         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              273.77       329.25       603.01       0.3147          1.8520            1.7431         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              273.77       583.99       857.75       0.5027          1.4125            1.3453         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              273.77       334.98       608.74       0.2947          1.9188            1.8045         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              273.77       612.94       886.71       0.4678          1.4692            1.3975         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              273.77       356.34       630.11       0.2692          2.0240            1.8933         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              273.77       678.63       952.40       0.4177          1.5636            1.4849         3.49
IVF-Binary-512-nl223-sign (self)                         273.77     1_131.96     1_405.73       0.3024          1.8948            1.7792         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               395.37       307.46       702.84       0.0577          7.7120            7.0592         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               395.37       297.51       692.89       0.0559          7.9326            7.2580         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               395.37       274.31       669.68       0.0521          8.6287            7.8189         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              395.37       328.05       723.42       0.3158          1.8398            1.7379         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              395.37       585.81       981.18       0.5020          1.4135            1.3477         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              395.37       337.09       732.46       0.3056          1.8727            1.7707         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              395.37       581.34       976.71       0.4830          1.4414            1.3763         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              395.37       342.50       737.87       0.2803          1.9712            1.8511         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              395.37       596.89       992.26       0.4348          1.5263            1.4540         3.67
IVF-Binary-512-nl316-sign (self)                         395.37       907.73     1_303.10       0.3123          1.8552            1.7464         3.67
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.96     1_893.84     1_994.81       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.96     6_366.54     6_467.50       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                191.57       290.13       481.71       0.5361          1.8068            1.5908         2.28
ExhaustiveBinary-256-random-rf10 (query)                 191.57       442.63       634.21       0.9868          1.0022            1.0000         2.28
ExhaustiveBinary-256-random-rf20 (query)                 191.57       620.61       812.18       0.9980          1.0003            1.0000         2.28
ExhaustiveBinary-256-random (self)                       191.57     1_399.74     1_591.31       0.9876          1.0021            1.0000         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   393.22       290.54       683.75       0.5754          1.5495            1.4128         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    393.22       449.66       842.87       0.9895          1.0018            1.0000         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    393.22       596.23       989.45       0.9983          1.0002            1.0000         2.28
ExhaustiveBinary-256-pca (self)                          393.22     1_397.15     1_790.37       0.9897          1.0017            1.0000         2.28
ExhaustiveBinary-512-random_no_rr (query)                298.47       400.24       698.71       0.5866          1.6778            1.4946         4.55
ExhaustiveBinary-512-random-rf10 (query)                 298.47       583.38       881.85       0.9966          1.0005            1.0000         4.55
ExhaustiveBinary-512-random-rf20 (query)                 298.47       740.55     1_039.02       0.9997          1.0001            1.0000         4.55
ExhaustiveBinary-512-random (self)                       298.47     1_818.13     2_116.60       0.9969          1.0004            1.0000         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   488.84       411.39       900.23       0.6388          1.4217            1.3032         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    488.84       564.96     1_053.80       0.9979          1.0003            1.0000         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    488.84       748.00     1_236.84       0.9998          1.0000            1.0000         4.55
ExhaustiveBinary-512-pca (self)                          488.84     1_804.02     2_292.86       0.9981          1.0002            1.0000         4.55
ExhaustiveBinary-1024-random_no_rr (query)               497.71       622.04     1_119.76       0.6446          1.4909            1.3512         9.11
ExhaustiveBinary-1024-random-rf10 (query)                497.71       798.10     1_295.81       0.9993          1.0001            1.0000         9.11
ExhaustiveBinary-1024-random-rf20 (query)                497.71       984.15     1_481.86       0.9999          1.0000            1.0000         9.11
ExhaustiveBinary-1024-random (self)                      497.71     2_645.39     3_143.10       0.9994          1.0001            1.0000         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  693.43       639.18     1_332.61       0.6795          1.3452            1.2483         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   693.43       802.88     1_496.31       0.9996          1.0001            1.0000         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   693.43       993.88     1_687.31       1.0000          1.0000            1.0000         9.11
ExhaustiveBinary-1024-pca (self)                         693.43     2_634.26     3_327.70       0.9997          1.0000            1.0000         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  127.40       799.14       926.54       0.0420         17.7082           13.0970         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   127.40       884.80     1_012.20       0.1896          2.5240            2.4052         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   127.40     1_348.55     1_475.94       0.3229          1.8300            1.7348         4.58
ExhaustiveBinary-768-sign (self)                         127.40     2_816.88     2_944.27       0.1997          2.4832            2.3546         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              644.58       103.48       748.07       0.5428          1.7090            1.5496         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             644.58       115.72       760.30       0.5406          1.7334            1.5625         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             644.58       120.24       764.83       0.5396          1.7531            1.5705         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             644.58       206.24       850.83       0.9891          1.0018            1.0000         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             644.58       324.96       969.54       0.9982          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            644.58       213.04       857.62       0.9884          1.0020            1.0000         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            644.58       331.75       976.33       0.9984          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            644.58       229.13       873.72       0.9878          1.0021            1.0000         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            644.58       341.32       985.90       0.9982          1.0002            1.0000         2.74
IVF-Binary-256-nl158-random (self)                       644.58       497.75     1_142.34       0.9891          1.0018            1.0000         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             447.44       106.07       553.50       0.5422          1.7157            1.5515         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             447.44       110.75       558.18       0.5414          1.7255            1.5576         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             447.44       130.94       578.37       0.5404          1.7477            1.5654         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            447.44       211.88       659.32       0.9890          1.0018            1.0000         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            447.44       328.10       775.53       0.9986          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            447.44       215.22       662.66       0.9885          1.0019            1.0000         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            447.44       341.57       789.01       0.9985          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            447.44       214.30       661.73       0.9878          1.0021            1.0000         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            447.44       337.65       785.09       0.9983          1.0002            1.0000         2.93
IVF-Binary-256-nl223-random (self)                       447.44       462.09       909.52       0.9892          1.0018            1.0000         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             518.68       108.11       626.79       0.5421          1.7133            1.5522         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             518.68       108.17       626.84       0.5417          1.7180            1.5546         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             518.68       114.14       632.81       0.5407          1.7339            1.5610         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            518.68       217.97       736.65       0.9892          1.0018            1.0000         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            518.68       333.46       852.13       0.9987          1.0002            1.0000         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            518.68       214.33       733.01       0.9889          1.0018            1.0000         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            518.68       344.23       862.90       0.9987          1.0002            1.0000         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            518.68       221.31       739.99       0.9882          1.0020            1.0000         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            518.68       342.51       861.18       0.9985          1.0002            1.0000         3.21
IVF-Binary-256-nl316-random (self)                       518.68       483.41     1_002.08       0.9895          1.0017            1.0000         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 805.00        89.67       894.68       0.5809          1.4971            1.3930         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                805.00       101.08       906.09       0.5792          1.5101            1.3989         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                805.00       105.32       910.33       0.5786          1.5188            1.4015         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                805.00       211.67     1_016.68       0.9910          1.0014            1.0000         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                805.00       311.46     1_116.46       0.9984          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               805.00       208.58     1_013.59       0.9906          1.0015            1.0000         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               805.00       320.02     1_125.02       0.9987          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               805.00       218.26     1_023.26       0.9902          1.0016            1.0000         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               805.00       327.34     1_132.35       0.9985          1.0002            1.0000         2.74
IVF-Binary-256-nl158-pca (self)                          805.00       461.62     1_266.62       0.9909          1.0014            1.0000         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                663.65        98.82       762.47       0.5803          1.5034            1.3951         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                663.65       100.35       764.00       0.5797          1.5083            1.3974         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                663.65       109.73       773.39       0.5789          1.5174            1.3997         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               663.65       207.66       871.32       0.9910          1.0015            1.0000         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               663.65       329.36       993.02       0.9987          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               663.65       206.44       870.10       0.9906          1.0015            1.0000         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               663.65       325.74       989.40       0.9987          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               663.65       215.95       879.61       0.9902          1.0016            1.0000         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               663.65       338.00     1_001.65       0.9985          1.0002            1.0000         2.93
IVF-Binary-256-nl223-pca (self)                          663.65       455.39     1_119.05       0.9910          1.0014            1.0000         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                715.20       105.65       820.85       0.5801          1.5018            1.3952         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                715.20       106.54       821.74       0.5799          1.5047            1.3966         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                715.20       114.12       829.32       0.5792          1.5123            1.3987         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               715.20       212.26       927.46       0.9912          1.0014            1.0000         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               715.20       338.26     1_053.45       0.9988          1.0001            1.0000         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               715.20       212.65       927.85       0.9910          1.0014            1.0000         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               715.20       331.58     1_046.78       0.9988          1.0001            1.0000         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               715.20       218.87       934.07       0.9903          1.0016            1.0000         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               715.20       349.03     1_064.23       0.9986          1.0002            1.0000         3.21
IVF-Binary-256-nl316-pca (self)                          715.20       472.43     1_187.62       0.9914          1.0013            1.0000         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              724.55       126.34       850.90       0.5923          1.6023            1.4620         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             724.55       138.19       862.75       0.5899          1.6243            1.4744         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             724.55       150.94       875.49       0.5888          1.6417            1.4804         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             724.55       235.49       960.05       0.9971          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             724.55       366.90     1_091.46       0.9992          1.0001            1.0000         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            724.55       247.43       971.99       0.9971          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            724.55       371.11     1_095.66       0.9998          1.0000            1.0000         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            724.55       257.06       981.61       0.9969          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            724.55       392.06     1_116.61       0.9997          1.0000            1.0000         5.02
IVF-Binary-512-nl158-random (self)                       724.55       613.21     1_337.76       0.9974          1.0003            1.0000         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             561.42       137.48       698.90       0.5911          1.6103            1.4676         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             561.42       138.54       699.96       0.5902          1.6197            1.4730         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             561.42       151.11       712.53       0.5889          1.6399            1.4803         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            561.42       244.15       805.57       0.9973          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            561.42       380.40       941.82       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            561.42       247.46       808.88       0.9972          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            561.42       374.92       936.33       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            561.42       261.24       822.65       0.9970          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            561.42       390.36       951.78       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-random (self)                       561.42       607.56     1_168.97       0.9974          1.0003            1.0000         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             659.45       143.35       802.80       0.5912          1.6086            1.4684         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             659.45       144.53       803.98       0.5909          1.6125            1.4703         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             659.45       154.20       813.66       0.5898          1.6268            1.4764         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            659.45       255.56       915.01       0.9974          1.0003            1.0000         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            659.45       380.09     1_039.55       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            659.45       251.70       911.15       0.9974          1.0004            1.0000         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            659.45       383.00     1_042.45       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            659.45       273.96       933.41       0.9971          1.0004            1.0000         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            659.45       395.46     1_054.91       0.9997          1.0000            1.0000         5.48
IVF-Binary-512-nl316-random (self)                       659.45       622.22     1_281.67       0.9976          1.0003            1.0000         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)                 916.62       127.84     1_044.46       0.6430          1.3832            1.2899         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)                916.62       138.08     1_054.70       0.6414          1.3947            1.2951         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)                916.62       149.39     1_066.01       0.6405          1.4045            1.2983         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)                916.62       241.02     1_157.64       0.9980          1.0003            1.0000         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)                916.62       358.25     1_274.87       0.9993          1.0001            1.0000         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)               916.62       246.62     1_163.24       0.9982          1.0002            1.0000         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)               916.62       371.23     1_287.85       0.9998          1.0000            1.0000         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)               916.62       259.19     1_175.81       0.9980          1.0003            1.0000         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)               916.62       407.81     1_324.43       0.9998          1.0000            1.0000         5.02
IVF-Binary-512-nl158-pca (self)                          916.62       617.69     1_534.31       0.9983          1.0002            1.0000         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                758.92       137.48       896.40       0.6422          1.3884            1.2919         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                758.92       138.80       897.72       0.6415          1.3935            1.2938         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                758.92       159.86       918.77       0.6407          1.4024            1.2975         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               758.92       242.78     1_001.70       0.9983          1.0002            1.0000         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               758.92       365.18     1_124.10       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               758.92       245.34     1_004.25       0.9983          1.0002            1.0000         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               758.92       380.67     1_139.59       0.9998          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               758.92       260.61     1_019.53       0.9981          1.0003            1.0000         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               758.92       383.03     1_141.95       0.9998          1.0000            1.0000         5.21
IVF-Binary-512-nl223-pca (self)                          758.92       615.62     1_374.54       0.9984          1.0002            1.0000         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                829.63       142.31       971.94       0.6423          1.3903            1.2927         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                829.63       150.92       980.55       0.6420          1.3925            1.2937         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                829.63       155.27       984.90       0.6414          1.3991            1.2961         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               829.63       249.08     1_078.71       0.9984          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               829.63       375.64     1_205.27       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               829.63       264.95     1_094.58       0.9983          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               829.63       381.39     1_211.02       0.9999          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               829.63       263.58     1_093.21       0.9982          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               829.63       391.09     1_220.72       0.9999          1.0000            1.0000         5.48
IVF-Binary-512-nl316-pca (self)                          829.63       658.33     1_487.95       0.9985          1.0002            1.0000         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)             922.46       206.62     1_129.09       0.6491          1.4436            1.3314         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)            922.46       215.98     1_138.44       0.6468          1.4602            1.3409         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)            922.46       234.33     1_156.80       0.6457          1.4722            1.3447         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)            922.46       338.79     1_261.25       0.9990          1.0002            1.0000         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)            922.46       462.10     1_384.56       0.9993          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)           922.46       344.16     1_266.63       0.9994          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)           922.46       507.98     1_430.45       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)           922.46       373.90     1_296.36       0.9994          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)           922.46       505.16     1_427.62       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-random (self)                      922.46       948.09     1_870.55       0.9995          1.0001            1.0000         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            759.19       210.81       970.01       0.6479          1.4492            1.3354         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            759.19       226.84       986.04       0.6470          1.4558            1.3394         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            759.19       234.57       993.77       0.6459          1.4693            1.3443         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           759.19       338.12     1_097.31       0.9993          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           759.19       469.44     1_228.63       0.9998          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           759.19       345.98     1_105.18       0.9994          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           759.19       481.70     1_240.89       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           759.19       369.28     1_128.48       0.9994          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           759.19       507.40     1_266.60       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-random (self)                      759.19       920.16     1_679.36       0.9995          1.0001            1.0000         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            833.61       221.98     1_055.60       0.6477          1.4477            1.3364        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            833.61       229.18     1_062.80       0.6473          1.4509            1.3386        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            833.61       249.99     1_083.61       0.6464          1.4612            1.3420        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           833.61       356.69     1_190.30       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           833.61       485.36     1_318.97       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           833.61       369.99     1_203.60       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           833.61       489.93     1_323.55       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           833.61       375.71     1_209.33       0.9994          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           833.61       520.37     1_353.98       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-random (self)                      833.61       941.41     1_775.03       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_128.52       204.02     1_332.54       0.6828          1.3188            1.2377         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_128.52       218.49     1_347.01       0.6811          1.3289            1.2434         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_128.52       244.76     1_373.28       0.6804          1.3356            1.2451         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_128.52       322.65     1_451.17       0.9991          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_128.52       453.68     1_582.20       0.9993          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_128.52       343.92     1_472.44       0.9996          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_128.52       485.76     1_614.29       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_128.52       368.79     1_497.31       0.9996          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_128.52       503.50     1_632.02       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-pca (self)                       1_128.52       940.48     2_069.00       0.9997          1.0000            1.0000         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               960.24       210.90     1_171.13       0.6818          1.3245            1.2403         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               960.24       215.19     1_175.42       0.6812          1.3284            1.2421         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               960.24       232.62     1_192.86       0.6805          1.3347            1.2444         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              960.24       344.79     1_305.02       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              960.24       474.37     1_434.61       0.9998          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              960.24       353.18     1_313.42       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              960.24       489.66     1_449.89       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              960.24       371.14     1_331.38       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              960.24       506.36     1_466.59       1.0000          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-pca (self)                         960.24       932.47     1_892.71       0.9997          1.0000            1.0000         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_057.87       224.93     1_282.80       0.6816          1.3253            1.2414        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_057.87       223.95     1_281.82       0.6814          1.3274            1.2423        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_057.87       235.95     1_293.82       0.6807          1.3324            1.2441        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_057.87       361.24     1_419.11       0.9996          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_057.87       484.62     1_542.49       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_057.87       354.75     1_412.62       0.9997          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_057.87       499.90     1_557.77       1.0000          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_057.87       381.75     1_439.62       0.9996          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_057.87       512.09     1_569.96       1.0000          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-pca (self)                       1_057.87       954.34     2_012.22       0.9997          1.0000            1.0000        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                549.03       377.64       926.67       0.0583          8.1268            7.2961         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               549.03       383.33       932.36       0.0529          9.3091            7.9708         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               549.03       401.19       950.22       0.0505         10.1556            8.5015         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               549.03       457.87     1_006.90       0.3170          1.8630            1.7551         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               549.03       811.16     1_360.19       0.4855          1.4615            1.3677         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              549.03       469.42     1_018.44       0.2845          1.9753            1.8503         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              549.03       841.73     1_390.76       0.4332          1.5441            1.4471         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              549.03       484.51     1_033.54       0.2675          2.0445            1.9133         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              549.03       864.13     1_413.16       0.4073          1.5928            1.4944         5.04
IVF-Binary-768-nl158-sign (self)                         549.03     1_337.30     1_886.33       0.2972          1.9369            1.8085         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               388.03       374.79       762.83       0.0576          8.2518            7.3733         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               388.03       387.34       775.37       0.0551          8.6834            7.6674         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               388.03       397.50       785.53       0.0516          9.5662            8.2933         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              388.03       461.39       849.42       0.3089          1.8833            1.7710         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              388.03       859.78     1_247.82       0.4712          1.4806            1.3939         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              388.03       469.42       857.46       0.2945          1.9305            1.8092         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              388.03       844.05     1_232.08       0.4486          1.5152            1.4266         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              388.03       480.86       868.89       0.2746          2.0094            1.8730         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              388.03       859.95     1_247.98       0.4160          1.5734            1.4836         5.23
IVF-Binary-768-nl223-sign (self)                         388.03     1_317.49     1_705.53       0.3066          1.8971            1.7753         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               463.80       383.85       847.65       0.0578          8.0396            7.2472         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               463.80       388.08       851.88       0.0567          8.2545            7.4105         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               463.80       411.75       875.55       0.0535          8.9914            7.9034         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              463.80       471.50       935.30       0.3154          1.8548            1.7481         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              463.80       836.54     1_300.33       0.4766          1.4696            1.3796         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              463.80       473.39       937.19       0.3078          1.8784            1.7688         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              463.80       844.93     1_308.73       0.4650          1.4877            1.3979         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              463.80       497.71       961.50       0.2871          1.9530            1.8316         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              463.80       860.62     1_324.41       0.4311          1.5454            1.4535         5.51
IVF-Binary-768-nl316-sign (self)                         463.80     1_355.80     1_819.60       0.3198          1.8447            1.7339         5.51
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
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.41       680.47       712.88       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.41     2_260.25     2_292.66       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             230.05        62.35       292.40       0.4587          1.0613            1.0633         2.56
ExhaustiveRaBitQ-rf5 (query)                             230.05       112.71       342.76       0.8093          1.0067            1.0054         2.56
ExhaustiveRaBitQ-rf10 (query)                            230.05       160.55       390.60       0.9208          1.0021            1.0006         2.56
ExhaustiveRaBitQ-rf20 (query)                            230.05       240.06       470.11       0.9802          1.0004            1.0000         2.56
ExhaustiveRaBitQ-rfB (query)                             230.05       153.08       383.14       0.9787          1.0005            1.0000         2.56
ExhaustiveRaBitQ (self)                                  230.05       502.74       732.80       0.9199          1.0022            1.0007         2.56
IVF-RaBitQ-nl158-np7-rf0 (query)                         248.62        47.44       296.06       0.4737          1.0570            1.0594         2.68
IVF-RaBitQ-nl158-np12-rf0 (query)                        248.62        53.14       301.76       0.4737          1.0570            1.0594         2.68
IVF-RaBitQ-nl158-np17-rf0 (query)                        248.62        51.71       300.33       0.4737          1.0570            1.0594         2.68
IVF-RaBitQ-nl158-np7-rf10 (query)                        248.62       127.14       375.76       0.9287          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np7-rf20 (query)                        248.62       191.44       440.06       0.9829          1.0004            1.0000         2.68
IVF-RaBitQ-nl158-np7-rfB (query)                         248.62       110.10       358.72       0.9781          1.0005            1.0000         2.68
IVF-RaBitQ-nl158-np12-rf10 (query)                       248.62       127.81       376.43       0.9287          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np12-rf20 (query)                       248.62       195.87       444.49       0.9829          1.0004            1.0000         2.68
IVF-RaBitQ-nl158-np12-rfB (query)                        248.62       112.75       361.37       0.9781          1.0005            1.0000         2.68
IVF-RaBitQ-nl158-np17-rf10 (query)                       248.62       139.90       388.52       0.9287          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np17-rf20 (query)                       248.62       209.75       458.37       0.9829          1.0004            1.0000         2.68
IVF-RaBitQ-nl158-np17-rfB (query)                        248.62       114.61       363.23       0.9781          1.0005            1.0000         2.68
IVF-RaBitQ-nl158 (self)                                  248.62       350.29       598.91       0.9781          1.0005            1.0000         2.68
IVF-RaBitQ-nl223-np11-rf0 (query)                        188.30        50.06       238.36       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np14-rf0 (query)                        188.30        51.66       239.96       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np21-rf0 (query)                        188.30        54.92       243.22       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np11-rf10 (query)                       188.30       127.20       315.50       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np11-rf20 (query)                       188.30       190.70       379.00       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np11-rfB (query)                        188.30       109.58       297.89       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf10 (query)                       188.30       125.87       314.17       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np14-rf20 (query)                       188.30       192.31       380.61       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np14-rfB (query)                        188.30       108.01       296.31       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf10 (query)                       188.30       128.38       316.68       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np21-rf20 (query)                       188.30       196.74       385.04       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np21-rfB (query)                        188.30       111.18       299.48       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223 (self)                                  188.30       352.29       540.59       0.9781          1.0005            1.0000         2.83
IVF-RaBitQ-nl316-np15-rf0 (query)                        242.16        52.73       294.89       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np17-rf0 (query)                        242.16        53.04       295.21       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np25-rf0 (query)                        242.16        57.16       299.33       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np15-rf10 (query)                       242.16       125.76       367.93       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np15-rf20 (query)                       242.16       190.44       432.60       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np15-rfB (query)                        242.16       106.29       348.46       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316-np17-rf10 (query)                       242.16       128.24       370.40       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np17-rf20 (query)                       242.16       192.60       434.76       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np17-rfB (query)                        242.16       107.28       349.44       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316-np25-rf10 (query)                       242.16       138.90       381.06       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np25-rf20 (query)                       242.16       199.30       441.46       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np25-rfB (query)                        242.16       110.38       352.54       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316 (self)                                  242.16       331.78       573.95       0.9781          1.0005            1.0000         3.05
IVF-RaBitQ-nl223-ex2-np14 (query)                        216.28       118.66       334.95       0.8667          1.0029            1.0025         6.26
IVF-RaBitQ-nl223-ex2-np21 (query)                        216.28       122.28       338.57       0.8667          1.0029            1.0025         6.26
IVF-RaBitQ-nl223-ex4-np14 (query)                        212.02       134.43       346.45       0.9451          1.0007            1.0002         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        212.02       146.53       358.55       0.9451          1.0007            1.0002         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        241.47       120.08       361.54       0.9713          1.0005            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        241.47       122.02       363.49       0.9713          1.0005            1.0000        15.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.87     1_297.22     1_365.09       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.87     4_335.88     4_403.74       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             387.36       100.50       487.86       0.4490          1.0427            1.0449         4.37
ExhaustiveRaBitQ-rf5 (query)                             387.36       166.98       554.34       0.7775          1.0056            1.0048         4.37
ExhaustiveRaBitQ-rf10 (query)                            387.36       239.54       626.90       0.8975          1.0019            1.0010         4.37
ExhaustiveRaBitQ-rf20 (query)                            387.36       343.80       731.17       0.9713          1.0005            1.0000         4.37
ExhaustiveRaBitQ-rfB (query)                             387.36       314.25       701.61       0.9714          1.0005            1.0000         4.37
ExhaustiveRaBitQ (self)                                  387.36       701.02     1_088.39       0.8982          1.0020            1.0010         4.37
IVF-RaBitQ-nl158-np7-rf0 (query)                         460.68        82.18       542.86       0.4604          1.0403            1.0428         4.59
IVF-RaBitQ-nl158-np12-rf0 (query)                        460.68        83.92       544.60       0.4604          1.0403            1.0428         4.59
IVF-RaBitQ-nl158-np17-rf0 (query)                        460.68        87.61       548.29       0.4604          1.0403            1.0428         4.59
IVF-RaBitQ-nl158-np7-rf10 (query)                        460.68       192.32       653.00       0.9052          1.0018            1.0008         4.59
IVF-RaBitQ-nl158-np7-rf20 (query)                        460.68       308.52       769.21       0.9742          1.0004            1.0000         4.59
IVF-RaBitQ-nl158-np7-rfB (query)                         460.68       224.38       685.06       0.9713          1.0005            1.0000         4.59
IVF-RaBitQ-nl158-np12-rf10 (query)                       460.68       198.99       659.68       0.9052          1.0018            1.0008         4.59
IVF-RaBitQ-nl158-np12-rf20 (query)                       460.68       302.69       763.37       0.9742          1.0004            1.0000         4.59
IVF-RaBitQ-nl158-np12-rfB (query)                        460.68       227.51       688.19       0.9713          1.0005            1.0000         4.59
IVF-RaBitQ-nl158-np17-rf10 (query)                       460.68       200.86       661.54       0.9052          1.0018            1.0008         4.59
IVF-RaBitQ-nl158-np17-rf20 (query)                       460.68       308.83       769.51       0.9742          1.0004            1.0000         4.59
IVF-RaBitQ-nl158-np17-rfB (query)                        460.68       232.56       693.24       0.9713          1.0005            1.0000         4.59
IVF-RaBitQ-nl158 (self)                                  460.68       703.69     1_164.37       0.9712          1.0005            1.0000         4.59
IVF-RaBitQ-nl223-np11-rf0 (query)                        345.06        84.95       430.01       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np14-rf0 (query)                        345.06        87.78       432.84       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np21-rf0 (query)                        345.06        91.91       436.97       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np11-rf10 (query)                       345.06       196.48       541.54       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np11-rf20 (query)                       345.06       309.77       654.83       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np11-rfB (query)                        345.06       218.46       563.52       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np14-rf10 (query)                       345.06       198.06       543.12       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np14-rf20 (query)                       345.06       303.31       648.37       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np14-rfB (query)                        345.06       221.61       566.67       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np21-rf10 (query)                       345.06       207.74       552.80       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np21-rf20 (query)                       345.06       320.36       665.42       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np21-rfB (query)                        345.06       227.59       572.65       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223 (self)                                  345.06       678.50     1_023.56       0.9717          1.0004            1.0000         4.89
IVF-RaBitQ-nl316-np15-rf0 (query)                        398.00        93.41       491.41       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np17-rf0 (query)                        398.00        94.51       492.51       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np25-rf0 (query)                        398.00        98.38       496.38       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np15-rf10 (query)                       398.00       202.29       600.29       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np15-rf20 (query)                       398.00       316.16       714.16       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np15-rfB (query)                        398.00       216.02       614.02       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np17-rf10 (query)                       398.00       202.29       600.29       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np17-rf20 (query)                       398.00       306.83       704.83       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np17-rfB (query)                        398.00       219.23       617.23       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np25-rf10 (query)                       398.00       217.95       615.95       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np25-rf20 (query)                       398.00       312.48       710.48       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np25-rfB (query)                        398.00       222.57       620.57       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316 (self)                                  398.00       678.72     1_076.72       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl223-ex2-np14 (query)                        398.53       229.42       627.96       0.8652          1.0020            1.0017        11.37
IVF-RaBitQ-nl223-ex2-np21 (query)                        398.53       235.64       634.17       0.8652          1.0020            1.0017        11.37
IVF-RaBitQ-nl223-ex4-np14 (query)                        410.79       256.49       667.28       0.9419          1.0006            1.0002        17.48
IVF-RaBitQ-nl223-ex4-np21 (query)                        410.79       271.65       682.44       0.9419          1.0006            1.0002        17.48
IVF-RaBitQ-nl223-ex8-np14 (query)                        465.24       232.50       697.75       0.9676          1.0004            1.0000        29.68
IVF-RaBitQ-nl223-ex8-np21 (query)                        465.24       236.92       702.16       0.9676          1.0004            1.0000        29.68
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.50     1_891.73     1_993.24       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.50     6_358.36     6_459.86       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             545.59       130.75       676.33       0.4437          1.0346            1.0365         6.16
ExhaustiveRaBitQ-rf5 (query)                             545.59       200.85       746.44       0.7684          1.0047            1.0042         6.16
ExhaustiveRaBitQ-rf10 (query)                            545.59       277.07       822.66       0.8898          1.0017            1.0010         6.16
ExhaustiveRaBitQ-rf20 (query)                            545.59       412.42       958.01       0.9668          1.0004            1.0000         6.16
ExhaustiveRaBitQ-rfB (query)                             545.59       411.39       956.98       0.9693          1.0004            1.0000         6.16
ExhaustiveRaBitQ (self)                                  545.59       825.30     1_370.89       0.8897          1.0017            1.0010         6.16
IVF-RaBitQ-nl158-np7-rf0 (query)                         642.89       105.60       748.49       0.4547          1.0327            1.0351         6.49
IVF-RaBitQ-nl158-np12-rf0 (query)                        642.89       112.97       755.85       0.4547          1.0327            1.0351         6.49
IVF-RaBitQ-nl158-np17-rf0 (query)                        642.89       115.11       758.00       0.4547          1.0327            1.0351         6.49
IVF-RaBitQ-nl158-np7-rf10 (query)                        642.89       240.72       883.61       0.8974          1.0016            1.0008         6.49
IVF-RaBitQ-nl158-np7-rf20 (query)                        642.89       368.75     1_011.64       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np7-rfB (query)                         642.89       307.05       949.94       0.9691          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np12-rf10 (query)                       642.89       245.47       888.36       0.8974          1.0016            1.0008         6.49
IVF-RaBitQ-nl158-np12-rf20 (query)                       642.89       396.45     1_039.34       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np12-rfB (query)                        642.89       311.00       953.89       0.9691          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np17-rf10 (query)                       642.89       249.16       892.05       0.8974          1.0016            1.0008         6.49
IVF-RaBitQ-nl158-np17-rf20 (query)                       642.89       379.98     1_022.87       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np17-rfB (query)                        642.89       315.88       958.77       0.9691          1.0004            1.0000         6.49
IVF-RaBitQ-nl158 (self)                                  642.89       964.77     1_607.66       0.9688          1.0004            1.0000         6.49
IVF-RaBitQ-nl223-np11-rf0 (query)                        486.17       115.90       602.07       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np14-rf0 (query)                        486.17       118.75       604.92       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np21-rf0 (query)                        486.17       122.59       608.76       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np11-rf10 (query)                       486.17       248.86       735.03       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np11-rf20 (query)                       486.17       372.73       858.91       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np11-rfB (query)                        486.17       289.72       775.89       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223-np14-rf10 (query)                       486.17       247.80       733.97       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np14-rf20 (query)                       486.17       386.00       872.17       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np14-rfB (query)                        486.17       296.14       782.31       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223-np21-rf10 (query)                       486.17       255.86       742.03       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np21-rf20 (query)                       486.17       385.04       871.21       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np21-rfB (query)                        486.17       311.09       797.26       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223 (self)                                  486.17       924.65     1_410.82       0.9692          1.0004            1.0000         6.99
IVF-RaBitQ-nl316-np15-rf0 (query)                        573.66       121.97       695.63       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np17-rf0 (query)                        573.66       123.92       697.58       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np25-rf0 (query)                        573.66       130.26       703.92       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np15-rf10 (query)                       573.66       259.39       833.05       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np15-rf20 (query)                       573.66       389.95       963.61       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np15-rfB (query)                        573.66       294.43       868.08       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316-np17-rf10 (query)                       573.66       257.94       831.60       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np17-rf20 (query)                       573.66       388.54       962.20       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np17-rfB (query)                        573.66       295.55       869.21       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316-np25-rf10 (query)                       573.66       267.30       840.96       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np25-rf20 (query)                       573.66       399.60       973.26       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np25-rfB (query)                        573.66       314.43       888.09       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316 (self)                                  573.66       926.72     1_500.38       0.9693          1.0004            1.0000         7.64
IVF-RaBitQ-nl223-ex2-np14 (query)                        596.34       327.61       923.95       0.8637          1.0016            1.0014        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        596.34       336.26       932.59       0.8637          1.0016            1.0014        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        570.75       389.47       960.22       0.9396          1.0005            1.0001        25.65
IVF-RaBitQ-nl223-ex4-np21 (query)                        570.75       385.35       956.10       0.9396          1.0005            1.0001        25.65
IVF-RaBitQ-nl223-ex8-np14 (query)                        656.92       342.67       999.59       0.9652          1.0004            1.0000        43.96
IVF-RaBitQ-nl223-ex8-np21 (query)                        656.92       354.95     1_011.87       0.9652          1.0004            1.0000        43.96
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.54       701.79       734.33       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.54     2_303.28     2_335.82       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             234.52        79.96       314.48       0.6872          1.0347            1.0333         2.57
ExhaustiveRaBitQ-rf5 (query)                             234.52       132.13       366.65       0.9895          1.0003            1.0000         2.57
ExhaustiveRaBitQ-rf10 (query)                            234.52       188.03       422.56       0.9995          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rf20 (query)                            234.52       282.57       517.09       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rfB (query)                             234.52       126.59       361.11       0.9959          1.0001            1.0000         2.57
ExhaustiveRaBitQ (self)                                  234.52       603.59       838.11       0.9997          1.0000            1.0000         2.57
IVF-RaBitQ-nl158-np7-rf0 (query)                         246.74        49.21       295.95       0.6910          1.0338            1.0325         2.67
IVF-RaBitQ-nl158-np12-rf0 (query)                        246.74        50.23       296.97       0.6910          1.0338            1.0325         2.67
IVF-RaBitQ-nl158-np17-rf0 (query)                        246.74        54.05       300.79       0.6910          1.0338            1.0325         2.67
IVF-RaBitQ-nl158-np7-rf10 (query)                        246.74       127.95       374.69       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np7-rf20 (query)                        246.74       195.42       442.16       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np7-rfB (query)                         246.74        81.04       327.78       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158-np12-rf10 (query)                       246.74       126.83       373.57       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np12-rf20 (query)                       246.74       202.06       448.80       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np12-rfB (query)                        246.74        83.73       330.47       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158-np17-rf10 (query)                       246.74       133.74       380.48       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rf20 (query)                       246.74       204.71       451.45       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rfB (query)                        246.74        86.78       333.51       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158 (self)                                  246.74       247.77       494.51       0.9956          1.0001            1.0000         2.67
IVF-RaBitQ-nl223-np11-rf0 (query)                        181.65        50.73       232.38       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np14-rf0 (query)                        181.65        52.30       233.94       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np21-rf0 (query)                        181.65        56.53       238.18       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np11-rf10 (query)                       181.65       125.71       307.36       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np11-rf20 (query)                       181.65       196.86       378.51       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np11-rfB (query)                        181.65        82.22       263.87       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223-np14-rf10 (query)                       181.65       126.40       308.05       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np14-rf20 (query)                       181.65       198.74       380.38       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np14-rfB (query)                        181.65        83.86       265.50       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223-np21-rf10 (query)                       181.65       130.59       312.24       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np21-rf20 (query)                       181.65       206.69       388.33       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np21-rfB (query)                        181.65        97.93       279.58       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223 (self)                                  181.65       252.55       434.20       0.9959          1.0001            1.0000         2.84
IVF-RaBitQ-nl316-np15-rf0 (query)                        216.24        53.00       269.24       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np17-rf0 (query)                        216.24        56.70       272.94       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np25-rf0 (query)                        216.24        58.22       274.46       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np15-rf10 (query)                       216.24       129.20       345.44       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rf20 (query)                       216.24       197.83       414.07       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rfB (query)                        216.24        87.35       303.59       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf10 (query)                       216.24       133.87       350.11       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf20 (query)                       216.24       199.05       415.29       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rfB (query)                        216.24        85.79       302.03       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf10 (query)                       216.24       132.71       348.95       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf20 (query)                       216.24       202.44       418.68       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rfB (query)                        216.24        94.67       310.91       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316 (self)                                  216.24       257.14       473.38       0.9960          1.0001            1.0000         3.06
IVF-RaBitQ-nl223-ex2-np14 (query)                        216.39        94.81       311.20       0.9249          1.0016            1.0012         6.27
IVF-RaBitQ-nl223-ex2-np21 (query)                        216.39       106.60       322.99       0.9249          1.0016            1.0012         6.27
IVF-RaBitQ-nl223-ex4-np14 (query)                        212.03       102.73       314.75       0.9733          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        212.03       106.31       318.34       0.9733          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        240.19        94.49       334.68       0.9915          1.0001            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        240.19       100.57       340.76       0.9915          1.0001            1.0000        15.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.40     1_297.11     1_365.50       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.40     4_390.49     4_458.88       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             391.54       124.97       516.51       0.6581          1.0282            1.0278         4.35
ExhaustiveRaBitQ-rf5 (query)                             391.54       189.18       580.72       0.9782          1.0005            1.0000         4.35
ExhaustiveRaBitQ-rf10 (query)                            391.54       263.86       655.40       0.9981          1.0000            1.0000         4.35
ExhaustiveRaBitQ-rf20 (query)                            391.54       375.56       767.11       0.9999          1.0000            1.0000         4.35
ExhaustiveRaBitQ-rfB (query)                             391.54       227.35       618.89       0.9902          1.0002            1.0000         4.35
ExhaustiveRaBitQ (self)                                  391.54       779.40     1_170.95       0.9985          1.0000            1.0000         4.35
IVF-RaBitQ-nl158-np7-rf0 (query)                         452.88        79.96       532.84       0.6616          1.0278            1.0276         4.59
IVF-RaBitQ-nl158-np12-rf0 (query)                        452.88        84.65       537.53       0.6616          1.0278            1.0276         4.59
IVF-RaBitQ-nl158-np17-rf0 (query)                        452.88        87.65       540.53       0.6616          1.0278            1.0276         4.59
IVF-RaBitQ-nl158-np7-rf10 (query)                        452.88       193.75       646.63       0.9981          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np7-rf20 (query)                        452.88       308.70       761.58       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np7-rfB (query)                         452.88       148.87       601.75       0.9901          1.0002            1.0000         4.59
IVF-RaBitQ-nl158-np12-rf10 (query)                       452.88       196.34       649.22       0.9981          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np12-rf20 (query)                       452.88       306.26       759.14       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np12-rfB (query)                        452.88       153.62       606.50       0.9901          1.0002            1.0000         4.59
IVF-RaBitQ-nl158-np17-rf10 (query)                       452.88       202.23       655.11       0.9981          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np17-rf20 (query)                       452.88       308.32       761.20       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np17-rfB (query)                        452.88       156.26       609.14       0.9901          1.0002            1.0000         4.59
IVF-RaBitQ-nl158 (self)                                  452.88       437.07       889.95       0.9890          1.0003            1.0000         4.59
IVF-RaBitQ-nl223-np11-rf0 (query)                        352.50        85.14       437.63       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np14-rf0 (query)                        352.50        87.68       440.18       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np21-rf0 (query)                        352.50        92.11       444.61       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np11-rf10 (query)                       352.50       198.87       551.37       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np11-rf20 (query)                       352.50       304.07       656.57       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np11-rfB (query)                        352.50       153.29       505.79       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223-np14-rf10 (query)                       352.50       201.24       553.74       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np14-rf20 (query)                       352.50       307.33       659.83       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np14-rfB (query)                        352.50       156.96       509.46       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223-np21-rf10 (query)                       352.50       209.34       561.84       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np21-rf20 (query)                       352.50       314.79       667.29       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np21-rfB (query)                        352.50       160.50       513.00       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223 (self)                                  352.50       446.31       798.81       0.9890          1.0003            1.0000         4.88
IVF-RaBitQ-nl316-np15-rf0 (query)                        394.41        92.99       487.40       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np17-rf0 (query)                        394.41        94.58       488.98       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np25-rf0 (query)                        394.41       100.54       494.95       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np15-rf10 (query)                       394.41       208.31       602.71       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rf20 (query)                       394.41       313.19       707.59       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rfB (query)                        394.41       159.70       554.10       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf10 (query)                       394.41       205.96       600.37       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf20 (query)                       394.41       325.73       720.14       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rfB (query)                        394.41       160.65       555.06       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf10 (query)                       394.41       211.29       605.69       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf20 (query)                       394.41       320.74       715.14       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rfB (query)                        394.41       170.15       564.56       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316 (self)                                  394.41       479.08       873.49       0.9893          1.0003            1.0000         5.36
IVF-RaBitQ-nl223-ex2-np14 (query)                        395.42       170.25       565.67       0.9257          1.0011            1.0008        11.37
IVF-RaBitQ-nl223-ex2-np21 (query)                        395.42       174.25       569.67       0.9257          1.0011            1.0008        11.37
IVF-RaBitQ-nl223-ex4-np14 (query)                        414.15       190.91       605.06       0.9699          1.0003            1.0000        17.47
IVF-RaBitQ-nl223-ex4-np21 (query)                        414.15       195.48       609.64       0.9699          1.0003            1.0000        17.47
IVF-RaBitQ-nl223-ex8-np14 (query)                        473.88       178.13       652.01       0.9867          1.0002            1.0000        29.68
IVF-RaBitQ-nl223-ex8-np21 (query)                        473.88       179.10       652.98       0.9867          1.0002            1.0000        29.68
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.88     1_847.17     1_947.05       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.88     6_548.06     6_647.94       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             583.00       163.17       746.18       0.5777          1.0323            1.0331         6.17
ExhaustiveRaBitQ-rf5 (query)                             583.00       240.14       823.14       0.9286          1.0016            1.0006         6.17
ExhaustiveRaBitQ-rf10 (query)                            583.00       318.32       901.32       0.9841          1.0003            1.0000         6.17
ExhaustiveRaBitQ-rf20 (query)                            583.00       458.75     1_041.75       0.9987          1.0000            1.0000         6.17
ExhaustiveRaBitQ-rfB (query)                             583.00       329.71       912.72       0.9772          1.0004            1.0000         6.17
ExhaustiveRaBitQ (self)                                  583.00       969.85     1_552.85       0.9852          1.0003            1.0000         6.17
IVF-RaBitQ-nl158-np7-rf0 (query)                         660.46       103.61       764.07       0.5836          1.0314            1.0324         6.50
IVF-RaBitQ-nl158-np12-rf0 (query)                        660.46       115.39       775.84       0.5836          1.0314            1.0324         6.50
IVF-RaBitQ-nl158-np17-rf0 (query)                        660.46       113.04       773.50       0.5836          1.0314            1.0324         6.50
IVF-RaBitQ-nl158-np7-rf10 (query)                        660.46       250.63       911.09       0.9852          1.0003            1.0000         6.50
IVF-RaBitQ-nl158-np7-rf20 (query)                        660.46       369.45     1_029.91       0.9987          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np7-rfB (query)                         660.46       216.18       876.63       0.9775          1.0004            1.0000         6.50
IVF-RaBitQ-nl158-np12-rf10 (query)                       660.46       244.17       904.63       0.9852          1.0003            1.0000         6.50
IVF-RaBitQ-nl158-np12-rf20 (query)                       660.46       387.84     1_048.30       0.9987          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np12-rfB (query)                        660.46       222.66       883.11       0.9775          1.0004            1.0000         6.50
IVF-RaBitQ-nl158-np17-rf10 (query)                       660.46       250.16       910.62       0.9852          1.0003            1.0000         6.50
IVF-RaBitQ-nl158-np17-rf20 (query)                       660.46       382.63     1_043.09       0.9987          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np17-rfB (query)                        660.46       227.65       888.11       0.9775          1.0004            1.0000         6.50
IVF-RaBitQ-nl158 (self)                                  660.46       648.81     1_309.27       0.9755          1.0005            1.0000         6.50
IVF-RaBitQ-nl223-np11-rf0 (query)                        506.98       112.60       619.58       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np14-rf0 (query)                        506.98       113.32       620.30       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np21-rf0 (query)                        506.98       119.79       626.77       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np11-rf10 (query)                       506.98       253.04       760.02       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np11-rf20 (query)                       506.98       396.02       903.00       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np11-rfB (query)                        506.98       228.30       735.28       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223-np14-rf10 (query)                       506.98       254.13       761.11       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np14-rf20 (query)                       506.98       391.46       898.44       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np14-rfB (query)                        506.98       235.54       742.52       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223-np21-rf10 (query)                       506.98       257.51       764.48       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np21-rf20 (query)                       506.98       393.78       900.76       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np21-rfB (query)                        506.98       240.64       747.62       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223 (self)                                  506.98       691.23     1_198.21       0.9758          1.0005            1.0000         6.94
IVF-RaBitQ-nl316-np15-rf0 (query)                        552.23       122.20       674.44       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np17-rf0 (query)                        552.23       126.82       679.05       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np25-rf0 (query)                        552.23       128.36       680.59       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np15-rf10 (query)                       552.23       263.68       815.91       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np15-rf20 (query)                       552.23       392.56       944.80       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np15-rfB (query)                        552.23       241.88       794.12       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316-np17-rf10 (query)                       552.23       262.87       815.10       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np17-rf20 (query)                       552.23       398.54       950.78       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np17-rfB (query)                        552.23       236.39       788.62       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316-np25-rf10 (query)                       552.23       275.48       827.71       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np25-rf20 (query)                       552.23       407.84       960.07       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np25-rfB (query)                        552.23       238.89       791.12       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316 (self)                                  552.23       705.68     1_257.91       0.9760          1.0005            1.0000         7.65
IVF-RaBitQ-nl223-ex2-np14 (query)                        550.44       258.41       808.85       0.9138          1.0012            1.0008        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        550.44       267.62       818.06       0.9138          1.0012            1.0008        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        574.23       288.65       862.88       0.9590          1.0005            1.0000        25.65
IVF-RaBitQ-nl223-ex4-np21 (query)                        574.23       297.06       871.29       0.9590          1.0005            1.0000        25.65
IVF-RaBitQ-nl223-ex8-np14 (query)                        701.88       265.36       967.24       0.9748          1.0004            1.0000        43.96
IVF-RaBitQ-nl223-ex8-np21 (query)                        701.88       270.27       972.15       0.9748          1.0004            1.0000        43.96
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.41       702.67       735.09       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.41     2_331.33     2_363.75       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             362.70        98.43       461.13       0.8703          1.0284            1.0233         2.57
ExhaustiveRaBitQ-rf5 (query)                             362.70       160.41       523.11       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rf10 (query)                            362.70       220.83       583.53       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rf20 (query)                            362.70       355.15       717.85       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ-rfB (query)                             362.70       135.95       498.65       1.0000          1.0000            1.0000         2.57
ExhaustiveRaBitQ (self)                                  362.70       703.00     1_065.70       1.0000          1.0000            1.0000         2.57
IVF-RaBitQ-nl158-np7-rf0 (query)                         240.79        49.51       290.30       0.8746          1.0263            1.0216         2.68
IVF-RaBitQ-nl158-np12-rf0 (query)                        240.79        56.98       297.77       0.8752          1.0259            1.0214         2.68
IVF-RaBitQ-nl158-np17-rf0 (query)                        240.79        64.16       304.95       0.8753          1.0259            1.0213         2.68
IVF-RaBitQ-nl158-np7-rf10 (query)                        240.79       137.88       378.67       0.9972          1.0006            1.0000         2.68
IVF-RaBitQ-nl158-np7-rf20 (query)                        240.79       201.17       441.96       0.9972          1.0006            1.0000         2.68
IVF-RaBitQ-nl158-np7-rfB (query)                         240.79        72.14       312.93       0.9972          1.0006            1.0000         2.68
IVF-RaBitQ-nl158-np12-rf10 (query)                       240.79       149.74       390.53       0.9998          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np12-rf20 (query)                       240.79       215.73       456.52       0.9998          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np12-rfB (query)                        240.79        79.25       320.04       0.9998          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np17-rf10 (query)                       240.79       148.22       389.01       1.0000          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np17-rf20 (query)                       240.79       223.21       464.00       1.0000          1.0000            1.0000         2.68
IVF-RaBitQ-nl158-np17-rfB (query)                        240.79        98.33       339.12       1.0000          1.0000            1.0000         2.68
IVF-RaBitQ-nl158 (self)                                  240.79       257.85       498.64       1.0000          1.0000            1.0000         2.68
IVF-RaBitQ-nl223-np11-rf0 (query)                        181.11        51.64       232.75       0.8826          1.0229            1.0188         2.83
IVF-RaBitQ-nl223-np14-rf0 (query)                        181.11        55.86       236.97       0.8827          1.0228            1.0187         2.83
IVF-RaBitQ-nl223-np21-rf0 (query)                        181.11        68.63       249.74       0.8828          1.0228            1.0187         2.83
IVF-RaBitQ-nl223-np11-rf10 (query)                       181.11       131.87       312.98       0.9994          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np11-rf20 (query)                       181.11       201.90       383.01       0.9994          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np11-rfB (query)                        181.11        73.15       254.26       0.9993          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf10 (query)                       181.11       137.08       318.19       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf20 (query)                       181.11       220.15       401.26       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np14-rfB (query)                        181.11        76.30       257.41       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf10 (query)                       181.11       142.50       323.60       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf20 (query)                       181.11       217.43       398.54       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rfB (query)                        181.11        85.26       266.37       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223 (self)                                  181.11       248.21       429.32       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl316-np15-rf0 (query)                        215.14        55.43       270.57       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np17-rf0 (query)                        215.14        56.89       272.03       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np25-rf0 (query)                        215.14        72.00       287.14       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np15-rf10 (query)                       215.14       132.14       347.28       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rf20 (query)                       215.14       205.03       420.17       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rfB (query)                        215.14        79.32       294.46       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf10 (query)                       215.14       133.05       348.19       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf20 (query)                       215.14       207.24       422.38       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rfB (query)                        215.14        76.40       291.54       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf10 (query)                       215.14       147.07       362.22       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf20 (query)                       215.14       218.64       433.78       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rfB (query)                        215.14        91.58       306.72       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316 (self)                                  215.14       247.30       462.44       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl223-ex2-np14 (query)                        237.04        84.81       321.85       0.9661          1.0014            1.0000         6.27
IVF-RaBitQ-nl223-ex2-np21 (query)                        237.04        90.47       327.51       0.9661          1.0014            1.0000         6.27
IVF-RaBitQ-nl223-ex4-np14 (query)                        221.00        88.87       309.87       0.9886          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        221.00        96.21       317.21       0.9887          1.0001            1.0000         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        263.24        84.88       348.12       0.9977          1.0000            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        263.24       104.34       367.58       0.9978          1.0000            1.0000        15.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.60     1_304.85     1_372.45       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.60     4_404.79     4_472.38       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             577.34       154.82       732.16       0.9088          1.0131            1.0099         4.36
ExhaustiveRaBitQ-rf5 (query)                             577.34       229.27       806.62       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rf10 (query)                            577.34       311.02       888.36       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rf20 (query)                            577.34       442.06     1_019.40       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rfB (query)                             577.34       232.75       810.09       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ (self)                                  577.34       957.96     1_535.31       1.0000          1.0000            1.0000         4.36
IVF-RaBitQ-nl158-np7-rf0 (query)                         452.33        83.89       536.22       0.9165          1.0109            1.0081         4.57
IVF-RaBitQ-nl158-np12-rf0 (query)                        452.33        96.96       549.29       0.9170          1.0107            1.0079         4.57
IVF-RaBitQ-nl158-np17-rf0 (query)                        452.33       107.45       559.79       0.9170          1.0107            1.0079         4.57
IVF-RaBitQ-nl158-np7-rf10 (query)                        452.33       195.22       647.56       0.9986          1.0003            1.0000         4.57
IVF-RaBitQ-nl158-np7-rf20 (query)                        452.33       302.25       754.58       0.9986          1.0003            1.0000         4.57
IVF-RaBitQ-nl158-np7-rfB (query)                         452.33       118.00       570.33       0.9986          1.0003            1.0000         4.57
IVF-RaBitQ-nl158-np12-rf10 (query)                       452.33       205.83       658.16       0.9999          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np12-rf20 (query)                       452.33       319.07       771.40       0.9999          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np12-rfB (query)                        452.33       129.10       581.43       0.9999          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np17-rf10 (query)                       452.33       227.45       679.78       1.0000          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np17-rf20 (query)                       452.33       329.85       782.19       1.0000          1.0000            1.0000         4.57
IVF-RaBitQ-nl158-np17-rfB (query)                        452.33       141.39       593.73       1.0000          1.0000            1.0000         4.57
IVF-RaBitQ-nl158 (self)                                  452.33       408.66       860.99       1.0000          1.0000            1.0000         4.57
IVF-RaBitQ-nl223-np11-rf0 (query)                        367.07        91.64       458.72       0.9215          1.0093            1.0069         4.90
IVF-RaBitQ-nl223-np14-rf0 (query)                        367.07        96.65       463.72       0.9216          1.0093            1.0068         4.90
IVF-RaBitQ-nl223-np21-rf0 (query)                        367.07       106.52       473.59       0.9216          1.0093            1.0068         4.90
IVF-RaBitQ-nl223-np11-rf10 (query)                       367.07       202.13       569.20       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np11-rf20 (query)                       367.07       307.23       674.31       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np11-rfB (query)                        367.07       120.77       487.85       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rf10 (query)                       367.07       206.86       573.94       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rf20 (query)                       367.07       336.30       703.37       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rfB (query)                        367.07       127.92       495.00       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rf10 (query)                       367.07       216.27       583.34       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rf20 (query)                       367.07       334.99       702.06       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rfB (query)                        367.07       137.29       504.37       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223 (self)                                  367.07       396.41       763.49       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl316-np15-rf0 (query)                        398.55        96.00       494.55       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np17-rf0 (query)                        398.55       100.10       498.66       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np25-rf0 (query)                        398.55       108.81       507.36       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np15-rf10 (query)                       398.55       206.92       605.48       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rf20 (query)                       398.55       316.23       714.78       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rfB (query)                        398.55       126.58       525.13       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf10 (query)                       398.55       217.00       615.55       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf20 (query)                       398.55       329.89       728.44       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rfB (query)                        398.55       128.04       526.59       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf10 (query)                       398.55       218.25       616.80       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf20 (query)                       398.55       331.68       730.23       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rfB (query)                        398.55       142.90       541.45       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316 (self)                                  398.55       406.29       804.85       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl223-ex2-np14 (query)                        389.31       137.30       526.61       0.9761          1.0007            1.0000        11.39
IVF-RaBitQ-nl223-ex2-np21 (query)                        389.31       148.98       538.29       0.9761          1.0007            1.0000        11.39
IVF-RaBitQ-nl223-ex4-np14 (query)                        408.85       149.50       558.35       0.9921          1.0001            1.0000        17.49
IVF-RaBitQ-nl223-ex4-np21 (query)                        408.85       158.87       567.72       0.9921          1.0001            1.0000        17.49
IVF-RaBitQ-nl223-ex8-np14 (query)                        460.62       141.08       601.70       0.9988          1.0000            1.0000        29.70
IVF-RaBitQ-nl223-ex8-np21 (query)                        460.62       151.10       611.72       0.9989          1.0000            1.0000        29.70
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.36     1_903.95     2_004.32       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.36     6_435.18     6_535.55       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             872.20       198.59     1_070.78       0.9143          1.0117            1.0085         6.16
ExhaustiveRaBitQ-rf5 (query)                             872.20       286.04     1_158.23       1.0000          1.0000            1.0000         6.16
ExhaustiveRaBitQ-rf10 (query)                            872.20       369.78     1_241.98       1.0000          1.0000            1.0000         6.16
ExhaustiveRaBitQ-rf20 (query)                            872.20       524.59     1_396.79       1.0000          1.0000            1.0000         6.16
ExhaustiveRaBitQ-rfB (query)                             872.20       311.99     1_184.19       0.9999          1.0000            1.0000         6.16
ExhaustiveRaBitQ (self)                                  872.20     1_144.65     2_016.85       1.0000          1.0000            1.0000         6.16
IVF-RaBitQ-nl158-np7-rf0 (query)                         641.10       109.26       750.36       0.9182          1.0105            1.0075         6.48
IVF-RaBitQ-nl158-np12-rf0 (query)                        641.10       127.13       768.23       0.9184          1.0104            1.0075         6.48
IVF-RaBitQ-nl158-np17-rf0 (query)                        641.10       140.48       781.58       0.9184          1.0104            1.0075         6.48
IVF-RaBitQ-nl158-np7-rf10 (query)                        641.10       252.75       893.84       0.9994          1.0001            1.0000         6.48
IVF-RaBitQ-nl158-np7-rf20 (query)                        641.10       366.68     1_007.78       0.9994          1.0001            1.0000         6.48
IVF-RaBitQ-nl158-np7-rfB (query)                         641.10       154.67       795.76       0.9994          1.0001            1.0000         6.48
IVF-RaBitQ-nl158-np12-rf10 (query)                       641.10       260.87       901.97       1.0000          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np12-rf20 (query)                       641.10       399.98     1_041.08       1.0000          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np12-rfB (query)                        641.10       168.93       810.02       0.9999          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np17-rf10 (query)                       641.10       274.38       915.48       1.0000          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np17-rf20 (query)                       641.10       409.13     1_050.23       1.0000          1.0000            1.0000         6.48
IVF-RaBitQ-nl158-np17-rfB (query)                        641.10       183.83       824.93       0.9999          1.0000            1.0000         6.48
IVF-RaBitQ-nl158 (self)                                  641.10       529.49     1_170.58       0.9999          1.0000            1.0000         6.48
IVF-RaBitQ-nl223-np11-rf0 (query)                        495.39       118.82       614.21       0.9222          1.0095            1.0066         6.95
IVF-RaBitQ-nl223-np14-rf0 (query)                        495.39       124.54       619.92       0.9223          1.0094            1.0066         6.95
IVF-RaBitQ-nl223-np21-rf0 (query)                        495.39       140.03       635.42       0.9223          1.0094            1.0066         6.95
IVF-RaBitQ-nl223-np11-rf10 (query)                       495.39       249.59       744.98       0.9998          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np11-rf20 (query)                       495.39       391.42       886.81       0.9998          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np11-rfB (query)                        495.39       158.12       653.51       0.9997          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rf10 (query)                       495.39       257.75       753.14       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rf20 (query)                       495.39       387.95       883.34       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rfB (query)                        495.39       172.80       668.19       0.9999          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rf10 (query)                       495.39       272.79       768.18       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rf20 (query)                       495.39       413.25       908.64       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rfB (query)                        495.39       181.82       677.21       0.9999          1.0000            1.0000         6.95
IVF-RaBitQ-nl223 (self)                                  495.39       535.30     1_030.69       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl316-np15-rf0 (query)                        559.26       125.39       684.65       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np17-rf0 (query)                        559.26       134.56       693.82       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np25-rf0 (query)                        559.26       145.14       704.39       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np15-rf10 (query)                       559.26       268.66       827.91       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np15-rf20 (query)                       559.26       399.84       959.09       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np15-rfB (query)                        559.26       164.71       723.97       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rf10 (query)                       559.26       262.82       822.08       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rf20 (query)                       559.26       416.48       975.74       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rfB (query)                        559.26       168.50       727.76       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rf10 (query)                       559.26       280.24       839.49       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rf20 (query)                       559.26       421.46       980.71       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rfB (query)                        559.26       184.15       743.40       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316 (self)                                  559.26       530.34     1_089.60       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl223-ex2-np14 (query)                        540.03       184.00       724.03       0.9645          1.0018            1.0000        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        540.03       199.52       739.55       0.9645          1.0018            1.0000        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        566.89       206.75       773.64       0.9777          1.0007            1.0000        25.64
IVF-RaBitQ-nl223-ex4-np21 (query)                        566.89       212.05       778.94       0.9777          1.0007            1.0000        25.64
IVF-RaBitQ-nl223-ex8-np14 (query)                        658.84       188.81       847.65       0.9835          1.0004            1.0000        43.95
IVF-RaBitQ-nl223-ex8-np21 (query)                        658.84       203.33       862.17       0.9835          1.0004            1.0000        43.95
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
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.72       675.47       708.19       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.72     2_230.75     2_263.47       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_160.96       282.92     2_443.87       0.9860          1.3730            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_160.96       401.30     2_562.25       0.9920          1.1256            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_160.96       581.49     2_742.44       0.9946          1.0108            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_160.96       863.49     3_024.45       0.9958          1.0027            1.0000       116.16
QG-d32-l64 (self)                                      2_160.96     1_909.58     4_070.53       0.9948          1.0103            1.0000       116.16
QG-d32-l128-ef15 (query)                               2_386.42       315.99     2_702.42       0.9865          1.3890            1.0000       116.16
QG-d32-l128-ef30 (query)                               2_386.42       450.02     2_836.44       0.9924          1.1307            1.0000       116.16
QG-d32-l128-ef60 (query)                               2_386.42       656.98     3_043.40       0.9947          1.0200            1.0000       116.16
QG-d32-l128-ef120 (query)                              2_386.42       939.60     3_326.02       0.9962          1.0076            1.0000       116.16
QG-d32-l128 (self)                                     2_386.42     2_113.17     4_499.60       0.9952          1.0213            1.0000       116.16
QG-d64-l64-ef15 (query)                                7_896.95       656.89     8_553.84       0.9992          1.0003            1.0000       183.30
QG-d64-l64-ef30 (query)                                7_896.95       879.66     8_776.60       0.9995          1.0003            1.0000       183.30
QG-d64-l64-ef60 (query)                                7_896.95     1_233.42     9_130.37       0.9996          1.0003            1.0000       183.30
QG-d64-l64-ef120 (query)                               7_896.95     1_737.69     9_634.64       0.9996          1.0003            1.0000       183.30
QG-d64-l64 (self)                                      7_896.95     3_988.41    11_885.36       0.9996          1.0003            1.0000       183.30
QG-d64-l128-ef15 (query)                               8_433.43       638.34     9_071.77       0.9994          1.0003            1.0000       183.30
QG-d64-l128-ef30 (query)                               8_433.43       884.46     9_317.89       0.9997          1.0002            1.0000       183.30
QG-d64-l128-ef60 (query)                               8_433.43     1_215.46     9_648.89       0.9997          1.0002            1.0000       183.30
QG-d64-l128-ef120 (query)                              8_433.43     1_766.47    10_199.90       0.9997          1.0002            1.0000       183.30
QG-d64-l128 (self)                                     8_433.43     4_028.23    12_461.66       0.9997          1.0002            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_166.20        89.49     1_255.70       0.7692          1.0747            1.0082        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_166.20       111.26     1_277.47       0.7768          1.0285            1.0079        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_166.20       136.66     1_302.86       0.7786          1.0097            1.0079        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_166.20       173.32     1_339.53       0.7788          1.0089            1.0080        10.85
HnswRaBitQ-m16-ex1 (self)                              1_166.20     4_416.48     5_582.68       0.6971          1.0185            1.0160        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_274.93        93.33     1_368.27       0.8657         92.7226            1.0011        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_274.93       115.80     1_390.74       0.8867         85.2370            1.0007        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_274.93       148.81     1_423.74       0.9268          1.0951            1.0005        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_274.93       188.13     1_463.06       0.9284          1.0009            1.0005        13.90
HnswRaBitQ-m16-ex3 (self)                              1_274.93     4_364.96     5_639.89       0.9034          1.0018            1.0012        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_332.65       101.80     1_434.46       0.9324          2.5240            1.0001        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_332.65       128.25     1_460.90       0.9629          1.4287            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_332.65       170.36     1_503.02       0.9737          1.0011            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_332.65       203.29     1_535.94       0.9760          1.0005            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_332.65     4_433.85     5_766.51       0.9694          1.0013            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        2_060.70        97.29     2_157.99       0.9467          1.0296            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        2_060.70       122.81     2_183.51       0.9786          1.0041            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        2_060.70       157.98     2_218.67       0.9910          1.0009            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       2_060.70       203.03     2_263.73       0.9936          1.0006            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              2_060.70     4_834.73     6_895.43       0.9927          1.0010            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_195.81        99.01     1_294.82       0.7768          1.0271            1.0079        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_195.81       122.13     1_317.94       0.7789          1.0090            1.0079        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_195.81       151.39     1_347.20       0.7793          1.0083            1.0079        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_195.81       190.71     1_386.52       0.7794          1.0082            1.0079        16.95
HnswRaBitQ-m32-ex1 (self)                              1_195.81     5_329.18     6_524.99       0.6972          1.0169            1.0160        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_284.31       105.47     1_389.79       0.9158          1.0153            1.0007        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_284.31       131.21     1_415.52       0.9254          1.0027            1.0006        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_284.31       163.40     1_447.71       0.9282          1.0010            1.0005        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_284.31       207.03     1_491.35       0.9288          1.0008            1.0005        20.00
HnswRaBitQ-m32-ex3 (self)                              1_284.31     5_914.72     7_199.03       0.9043          1.0016            1.0011        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_382.13       118.49     1_500.62       0.9572          1.0161            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_382.13       145.97     1_528.10       0.9713          1.0032            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_382.13       179.72     1_561.84       0.9755          1.0008            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_382.13       224.15     1_606.28       0.9765          1.0004            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_382.13     5_636.80     7_018.93       0.9711          1.0004            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_095.59       114.12     2_209.71       0.9724          1.1281            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_095.59       141.24     2_236.83       0.9885          1.0017            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_095.59       174.43     2_270.02       0.9933          1.0004            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_095.59       217.62     2_313.20       0.9943          1.0001            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_095.59     5_715.07     7_810.66       0.9952          1.0002            1.0000        27.63
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.70     1_353.61     1_422.31       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.70     4_544.33     4_613.03       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                4_427.55       506.21     4_933.76       0.9855          1.0049            1.0000       213.81
QG-d32-l64-ef30 (query)                                4_427.55       679.85     5_107.40       0.9908          1.0046            1.0000       213.81
QG-d32-l64-ef60 (query)                                4_427.55       913.48     5_341.03       0.9930          1.0045            1.0000       213.81
QG-d32-l64-ef120 (query)                               4_427.55     1_251.33     5_678.87       0.9941          1.0041            1.0000       213.81
QG-d32-l64 (self)                                      4_427.55     2_972.74     7_400.29       0.9928          1.0053            1.0000       213.81
QG-d32-l128-ef15 (query)                               4_869.46       500.42     5_369.87       0.9809          1.3216            1.0000       213.81
QG-d32-l128-ef30 (query)                               4_869.46       678.60     5_548.06       0.9863          1.2900            1.0000       213.81
QG-d32-l128-ef60 (query)                               4_869.46       912.97     5_782.43       0.9897          1.1275            1.0000       213.81
QG-d32-l128-ef120 (query)                              4_869.46     1_257.64     6_127.10       0.9916          1.0359            1.0000       213.81
QG-d32-l128 (self)                                     4_869.46     2_970.60     7_840.06       0.9892          1.1179            1.0000       213.81
QG-d64-l64-ef15 (query)                               17_284.99     1_094.04    18_379.03       0.9972          1.0017            1.0000       329.78
QG-d64-l64-ef30 (query)                               17_284.99     1_330.10    18_615.09       0.9979          1.0014            1.0000       329.78
QG-d64-l64-ef60 (query)                               17_284.99     1_716.65    19_001.64       0.9982          1.0014            1.0000       329.78
QG-d64-l64-ef120 (query)                              17_284.99     2_361.90    19_646.89       0.9984          1.0012            1.0000       329.78
QG-d64-l64 (self)                                     17_284.99     5_696.90    22_981.88       0.9981          1.0013            1.0000       329.78
QG-d64-l128-ef15 (query)                              17_393.58     1_016.61    18_410.18       0.9967          1.0018            1.0000       329.78
QG-d64-l128-ef30 (query)                              17_393.58     1_308.90    18_702.47       0.9974          1.0017            1.0000       329.78
QG-d64-l128-ef60 (query)                              17_393.58     1_718.82    19_112.40       0.9977          1.0017            1.0000       329.78
QG-d64-l128-ef120 (query)                             17_393.58     2_328.16    19_721.74       0.9979          1.0015            1.0000       329.78
QG-d64-l128 (self)                                    17_393.58     5_664.46    23_058.04       0.9977          1.0015            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_303.55       186.94     2_490.49       0.7652          1.0387            1.0056        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_303.55       203.62     2_507.17       0.7753          1.0154            1.0053        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_303.55       248.04     2_551.59       0.7788          1.0067            1.0052        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_303.55       304.76     2_608.31       0.7794          1.0058            1.0052        14.15
HnswRaBitQ-m16-ex1 (self)                              2_303.55     9_321.24    11_624.79       0.6967          1.0127            1.0107        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_476.86       192.53     2_669.39       0.8911          1.1289            1.0008        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_476.86       227.79     2_704.65       0.9155          1.0409            1.0005        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_476.86       280.39     2_757.25       0.9247          1.0375            1.0004        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_476.86       342.95     2_819.81       0.9276          1.0008            1.0004        20.25
HnswRaBitQ-m16-ex3 (self)                              2_476.86     9_632.90    12_109.76       0.9000          1.2087            1.0008        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        2_675.09       192.36     2_867.45       0.8706        169.4226            1.0002        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        2_675.09       234.95     2_910.04       0.9004        169.3830            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        2_675.09       290.06     2_965.15       0.9133        169.3422            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       2_675.09       375.60     3_050.69       0.9747          1.4784            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              2_675.09     9_331.77    12_006.86       0.9143        153.3417            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        4_080.63       189.83     4_270.46       0.9318          2.3047            1.0000        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        4_080.63       234.18     4_314.81       0.9691          2.2005            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        4_080.63       285.93     4_366.56       0.9872          1.8489            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       4_080.63       351.18     4_431.81       0.9922          1.6387            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              4_080.63     9_729.30    13_809.93       0.9879          2.1454            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_361.61       193.72     2_555.33       0.7718          1.5638            1.0053        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_361.61       247.65     2_609.25       0.7777          1.1452            1.0052        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_361.61       283.13     2_644.73       0.7795          1.0057            1.0052        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_361.61       339.38     2_700.99       0.7798          1.0055            1.0052        20.25
HnswRaBitQ-m32-ex1 (self)                              2_361.61    11_696.17    14_057.78       0.6967          1.0117            1.0107        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_520.16       216.33     2_736.49       0.9109          1.0355            1.0005        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_520.16       265.81     2_785.97       0.9235          1.0048            1.0004        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_520.16       314.32     2_834.48       0.9273          1.0016            1.0004        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_520.16       372.20     2_892.36       0.9281          1.0005            1.0004        26.36
HnswRaBitQ-m32-ex3 (self)                              2_520.16    12_108.03    14_628.19       0.9027          1.0020            1.0008        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_738.10       241.74     2_979.84       0.9512          1.0270            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_738.10       291.27     3_029.37       0.9689          1.0030            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_738.10       337.41     3_075.51       0.9743          1.0005            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_738.10       399.86     3_137.96       0.9755          1.0002            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_738.10    12_440.40    15_178.50       0.9689          1.0005            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_183.64       240.20     4_423.83       0.9667          1.0065            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_183.64       270.68     4_454.32       0.9858          1.0014            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_183.64       324.44     4_508.08       0.9928          1.0003            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_183.64       383.63     4_567.27       0.9942          1.0001            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_183.64    12_195.85    16_379.49       0.9940          1.0002            1.0000        41.62
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       102.44     1_909.06     2_011.50       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        102.44     6_420.54     6_522.98       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                6_434.15       622.74     7_056.89       0.9756          1.0093            1.0000       311.47
QG-d32-l64-ef30 (query)                                6_434.15       835.98     7_270.14       0.9813          1.0090            1.0000       311.47
QG-d32-l64-ef60 (query)                                6_434.15     1_092.36     7_526.51       0.9842          1.0089            1.0000       311.47
QG-d32-l64-ef120 (query)                               6_434.15     1_465.27     7_899.43       0.9853          1.0088            1.0000       311.47
QG-d32-l64 (self)                                      6_434.15     3_572.03    10_006.18       0.9839          1.0095            1.0000       311.47
QG-d32-l128-ef15 (query)                               6_973.02       638.98     7_612.01       0.9828          1.0050            1.0000       311.47
QG-d32-l128-ef30 (query)                               6_973.02       830.49     7_803.52       0.9882          1.0048            1.0000       311.47
QG-d32-l128-ef60 (query)                               6_973.02     1_165.19     8_138.21       0.9908          1.0046            1.0000       311.47
QG-d32-l128-ef120 (query)                              6_973.02     1_488.09     8_461.12       0.9919          1.0045            1.0000       311.47
QG-d32-l128 (self)                                     6_973.02     3_850.89    10_823.91       0.9907          1.0046            1.0000       311.47
QG-d64-l64-ef15 (query)                               25_282.06     1_294.24    26_576.29       0.9917          1.0029            1.0000       476.27
QG-d64-l64-ef30 (query)                               25_282.06     1_633.23    26_915.29       0.9928          1.0027            1.0000       476.27
QG-d64-l64-ef60 (query)                               25_282.06     2_096.21    27_378.27       0.9937          1.0024            1.0000       476.27
QG-d64-l64-ef120 (query)                              25_282.06     2_771.61    28_053.67       0.9941          1.0024            1.0000       476.27
QG-d64-l64 (self)                                     25_282.06     6_907.42    32_189.48       0.9937          1.0025            1.0000       476.27
QG-d64-l128-ef15 (query)                              25_608.05     1_294.24    26_902.29       0.9935          1.0042            1.0000       476.27
QG-d64-l128-ef30 (query)                              25_608.05     1_652.33    27_260.38       0.9944          1.0041            1.0000       476.27
QG-d64-l128-ef60 (query)                              25_608.05     2_103.74    27_711.79       0.9950          1.0040            1.0000       476.27
QG-d64-l128-ef120 (query)                             25_608.05     2_780.45    28_388.50       0.9952          1.0039            1.0000       476.27
QG-d64-l128 (self)                                    25_608.05     6_973.69    32_581.74       0.9953          1.0040            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        3_091.42       232.26     3_323.67       0.7478         38.9519            1.0046        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        3_091.42       282.91     3_374.32       0.7600         38.4207            1.0043        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        3_091.42       349.06     3_440.48       0.7781          1.0065            1.0041        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       3_091.42       424.12     3_515.54       0.7794          1.0048            1.0041        17.45
HnswRaBitQ-m16-ex1 (self)                              3_091.42    14_011.23    17_102.65       0.6952          1.0102            1.0085        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_367.10       259.46     3_626.56       0.8864          1.0271            1.0007        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_367.10       314.63     3_681.73       0.9129          1.0076            1.0004        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_367.10       395.02     3_762.12       0.9243          1.0018            1.0003        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_367.10       461.98     3_829.08       0.9272          1.0010            1.0003        26.61
HnswRaBitQ-m16-ex3 (self)                              3_367.10    14_324.09    17_691.19       0.8994          1.0028            1.0007        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        3_654.99       276.33     3_931.31       0.9188          1.0317            1.0002        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        3_654.99       337.58     3_992.57       0.9541          1.0062            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        3_654.99       410.77     4_065.76       0.9702          1.0014            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       3_654.99       504.58     4_159.56       0.9745          1.0004            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              3_654.99    15_702.88    19_357.87       0.9645          1.0014            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        5_948.90       258.96     6_207.86       0.9264          1.0963            1.0001        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        5_948.90       326.78     6_275.68       0.9672          1.0254            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        5_948.90       384.47     6_333.37       0.9869          1.0015            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       5_948.90       467.88     6_416.79       0.9922          1.0004            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              5_948.90    14_248.71    20_197.62       0.9891          1.0014            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        3_192.20       282.16     3_474.36       0.7746          1.0686            1.0042        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        3_192.20       327.89     3_520.09       0.7785          1.0070            1.0041        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        3_192.20       390.80     3_583.00       0.7794          1.0046            1.0041        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       3_192.20       482.13     3_674.33       0.7797          1.0044            1.0041        23.56
HnswRaBitQ-m32-ex1 (self)                              3_192.20    17_510.90    20_703.09       0.6953          1.0092            1.0086        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_500.34       327.39     3_827.73       0.9092          1.3347            1.0004        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_500.34       449.67     3_950.01       0.9223          1.2644            1.0003        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_500.34       456.93     3_957.26       0.9270          1.0493            1.0003        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_500.34       525.33     4_025.67       0.9281          1.0005            1.0003        32.71
HnswRaBitQ-m32-ex3 (self)                              3_500.34    18_112.57    21_612.91       0.9018          1.0009            1.0006        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_717.26       342.34     4_059.60       0.9496          1.0578            1.0000        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_717.26       396.88     4_114.14       0.9680          1.0052            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_717.26       470.16     4_187.42       0.9739          1.0008            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_717.26       545.61     4_262.86       0.9753          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_717.26    18_589.46    22_306.72       0.9681          1.0005            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        5_925.08       312.04     6_237.12       0.9633          1.0336            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        5_925.08       374.90     6_299.98       0.9839          1.0178            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        5_925.08       447.74     6_372.81       0.9916          1.0008            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       5_925.08       514.45     6_439.52       0.9934          1.0001            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              5_925.08    18_081.87    24_006.95       0.9933          1.0012            1.0000        55.60
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.85       713.48       746.34       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.85     2_456.57     2_489.42       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_663.29        84.82     2_748.11       0.9732          1.0008            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_663.29       143.97     2_807.26       0.9985          1.0001            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_663.29       253.89     2_917.18       0.9999          1.0000            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_663.29       478.69     3_141.98       1.0000          1.0000            1.0000       116.16
QG-d32-l64 (self)                                      2_663.29       775.12     3_438.40       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef15 (query)                               2_929.02        82.07     3_011.09       0.9732          1.0008            1.0000       116.16
QG-d32-l128-ef30 (query)                               2_929.02       137.70     3_066.73       0.9986          1.0001            1.0000       116.16
QG-d32-l128-ef60 (query)                               2_929.02       253.19     3_182.21       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef120 (query)                              2_929.02       482.99     3_412.01       1.0000          1.0000            1.0000       116.16
QG-d32-l128 (self)                                     2_929.02       778.96     3_707.98       1.0000          1.0000            1.0000       116.16
QG-d64-l64-ef15 (query)                                5_400.24       124.49     5_524.74       0.9942          1.0001            1.0000       183.30
QG-d64-l64-ef30 (query)                                5_400.24       242.68     5_642.92       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef60 (query)                                5_400.24       428.69     5_828.94       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef120 (query)                               5_400.24       826.37     6_226.62       1.0000          1.0000            1.0000       183.30
QG-d64-l64 (self)                                      5_400.24     1_333.65     6_733.89       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef15 (query)                               5_923.83       124.32     6_048.15       0.9938          1.0001            1.0000       183.30
QG-d64-l128-ef30 (query)                               5_923.83       226.26     6_150.09       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef60 (query)                               5_923.83       429.53     6_353.36       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef120 (query)                              5_923.83       838.55     6_762.38       1.0000          1.0000            1.0000       183.30
QG-d64-l128 (self)                                     5_923.83     1_335.84     7_259.67       1.0000          1.0000            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_223.11        77.70     1_300.81       0.8534          1.0073            1.0059        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_223.11        98.01     1_321.12       0.8661          1.0057            1.0049        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_223.11       122.56     1_345.67       0.8691          1.0053            1.0046        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_223.11       159.75     1_382.87       0.8696          1.0052            1.0046        10.85
HnswRaBitQ-m16-ex1 (self)                              1_223.11     5_209.12     6_432.24       0.8312          1.0108            1.0097        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_284.07        81.65     1_365.72       0.9279          1.0028            1.0008        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_284.07        99.73     1_383.80       0.9506          1.0010            1.0003        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_284.07       139.22     1_423.29       0.9566          1.0006            1.0001        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_284.07       171.84     1_455.91       0.9576          1.0005            1.0001        13.90
HnswRaBitQ-m16-ex3 (self)                              1_284.07     5_571.30     6_855.36       0.9469          1.0010            1.0005        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_400.57        89.76     1_490.33       0.9469          1.0024            1.0001        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_400.57       107.94     1_508.51       0.9768          1.0006            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_400.57       144.27     1_544.84       0.9853          1.0002            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_400.57       176.88     1_577.45       0.9866          1.0001            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_400.57     5_538.24     6_938.81       0.9836          1.0002            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        2_118.51        87.77     2_206.29       0.9521          1.0031            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        2_118.51       108.09     2_226.60       0.9854          1.0006            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        2_118.51       137.25     2_255.77       0.9954          1.0001            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       2_118.51       178.94     2_297.45       0.9970          1.0001            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              2_118.51     5_245.02     7_363.53       0.9965          1.0001            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_256.90        91.49     1_348.39       0.8621          1.0061            1.0052        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_256.90       109.75     1_366.65       0.8685          1.0054            1.0047        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_256.90       138.82     1_395.72       0.8696          1.0052            1.0046        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_256.90       180.28     1_437.18       0.8697          1.0052            1.0046        16.95
HnswRaBitQ-m32-ex1 (self)                              1_256.90     6_022.47     7_279.37       0.8314          1.0108            1.0097        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_450.30       102.12     1_552.42       0.9430          1.0015            1.0004        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_450.30       135.71     1_586.01       0.9549          1.0007            1.0002        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_450.30       156.32     1_606.62       0.9573          1.0005            1.0001        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_450.30       200.31     1_650.61       0.9576          1.0004            1.0001        20.00
HnswRaBitQ-m32-ex3 (self)                              1_450.30     6_539.00     7_989.30       0.9475          1.0009            1.0005        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_501.17       104.07     1_605.24       0.9667          1.0012            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_501.17       133.68     1_634.85       0.9829          1.0003            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_501.17       166.49     1_667.66       0.9863          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_501.17       208.85     1_710.03       0.9868          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_501.17     7_175.89     8_677.06       0.9845          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_211.34       100.15     2_311.48       0.9739          1.0012            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_211.34       124.03     2_335.37       0.9927          1.0003            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_211.34       156.48     2_367.81       0.9968          1.0001            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_211.34       200.87     2_412.20       0.9973          1.0000            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_211.34     6_380.17     8_591.50       0.9976          1.0000            1.0000        27.63
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.20     1_368.79     1_438.99       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         70.20     4_509.18     4_579.38       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                5_195.45       155.14     5_350.59       0.9602          1.0035            1.0000       213.81
QG-d32-l64-ef30 (query)                                5_195.45       244.38     5_439.83       0.9919          1.0013            1.0000       213.81
QG-d32-l64-ef60 (query)                                5_195.45       422.10     5_617.55       0.9979          1.0007            1.0000       213.81
QG-d32-l64-ef120 (query)                               5_195.45       750.02     5_945.47       0.9991          1.0004            1.0000       213.81
QG-d32-l64 (self)                                      5_195.45     1_264.06     6_459.51       0.9979          1.0008            1.0000       213.81
QG-d32-l128-ef15 (query)                               5_684.10       145.85     5_829.95       0.9617          1.0032            1.0000       213.81
QG-d32-l128-ef30 (query)                               5_684.10       237.82     5_921.92       0.9930          1.0013            1.0000       213.81
QG-d32-l128-ef60 (query)                               5_684.10       414.37     6_098.47       0.9986          1.0006            1.0000       213.81
QG-d32-l128-ef120 (query)                              5_684.10       748.61     6_432.70       0.9994          1.0004            1.0000       213.81
QG-d32-l128 (self)                                     5_684.10     1_278.46     6_962.56       0.9986          1.0006            1.0000       213.81
QG-d64-l64-ef15 (query)                               16_180.54       239.36    16_419.89       0.9931          1.0002            1.0000       329.78
QG-d64-l64-ef30 (query)                               16_180.54       402.56    16_583.10       0.9997          1.0000            1.0000       329.78
QG-d64-l64-ef60 (query)                               16_180.54       731.68    16_912.22       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef120 (query)                              16_180.54     1_268.62    17_449.15       1.0000          1.0000            1.0000       329.78
QG-d64-l64 (self)                                     16_180.54     2_284.77    18_465.31       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef15 (query)                              16_265.73       236.89    16_502.62       0.9931          1.0002            1.0000       329.78
QG-d64-l128-ef30 (query)                              16_265.73       398.82    16_664.55       0.9997          1.0000            1.0000       329.78
QG-d64-l128-ef60 (query)                              16_265.73       718.33    16_984.06       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef120 (query)                             16_265.73     1_332.18    17_597.91       1.0000          1.0000            1.0000       329.78
QG-d64-l128 (self)                                    16_265.73     2_246.89    18_512.61       1.0000          1.0000            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_434.02       156.92     2_590.94       0.8460          1.0065            1.0043        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_434.02       183.62     2_617.64       0.8669          1.0042            1.0033        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_434.02       231.43     2_665.45       0.8738          1.0035            1.0029        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_434.02       278.31     2_712.32       0.8749          1.0034            1.0029        14.15
HnswRaBitQ-m16-ex1 (self)                              2_434.02    10_988.66    13_422.68       0.8356          1.0068            1.0060        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_658.20       166.61     2_824.81       0.9104          1.0035            1.0010        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_658.20       201.09     2_859.29       0.9442          1.0013            1.0003        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_658.20       246.64     2_904.84       0.9561          1.0005            1.0001        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_658.20       298.67     2_956.87       0.9584          1.0004            1.0001        20.25
HnswRaBitQ-m16-ex3 (self)                              2_658.20    11_839.70    14_497.90       0.9464          1.0008            1.0003        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        3_088.87       180.19     3_269.06       0.9246          1.0036            1.0007        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        3_088.87       210.07     3_298.94       0.9666          1.0011            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        3_088.87       266.21     3_355.09       0.9824          1.0004            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       3_088.87       320.95     3_409.83       0.9857          1.0002            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              3_088.87    11_819.03    14_907.90       0.9811          1.0004            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        4_303.13       167.51     4_470.64       0.9277          1.0035            1.0006        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        4_303.13       208.21     4_511.34       0.9736          1.0011            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        4_303.13       249.84     4_552.97       0.9923          1.0003            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       4_303.13       306.59     4_609.72       0.9962          1.0002            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              4_303.13    12_200.31    16_503.44       0.9936          1.0003            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_478.77       172.89     2_651.66       0.8631          1.0047            1.0034        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_478.77       208.31     2_687.09       0.8726          1.0037            1.0030        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_478.77       261.66     2_740.43       0.8750          1.0033            1.0029        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_478.77       329.22     2_807.99       0.8752          1.0033            1.0028        20.25
HnswRaBitQ-m32-ex1 (self)                              2_478.77    12_307.22    14_786.00       0.8364          1.0066            1.0059        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_579.90       186.81     2_766.71       0.9369          1.0016            1.0004        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_579.90       236.49     2_816.39       0.9541          1.0006            1.0001        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_579.90       274.76     2_854.67       0.9582          1.0003            1.0001        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_579.90       334.31     2_914.22       0.9588          1.0003            1.0001        26.36
HnswRaBitQ-m32-ex3 (self)                              2_579.90    12_696.97    15_276.87       0.9482          1.0006            1.0003        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_772.42       201.54     2_973.95       0.9571          1.0014            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_772.42       237.77     3_010.18       0.9795          1.0004            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_772.42       287.47     3_059.88       0.9854          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_772.42       345.33     3_117.75       0.9864          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_772.42    13_679.95    16_452.36       0.9837          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_249.67       196.34     4_446.01       0.9638          1.0015            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_249.67       231.70     4_481.37       0.9892          1.0003            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_249.67       281.10     4_530.77       0.9958          1.0001            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_249.67       340.57     4_590.24       0.9969          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_249.67    12_798.44    17_048.11       0.9969          1.0001            1.0000        41.62
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.99     1_872.12     1_973.11       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.99     6_276.49     6_377.48       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                6_963.12       282.19     7_245.30       0.9477          1.0089            1.0000       311.47
QG-d32-l64-ef30 (query)                                6_963.12       420.74     7_383.86       0.9774          1.0070            1.0000       311.47
QG-d32-l64-ef60 (query)                                6_963.12       735.68     7_698.79       0.9877          1.0058            1.0000       311.47
QG-d32-l64-ef120 (query)                               6_963.12     1_058.74     8_021.86       0.9917          1.0046            1.0000       311.47
QG-d32-l64 (self)                                      6_963.12     2_058.33     9_021.44       0.9878          1.0059            1.0000       311.47
QG-d32-l128-ef15 (query)                               7_492.44       255.74     7_748.18       0.9538          1.0067            1.0000       311.47
QG-d32-l128-ef30 (query)                               7_492.44       403.96     7_896.40       0.9830          1.0047            1.0000       311.47
QG-d32-l128-ef60 (query)                               7_492.44       647.85     8_140.29       0.9914          1.0039            1.0000       311.47
QG-d32-l128-ef120 (query)                              7_492.44     1_056.46     8_548.90       0.9939          1.0034            1.0000       311.47
QG-d32-l128 (self)                                     7_492.44     2_051.15     9_543.59       0.9915          1.0042            1.0000       311.47
QG-d64-l64-ef15 (query)                               28_367.58       490.71    28_858.29       0.9924          1.0010            1.0000       476.27
QG-d64-l64-ef30 (query)                               28_367.58       783.00    29_150.58       0.9983          1.0004            1.0000       476.27
QG-d64-l64-ef60 (query)                               28_367.58     1_263.63    29_631.21       0.9993          1.0002            1.0000       476.27
QG-d64-l64-ef120 (query)                              28_367.58     2_022.66    30_390.24       0.9996          1.0001            1.0000       476.27
QG-d64-l64 (self)                                     28_367.58     4_079.62    32_447.20       0.9993          1.0003            1.0000       476.27
QG-d64-l128-ef15 (query)                              28_229.05       486.94    28_715.99       0.9929          1.0009            1.0000       476.27
QG-d64-l128-ef30 (query)                              28_229.05       785.95    29_015.00       0.9987          1.0004            1.0000       476.27
QG-d64-l128-ef60 (query)                              28_229.05     1_266.76    29_495.81       0.9996          1.0002            1.0000       476.27
QG-d64-l128-ef120 (query)                             28_229.05     2_031.11    30_260.16       0.9999          1.0001            1.0000       476.27
QG-d64-l128 (self)                                    28_229.05     4_267.22    32_496.27       0.9997          1.0002            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        3_237.61       210.87     3_448.48       0.8240          1.0096            1.0039        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        3_237.61       254.53     3_492.15       0.8514          1.0048            1.0029        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        3_237.61       325.75     3_563.36       0.8627          1.0033            1.0025        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       3_237.61       390.47     3_628.09       0.8654          1.0029            1.0024        17.45
HnswRaBitQ-m16-ex1 (self)                              3_237.61    16_263.86    19_501.47       0.8184          1.0061            1.0051        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_614.56       230.19     3_844.75       0.8868          1.0080            1.0012        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_614.56       276.41     3_890.97       0.9297          1.0038            1.0003        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_614.56       348.76     3_963.33       0.9492          1.0015            1.0001        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_614.56       409.33     4_023.90       0.9544          1.0006            1.0001        26.61
HnswRaBitQ-m16-ex3 (self)                              3_614.56    16_793.64    20_408.20       0.9382          1.0014            1.0003        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        3_789.13       246.55     4_035.69       0.9000          1.0080            1.0010        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        3_789.13       302.59     4_091.72       0.9522          1.0030            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        3_789.13       365.67     4_154.81       0.9765          1.0011            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       3_789.13       430.18     4_219.31       0.9833          1.0004            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              3_789.13    17_230.22    21_019.35       0.9750          1.0011            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        6_009.22       245.77     6_254.99       0.8865         81.6265            1.0011        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        6_009.22       311.26     6_320.48       0.9595          1.0030            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        6_009.22       362.96     6_372.18       0.9874          1.0008            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       6_009.22       441.95     6_451.17       0.9947          1.0003            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              6_009.22    16_724.64    22_733.86       0.9892          1.0006            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        3_259.29       244.83     3_504.13       0.8196        186.1208            1.0031        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        3_259.29       319.16     3_578.45       0.8616          1.0114            1.0025        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        3_259.29       379.09     3_638.38       0.8651          1.0028            1.0024        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       3_259.29       455.51     3_714.81       0.8658          1.0027            1.0024        23.56
HnswRaBitQ-m32-ex1 (self)                              3_259.29    20_388.71    23_648.00       0.8200          1.0056            1.0050        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_845.92       287.19     4_133.11       0.9256          1.0893            1.0004        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_845.92       339.33     4_185.25       0.9482          1.0008            1.0002        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_845.92       403.62     4_249.54       0.9546          1.0004            1.0001        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_845.92       471.58     4_317.49       0.9556          1.0003            1.0001        32.71
HnswRaBitQ-m32-ex3 (self)                              3_845.92    21_542.28    25_388.20       0.9423          1.0006            1.0003        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_871.31       309.63     4_180.93       0.9084        157.1464            1.0000        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_871.31       389.68     4_260.98       0.9724          1.2139            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_871.31       456.33     4_327.63       0.9829          1.0246            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_871.31       521.82     4_393.12       0.9848          1.0001            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_871.31    21_751.55    25_622.86       0.9805          1.0019            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        6_039.62       275.69     6_315.31       0.9503          1.1347            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        6_039.62       337.57     6_377.19       0.9825          1.0432            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        6_039.62       390.85     6_430.46       0.9937          1.0003            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       6_039.62       462.63     6_502.25       0.9960          1.0001            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              6_039.62    21_105.12    27_144.74       0.9951          1.0003            1.0000        55.60
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.21       759.18       792.39       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.21     2_499.20     2_532.41       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_672.53        64.44     2_736.97       0.9966          1.0001            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_672.53        96.64     2_769.17       1.0000          1.0000            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_672.53       170.09     2_842.63       1.0000          1.0000            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_672.53       324.49     2_997.02       1.0000          1.0000            1.0000       116.16
QG-d32-l64 (self)                                      2_672.53       522.16     3_194.69       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef15 (query)                               3_699.33        79.06     3_778.39       0.9959          1.0001            1.0000       116.16
QG-d32-l128-ef30 (query)                               3_699.33        96.56     3_795.89       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef60 (query)                               3_699.33       167.75     3_867.09       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef120 (query)                              3_699.33       326.04     4_025.37       1.0000          1.0000            1.0000       116.16
QG-d32-l128 (self)                                     3_699.33       516.80     4_216.13       1.0000          1.0000            1.0000       116.16
QG-d64-l64-ef15 (query)                                3_273.51        72.48     3_345.99       0.9981          1.0000            1.0000       183.30
QG-d64-l64-ef30 (query)                                3_273.51       115.27     3_388.78       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef60 (query)                                3_273.51       205.13     3_478.64       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef120 (query)                               3_273.51       388.42     3_661.93       1.0000          1.0000            1.0000       183.30
QG-d64-l64 (self)                                      3_273.51       619.76     3_893.27       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef15 (query)                               4_747.26        73.46     4_820.72       0.9981          1.0000            1.0000       183.30
QG-d64-l128-ef30 (query)                               4_747.26       113.35     4_860.61       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef60 (query)                               4_747.26       203.35     4_950.60       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef120 (query)                              4_747.26       401.05     5_148.30       1.0000          1.0000            1.0000       183.30
QG-d64-l128 (self)                                     4_747.26       647.60     5_394.85       1.0000          1.0000            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_339.73        67.30     1_407.02       0.9350          1.0411            1.0034        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_339.73        76.28     1_416.01       0.9370          1.0315            1.0032        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_339.73        94.75     1_434.48       0.9382          1.0230            1.0032        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_339.73       128.60     1_468.33       0.9390          1.0164            1.0032        10.85
HnswRaBitQ-m16-ex1 (self)                              1_339.73     3_180.86     4_520.59       0.9118          1.0214            1.0087        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_382.15        66.33     1_448.47       0.9745          1.0378            1.0000        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_382.15        77.66     1_459.80       0.9778          1.0242            1.0000        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_382.15        97.04     1_479.19       0.9794          1.0107            1.0000        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_382.15       132.64     1_514.79       0.9802          1.0030            1.0000        13.90
HnswRaBitQ-m16-ex3 (self)                              1_382.15     3_312.16     4_694.31       0.9727          1.0127            1.0000        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_530.77       111.77     1_642.54       0.9889          1.0228            1.0000        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_530.77       119.85     1_650.61       0.9919          1.0170            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_530.77       106.18     1_636.95       0.9929          1.0096            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_530.77       138.49     1_669.25       0.9936          1.0050            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_530.77     3_389.18     4_919.95       0.9911          1.0089            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        2_536.09        70.12     2_606.21       0.9953          1.0061            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        2_536.09        89.23     2_625.31       0.9980          1.0042            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        2_536.09       115.03     2_651.11       0.9986          1.0028            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       2_536.09       138.91     2_675.00       0.9989          1.0013            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              2_536.09     3_405.20     5_941.29       0.9985          1.0016            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_375.66        71.82     1_447.47       0.9397          1.0078            1.0032        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_375.66        85.52     1_461.18       0.9404          1.0073            1.0032        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_375.66       105.56     1_481.22       0.9407          1.0061            1.0032        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_375.66       144.20     1_519.85       0.9409          1.0053            1.0031        16.95
HnswRaBitQ-m32-ex1 (self)                              1_375.66     3_746.94     5_122.60       0.9133          1.0129            1.0086        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_448.40        76.77     1_525.18       0.9784          1.0049            1.0000        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_448.40        90.30     1_538.70       0.9799          1.0031            1.0000        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_448.40       112.71     1_561.12       0.9801          1.0024            1.0000        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_448.40       166.11     1_614.51       0.9804          1.0009            1.0000        20.00
HnswRaBitQ-m32-ex3 (self)                              1_448.40     3_781.88     5_230.28       0.9736          1.0033            1.0000        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_590.01        90.72     1_680.73       0.9919          1.0067            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_590.01        99.27     1_689.28       0.9935          1.0055            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_590.01       124.24     1_714.25       0.9940          1.0035            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_590.01       170.17     1_760.18       0.9943          1.0017            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_590.01     4_000.71     5_590.72       0.9920          1.0046            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_283.69        81.75     2_365.44       0.9969          1.0029            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_283.69        97.04     2_380.73       0.9989          1.0015            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_283.69       124.48     2_408.17       0.9991          1.0012            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_283.69       156.96     2_440.64       0.9993          1.0003            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_283.69     3_791.97     6_075.66       0.9988          1.0009            1.0000        27.63
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.18     1_351.46     1_420.64       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.18     4_698.32     4_767.50       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                4_867.34        91.96     4_959.30       0.9976          1.0001            1.0000       213.81
QG-d32-l64-ef30 (query)                                4_867.34       133.41     5_000.75       1.0000          1.0000            1.0000       213.81
QG-d32-l64-ef60 (query)                                4_867.34       214.60     5_081.93       1.0000          1.0000            1.0000       213.81
QG-d32-l64-ef120 (query)                               4_867.34       402.72     5_270.06       1.0000          1.0000            1.0000       213.81
QG-d32-l64 (self)                                      4_867.34       645.14     5_512.48       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef15 (query)                               7_056.85        90.44     7_147.29       0.9971          1.0001            1.0000       213.81
QG-d32-l128-ef30 (query)                               7_056.85       131.85     7_188.69       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef60 (query)                               7_056.85       213.28     7_270.13       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef120 (query)                              7_056.85       381.82     7_438.66       1.0000          1.0000            1.0000       213.81
QG-d32-l128 (self)                                     7_056.85       649.30     7_706.14       1.0000          1.0000            1.0000       213.81
QG-d64-l64-ef15 (query)                                6_158.42       103.40     6_261.82       0.9986          1.0000            1.0000       329.78
QG-d64-l64-ef30 (query)                                6_158.42       146.34     6_304.76       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef60 (query)                                6_158.42       266.18     6_424.60       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef120 (query)                               6_158.42       567.37     6_725.80       1.0000          1.0000            1.0000       329.78
QG-d64-l64 (self)                                      6_158.42       937.08     7_095.50       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef15 (query)                               9_004.97        99.17     9_104.15       0.9984          1.0000            1.0000       329.78
QG-d64-l128-ef30 (query)                               9_004.97       143.02     9_148.00       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef60 (query)                               9_004.97       237.49     9_242.46       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef120 (query)                              9_004.97       438.56     9_443.54       1.0000          1.0000            1.0000       329.78
QG-d64-l128 (self)                                     9_004.97       717.17     9_722.15       1.0000          1.0000            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_260.49       117.34     2_377.83       0.9386          1.3102            1.0007        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_260.49       133.12     2_393.61       0.9452          1.2057            1.0006        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_260.49       165.62     2_426.11       0.9496          1.1289            1.0006        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_260.49       200.42     2_460.91       0.9547          1.0458            1.0005        14.15
HnswRaBitQ-m16-ex1 (self)                              2_260.49     6_372.93     8_633.42       0.9281          1.1140            1.0040        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_419.13       125.40     2_544.52       0.9808          1.0523            1.0000        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_419.13       136.16     2_555.29       0.9836          1.0381            1.0000        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_419.13       162.61     2_581.74       0.9847          1.0224            1.0000        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_419.13       216.90     2_636.02       0.9853          1.0131            1.0000        20.25
HnswRaBitQ-m16-ex3 (self)                              2_419.13     6_432.53     8_851.66       0.9802          1.0158            1.0000        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        2_650.55       140.06     2_790.61       0.9779          1.2382            1.0000        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        2_650.55       144.98     2_795.53       0.9843          1.1586            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        2_650.55       173.55     2_824.10       0.9879          1.0979            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       2_650.55       215.13     2_865.68       0.9920          1.0382            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              2_650.55     6_923.90     9_574.44       0.9891          1.0685            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        4_086.77       125.66     4_212.43       0.9851          1.2247            1.0000        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        4_086.77       142.07     4_228.84       0.9925          1.1215            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        4_086.77       168.24     4_255.01       0.9968          1.0378            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       4_086.77       215.28     4_302.05       0.9983          1.0108            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              4_086.77     6_557.15    10_643.91       0.9971          1.0245            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_343.85       125.14     2_468.99       0.9575          1.0024            1.0006        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_343.85       143.07     2_486.93       0.9583          1.0022            1.0005        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_343.85       175.22     2_519.07       0.9583          1.0022            1.0005        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_343.85       214.31     2_558.16       0.9583          1.0022            1.0005        20.25
HnswRaBitQ-m32-ex1 (self)                              2_343.85     7_397.45     9_741.30       0.9352          1.0066            1.0039        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_513.14       135.93     2_649.07       0.9851          1.0005            1.0000        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_513.14       151.08     2_664.21       0.9864          1.0002            1.0000        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_513.14       180.71     2_693.85       0.9865          1.0002            1.0000        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_513.14       227.61     2_740.75       0.9865          1.0002            1.0000        26.36
HnswRaBitQ-m32-ex3 (self)                              2_513.14     7_369.81     9_882.94       0.9817          1.0006            1.0000        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_715.84       143.05     2_858.89       0.9944          1.0007            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_715.84       172.25     2_888.09       0.9958          1.0005            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_715.84       189.49     2_905.33       0.9960          1.0000            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_715.84       237.82     2_953.66       0.9960          1.0000            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_715.84     7_539.41    10_255.25       0.9947          1.0003            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_201.79       138.91     4_340.70       0.9976          1.0003            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_201.79       154.92     4_356.71       0.9994          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_201.79       184.79     4_386.58       0.9995          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_201.79       233.94     4_435.73       0.9995          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_201.79     7_498.95    11_700.74       0.9992          1.0005            1.0000        41.62
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.18     1_887.56     1_988.74       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.18     6_368.47     6_469.65       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                6_846.44       109.37     6_955.81       0.9974          1.0001            1.0000       311.47
QG-d32-l64-ef30 (query)                                6_846.44       151.42     6_997.86       1.0000          1.0000            1.0000       311.47
QG-d32-l64-ef60 (query)                                6_846.44       243.38     7_089.82       1.0000          1.0000            1.0000       311.47
QG-d32-l64-ef120 (query)                               6_846.44       435.76     7_282.21       1.0000          1.0000            1.0000       311.47
QG-d32-l64 (self)                                      6_846.44       738.24     7_584.68       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef15 (query)                               9_892.48       106.49     9_998.97       0.9968          1.0001            1.0000       311.47
QG-d32-l128-ef30 (query)                               9_892.48       151.27    10_043.76       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef60 (query)                               9_892.48       240.00    10_132.48       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef120 (query)                              9_892.48       432.20    10_324.68       1.0000          1.0000            1.0000       311.47
QG-d32-l128 (self)                                     9_892.48       745.65    10_638.13       1.0000          1.0000            1.0000       311.47
QG-d64-l64-ef15 (query)                                8_632.25       117.79     8_750.05       0.9981          1.0000            1.0000       476.27
QG-d64-l64-ef30 (query)                                8_632.25       161.65     8_793.90       1.0000          1.0000            1.0000       476.27
QG-d64-l64-ef60 (query)                                8_632.25       263.30     8_895.55       1.0000          1.0000            1.0000       476.27
QG-d64-l64-ef120 (query)                               8_632.25       490.54     9_122.79       1.0000          1.0000            1.0000       476.27
QG-d64-l64 (self)                                      8_632.25       797.59     9_429.85       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef15 (query)                              12_861.26       115.03    12_976.29       0.9980          1.0000            1.0000       476.27
QG-d64-l128-ef30 (query)                              12_861.26       163.32    13_024.58       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef60 (query)                              12_861.26       272.32    13_133.58       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef120 (query)                             12_861.26       482.92    13_344.18       1.0000          1.0000            1.0000       476.27
QG-d64-l128 (self)                                    12_861.26       798.52    13_659.78       1.0000          1.0000            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        2_954.83       151.00     3_105.83       0.9494          1.0166            1.0015        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        2_954.83       171.36     3_126.19       0.9511          1.0069            1.0014        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        2_954.83       199.96     3_154.80       0.9512          1.0069            1.0014        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       2_954.83       251.22     3_206.06       0.9513          1.0044            1.0014        17.45
HnswRaBitQ-m16-ex1 (self)                              2_954.83     7_639.89    10_594.73       0.9213          1.0133            1.0063        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_316.11       159.22     3_475.34       0.9747          1.0254            1.0000        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_316.11       178.52     3_494.63       0.9762          1.0239            1.0000        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_316.11       213.66     3_529.78       0.9767          1.0185            1.0000        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_316.11       270.90     3_587.02       0.9771          1.0128            1.0000        26.61
HnswRaBitQ-m16-ex3 (self)                              3_316.11     7_936.21    11_252.33       0.9699          1.0118            1.0000        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        3_386.26       170.00     3_556.26       0.9915          1.0167            1.0000        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        3_386.26       186.55     3_572.81       0.9940          1.0123            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        3_386.26       228.88     3_615.14       0.9945          1.0066            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       3_386.26       270.91     3_657.17       0.9947          1.0040            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              3_386.26     8_107.30    11_493.56       0.9927          1.0064            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        5_189.61       159.56     5_349.17       0.9962          1.0058            1.0000        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        5_189.61       180.67     5_370.28       0.9987          1.0053            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        5_189.61       210.97     5_400.59       0.9988          1.0051            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       5_189.61       262.89     5_452.50       0.9989          1.0050            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              5_189.61     7_845.52    13_035.13       0.9989          1.0026            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        3_059.23       166.66     3_225.89       0.9508          1.0035            1.0015        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        3_059.23       197.57     3_256.80       0.9514          1.0034            1.0014        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        3_059.23       219.91     3_279.14       0.9515          1.0034            1.0014        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       3_059.23       277.49     3_336.72       0.9515          1.0034            1.0014        23.56
HnswRaBitQ-m32-ex1 (self)                              3_059.23     8_823.52    11_882.75       0.9215          1.0104            1.0063        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_292.63       183.38     3_476.02       0.9767          1.0010            1.0000        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_292.63       202.08     3_494.72       0.9779          1.0008            1.0000        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_292.63       232.72     3_525.35       0.9780          1.0006            1.0000        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_292.63       292.62     3_585.25       0.9780          1.0006            1.0000        32.71
HnswRaBitQ-m32-ex3 (self)                              3_292.63     9_199.60    12_492.24       0.9707          1.0013            1.0000        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_520.88       189.44     3_710.32       0.9933          1.0004            1.0000        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_520.88       212.18     3_733.06       0.9949          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_520.88       243.15     3_764.03       0.9950          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_520.88       307.17     3_828.05       0.9950          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_520.88     9_775.28    13_296.16       0.9931          1.0005            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        5_240.40       178.77     5_419.17       0.9977          1.0002            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        5_240.40       200.38     5_440.79       0.9993          1.0000            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        5_240.40       233.11     5_473.52       0.9994          1.0000            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       5_240.40       291.54     5_531.95       0.9994          1.0000            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              5_240.40     9_015.97    14_256.37       0.9992          1.0000            1.0000        55.60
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
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        35.33       689.48       724.81       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         35.33     2_277.52     2_312.84       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              146.23       354.89       501.13       0.0971          1.7176            1.5960         7.12
ExhaustiveTQ-b2-rf5 (query)                              146.23       431.42       577.65       0.2336          1.2025            1.2205         7.12
ExhaustiveTQ-b2-rf10 (query)                             146.23       575.51       721.74       0.2853          1.1453            1.1620         7.12
ExhaustiveTQ-b2-rf20 (query)                             146.23       933.58     1_079.81       0.3809          1.0970            1.0941         7.12
ExhaustiveTQ-b2 (self)                                   146.23     3_094.51     3_240.75       0.3815          1.0980            1.0956         7.12
ExhaustiveTQ-b4-rf0 (query)                              230.68       565.50       796.17       0.1094          1.5329            1.4998        13.22
ExhaustiveTQ-b4-rf5 (query)                              230.68       655.28       885.96       0.2368          1.1884            1.2090        13.22
ExhaustiveTQ-b4-rf10 (query)                             230.68       784.46     1_015.14       0.2884          1.1372            1.1544        13.22
ExhaustiveTQ-b4-rf20 (query)                             230.68     1_165.67     1_396.35       0.3823          1.0940            1.0971        13.22
ExhaustiveTQ-b4 (self)                                   230.68     3_821.04     4_051.72       0.3841          1.0937            1.0948        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          310.10       104.13       414.23       0.0971          1.7176            1.5960         7.61
IVF-TQ-b2-nl158-np12-rf0 (query)                         310.10       116.34       426.43       0.0971          1.7176            1.5960         7.61
IVF-TQ-b2-nl158-np17-rf0 (query)                         310.10       126.56       436.66       0.0971          1.7176            1.5960         7.61
IVF-TQ-b2-nl158-np7-rf10 (query)                         310.10       279.52       589.61       0.2853          1.1453            1.1620         7.61
IVF-TQ-b2-nl158-np7-rf20 (query)                         310.10       584.82       894.91       0.3809          1.0970            1.0941         7.61
IVF-TQ-b2-nl158-np12-rf10 (query)                        310.10       288.56       598.66       0.2853          1.1453            1.1620         7.61
IVF-TQ-b2-nl158-np12-rf20 (query)                        310.10       595.26       905.36       0.3809          1.0970            1.0941         7.61
IVF-TQ-b2-nl158-np17-rf10 (query)                        310.10       300.52       610.62       0.2853          1.1453            1.1620         7.61
IVF-TQ-b2-nl158-np17-rf20 (query)                        310.10       607.73       917.83       0.3809          1.0970            1.0941         7.61
IVF-TQ-b2-nl158 (self)                                   310.10     1_049.78     1_359.88       0.3815          1.0980            1.0956         7.61
IVF-TQ-b2-nl223-np11-rf0 (query)                         257.45       110.90       368.35       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np14-rf0 (query)                         257.45       116.67       374.12       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np21-rf0 (query)                         257.45       138.36       395.81       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np11-rf10 (query)                        257.45       286.40       543.85       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np11-rf20 (query)                        257.45       546.21       803.66       0.3809          1.0970            1.0941         7.74
IVF-TQ-b2-nl223-np14-rf10 (query)                        257.45       295.00       552.45       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np14-rf20 (query)                        257.45       572.14       829.59       0.3809          1.0970            1.0941         7.74
IVF-TQ-b2-nl223-np21-rf10 (query)                        257.45       308.71       566.16       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np21-rf20 (query)                        257.45       593.74       851.19       0.3809          1.0970            1.0940         7.74
IVF-TQ-b2-nl223 (self)                                   257.45     1_028.85     1_286.30       0.3815          1.0980            1.0956         7.74
IVF-TQ-b2-nl316-np15-rf0 (query)                         267.18       114.52       381.70       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np17-rf0 (query)                         267.18       117.21       384.39       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np25-rf0 (query)                         267.18       131.31       398.49       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np15-rf10 (query)                        267.18       276.34       543.52       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np15-rf20 (query)                        267.18       516.82       784.00       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316-np17-rf10 (query)                        267.18       280.17       547.36       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np17-rf20 (query)                        267.18       519.12       786.31       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316-np25-rf10 (query)                        267.18       298.43       565.62       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np25-rf20 (query)                        267.18       555.07       822.25       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316 (self)                                   267.18     1_044.04     1_311.22       0.3815          1.0980            1.0957         7.93
IVF-TQ-b4-nl158-np7-rf0 (query)                          395.23       141.07       536.31       0.1094          1.5329            1.4998        13.85
IVF-TQ-b4-nl158-np12-rf0 (query)                         395.23       167.50       562.73       0.1094          1.5329            1.4998        13.85
IVF-TQ-b4-nl158-np17-rf0 (query)                         395.23       177.88       573.11       0.1094          1.5329            1.4998        13.85
IVF-TQ-b4-nl158-np7-rf10 (query)                         395.23       324.01       719.24       0.2884          1.1372            1.1544        13.85
IVF-TQ-b4-nl158-np7-rf20 (query)                         395.23       620.56     1_015.79       0.3823          1.0940            1.0971        13.85
IVF-TQ-b4-nl158-np12-rf10 (query)                        395.23       341.75       736.98       0.2884          1.1372            1.1543        13.85
IVF-TQ-b4-nl158-np12-rf20 (query)                        395.23       651.60     1_046.83       0.3823          1.0940            1.0971        13.85
IVF-TQ-b4-nl158-np17-rf10 (query)                        395.23       359.59       754.83       0.2884          1.1372            1.1544        13.85
IVF-TQ-b4-nl158-np17-rf20 (query)                        395.23       655.80     1_051.03       0.3823          1.0940            1.0971        13.85
IVF-TQ-b4-nl158 (self)                                   395.23     1_072.47     1_467.70       0.3841          1.0937            1.0948        13.85
IVF-TQ-b4-nl223-np11-rf0 (query)                         343.24       150.49       493.73       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np14-rf0 (query)                         343.24       163.30       506.54       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np21-rf0 (query)                         343.24       181.21       524.46       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np11-rf10 (query)                        343.24       338.74       681.98       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np11-rf20 (query)                        343.24       602.48       945.72       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223-np14-rf10 (query)                        343.24       349.22       692.46       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np14-rf20 (query)                        343.24       632.95       976.19       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223-np21-rf10 (query)                        343.24       372.67       715.91       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np21-rf20 (query)                        343.24       664.20     1_007.44       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223 (self)                                   343.24     1_189.74     1_532.98       0.3841          1.0937            1.0948        14.05
IVF-TQ-b4-nl316-np15-rf0 (query)                         378.46       160.05       538.51       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np17-rf0 (query)                         378.46       164.93       543.39       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np25-rf0 (query)                         378.46       186.64       565.10       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np15-rf10 (query)                        378.46       346.36       724.82       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np15-rf20 (query)                        378.46       595.04       973.50       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316-np17-rf10 (query)                        378.46       352.78       731.23       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np17-rf20 (query)                        378.46       616.43       994.88       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316-np25-rf10 (query)                        378.46       382.17       760.63       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np25-rf20 (query)                        378.46       648.63     1_027.09       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316 (self)                                   378.46     1_098.67     1_477.13       0.3841          1.0937            1.0948        14.34
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.52     1_349.02     1_418.54       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.52     4_595.87     4_665.39       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              340.09       652.94       993.04       0.1208          1.3711            1.3321        13.97
ExhaustiveTQ-b2-rf5 (query)                              340.09       758.61     1_098.70       0.2421          1.1334            1.1574        13.97
ExhaustiveTQ-b2-rf10 (query)                             340.09       905.04     1_245.14       0.2935          1.0981            1.1178        13.97
ExhaustiveTQ-b2-rf20 (query)                             340.09     1_288.96     1_629.06       0.3880          1.0664            1.0469        13.97
ExhaustiveTQ-b2 (self)                                   340.09     4_205.24     4_545.33       0.3879          1.0667            1.0471        13.97
ExhaustiveTQ-b4-rf0 (query)                              462.41     1_144.50     1_606.91       0.1315          1.3171            1.3127        26.18
ExhaustiveTQ-b4-rf5 (query)                              462.41     1_239.52     1_701.93       0.2471          1.1254            1.1483        26.18
ExhaustiveTQ-b4-rf10 (query)                             462.41     1_403.09     1_865.50       0.2970          1.0929            1.0979        26.18
ExhaustiveTQ-b4-rf20 (query)                             462.41     1_765.62     2_228.03       0.3883          1.0643            1.0493        26.18
ExhaustiveTQ-b4 (self)                                   462.41     5_838.08     6_300.49       0.3882          1.0646            1.0495        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          640.48       192.45       832.94       0.1208          1.3711            1.3321        14.78
IVF-TQ-b2-nl158-np12-rf0 (query)                         640.48       215.39       855.87       0.1208          1.3711            1.3321        14.78
IVF-TQ-b2-nl158-np17-rf0 (query)                         640.48       233.49       873.98       0.1208          1.3711            1.3321        14.78
IVF-TQ-b2-nl158-np7-rf10 (query)                         640.48       403.01     1_043.49       0.2934          1.0981            1.1178        14.78
IVF-TQ-b2-nl158-np7-rf20 (query)                         640.48       717.46     1_357.94       0.3880          1.0664            1.0469        14.78
IVF-TQ-b2-nl158-np12-rf10 (query)                        640.48       423.11     1_063.59       0.2935          1.0981            1.1178        14.78
IVF-TQ-b2-nl158-np12-rf20 (query)                        640.48       743.63     1_384.12       0.3880          1.0664            1.0469        14.78
IVF-TQ-b2-nl158-np17-rf10 (query)                        640.48       441.54     1_082.03       0.2934          1.0981            1.1178        14.78
IVF-TQ-b2-nl158-np17-rf20 (query)                        640.48       778.56     1_419.05       0.3880          1.0664            1.0469        14.78
IVF-TQ-b2-nl158 (self)                                   640.48     1_402.40     2_042.89       0.3879          1.0667            1.0471        14.78
IVF-TQ-b2-nl223-np11-rf0 (query)                         516.58       202.21       718.79       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np14-rf0 (query)                         516.58       212.82       729.40       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np21-rf0 (query)                         516.58       245.18       761.76       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np11-rf10 (query)                        516.58       406.12       922.69       0.2935          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np11-rf20 (query)                        516.58       692.99     1_209.57       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223-np14-rf10 (query)                        516.58       414.23       930.81       0.2935          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np14-rf20 (query)                        516.58       717.12     1_233.70       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223-np21-rf10 (query)                        516.58       462.59       979.17       0.2934          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np21-rf20 (query)                        516.58       756.82     1_273.39       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223 (self)                                   516.58     1_425.24     1_941.81       0.3879          1.0667            1.0471        15.00
IVF-TQ-b2-nl316-np15-rf0 (query)                         584.49       211.30       795.79       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np17-rf0 (query)                         584.49       218.85       803.35       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np25-rf0 (query)                         584.49       237.89       822.39       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np15-rf10 (query)                        584.49       409.57       994.07       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np15-rf20 (query)                        584.49       694.78     1_279.28       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316-np17-rf10 (query)                        584.49       417.64     1_002.13       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np17-rf20 (query)                        584.49       700.13     1_284.62       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316-np25-rf10 (query)                        584.49       442.08     1_026.57       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np25-rf20 (query)                        584.49       742.74     1_327.23       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316 (self)                                   584.49     1_443.94     2_028.44       0.3879          1.0667            1.0471        15.38
IVF-TQ-b4-nl158-np7-rf0 (query)                          767.90       267.96     1_035.85       0.1315          1.3171            1.3127        27.30
IVF-TQ-b4-nl158-np12-rf0 (query)                         767.90       302.80     1_070.69       0.1315          1.3171            1.3127        27.30
IVF-TQ-b4-nl158-np17-rf0 (query)                         767.90       332.01     1_099.90       0.1315          1.3171            1.3127        27.30
IVF-TQ-b4-nl158-np7-rf10 (query)                         767.90       494.56     1_262.46       0.2970          1.0929            1.0979        27.30
IVF-TQ-b4-nl158-np7-rf20 (query)                         767.90       812.80     1_580.70       0.3883          1.0643            1.0493        27.30
IVF-TQ-b4-nl158-np12-rf10 (query)                        767.90       534.44     1_302.34       0.2970          1.0929            1.0979        27.30
IVF-TQ-b4-nl158-np12-rf20 (query)                        767.90       853.40     1_621.29       0.3883          1.0643            1.0493        27.30
IVF-TQ-b4-nl158-np17-rf10 (query)                        767.90       560.81     1_328.71       0.2970          1.0929            1.0979        27.30
IVF-TQ-b4-nl158-np17-rf20 (query)                        767.90       896.67     1_664.57       0.3883          1.0643            1.0493        27.30
IVF-TQ-b4-nl158 (self)                                   767.90     1_589.35     2_357.24       0.3882          1.0646            1.0495        27.30
IVF-TQ-b4-nl223-np11-rf0 (query)                         647.14       286.17       933.32       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np14-rf0 (query)                         647.14       312.88       960.03       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np21-rf0 (query)                         647.14       337.04       984.19       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np11-rf10 (query)                        647.14       501.42     1_148.56       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np11-rf20 (query)                        647.14       803.76     1_450.90       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223-np14-rf10 (query)                        647.14       521.22     1_168.36       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np14-rf20 (query)                        647.14       843.50     1_490.64       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223-np21-rf10 (query)                        647.14       563.99     1_211.13       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np21-rf20 (query)                        647.14       879.09     1_526.23       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223 (self)                                   647.14     1_858.22     2_505.36       0.3882          1.0646            1.0495        27.61
IVF-TQ-b4-nl316-np15-rf0 (query)                         685.01       305.31       990.32       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np17-rf0 (query)                         685.01       307.62       992.63       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np25-rf0 (query)                         685.01       339.48     1_024.48       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np15-rf10 (query)                        685.01       500.27     1_185.28       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np15-rf20 (query)                        685.01       815.24     1_500.25       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316-np17-rf10 (query)                        685.01       521.05     1_206.06       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np17-rf20 (query)                        685.01       865.23     1_550.23       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316-np25-rf10 (query)                        685.01       600.02     1_285.03       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np25-rf20 (query)                        685.01       863.57     1_548.58       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316 (self)                                   685.01     1_560.94     2_245.95       0.3882          1.0646            1.0495        28.19
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.45     1_913.82     2_015.27       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.45     6_481.18     6_582.63       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              611.60       945.04     1_556.64       0.1292          1.2710            1.2627        21.33
ExhaustiveTQ-b2-rf5 (query)                              611.60     1_029.87     1_641.48       0.2468          1.1062            1.1333        21.33
ExhaustiveTQ-b2-rf10 (query)                             611.60     1_196.70     1_808.30       0.3000          1.0773            1.0631        21.33
ExhaustiveTQ-b2-rf20 (query)                             611.60     1_594.08     2_205.69       0.3956          1.0509            1.0334        21.33
ExhaustiveTQ-b2 (self)                                   611.60     5_531.94     6_143.54       0.3973          1.0507            1.0331        21.33
ExhaustiveTQ-b4-rf0 (query)                              744.82     1_737.85     2_482.67       0.1340          1.2532            1.2592        39.64
ExhaustiveTQ-b4-rf5 (query)                              744.82     1_836.02     2_580.84       0.2400          1.1136            1.1402        39.64
ExhaustiveTQ-b4-rf10 (query)                             744.82     1_978.73     2_723.56       0.2870          1.0888            1.1143        39.64
ExhaustiveTQ-b4-rf20 (query)                             744.82     2_383.95     3_128.77       0.3752          1.0657            1.0806        39.64
ExhaustiveTQ-b4 (self)                                   744.82     7_810.96     8_555.78       0.3767          1.0654            1.0640        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_004.53       288.72     1_293.25       0.1292          1.2710            1.2627        22.44
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_004.53       313.56     1_318.09       0.1292          1.2710            1.2627        22.44
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_004.53       339.54     1_344.07       0.1292          1.2710            1.2628        22.44
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_004.53       511.29     1_515.81       0.3000          1.0773            1.0631        22.44
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_004.53       845.85     1_850.37       0.3956          1.0509            1.0334        22.44
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_004.53       547.44     1_551.97       0.3000          1.0773            1.0631        22.44
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_004.53       900.17     1_904.69       0.3956          1.0509            1.0334        22.44
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_004.53       578.09     1_582.62       0.3000          1.0773            1.0631        22.44
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_004.53       929.17     1_933.70       0.3956          1.0509            1.0334        22.44
IVF-TQ-b2-nl158 (self)                                 1_004.53     1_800.26     2_804.79       0.3973          1.0507            1.0331        22.44
IVF-TQ-b2-nl223-np11-rf0 (query)                         836.33       301.30     1_137.63       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np14-rf0 (query)                         836.33       314.63     1_150.96       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np21-rf0 (query)                         836.33       348.20     1_184.53       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np11-rf10 (query)                        836.33       524.98     1_361.31       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np11-rf20 (query)                        836.33       847.92     1_684.25       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223-np14-rf10 (query)                        836.33       539.22     1_375.55       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np14-rf20 (query)                        836.33       867.99     1_704.32       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223-np21-rf10 (query)                        836.33       573.40     1_409.73       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np21-rf20 (query)                        836.33       911.65     1_747.98       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223 (self)                                   836.33     1_819.81     2_656.14       0.3973          1.0507            1.0331        22.78
IVF-TQ-b2-nl316-np15-rf0 (query)                         901.58       319.81     1_221.38       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np17-rf0 (query)                         901.58       321.84     1_223.42       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np25-rf0 (query)                         901.58       363.13     1_264.71       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np15-rf10 (query)                        901.58       536.88     1_438.46       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np15-rf20 (query)                        901.58       825.00     1_726.58       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316-np17-rf10 (query)                        901.58       538.56     1_440.13       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np17-rf20 (query)                        901.58       842.99     1_744.57       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316-np25-rf10 (query)                        901.58       568.68     1_470.26       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np25-rf20 (query)                        901.58       876.24     1_777.82       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316 (self)                                   901.58     1_832.09     2_733.66       0.3973          1.0507            1.0331        23.39
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_143.91       412.88     1_556.79       0.1340          1.2532            1.2592        41.21
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_143.91       451.12     1_595.03       0.1340          1.2532            1.2592        41.21
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_143.91       493.95     1_637.86       0.1340          1.2532            1.2592        41.21
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_143.91       653.48     1_797.39       0.2870          1.0888            1.1143        41.21
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_143.91       990.95     2_134.86       0.3752          1.0657            1.0806        41.21
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_143.91       708.58     1_852.49       0.2870          1.0888            1.1143        41.21
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_143.91     1_065.59     2_209.49       0.3752          1.0657            1.0806        41.21
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_143.91       743.17     1_887.08       0.2870          1.0888            1.1143        41.21
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_143.91     1_117.66     2_261.57       0.3752          1.0657            1.0807        41.21
IVF-TQ-b4-nl158 (self)                                 1_143.91     2_084.36     3_228.27       0.3767          1.0654            1.0641        41.21
IVF-TQ-b4-nl223-np11-rf0 (query)                         994.48       433.84     1_428.32       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np14-rf0 (query)                         994.48       458.09     1_452.57       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np21-rf0 (query)                         994.48       506.94     1_501.42       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np11-rf10 (query)                        994.48       669.36     1_663.84       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np11-rf20 (query)                        994.48     1_009.61     2_004.10       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223-np14-rf10 (query)                        994.48       695.23     1_689.71       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np14-rf20 (query)                        994.48     1_025.03     2_019.51       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223-np21-rf10 (query)                        994.48       749.83     1_744.31       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np21-rf20 (query)                        994.48     1_095.43     2_089.92       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223 (self)                                   994.48     2_105.51     3_099.99       0.3767          1.0654            1.0640        41.69
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_067.37       455.07     1_522.44       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_067.37       482.47     1_549.84       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_067.37       526.80     1_594.17       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_067.37       678.93     1_746.30       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_067.37       980.40     2_047.77       0.3752          1.0657            1.0806        42.65
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_067.37       694.11     1_761.49       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_067.37     1_007.04     2_074.41       0.3752          1.0657            1.0806        42.65
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_067.37       746.56     1_813.94       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_067.37     1_062.99     2_130.36       0.3752          1.0657            1.0807        42.65
IVF-TQ-b4-nl316 (self)                                 1_067.37     2_167.27     3_234.64       0.3767          1.0654            1.0641        42.65
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.91       735.68       769.59       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.91     2_443.72     2_477.63       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              146.38       367.44       513.82       0.0755          2.3282            1.9295         7.12
ExhaustiveTQ-b2-rf5 (query)                              146.38       442.12       588.50       0.2072          1.3307            1.3578         7.12
ExhaustiveTQ-b2-rf10 (query)                             146.38       573.24       719.62       0.2886          1.2207            1.2321         7.12
ExhaustiveTQ-b2-rf20 (query)                             146.38       955.92     1_102.31       0.4151          1.1328            1.1147         7.12
ExhaustiveTQ-b2 (self)                                   146.38     3_270.28     3_416.66       0.4136          1.1619            1.1367         7.12
ExhaustiveTQ-b4-rf0 (query)                              245.13       589.88       835.01       0.1023          1.7129            1.7532        13.22
ExhaustiveTQ-b4-rf5 (query)                              245.13       672.55       917.68       0.2385          1.2770            1.2999        13.22
ExhaustiveTQ-b4-rf10 (query)                             245.13       827.14     1_072.27       0.3201          1.1873            1.1952        13.22
ExhaustiveTQ-b4-rf20 (query)                             245.13     1_187.86     1_432.98       0.4480          1.1142            1.1029        13.22
ExhaustiveTQ-b4 (self)                                   245.13     3_888.83     4_133.95       0.4462          1.1397            1.1285        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          319.85       106.87       426.71       0.0755          2.3282            1.9295         7.60
IVF-TQ-b2-nl158-np12-rf0 (query)                         319.85       117.93       437.78       0.0755          2.3282            1.9295         7.60
IVF-TQ-b2-nl158-np17-rf0 (query)                         319.85       136.24       456.09       0.0755          2.3282            1.9295         7.60
IVF-TQ-b2-nl158-np7-rf10 (query)                         319.85       273.21       593.06       0.2886          1.2207            1.2321         7.60
IVF-TQ-b2-nl158-np7-rf20 (query)                         319.85       562.09       881.94       0.4151          1.1328            1.1147         7.60
IVF-TQ-b2-nl158-np12-rf10 (query)                        319.85       297.32       617.17       0.2886          1.2207            1.2321         7.60
IVF-TQ-b2-nl158-np12-rf20 (query)                        319.85       609.96       929.80       0.4151          1.1328            1.1147         7.60
IVF-TQ-b2-nl158-np17-rf10 (query)                        319.85       326.99       646.84       0.2886          1.2207            1.2322         7.60
IVF-TQ-b2-nl158-np17-rf20 (query)                        319.85       639.12       958.97       0.4151          1.1328            1.1147         7.60
IVF-TQ-b2-nl158 (self)                                   319.85     1_068.73     1_388.57       0.4136          1.1619            1.1367         7.60
IVF-TQ-b2-nl223-np11-rf0 (query)                         259.11       107.11       366.22       0.0756          2.3281            1.9295         7.74
IVF-TQ-b2-nl223-np14-rf0 (query)                         259.11       113.10       372.21       0.0755          2.3282            1.9295         7.74
IVF-TQ-b2-nl223-np21-rf0 (query)                         259.11       139.68       398.80       0.0755          2.3282            1.9295         7.74
IVF-TQ-b2-nl223-np11-rf10 (query)                        259.11       271.41       530.52       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np11-rf20 (query)                        259.11       529.28       788.40       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223-np14-rf10 (query)                        259.11       277.76       536.88       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np14-rf20 (query)                        259.11       538.97       798.08       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223-np21-rf10 (query)                        259.11       317.21       576.32       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np21-rf20 (query)                        259.11       601.06       860.17       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223 (self)                                   259.11     1_058.63     1_317.75       0.4136          1.1619            1.1367         7.74
IVF-TQ-b2-nl316-np15-rf0 (query)                         447.15       112.43       559.58       0.0756          2.3281            1.9295         7.92
IVF-TQ-b2-nl316-np17-rf0 (query)                         447.15       117.28       564.42       0.0755          2.3282            1.9295         7.92
IVF-TQ-b2-nl316-np25-rf0 (query)                         447.15       134.98       582.12       0.0755          2.3282            1.9295         7.92
IVF-TQ-b2-nl316-np15-rf10 (query)                        447.15       273.20       720.35       0.2886          1.2207            1.2321         7.92
IVF-TQ-b2-nl316-np15-rf20 (query)                        447.15       514.04       961.19       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316-np17-rf10 (query)                        447.15       308.35       755.50       0.2886          1.2207            1.2321         7.92
IVF-TQ-b2-nl316-np17-rf20 (query)                        447.15       522.17       969.32       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316-np25-rf10 (query)                        447.15       305.64       752.78       0.2886          1.2207            1.2322         7.92
IVF-TQ-b2-nl316-np25-rf20 (query)                        447.15       559.23     1_006.38       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316 (self)                                   447.15     1_077.12     1_524.27       0.4136          1.1619            1.1367         7.92
IVF-TQ-b4-nl158-np7-rf0 (query)                          461.83       142.65       604.48       0.1023          1.7129            1.7533        13.85
IVF-TQ-b4-nl158-np12-rf0 (query)                         461.83       164.97       626.80       0.1023          1.7129            1.7533        13.85
IVF-TQ-b4-nl158-np17-rf0 (query)                         461.83       203.14       664.97       0.1023          1.7130            1.7533        13.85
IVF-TQ-b4-nl158-np7-rf10 (query)                         461.83       318.87       780.70       0.3201          1.1873            1.1952        13.85
IVF-TQ-b4-nl158-np7-rf20 (query)                         461.83       619.09     1_080.92       0.4480          1.1142            1.1029        13.85
IVF-TQ-b4-nl158-np12-rf10 (query)                        461.83       354.33       816.16       0.3201          1.1873            1.1952        13.85
IVF-TQ-b4-nl158-np12-rf20 (query)                        461.83       667.05     1_128.88       0.4480          1.1142            1.1029        13.85
IVF-TQ-b4-nl158-np17-rf10 (query)                        461.83       390.98       852.81       0.3201          1.1873            1.1952        13.85
IVF-TQ-b4-nl158-np17-rf20 (query)                        461.83       715.68     1_177.52       0.4480          1.1142            1.1029        13.85
IVF-TQ-b4-nl158 (self)                                   461.83     1_106.59     1_568.42       0.4462          1.1397            1.1285        13.85
IVF-TQ-b4-nl223-np11-rf0 (query)                         384.10       148.74       532.84       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np14-rf0 (query)                         384.10       158.10       542.20       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np21-rf0 (query)                         384.10       199.67       583.77       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np11-rf10 (query)                        384.10       336.28       720.38       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np11-rf20 (query)                        384.10       590.00       974.10       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223-np14-rf10 (query)                        384.10       339.04       723.14       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np14-rf20 (query)                        384.10       604.07       988.17       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223-np21-rf10 (query)                        384.10       404.38       788.48       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np21-rf20 (query)                        384.10       677.81     1_061.91       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223 (self)                                   384.10     1_115.23     1_499.33       0.4462          1.1397            1.1285        14.05
IVF-TQ-b4-nl316-np15-rf0 (query)                         521.18       162.93       684.11       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np17-rf0 (query)                         521.18       159.29       680.47       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np25-rf0 (query)                         521.18       191.82       713.00       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np15-rf10 (query)                        521.18       340.91       862.09       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np15-rf20 (query)                        521.18       570.54     1_091.72       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316-np17-rf10 (query)                        521.18       333.27       854.45       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np17-rf20 (query)                        521.18       592.26     1_113.44       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316-np25-rf10 (query)                        521.18       393.86       915.04       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np25-rf20 (query)                        521.18       636.23     1_157.41       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316 (self)                                   521.18     1_099.45     1_620.64       0.4462          1.1397            1.1286        14.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.37     1_306.92     1_376.29       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.37     4_468.95     4_538.33       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              348.59       634.02       982.61       0.0844          1.6537            1.5906        13.97
ExhaustiveTQ-b2-rf5 (query)                              348.59       722.42     1_071.02       0.2173          1.2230            1.2550        13.97
ExhaustiveTQ-b2-rf10 (query)                             348.59       870.38     1_218.98       0.2887          1.1550            1.1707        13.97
ExhaustiveTQ-b2-rf20 (query)                             348.59     1_258.10     1_606.70       0.4020          1.0974            1.0847        13.97
ExhaustiveTQ-b2 (self)                                   348.59     4_091.14     4_439.73       0.4025          1.1135            1.0971        13.97
ExhaustiveTQ-b4-rf0 (query)                              458.36     1_107.12     1_565.48       0.1045          1.5026            1.5346        26.18
ExhaustiveTQ-b4-rf5 (query)                              458.36     1_207.01     1_665.37       0.2294          1.2109            1.2410        26.18
ExhaustiveTQ-b4-rf10 (query)                             458.36     1_376.62     1_834.98       0.2943          1.1499            1.1675        26.18
ExhaustiveTQ-b4-rf20 (query)                             458.36     1_729.35     2_187.71       0.4029          1.0975            1.0930        26.18
ExhaustiveTQ-b4 (self)                                   458.36     5_697.23     6_155.59       0.4037          1.1130            1.1087        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          621.88       186.40       808.28       0.0844          1.6537            1.5906        14.76
IVF-TQ-b2-nl158-np12-rf0 (query)                         621.88       203.63       825.50       0.0844          1.6537            1.5906        14.76
IVF-TQ-b2-nl158-np17-rf0 (query)                         621.88       234.08       855.96       0.0844          1.6537            1.5905        14.76
IVF-TQ-b2-nl158-np7-rf10 (query)                         621.88       398.13     1_020.00       0.2887          1.1550            1.1707        14.76
IVF-TQ-b2-nl158-np7-rf20 (query)                         621.88       718.33     1_340.21       0.4020          1.0974            1.0847        14.76
IVF-TQ-b2-nl158-np12-rf10 (query)                        621.88       425.66     1_047.53       0.2887          1.1550            1.1707        14.76
IVF-TQ-b2-nl158-np12-rf20 (query)                        621.88       759.03     1_380.91       0.4020          1.0974            1.0847        14.76
IVF-TQ-b2-nl158-np17-rf10 (query)                        621.88       443.51     1_065.38       0.2887          1.1550            1.1707        14.76
IVF-TQ-b2-nl158-np17-rf20 (query)                        621.88       811.22     1_433.09       0.4020          1.0974            1.0847        14.76
IVF-TQ-b2-nl158 (self)                                   621.88     1_397.21     2_019.09       0.4025          1.1135            1.0971        14.76
IVF-TQ-b2-nl223-np11-rf0 (query)                         508.94       194.45       703.38       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np14-rf0 (query)                         508.94       204.76       713.70       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np21-rf0 (query)                         508.94       238.65       747.58       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np11-rf10 (query)                        508.94       417.87       926.81       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np11-rf20 (query)                        508.94       731.69     1_240.62       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223-np14-rf10 (query)                        508.94       457.06       966.00       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np14-rf20 (query)                        508.94       750.70     1_259.63       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223-np21-rf10 (query)                        508.94       499.41     1_008.35       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np21-rf20 (query)                        508.94       797.55     1_306.49       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223 (self)                                   508.94     1_484.21     1_993.15       0.4025          1.1135            1.0971        14.99
IVF-TQ-b2-nl316-np15-rf0 (query)                         595.98       206.76       802.74       0.0844          1.6537            1.5906        15.33
IVF-TQ-b2-nl316-np17-rf0 (query)                         595.98       212.20       808.18       0.0844          1.6537            1.5906        15.33
IVF-TQ-b2-nl316-np25-rf0 (query)                         595.98       232.84       828.82       0.0844          1.6537            1.5905        15.33
IVF-TQ-b2-nl316-np15-rf10 (query)                        595.98       405.19     1_001.17       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np15-rf20 (query)                        595.98       655.07     1_251.05       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316-np17-rf10 (query)                        595.98       399.63       995.60       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np17-rf20 (query)                        595.98       679.79     1_275.77       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316-np25-rf10 (query)                        595.98       433.11     1_029.09       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np25-rf20 (query)                        595.98       713.58     1_309.56       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316 (self)                                   595.98     1_437.59     2_033.57       0.4025          1.1135            1.0971        15.33
IVF-TQ-b4-nl158-np7-rf0 (query)                          755.18       255.36     1_010.54       0.1045          1.5026            1.5346        27.26
IVF-TQ-b4-nl158-np12-rf0 (query)                         755.18       291.90     1_047.08       0.1045          1.5026            1.5346        27.26
IVF-TQ-b4-nl158-np17-rf0 (query)                         755.18       326.89     1_082.07       0.1045          1.5026            1.5346        27.26
IVF-TQ-b4-nl158-np7-rf10 (query)                         755.18       504.72     1_259.90       0.2943          1.1499            1.1675        27.26
IVF-TQ-b4-nl158-np7-rf20 (query)                         755.18       853.29     1_608.48       0.4029          1.0975            1.0930        27.26
IVF-TQ-b4-nl158-np12-rf10 (query)                        755.18       557.82     1_313.01       0.2943          1.1499            1.1675        27.26
IVF-TQ-b4-nl158-np12-rf20 (query)                        755.18       874.55     1_629.73       0.4029          1.0975            1.0930        27.26
IVF-TQ-b4-nl158-np17-rf10 (query)                        755.18       559.00     1_314.18       0.2943          1.1499            1.1675        27.26
IVF-TQ-b4-nl158-np17-rf20 (query)                        755.18       990.70     1_745.88       0.4029          1.0975            1.0930        27.26
IVF-TQ-b4-nl158 (self)                                   755.18     1_645.84     2_401.02       0.4037          1.1130            1.1087        27.26
IVF-TQ-b4-nl223-np11-rf0 (query)                         640.76       295.66       936.42       0.1045          1.5027            1.5346        27.58
IVF-TQ-b4-nl223-np14-rf0 (query)                         640.76       289.56       930.32       0.1045          1.5027            1.5346        27.58
IVF-TQ-b4-nl223-np21-rf0 (query)                         640.76       329.60       970.36       0.1045          1.5026            1.5346        27.58
IVF-TQ-b4-nl223-np11-rf10 (query)                        640.76       494.84     1_135.60       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np11-rf20 (query)                        640.76       800.53     1_441.29       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223-np14-rf10 (query)                        640.76       506.11     1_146.88       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np14-rf20 (query)                        640.76       853.09     1_493.85       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223-np21-rf10 (query)                        640.76       552.04     1_192.81       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np21-rf20 (query)                        640.76       893.73     1_534.49       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223 (self)                                   640.76     1_652.12     2_292.88       0.4037          1.1130            1.1087        27.58
IVF-TQ-b4-nl316-np15-rf0 (query)                         690.23       285.93       976.16       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np17-rf0 (query)                         690.23       295.93       986.16       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np25-rf0 (query)                         690.23       335.49     1_025.72       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np15-rf10 (query)                        690.23       494.16     1_184.39       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np15-rf20 (query)                        690.23       760.07     1_450.30       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316-np17-rf10 (query)                        690.23       506.75     1_196.98       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np17-rf20 (query)                        690.23       812.49     1_502.72       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316-np25-rf10 (query)                        690.23       575.75     1_265.98       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np25-rf20 (query)                        690.23       843.67     1_533.90       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316 (self)                                   690.23     1_647.84     2_338.07       0.4037          1.1130            1.1087        28.09
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       101.55     1_881.96     1_983.51       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        101.55     6_294.78     6_396.32       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              596.65       934.12     1_530.77       0.0841          1.5107            1.4226        21.33
ExhaustiveTQ-b2-rf5 (query)                              596.65     1_018.62     1_615.28       0.2144          1.1739            1.2057        21.33
ExhaustiveTQ-b2-rf10 (query)                             596.65     1_175.61     1_772.26       0.2771          1.1266            1.1512        21.33
ExhaustiveTQ-b2-rf20 (query)                             596.65     1_585.62     2_182.27       0.3769          1.0843            1.0725        21.33
ExhaustiveTQ-b2 (self)                                   596.65     5_185.49     5_782.15       0.3767          1.0935            1.0803        21.33
ExhaustiveTQ-b4-rf0 (query)                              751.57     1_743.22     2_494.79       0.0985          1.4232            1.4110        39.64
ExhaustiveTQ-b4-rf5 (query)                              751.57     1_843.20     2_594.77       0.2167          1.1746            1.2047        39.64
ExhaustiveTQ-b4-rf10 (query)                             751.57     1_980.57     2_732.14       0.2692          1.1311            1.1558        39.64
ExhaustiveTQ-b4-rf20 (query)                             751.57     2_370.01     3_121.59       0.3604          1.0923            1.1071        39.64
ExhaustiveTQ-b4 (self)                                   751.57     7_867.57     8_619.14       0.3608          1.1024            1.1182        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_013.60       284.21     1_297.81       0.0841          1.5107            1.4226        22.43
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_013.60       307.99     1_321.59       0.0841          1.5107            1.4226        22.43
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_013.60       341.37     1_354.98       0.0841          1.5107            1.4226        22.43
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_013.60       520.71     1_534.31       0.2771          1.1266            1.1512        22.43
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_013.60       856.31     1_869.91       0.3770          1.0843            1.0725        22.43
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_013.60       552.41     1_566.01       0.2771          1.1266            1.1512        22.43
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_013.60       905.22     1_918.82       0.3770          1.0843            1.0725        22.43
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_013.60       588.50     1_602.10       0.2771          1.1266            1.1512        22.43
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_013.60       978.04     1_991.64       0.3770          1.0843            1.0725        22.43
IVF-TQ-b2-nl158 (self)                                 1_013.60     1_804.20     2_817.80       0.3767          1.0935            1.0803        22.43
IVF-TQ-b2-nl223-np11-rf0 (query)                         841.71       294.86     1_136.57       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np14-rf0 (query)                         841.71       309.59     1_151.29       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np21-rf0 (query)                         841.71       335.90     1_177.60       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np11-rf10 (query)                        841.71       523.89     1_365.60       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np11-rf20 (query)                        841.71       847.07     1_688.78       0.3770          1.0843            1.0725        22.78
IVF-TQ-b2-nl223-np14-rf10 (query)                        841.71       552.30     1_394.01       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np14-rf20 (query)                        841.71       867.45     1_709.16       0.3770          1.0843            1.0725        22.78
IVF-TQ-b2-nl223-np21-rf10 (query)                        841.71       583.18     1_424.89       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np21-rf20 (query)                        841.71       927.10     1_768.80       0.3769          1.0843            1.0725        22.78
IVF-TQ-b2-nl223 (self)                                   841.71     1_820.48     2_662.19       0.3767          1.0935            1.0803        22.78
IVF-TQ-b2-nl316-np15-rf0 (query)                         904.03       313.74     1_217.77       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np17-rf0 (query)                         904.03       315.61     1_219.64       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np25-rf0 (query)                         904.03       345.31     1_249.34       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np15-rf10 (query)                        904.03       522.97     1_427.00       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np15-rf20 (query)                        904.03       828.41     1_732.44       0.3770          1.0843            1.0724        23.35
IVF-TQ-b2-nl316-np17-rf10 (query)                        904.03       531.30     1_435.33       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np17-rf20 (query)                        904.03       837.39     1_741.42       0.3770          1.0843            1.0724        23.35
IVF-TQ-b2-nl316-np25-rf10 (query)                        904.03       565.15     1_469.18       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np25-rf20 (query)                        904.03       879.01     1_783.04       0.3770          1.0843            1.0725        23.35
IVF-TQ-b2-nl316 (self)                                   904.03     1_882.23     2_786.26       0.3767          1.0935            1.0803        23.35
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_140.73       393.60     1_534.34       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_140.73       445.01     1_585.74       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_140.73       502.88     1_643.61       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_140.73       671.65     1_812.38       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_140.73       989.57     2_130.30       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_140.73       712.40     1_853.14       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_140.73     1_061.62     2_202.35       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_140.73       774.48     1_915.22       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_140.73     1_166.21     2_306.95       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158 (self)                                 1_140.73     2_152.37     3_293.10       0.3608          1.1024            1.1182        41.20
IVF-TQ-b4-nl223-np11-rf0 (query)                         989.98       429.22     1_419.20       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np14-rf0 (query)                         989.98       443.91     1_433.89       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np21-rf0 (query)                         989.98       503.21     1_493.19       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np11-rf10 (query)                        989.98       671.17     1_661.15       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np11-rf20 (query)                        989.98       986.38     1_976.36       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223-np14-rf10 (query)                        989.98       693.96     1_683.94       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np14-rf20 (query)                        989.98     1_019.61     2_009.59       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223-np21-rf10 (query)                        989.98       751.03     1_741.01       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np21-rf20 (query)                        989.98     1_106.80     2_096.78       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223 (self)                                   989.98     2_193.94     3_183.92       0.3608          1.1024            1.1182        41.69
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_058.81       471.41     1_530.21       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_058.81       457.37     1_516.17       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_058.81       508.98     1_567.79       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_058.81       674.39     1_733.20       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_058.81       969.88     2_028.69       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_058.81       677.27     1_736.07       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_058.81       982.28     2_041.09       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_058.81       735.10     1_793.91       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_058.81     1_058.10     2_116.91       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316 (self)                                 1_058.81     2_219.49     3_278.29       0.3608          1.1024            1.1182        42.56
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.15       740.14       773.29       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.15     2_502.04     2_535.19       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              149.04       377.34       526.39       0.7918          1.0898            1.0632         7.12
ExhaustiveTQ-b2-rf5 (query)                              149.04       452.28       601.33       0.9995          1.0000            1.0000         7.12
ExhaustiveTQ-b2-rf10 (query)                             149.04       584.64       733.68       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b2-rf20 (query)                             149.04       967.54     1_116.58       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b2 (self)                                   149.04     3_201.53     3_350.58       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b4-rf0 (query)                              258.55       623.80       882.35       0.8727          1.0322            1.0183        13.22
ExhaustiveTQ-b4-rf5 (query)                              258.55       689.04       947.59       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4-rf10 (query)                             258.55       819.19     1_077.74       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4-rf20 (query)                             258.55     1_214.59     1_473.14       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4 (self)                                   258.55     3_914.11     4_172.67       1.0000          1.0000            1.0000        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          333.20       122.06       455.26       0.7916          1.0896            1.0636         7.61
IVF-TQ-b2-nl158-np12-rf0 (query)                         333.20       161.84       495.03       0.7919          1.0897            1.0632         7.61
IVF-TQ-b2-nl158-np17-rf0 (query)                         333.20       199.73       532.93       0.7918          1.0898            1.0632         7.61
IVF-TQ-b2-nl158-np7-rf10 (query)                         333.20       331.08       664.28       0.9975          1.0006            1.0000         7.61
IVF-TQ-b2-nl158-np7-rf20 (query)                         333.20       634.15       967.35       0.9975          1.0006            1.0000         7.61
IVF-TQ-b2-nl158-np12-rf10 (query)                        333.20       390.31       723.51       0.9999          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np12-rf20 (query)                        333.20       712.06     1_045.26       0.9999          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np17-rf10 (query)                        333.20       432.72       765.92       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np17-rf20 (query)                        333.20       778.12     1_111.32       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl158 (self)                                   333.20     1_147.83     1_481.03       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl223-np11-rf0 (query)                         252.20       127.47       379.67       0.7919          1.0895            1.0632         7.75
IVF-TQ-b2-nl223-np14-rf0 (query)                         252.20       144.73       396.93       0.7919          1.0897            1.0632         7.75
IVF-TQ-b2-nl223-np21-rf0 (query)                         252.20       182.38       434.58       0.7918          1.0898            1.0632         7.75
IVF-TQ-b2-nl223-np11-rf10 (query)                        252.20       315.36       567.56       0.9995          1.0001            1.0000         7.75
IVF-TQ-b2-nl223-np11-rf20 (query)                        252.20       590.60       842.80       0.9995          1.0001            1.0000         7.75
IVF-TQ-b2-nl223-np14-rf10 (query)                        252.20       341.65       593.85       0.9999          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np14-rf20 (query)                        252.20       625.35       877.55       0.9999          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np21-rf10 (query)                        252.20       397.17       649.38       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np21-rf20 (query)                        252.20       716.05       968.25       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl223 (self)                                   252.20     1_057.72     1_309.93       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl316-np15-rf0 (query)                         284.46       129.58       414.04       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np17-rf0 (query)                         284.46       139.07       423.53       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np25-rf0 (query)                         284.46       175.53       459.98       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np15-rf10 (query)                        284.46       309.74       594.19       0.9996          1.0001            1.0000         7.93
IVF-TQ-b2-nl316-np15-rf20 (query)                        284.46       572.84       857.29       0.9996          1.0001            1.0000         7.93
IVF-TQ-b2-nl316-np17-rf10 (query)                        284.46       321.77       606.22       0.9999          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np17-rf20 (query)                        284.46       592.70       877.16       0.9999          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np25-rf10 (query)                        284.46       369.95       654.41       1.0000          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np25-rf20 (query)                        284.46       665.73       950.19       1.0000          1.0000            1.0000         7.93
IVF-TQ-b2-nl316 (self)                                   284.46     1_014.87     1_299.33       1.0000          1.0000            1.0000         7.93
IVF-TQ-b4-nl158-np7-rf0 (query)                          403.48       167.92       571.41       0.8719          1.0326            1.0188        13.87
IVF-TQ-b4-nl158-np12-rf0 (query)                         403.48       234.94       638.42       0.8727          1.0322            1.0183        13.87
IVF-TQ-b4-nl158-np17-rf0 (query)                         403.48       293.04       696.53       0.8727          1.0322            1.0183        13.87
IVF-TQ-b4-nl158-np7-rf10 (query)                         403.48       375.06       778.55       0.9975          1.0006            1.0000        13.87
IVF-TQ-b4-nl158-np7-rf20 (query)                         403.48       658.37     1_061.86       0.9975          1.0006            1.0000        13.87
IVF-TQ-b4-nl158-np12-rf10 (query)                        403.48       486.95       890.44       0.9999          1.0000            1.0000        13.87
IVF-TQ-b4-nl158-np12-rf20 (query)                        403.48       786.50     1_189.99       0.9999          1.0000            1.0000        13.87
IVF-TQ-b4-nl158-np17-rf10 (query)                        403.48       532.42       935.91       1.0000          1.0000            1.0000        13.87
IVF-TQ-b4-nl158-np17-rf20 (query)                        403.48       881.06     1_284.54       1.0000          1.0000            1.0000        13.87
IVF-TQ-b4-nl158 (self)                                   403.48     1_266.30     1_669.78       1.0000          1.0000            1.0000        13.87
IVF-TQ-b4-nl223-np11-rf0 (query)                         349.43       180.67       530.09       0.8727          1.0322            1.0184        14.07
IVF-TQ-b4-nl223-np14-rf0 (query)                         349.43       225.92       575.34       0.8727          1.0322            1.0183        14.07
IVF-TQ-b4-nl223-np21-rf0 (query)                         349.43       269.07       618.50       0.8727          1.0322            1.0183        14.07
IVF-TQ-b4-nl223-np11-rf10 (query)                        349.43       370.73       720.15       0.9995          1.0001            1.0000        14.07
IVF-TQ-b4-nl223-np11-rf20 (query)                        349.43       637.77       987.20       0.9995          1.0001            1.0000        14.07
IVF-TQ-b4-nl223-np14-rf10 (query)                        349.43       407.64       757.07       0.9999          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np14-rf20 (query)                        349.43       690.91     1_040.33       0.9999          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np21-rf10 (query)                        349.43       489.25       838.67       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np21-rf20 (query)                        349.43       801.08     1_150.51       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl223 (self)                                   349.43     1_165.63     1_515.05       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl316-np15-rf0 (query)                         358.35       180.68       539.03       0.8726          1.0322            1.0184        14.35
IVF-TQ-b4-nl316-np17-rf0 (query)                         358.35       196.15       554.50       0.8727          1.0322            1.0184        14.35
IVF-TQ-b4-nl316-np25-rf0 (query)                         358.35       248.64       606.99       0.8727          1.0322            1.0183        14.35
IVF-TQ-b4-nl316-np15-rf10 (query)                        358.35       363.28       721.63       0.9996          1.0001            1.0000        14.35
IVF-TQ-b4-nl316-np15-rf20 (query)                        358.35       636.92       995.27       0.9996          1.0001            1.0000        14.35
IVF-TQ-b4-nl316-np17-rf10 (query)                        358.35       382.01       740.37       0.9999          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np17-rf20 (query)                        358.35       655.18     1_013.53       0.9999          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np25-rf10 (query)                        358.35       451.35       809.70       1.0000          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np25-rf20 (query)                        358.35       759.10     1_117.45       1.0000          1.0000            1.0000        14.35
IVF-TQ-b4-nl316 (self)                                   358.35     1_126.29     1_484.64       1.0000          1.0000            1.0000        14.35
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.13     1_321.66     1_390.79       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         69.13     4_590.34     4_659.47       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              347.24       632.14       979.38       0.8424          1.0447            1.0331        13.97
ExhaustiveTQ-b2-rf5 (query)                              347.24       716.63     1_063.87       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2-rf10 (query)                             347.24       867.26     1_214.50       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2-rf20 (query)                             347.24     1_279.15     1_626.39       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2 (self)                                   347.24     4_186.51     4_533.75       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b4-rf0 (query)                              455.12     1_123.35     1_578.48       0.8985          1.0191            1.0110        26.18
ExhaustiveTQ-b4-rf5 (query)                              455.12     1_204.31     1_659.43       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4-rf10 (query)                             455.12     1_355.60     1_810.72       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4-rf20 (query)                             455.12     1_740.14     2_195.26       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4 (self)                                   455.12     5_742.64     6_197.76       1.0000          1.0000            1.0000        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          628.99       213.80       842.79       0.8421          1.0449            1.0333        14.80
IVF-TQ-b2-nl158-np12-rf0 (query)                         628.99       281.95       910.94       0.8424          1.0447            1.0331        14.80
IVF-TQ-b2-nl158-np17-rf0 (query)                         628.99       337.92       966.92       0.8424          1.0447            1.0331        14.80
IVF-TQ-b2-nl158-np7-rf10 (query)                         628.99       440.18     1_069.17       0.9987          1.0003            1.0000        14.80
IVF-TQ-b2-nl158-np7-rf20 (query)                         628.99       740.29     1_369.28       0.9987          1.0003            1.0000        14.80
IVF-TQ-b2-nl158-np12-rf10 (query)                        628.99       518.81     1_147.80       0.9999          1.0000            1.0000        14.80
IVF-TQ-b2-nl158-np12-rf20 (query)                        628.99       851.19     1_480.18       0.9999          1.0000            1.0000        14.80
IVF-TQ-b2-nl158-np17-rf10 (query)                        628.99       589.27     1_218.26       1.0000          1.0000            1.0000        14.80
IVF-TQ-b2-nl158-np17-rf20 (query)                        628.99       943.48     1_572.47       1.0000          1.0000            1.0000        14.80
IVF-TQ-b2-nl158 (self)                                   628.99     1_497.37     2_126.36       1.0000          1.0000            1.0000        14.80
IVF-TQ-b2-nl223-np11-rf0 (query)                         516.86       231.20       748.06       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np14-rf0 (query)                         516.86       258.11       774.97       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np21-rf0 (query)                         516.86       317.20       834.06       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np11-rf10 (query)                        516.86       445.74       962.60       0.9997          1.0001            1.0000        15.03
IVF-TQ-b2-nl223-np11-rf20 (query)                        516.86       725.44     1_242.31       0.9997          1.0001            1.0000        15.03
IVF-TQ-b2-nl223-np14-rf10 (query)                        516.86       473.16       990.02       0.9999          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np14-rf20 (query)                        516.86       785.72     1_302.59       0.9999          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np21-rf10 (query)                        516.86       545.50     1_062.36       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np21-rf20 (query)                        516.86       882.42     1_399.29       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl223 (self)                                   516.86     1_423.41     1_940.28       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl316-np15-rf0 (query)                         562.38       237.71       800.09       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np17-rf0 (query)                         562.38       249.96       812.34       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np25-rf0 (query)                         562.38       308.79       871.17       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np15-rf10 (query)                        562.38       449.71     1_012.10       0.9999          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np15-rf20 (query)                        562.38       722.74     1_285.12       0.9999          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np17-rf10 (query)                        562.38       453.58     1_015.96       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np17-rf20 (query)                        562.38       756.28     1_318.66       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np25-rf10 (query)                        562.38       517.37     1_079.75       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np25-rf20 (query)                        562.38       845.61     1_407.99       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316 (self)                                   562.38     1_387.01     1_949.39       1.0000          1.0000            1.0000        15.39
IVF-TQ-b4-nl158-np7-rf0 (query)                          745.77       312.49     1_058.26       0.8979          1.0193            1.0112        27.33
IVF-TQ-b4-nl158-np12-rf0 (query)                         745.77       434.21     1_179.98       0.8985          1.0191            1.0110        27.33
IVF-TQ-b4-nl158-np17-rf0 (query)                         745.77       544.67     1_290.44       0.8985          1.0191            1.0110        27.33
IVF-TQ-b4-nl158-np7-rf10 (query)                         745.77       536.14     1_281.92       0.9987          1.0003            1.0000        27.33
IVF-TQ-b4-nl158-np7-rf20 (query)                         745.77       846.12     1_591.89       0.9987          1.0003            1.0000        27.33
IVF-TQ-b4-nl158-np12-rf10 (query)                        745.77       672.21     1_417.99       0.9999          1.0000            1.0000        27.33
IVF-TQ-b4-nl158-np12-rf20 (query)                        745.77     1_016.64     1_762.41       0.9999          1.0000            1.0000        27.33
IVF-TQ-b4-nl158-np17-rf10 (query)                        745.77       783.99     1_529.77       1.0000          1.0000            1.0000        27.33
IVF-TQ-b4-nl158-np17-rf20 (query)                        745.77     1_151.36     1_897.13       1.0000          1.0000            1.0000        27.33
IVF-TQ-b4-nl158 (self)                                   745.77     1_771.96     2_517.73       1.0000          1.0000            1.0000        27.33
IVF-TQ-b4-nl223-np11-rf0 (query)                         628.10       338.90       967.00       0.8984          1.0192            1.0111        27.66
IVF-TQ-b4-nl223-np14-rf0 (query)                         628.10       390.31     1_018.41       0.8985          1.0191            1.0110        27.66
IVF-TQ-b4-nl223-np21-rf0 (query)                         628.10       499.67     1_127.77       0.8985          1.0191            1.0110        27.66
IVF-TQ-b4-nl223-np11-rf10 (query)                        628.10       548.85     1_176.95       0.9997          1.0001            1.0000        27.66
IVF-TQ-b4-nl223-np11-rf20 (query)                        628.10       844.37     1_472.47       0.9997          1.0001            1.0000        27.66
IVF-TQ-b4-nl223-np14-rf10 (query)                        628.10       603.43     1_231.53       0.9999          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np14-rf20 (query)                        628.10       937.49     1_565.59       0.9999          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np21-rf10 (query)                        628.10       722.84     1_350.94       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np21-rf20 (query)                        628.10     1_061.66     1_689.76       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl223 (self)                                   628.10     1_671.27     2_299.37       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl316-np15-rf0 (query)                         681.51       352.11     1_033.61       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np17-rf0 (query)                         681.51       369.22     1_050.73       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np25-rf0 (query)                         681.51       473.12     1_154.63       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np15-rf10 (query)                        681.51       550.85     1_232.36       0.9999          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np15-rf20 (query)                        681.51       843.40     1_524.91       0.9999          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np17-rf10 (query)                        681.51       601.29     1_282.79       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np17-rf20 (query)                        681.51       883.61     1_565.11       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np25-rf10 (query)                        681.51       682.69     1_364.19       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np25-rf20 (query)                        681.51       999.30     1_680.81       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316 (self)                                   681.51     1_627.45     2_308.96       1.0000          1.0000            1.0000        28.20
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-13-g44ed443), run on 2026-12-03
=====================================================================================================================================================
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       104.88     1_941.56     2_046.44       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        104.88     6_504.04     6_608.92       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              617.55       986.76     1_604.31       0.8736          1.0271            1.0200        21.33
ExhaustiveTQ-b2-rf5 (query)                              617.55     1_117.76     1_735.31       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2-rf10 (query)                             617.55     1_269.62     1_887.17       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2-rf20 (query)                             617.55     1_740.23     2_357.78       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2 (self)                                   617.55     5_323.79     5_941.33       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b4-rf0 (query)                              759.14     1_797.66     2_556.80       0.9097          1.0146            1.0083        39.64
ExhaustiveTQ-b4-rf5 (query)                              759.14     1_892.62     2_651.76       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4-rf10 (query)                             759.14     2_008.42     2_767.56       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4-rf20 (query)                             759.14     2_407.66     3_166.81       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4 (self)                                   759.14     7_820.95     8_580.09       1.0000          1.0000            1.0000        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_046.71       336.29     1_383.00       0.8735          1.0272            1.0201        22.43
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_046.71       448.14     1_494.84       0.8736          1.0271            1.0200        22.43
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_046.71       514.99     1_561.69       0.8736          1.0271            1.0200        22.43
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_046.71       609.59     1_656.29       0.9994          1.0001            1.0000        22.43
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_046.71       910.27     1_956.98       0.9994          1.0001            1.0000        22.43
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_046.71       695.96     1_742.67       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_046.71     1_058.44     2_105.15       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_046.71       792.93     1_839.63       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_046.71     1_161.16     2_207.86       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl158 (self)                                 1_046.71     2_039.81     3_086.51       1.0000          1.0000            1.0000        22.43
IVF-TQ-b2-nl223-np11-rf0 (query)                         901.23       353.91     1_255.14       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np14-rf0 (query)                         901.23       397.99     1_299.23       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np21-rf0 (query)                         901.23       471.30     1_372.53       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np11-rf10 (query)                        901.23       607.42     1_508.65       0.9999          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np11-rf20 (query)                        901.23       910.30     1_811.54       0.9999          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np14-rf10 (query)                        901.23       644.25     1_545.48       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np14-rf20 (query)                        901.23       991.63     1_892.86       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np21-rf10 (query)                        901.23       728.95     1_630.19       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np21-rf20 (query)                        901.23     1_096.43     1_997.67       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223 (self)                                   901.23     2_040.62     2_941.85       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl316-np15-rf0 (query)                         913.75       357.61     1_271.36       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np17-rf0 (query)                         913.75       375.82     1_289.58       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np25-rf0 (query)                         913.75       448.29     1_362.05       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np15-rf10 (query)                        913.75       611.39     1_525.15       0.9999          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np15-rf20 (query)                        913.75       930.44     1_844.20       0.9999          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np17-rf10 (query)                        913.75       619.17     1_532.93       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np17-rf20 (query)                        913.75       952.72     1_866.48       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np25-rf10 (query)                        913.75       700.37     1_614.13       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np25-rf20 (query)                        913.75     1_068.62     1_982.37       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316 (self)                                   913.75     1_986.79     2_900.55       1.0000          1.0000            1.0000        23.34
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_160.94       486.59     1_647.53       0.9094          1.0147            1.0084        41.20
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_160.94       665.53     1_826.47       0.9097          1.0146            1.0083        41.20
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_160.94       801.65     1_962.59       0.9097          1.0146            1.0083        41.20
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_160.94       748.85     1_909.78       0.9994          1.0001            1.0000        41.20
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_160.94     1_070.74     2_231.68       0.9994          1.0001            1.0000        41.20
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_160.94       982.25     2_143.19       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_160.94     1_311.12     2_472.05       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_160.94     1_229.59     2_390.53       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_160.94     1_551.57     2_712.50       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl158 (self)                                 1_160.94     2_542.65     3_703.58       1.0000          1.0000            1.0000        41.20
IVF-TQ-b4-nl223-np11-rf0 (query)                       1_017.70       515.54     1_533.23       0.9096          1.0146            1.0084        41.68
IVF-TQ-b4-nl223-np14-rf0 (query)                       1_017.70       598.34     1_616.03       0.9097          1.0146            1.0083        41.68
IVF-TQ-b4-nl223-np21-rf0 (query)                       1_017.70       750.58     1_768.27       0.9097          1.0146            1.0083        41.68
IVF-TQ-b4-nl223-np11-rf10 (query)                      1_017.70       751.10     1_768.79       0.9999          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np11-rf20 (query)                      1_017.70     1_064.45     2_082.14       0.9999          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np14-rf10 (query)                      1_017.70       834.77     1_852.47       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np14-rf20 (query)                      1_017.70     1_160.75     2_178.45       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np21-rf10 (query)                      1_017.70     1_003.39     2_021.08       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np21-rf20 (query)                      1_017.70     1_356.83     2_374.53       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223 (self)                                 1_017.70     2_449.03     3_466.73       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_074.50       533.13     1_607.64       0.9097          1.0146            1.0084        42.54
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_074.50       568.18     1_642.68       0.9097          1.0146            1.0083        42.54
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_074.50       712.64     1_787.14       0.9097          1.0146            1.0083        42.54
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_074.50       752.83     1_827.33       0.9999          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_074.50     1_071.80     2_146.30       0.9999          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_074.50       801.82     1_876.32       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_074.50     1_123.08     2_197.59       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_074.50       955.22     2_029.72       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_074.50     1_302.85     2_377.35       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316 (self)                                 1_074.50     2_389.19     3_463.69       1.0000          1.0000            1.0000        42.54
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
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.26       689.10       722.36       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.26     2_224.54     2_257.80       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             130.54       356.90       487.44       0.2548          1.4608            1.4085         4.41
ExhaustiveSAQ-b2-rf10 (query)                            130.54       647.20       777.74       0.4535          1.2248            1.1382         4.41
ExhaustiveSAQ-b2-rf20 (query)                            130.54       978.84     1_109.38       0.5332          1.1953            1.0711         4.41
ExhaustiveSAQ-b2 (self)                                  130.54     2_111.95     2_242.48       0.4552          1.2142            1.1385         4.41
ExhaustiveSAQ-b4-rf0 (query)                             126.88       436.08       562.97       0.3182          1.4495            1.4071         7.28
ExhaustiveSAQ-b4-rf10 (query)                            126.88       834.58       961.46       0.4797          1.2245            1.1382         7.28
ExhaustiveSAQ-b4-rf20 (query)                            126.88     1_206.31     1_333.19       0.5404          1.1951            1.0710         7.28
ExhaustiveSAQ-b4 (self)                                  126.88     2_673.59     2_800.47       0.4810          1.2137            1.1385         7.28
ExhaustiveSAQ-b8-rf0 (query)                             150.75       459.66       610.41       0.4161          1.4437            1.4061        13.38
ExhaustiveSAQ-b8-rf10 (query)                            150.75       925.92     1_076.67       0.4804          1.2245            1.1382        13.38
ExhaustiveSAQ-b8-rf20 (query)                            150.75     1_393.14     1_543.89       0.5404          1.1951            1.0710        13.38
ExhaustiveSAQ-b8 (self)                                  150.75     3_074.72     3_225.47       0.4817          1.2137            1.1385        13.38
IVF-SAQ-nl223-b2-np11-rf0 (query)                        260.00       166.45       426.45       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       260.00       290.69       550.69       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       260.00       508.19       768.19       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        260.00       224.19       484.19       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       260.00       271.55       531.55       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       260.00       358.14       618.14       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        260.00       386.76       646.76       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       260.00       308.54       568.54       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       260.00       369.68       629.68       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  260.00     1_036.86     1_296.86       0.9688          1.0009            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        271.35       151.74       423.09       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np11-rf10 (query)                       271.35       502.15       773.50       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf20 (query)                       271.35       418.16       689.51       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf0 (query)                        271.35       148.38       419.73       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np14-rf10 (query)                       271.35       311.34       582.69       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf20 (query)                       271.35       509.68       781.03       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf0 (query)                        271.35       200.32       471.66       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np21-rf10 (query)                       271.35       304.39       575.73       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf20 (query)                       271.35       393.25       664.60       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4 (self)                                  271.35     1_115.29     1_386.64       0.9985          1.0000            1.0000         8.82
IVF-SAQ-nl223-b8-np11-rf0 (query)                        331.01       373.99       705.00       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf10 (query)                       331.01       336.62       667.63       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf20 (query)                       331.01       450.70       781.71       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf0 (query)                        331.01       167.88       498.90       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf10 (query)                       331.01       547.21       878.22       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf20 (query)                       331.01       537.71       868.72       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf0 (query)                        331.01       169.89       500.91       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf10 (query)                       331.01       364.44       695.45       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf20 (query)                       331.01       450.83       781.84       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8 (self)                                  331.01     1_176.96     1_507.98       0.9999          1.0000            1.0000        14.92
HnswSAQ-m16-b2-ef15 (query)                            1_152.37        59.86     1_212.24       0.5519          1.0476            1.0390        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_152.37        63.70     1_216.08       0.5528          1.0406            1.0389        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_152.37        83.63     1_236.01       0.5533          1.0384            1.0390        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_152.37       118.53     1_270.91       0.5537          1.0371            1.0389        11.15
HnswSAQ-m16-b2 (self)                                  1_152.37     2_458.41     3_610.78       0.5562          1.0378            1.0386        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_123.21        75.69     1_198.90       0.6965          1.0342            1.0158        14.33
HnswSAQ-m16-b4-ef30 (query)                            1_123.21        98.42     1_221.63       0.6957          1.0192            1.0161        14.33
HnswSAQ-m16-b4-ef60 (query)                            1_123.21       133.81     1_257.02       0.6939          1.0175            1.0164        14.33
HnswSAQ-m16-b4-ef120 (query)                           1_123.21       196.85     1_320.06       0.6930          1.0170            1.0166        14.33
HnswSAQ-m16-b4 (self)                                  1_123.21     6_045.66     7_168.87       0.5699          1.0357            1.0365        14.33
HnswSAQ-m16-b8-ef15 (query)                            1_219.81        83.73     1_303.54       0.9437          1.0228            1.0000        20.44
HnswSAQ-m16-b8-ef30 (query)                            1_219.81       110.43     1_330.24       0.9705          1.0108            1.0000        20.44
HnswSAQ-m16-b8-ef60 (query)                            1_219.81       151.32     1_371.13       0.9817          1.0012            1.0000        20.44
HnswSAQ-m16-b8-ef120 (query)                           1_219.81       213.08     1_432.89       0.9841          1.0004            1.0000        20.44
HnswSAQ-m16-b8 (self)                                  1_219.81     8_700.56     9_920.37       0.9768          1.0017            1.0000        20.44
HnswSAQ-m32-b2-ef15 (query)                            1_152.92        56.23     1_209.14       0.5540          1.0474            1.0389        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_152.92        70.77     1_223.69       0.5528          1.0392            1.0390        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_152.92        96.73     1_249.65       0.5535          1.0371            1.0389        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_152.92       133.40     1_286.31       0.5537          1.0369            1.0389        17.25
HnswSAQ-m32-b2 (self)                                  1_152.92     2_881.69     4_034.61       0.5564          1.0369            1.0386        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_197.24        88.22     1_285.46       0.6974          1.0250            1.0159        20.44
HnswSAQ-m32-b4-ef30 (query)                            1_197.24       115.30     1_312.54       0.6948          1.0174            1.0163        20.44
HnswSAQ-m32-b4-ef60 (query)                            1_197.24       156.36     1_353.60       0.6933          1.0167            1.0165        20.44
HnswSAQ-m32-b4-ef120 (query)                           1_197.24       206.83     1_404.08       0.6931          1.0163            1.0166        20.44
HnswSAQ-m32-b4 (self)                                  1_197.24     7_859.88     9_057.13       0.5684          1.0354            1.0368        20.44
HnswSAQ-m32-b8-ef15 (query)                            1_157.25       109.92     1_267.16       0.9652          1.0036            1.0000        26.54
HnswSAQ-m32-b8-ef30 (query)                            1_157.25       129.82     1_287.07       0.9794          1.0014            1.0000        26.54
HnswSAQ-m32-b8-ef60 (query)                            1_157.25       176.71     1_333.95       0.9836          1.0004            1.0000        26.54
HnswSAQ-m32-b8-ef120 (query)                           1_157.25       233.74     1_390.98       0.9847          1.0002            1.0000        26.54
HnswSAQ-m32-b8 (self)                                  1_157.25    10_713.61    11_870.86       0.9788          1.0004            1.0000        26.54
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.55     1_403.21     1_471.76       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.55     4_572.29     4_640.84       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             320.23       464.08       784.30       0.2165          1.6192            1.3023         8.72
ExhaustiveSAQ-b2-rf10 (query)                            320.23       866.57     1_186.80       0.3522          1.3369            1.1337         8.72
ExhaustiveSAQ-b2-rf20 (query)                            320.23     1_239.03     1_559.25       0.4225          1.3122            1.1041         8.72
ExhaustiveSAQ-b2 (self)                                  320.23     2_742.08     3_062.30       0.3510          1.3580            1.1343         8.72
ExhaustiveSAQ-b4-rf0 (query)                             368.92       564.79       933.71       0.2673          1.6146            1.3020        14.57
ExhaustiveSAQ-b4-rf10 (query)                            368.92     1_109.17     1_478.09       0.3575          1.3368            1.1337        14.57
ExhaustiveSAQ-b4-rf20 (query)                            368.92     1_666.71     2_035.63       0.4233          1.3122            1.1041        14.57
ExhaustiveSAQ-b4 (self)                                  368.92     3_603.43     3_972.35       0.3561          1.3579            1.1343        14.57
ExhaustiveSAQ-b8-rf0 (query)                             403.16       507.63       910.78       0.2871          1.6150            1.3018        26.58
ExhaustiveSAQ-b8-rf10 (query)                            403.16     1_108.32     1_511.47       0.3575          1.3368            1.1337        26.58
ExhaustiveSAQ-b8-rf20 (query)                            403.16     1_680.64     2_083.79       0.4233          1.3123            1.1041        26.58
ExhaustiveSAQ-b8 (self)                                  403.16     3_510.45     3_913.61       0.3560          1.3581            1.1343        26.58
IVF-SAQ-nl223-b2-np11-rf0 (query)                        545.86       317.70       863.56       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np11-rf10 (query)                       545.86       459.35     1_005.21       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf20 (query)                       545.86       590.36     1_136.21       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf0 (query)                        545.86       319.57       865.43       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np14-rf10 (query)                       545.86       456.71     1_002.57       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf20 (query)                       545.86       592.87     1_138.72       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf0 (query)                        545.86       334.39       880.25       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np21-rf10 (query)                       545.86       499.33     1_045.19       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf20 (query)                       545.86       589.50     1_135.36       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2 (self)                                  545.86     1_461.15     2_007.01       0.9576          1.0007            1.0000        10.71
IVF-SAQ-nl223-b4-np11-rf0 (query)                        581.77       313.81       895.58       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np11-rf10 (query)                       581.77       582.95     1_164.72       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf20 (query)                       581.77       741.12     1_322.89       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf0 (query)                        581.77       330.20       911.97       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np14-rf10 (query)                       581.77       575.88     1_157.66       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf20 (query)                       581.77       751.28     1_333.05       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf0 (query)                        581.77       325.57       907.34       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np21-rf10 (query)                       581.77       570.02     1_151.80       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf20 (query)                       581.77       738.13     1_319.90       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4 (self)                                  581.77     1_789.79     2_371.57       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b8-np11-rf0 (query)                        597.44       306.84       904.28       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf10 (query)                       597.44       567.75     1_165.19       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf20 (query)                       597.44       747.32     1_344.76       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf0 (query)                        597.44       318.38       915.82       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf10 (query)                       597.44       577.06     1_174.49       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf20 (query)                       597.44       748.65     1_346.09       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf0 (query)                        597.44       333.98       931.42       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf10 (query)                       597.44       564.78     1_162.22       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf20 (query)                       597.44       749.06     1_346.49       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8 (self)                                  597.44     1_801.16     2_398.60       0.9998          1.0001            1.0000        28.70
HnswSAQ-m16-b2-ef15 (query)                            2_131.36       121.45     2_252.81       0.5379          1.2941            1.0285        15.16
HnswSAQ-m16-b2-ef30 (query)                            2_131.36       152.80     2_284.17       0.5372          1.2785            1.0290        15.16
HnswSAQ-m16-b2-ef60 (query)                            2_131.36       176.34     2_307.71       0.5366          1.2721            1.0292        15.16
HnswSAQ-m16-b2-ef120 (query)                           2_131.36       225.88     2_357.25       0.5368          1.0273            1.0292        15.16
HnswSAQ-m16-b2 (self)                                  2_131.36     5_487.64     7_619.00       0.4873          1.2719            1.0376        15.16
HnswSAQ-m16-b4-ef15 (query)                            2_250.89       165.98     2_416.87       0.7850        134.1958            1.0029        21.72
HnswSAQ-m16-b4-ef30 (query)                            2_250.89       196.01     2_446.90       0.7990        134.0675            1.0025        21.72
HnswSAQ-m16-b4-ef60 (query)                            2_250.89       248.46     2_499.35       0.8038        134.0337            1.0024        21.72
HnswSAQ-m16-b4-ef120 (query)                           2_250.89       329.53     2_580.42       0.8319         48.2115            1.0023        21.72
HnswSAQ-m16-b4 (self)                                  2_250.89    12_536.79    14_787.68       0.7483        130.6747            1.0051        21.72
HnswSAQ-m16-b8-ef15 (query)                            2_278.02       191.93     2_469.95       0.9314          1.0903            1.0000        34.11
HnswSAQ-m16-b8-ef30 (query)                            2_278.02       229.63     2_507.65       0.9681          1.0524            1.0000        34.11
HnswSAQ-m16-b8-ef60 (query)                            2_278.02       286.27     2_564.29       0.9843          1.0383            1.0000        34.11
HnswSAQ-m16-b8-ef120 (query)                           2_278.02       376.63     2_654.65       0.9889          1.0004            1.0000        34.11
HnswSAQ-m16-b8 (self)                                  2_278.02    18_554.45    20_832.47       0.9813          1.0545            1.0000        34.11
HnswSAQ-m32-b2-ef15 (query)                            2_220.20       136.02     2_356.22       0.5399          1.1772            1.0285        21.27
HnswSAQ-m32-b2-ef30 (query)                            2_220.20       159.73     2_379.93       0.5377          1.0280            1.0290        21.27
HnswSAQ-m32-b2-ef60 (query)                            2_220.20       197.81     2_418.01       0.5369          1.0271            1.0291        21.27
HnswSAQ-m32-b2-ef120 (query)                           2_220.20       251.23     2_471.42       0.5369          1.0271            1.0291        21.27
HnswSAQ-m32-b2 (self)                                  2_220.20     6_867.16     9_087.35       0.4873          1.0348            1.0377        21.27
HnswSAQ-m32-b4-ef15 (query)                            2_325.62       196.09     2_521.71       0.8385          1.0122            1.0024        27.82
HnswSAQ-m32-b4-ef30 (query)                            2_325.62       235.40     2_561.01       0.8444          1.0035            1.0023        27.82
HnswSAQ-m32-b4-ef60 (query)                            2_325.62       289.94     2_615.56       0.8462          1.0026            1.0023        27.82
HnswSAQ-m32-b4-ef120 (query)                           2_325.62       370.17     2_695.78       0.8466          1.0025            1.0023        27.82
HnswSAQ-m32-b4 (self)                                  2_325.62    15_656.59    17_982.21       0.7859          1.0052            1.0049        27.82
HnswSAQ-m32-b8-ef15 (query)                            2_360.19       220.68     2_580.87       0.9644          1.0099            1.0000        40.21
HnswSAQ-m32-b8-ef30 (query)                            2_360.19       265.51     2_625.70       0.9824          1.0013            1.0000        40.21
HnswSAQ-m32-b8-ef60 (query)                            2_360.19       326.49     2_686.69       0.9885          1.0002            1.0000        40.21
HnswSAQ-m32-b8-ef120 (query)                           2_360.19       419.38     2_779.57       0.9900          1.0001            1.0000        40.21
HnswSAQ-m32-b8 (self)                                  2_360.19    23_111.10    25_471.29       0.9851          1.0003            1.0000        40.21
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.56     1_955.79     2_056.34       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.56     6_655.50     6_756.06       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             755.73       609.38     1_365.11       0.2006          1.3059            1.2661        14.15
ExhaustiveSAQ-b2-rf10 (query)                            755.73     1_090.27     1_846.00       0.3021          1.1668            1.1248        14.15
ExhaustiveSAQ-b2-rf20 (query)                            755.73     1_588.23     2_343.96       0.3789          1.1451            1.1021        14.15
ExhaustiveSAQ-b2 (self)                                  755.73     3_433.51     4_189.24       0.2999          1.1662            1.1253        14.15
ExhaustiveSAQ-b4-rf0 (query)                             885.61       610.30     1_495.91       0.2242          1.3047            1.2658        22.86
ExhaustiveSAQ-b4-rf10 (query)                            885.61     1_223.03     2_108.64       0.3028          1.1668            1.1248        22.86
ExhaustiveSAQ-b4-rf20 (query)                            885.61     1_823.28     2_708.89       0.3789          1.1451            1.1021        22.86
ExhaustiveSAQ-b4 (self)                                  885.61     3_888.05     4_773.66       0.3006          1.1662            1.1253        22.86
ExhaustiveSAQ-b8-rf0 (query)                             829.86       608.89     1_438.75       0.2327          1.3046            1.2658        39.64
ExhaustiveSAQ-b8-rf10 (query)                            829.86     1_308.02     2_137.88       0.3028          1.1668            1.1248        39.64
ExhaustiveSAQ-b8-rf20 (query)                            829.86     2_047.79     2_877.65       0.3789          1.1451            1.1021        39.64
ExhaustiveSAQ-b8 (self)                                  829.86     4_165.87     4_995.73       0.3006          1.1662            1.1253        39.64
IVF-SAQ-nl223-b2-np11-rf0 (query)                      1_028.83       474.57     1_503.39       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np11-rf10 (query)                     1_028.83       719.82     1_748.65       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf20 (query)                     1_028.83       881.75     1_910.57       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf0 (query)                      1_028.83       470.15     1_498.97       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np14-rf10 (query)                     1_028.83       700.80     1_729.63       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf20 (query)                     1_028.83       877.58     1_906.41       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf0 (query)                      1_028.83       477.96     1_506.79       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np21-rf10 (query)                     1_028.83       723.43     1_752.25       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf20 (query)                     1_028.83       893.12     1_921.95       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2 (self)                                1_028.83     2_311.52     3_340.34       0.9899          1.0003            1.0000        16.81
IVF-SAQ-nl223-b4-np11-rf0 (query)                      1_228.55       473.39     1_701.94       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np11-rf10 (query)                     1_228.55       758.73     1_987.28       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf20 (query)                     1_228.55       996.34     2_224.89       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf0 (query)                      1_228.55       468.26     1_696.81       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np14-rf10 (query)                     1_228.55       760.77     1_989.32       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf20 (query)                     1_228.55       984.75     2_213.30       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf0 (query)                      1_228.55       475.75     1_704.30       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np21-rf10 (query)                     1_228.55       775.12     2_003.67       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf20 (query)                     1_228.55       982.56     2_211.11       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4 (self)                                1_228.55     2_460.15     3_688.71       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b8-np11-rf0 (query)                      1_127.99       487.41     1_615.40       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np11-rf10 (query)                     1_127.99       825.31     1_953.30       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np11-rf20 (query)                     1_127.99     1_056.64     2_184.63       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf0 (query)                      1_127.99       506.76     1_634.75       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf10 (query)                     1_127.99       836.15     1_964.14       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf20 (query)                     1_127.99     1_071.09     2_199.08       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf0 (query)                      1_127.99       488.34     1_616.33       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf10 (query)                     1_127.99       827.88     1_955.88       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf20 (query)                     1_127.99     1_072.04     2_200.03       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8 (self)                                1_127.99     2_676.73     3_804.72       0.9995          1.0002            1.0000        42.32
HnswSAQ-m16-b2-ef15 (query)                            3_432.27       302.48     3_734.75       0.6312          1.0364            1.0132        21.68
HnswSAQ-m16-b2-ef30 (query)                            3_432.27       339.58     3_771.85       0.6292          1.0270            1.0135        21.68
HnswSAQ-m16-b2-ef60 (query)                            3_432.27       410.62     3_842.89       0.6261          1.0169            1.0139        21.68
HnswSAQ-m16-b2-ef120 (query)                           3_432.27       489.61     3_921.88       0.6250          1.0137            1.0140        21.68
HnswSAQ-m16-b2 (self)                                  3_432.27    14_457.93    17_890.20       0.5044          1.0299            1.0274        21.68
HnswSAQ-m16-b4-ef15 (query)                            3_483.88       335.51     3_819.39       0.8569          1.0463            1.0013        30.85
HnswSAQ-m16-b4-ef30 (query)                            3_483.88       384.87     3_868.75       0.8778          1.0085            1.0010        30.85
HnswSAQ-m16-b4-ef60 (query)                            3_483.88       443.42     3_927.30       0.8858          1.0021            1.0009        30.85
HnswSAQ-m16-b4-ef120 (query)                           3_483.88       536.93     4_020.81       0.8882          1.0012            1.0008        30.85
HnswSAQ-m16-b4 (self)                                  3_483.88    20_435.68    23_919.55       0.8448          1.0027            1.0018        30.85
HnswSAQ-m16-b8-ef15 (query)                            3_598.72       361.65     3_960.37       0.9254          1.1787            1.0001        47.63
HnswSAQ-m16-b8-ef30 (query)                            3_598.72       396.72     3_995.44       0.9654          1.0071            1.0000        47.63
HnswSAQ-m16-b8-ef60 (query)                            3_598.72       480.25     4_078.97       0.9834          1.0013            1.0000        47.63
HnswSAQ-m16-b8-ef120 (query)                           3_598.72       589.47     4_188.19       0.9881          1.0002            1.0000        47.63
HnswSAQ-m16-b8 (self)                                  3_598.72    27_848.19    31_446.91       0.9794          1.0018            1.0000        47.63
HnswSAQ-m32-b2-ef15 (query)                            3_439.95       340.84     3_780.79       0.6314          1.1155            1.0132        27.79
HnswSAQ-m32-b2-ef30 (query)                            3_439.95       386.93     3_826.88       0.6288          1.0171            1.0137        27.79
HnswSAQ-m32-b2-ef60 (query)                            3_439.95       457.72     3_897.67       0.6257          1.0135            1.0140        27.79
HnswSAQ-m32-b2-ef120 (query)                           3_439.95       552.10     3_992.06       0.6248          1.0134            1.0140        27.79
HnswSAQ-m32-b2 (self)                                  3_439.95    19_336.02    22_775.97       0.5027          1.0259            1.0277        27.79
HnswSAQ-m32-b4-ef15 (query)                            3_544.26       362.45     3_906.71       0.8751          1.0108            1.0010        36.95
HnswSAQ-m32-b4-ef30 (query)                            3_544.26       415.79     3_960.05       0.8843          1.0051            1.0009        36.95
HnswSAQ-m32-b4-ef60 (query)                            3_544.26       484.93     4_029.19       0.8879          1.0018            1.0008        36.95
HnswSAQ-m32-b4-ef120 (query)                           3_544.26       609.48     4_153.74       0.8886          1.0011            1.0008        36.95
HnswSAQ-m32-b4 (self)                                  3_544.26    27_272.55    30_816.81       0.8463          1.0025            1.0018        36.95
HnswSAQ-m32-b8-ef15 (query)                            3_523.90       402.83     3_926.73       0.9616          1.0141            1.0000        53.74
HnswSAQ-m32-b8-ef30 (query)                            3_523.90       454.37     3_978.27       0.9809          1.0008            1.0000        53.74
HnswSAQ-m32-b8-ef60 (query)                            3_523.90       541.93     4_065.83       0.9878          1.0001            1.0000        53.74
HnswSAQ-m32-b8-ef120 (query)                           3_523.90       642.27     4_166.17       0.9890          1.0001            1.0000        53.74
HnswSAQ-m32-b8 (self)                                  3_523.90    35_153.42    38_677.32       0.9835          1.0004            1.0000        53.74
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.23       735.28       768.51       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.23     2_324.95     2_358.18       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             114.14       763.76       877.90       0.8572          1.0068            1.0056         4.41
ExhaustiveSAQ-b2-rf10 (query)                            114.14       984.14     1_098.29       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf20 (query)                            114.14     1_203.41     1_317.56       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2 (self)                                  114.14     3_314.86     3_429.01       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b4-rf0 (query)                             109.30       845.53       954.82       0.9818          1.0001            1.0000         6.32
ExhaustiveSAQ-b4-rf10 (query)                            109.30     1_140.67     1_249.97       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b4-rf20 (query)                            109.30     1_368.23     1_477.52       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b4 (self)                                  109.30     3_627.87     3_737.17       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b8-rf0 (query)                             132.84     1_097.82     1_230.66       0.9937          1.0000            1.0000        11.09
ExhaustiveSAQ-b8-rf10 (query)                            132.84     1_463.96     1_596.80       1.0000          1.0000            1.0000        11.09
ExhaustiveSAQ-b8-rf20 (query)                            132.84     1_778.81     1_911.64       1.0000          1.0000            1.0000        11.09
ExhaustiveSAQ-b8 (self)                                  132.84     4_839.51     4_972.35       1.0000          1.0000            1.0000        11.09
IVF-SAQ-nl223-b2-np11-rf0 (query)                        224.84       111.59       336.43       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       224.84       238.28       463.12       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       224.84       331.85       556.69       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        224.84       112.63       337.47       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       224.84       244.28       469.12       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       224.84       335.28       560.11       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        224.84       116.77       341.61       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       224.84       249.80       474.64       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       224.84       348.20       573.04       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  224.84       777.72     1_002.56       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        222.72       111.08       333.80       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np11-rf10 (query)                       222.72       246.10       468.82       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np11-rf20 (query)                       222.72       365.99       588.71       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf0 (query)                        222.72       113.39       336.11       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf10 (query)                       222.72       269.95       492.67       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf20 (query)                       222.72       369.44       592.17       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf0 (query)                        222.72       125.09       347.81       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf10 (query)                       222.72       254.53       477.25       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf20 (query)                       222.72       364.14       586.86       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4 (self)                                  222.72       836.87     1_059.59       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b8-np11-rf0 (query)                        526.96       146.41       673.37       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np11-rf10 (query)                       526.96       320.88       847.84       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np11-rf20 (query)                       526.96       423.95       950.90       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf0 (query)                        526.96       154.04       681.00       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf10 (query)                       526.96       399.88       926.83       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf20 (query)                       526.96       428.11       955.07       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf0 (query)                        526.96       142.83       669.78       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf10 (query)                       526.96       308.99       835.95       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf20 (query)                       526.96       439.47       966.42       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8 (self)                                  526.96     1_010.59     1_537.55       1.0000          1.0000            1.0000        12.63
HnswSAQ-m16-b2-ef15 (query)                            1_155.53        51.46     1_206.99       0.9434          1.0040            1.0002        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_155.53        67.54     1_223.07       0.9722          1.0007            1.0000        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_155.53        97.60     1_253.13       0.9803          1.0002            1.0000        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_155.53       131.25     1_286.78       0.9815          1.0001            1.0000        11.15
HnswSAQ-m16-b2 (self)                                  1_155.53     2_766.46     3_921.98       0.9908          1.0001            1.0000        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_130.03        57.26     1_187.28       0.9458          1.0024            1.0002        13.05
HnswSAQ-m16-b4-ef30 (query)                            1_130.03        73.75     1_203.78       0.9734          1.0006            1.0000        13.05
HnswSAQ-m16-b4-ef60 (query)                            1_130.03       106.68     1_236.71       0.9813          1.0002            1.0000        13.05
HnswSAQ-m16-b4-ef120 (query)                           1_130.03       150.69     1_280.71       0.9824          1.0001            1.0000        13.05
HnswSAQ-m16-b4 (self)                                  1_130.03     3_907.67     5_037.70       0.9948          1.0001            1.0000        13.05
HnswSAQ-m16-b8-ef15 (query)                            1_156.99        77.68     1_234.67       0.9527          1.0024            1.0000        18.15
HnswSAQ-m16-b8-ef30 (query)                            1_156.99       102.26     1_259.25       0.9860          1.0006            1.0000        18.15
HnswSAQ-m16-b8-ef60 (query)                            1_156.99       149.48     1_306.47       0.9961          1.0001            1.0000        18.15
HnswSAQ-m16-b8-ef120 (query)                           1_156.99       205.20     1_362.19       0.9976          1.0001            1.0000        18.15
HnswSAQ-m16-b8 (self)                                  1_156.99     9_471.30    10_628.29       0.9977          1.0001            1.0000        18.15
HnswSAQ-m32-b2-ef15 (query)                            1_161.82        55.42     1_217.25       0.9617          1.0012            1.0000        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_161.82        74.44     1_236.26       0.9781          1.0003            1.0000        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_161.82       100.82     1_262.64       0.9812          1.0001            1.0000        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_161.82       142.89     1_304.72       0.9816          1.0001            1.0000        17.25
HnswSAQ-m32-b2 (self)                                  1_161.82     3_442.70     4_604.52       0.9916          1.0000            1.0000        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_155.49        63.63     1_219.12       0.9631          1.0012            1.0000        19.16
HnswSAQ-m32-b4-ef30 (query)                            1_155.49        84.23     1_239.72       0.9787          1.0003            1.0000        19.16
HnswSAQ-m32-b4-ef60 (query)                            1_155.49       116.76     1_272.25       0.9821          1.0001            1.0000        19.16
HnswSAQ-m32-b4-ef120 (query)                           1_155.49       163.79     1_319.28       0.9825          1.0001            1.0000        19.16
HnswSAQ-m32-b4 (self)                                  1_155.49     4_452.13     5_607.63       0.9957          1.0000            1.0000        19.16
HnswSAQ-m32-b8-ef15 (query)                            1_222.78        89.69     1_312.47       0.9745          1.0012            1.0000        24.25
HnswSAQ-m32-b8-ef30 (query)                            1_222.78       119.58     1_342.36       0.9931          1.0002            1.0000        24.25
HnswSAQ-m32-b8-ef60 (query)                            1_222.78       163.21     1_386.00       0.9973          1.0000            1.0000        24.25
HnswSAQ-m32-b8-ef120 (query)                           1_222.78       221.06     1_443.84       0.9978          1.0000            1.0000        24.25
HnswSAQ-m32-b8 (self)                                  1_222.78    10_835.68    12_058.46       0.9989          1.0000            1.0000        24.25
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.83     1_361.95     1_430.77       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.83     4_549.09     4_617.92       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             358.69       876.99     1_235.69       0.9801          1.0001            1.0000         7.70
ExhaustiveSAQ-b2-rf10 (query)                            358.69     1_187.07     1_545.77       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b2-rf20 (query)                            358.69     1_466.31     1_825.01       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b2 (self)                                  358.69     3_869.23     4_227.93       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b4-rf0 (query)                             383.32     1_214.53     1_597.85       0.9836          1.0000            1.0000        10.56
ExhaustiveSAQ-b4-rf10 (query)                            383.32     1_616.20     1_999.52       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b4-rf20 (query)                            383.32     1_980.17     2_363.49       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b4 (self)                                  383.32     5_342.16     5_725.47       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b8-rf0 (query)                             437.43     1_238.27     1_675.70       0.9887          1.0000            1.0000        15.90
ExhaustiveSAQ-b8-rf10 (query)                            437.43     1_805.46     2_242.90       1.0000          1.0000            1.0000        15.90
ExhaustiveSAQ-b8-rf20 (query)                            437.43     2_248.40     2_685.83       1.0000          1.0000            1.0000        15.90
ExhaustiveSAQ-b8 (self)                                  437.43     5_977.56     6_414.99       1.0000          1.0000            1.0000        15.90
IVF-SAQ-nl223-b2-np11-rf0 (query)                        575.08       230.53       805.61       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np11-rf10 (query)                       575.08       388.18       963.26       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np11-rf20 (query)                       575.08       524.74     1_099.82       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf0 (query)                        575.08       233.63       808.71       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf10 (query)                       575.08       384.17       959.25       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf20 (query)                       575.08       517.04     1_092.12       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf0 (query)                        575.08       228.37       803.45       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf10 (query)                       575.08       401.08       976.15       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf20 (query)                       575.08       531.72     1_106.80       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2 (self)                                  575.08     1_281.51     1_856.58       0.9995          1.0000            1.0000         9.24
IVF-SAQ-nl223-b4-np11-rf0 (query)                        582.90       251.64       834.53       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np11-rf10 (query)                       582.90       447.70     1_030.59       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np11-rf20 (query)                       582.90       599.63     1_182.53       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf0 (query)                        582.90       262.99       845.88       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf10 (query)                       582.90       452.14     1_035.03       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf20 (query)                       582.90       604.62     1_187.52       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf0 (query)                        582.90       261.29       844.19       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf10 (query)                       582.90       458.85     1_041.75       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf20 (query)                       582.90       608.57     1_191.47       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4 (self)                                  582.90     1_451.10     2_034.00       0.9995          1.0000            1.0000        12.67
IVF-SAQ-nl223-b8-np11-rf0 (query)                        689.41       263.71       953.13       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np11-rf10 (query)                       689.41       503.51     1_192.93       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np11-rf20 (query)                       689.41       689.18     1_378.60       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf0 (query)                        689.41       272.67       962.08       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf10 (query)                       689.41       500.41     1_189.83       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf20 (query)                       689.41       677.35     1_366.76       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf0 (query)                        689.41       262.69       952.11       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf10 (query)                       689.41       508.70     1_198.11       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf20 (query)                       689.41       691.87     1_381.28       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8 (self)                                  689.41     1_620.04     2_309.45       0.9995          1.0000            1.0000        18.01
HnswSAQ-m16-b2-ef15 (query)                            2_237.95       109.56     2_347.51       0.9235          1.0033            1.0007        14.02
HnswSAQ-m16-b2-ef30 (query)                            2_237.95       125.02     2_362.96       0.9649          1.0010            1.0000        14.02
HnswSAQ-m16-b2-ef60 (query)                            2_237.95       157.89     2_395.84       0.9796          1.0004            1.0000        14.02
HnswSAQ-m16-b2-ef120 (query)                           2_237.95       219.81     2_457.76       0.9825          1.0002            1.0000        14.02
HnswSAQ-m16-b2 (self)                                  2_237.95     4_089.35     6_327.29       0.9924          1.0003            1.0000        14.02
HnswSAQ-m16-b4-ef15 (query)                            2_381.13       181.42     2_562.55       0.9243          1.0038            1.0006        18.09
HnswSAQ-m16-b4-ef30 (query)                            2_381.13       216.26     2_597.39       0.9671          1.0011            1.0000        18.09
HnswSAQ-m16-b4-ef60 (query)                            2_381.13       277.08     2_658.21       0.9832          1.0004            1.0000        18.09
HnswSAQ-m16-b4-ef120 (query)                           2_381.13       361.25     2_742.38       0.9863          1.0002            1.0000        18.09
HnswSAQ-m16-b4 (self)                                  2_381.13    12_490.77    14_871.90       0.9916          1.0003            1.0000        18.09
HnswSAQ-m16-b8-ef15 (query)                            2_408.66       183.05     2_591.71       0.9286          1.0035            1.0006        23.43
HnswSAQ-m16-b8-ef30 (query)                            2_408.66       220.14     2_628.80       0.9737          1.0010            1.0000        23.43
HnswSAQ-m16-b8-ef60 (query)                            2_408.66       293.00     2_701.66       0.9921          1.0003            1.0000        23.43
HnswSAQ-m16-b8-ef120 (query)                           2_408.66       372.20     2_780.86       0.9958          1.0002            1.0000        23.43
HnswSAQ-m16-b8 (self)                                  2_408.66    16_094.87    18_503.53       0.9946          1.0003            1.0000        23.43
HnswSAQ-m32-b2-ef15 (query)                            2_416.14       151.29     2_567.43       0.9546          1.0015            1.0000        20.12
HnswSAQ-m32-b2-ef30 (query)                            2_416.14       145.49     2_561.63       0.9768          1.0004            1.0000        20.12
HnswSAQ-m32-b2-ef60 (query)                            2_416.14       182.42     2_598.56       0.9822          1.0001            1.0000        20.12
HnswSAQ-m32-b2-ef120 (query)                           2_416.14       235.30     2_651.44       0.9830          1.0001            1.0000        20.12
HnswSAQ-m32-b2 (self)                                  2_416.14     5_114.38     7_530.52       0.9955          1.0001            1.0000        20.12
HnswSAQ-m32-b4-ef15 (query)                            2_513.84       218.59     2_732.44       0.9585          1.0013            1.0000        24.19
HnswSAQ-m32-b4-ef30 (query)                            2_513.84       256.63     2_770.47       0.9805          1.0004            1.0000        24.19
HnswSAQ-m32-b4-ef60 (query)                            2_513.84       325.44     2_839.29       0.9860          1.0001            1.0000        24.19
HnswSAQ-m32-b4-ef120 (query)                           2_513.84       401.87     2_915.72       0.9869          1.0001            1.0000        24.19
HnswSAQ-m32-b4 (self)                                  2_513.84    15_484.63    17_998.47       0.9946          1.0001            1.0000        24.19
HnswSAQ-m32-b8-ef15 (query)                            2_498.97       210.57     2_709.54       0.9640          1.0013            1.0000        29.53
HnswSAQ-m32-b8-ef30 (query)                            2_498.97       256.41     2_755.38       0.9892          1.0003            1.0000        29.53
HnswSAQ-m32-b8-ef60 (query)                            2_498.97       323.44     2_822.41       0.9956          1.0001            1.0000        29.53
HnswSAQ-m32-b8-ef120 (query)                           2_498.97       401.03     2_900.00       0.9965          1.0000            1.0000        29.53
HnswSAQ-m32-b8 (self)                                  2_498.97    20_072.62    22_571.60       0.9979          1.0001            1.0000        29.53
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.53     1_948.58     2_049.12       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.53     6_609.92     6_710.46       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             710.95     1_205.96     1_916.91       0.9792          1.0001            1.0000        13.77
ExhaustiveSAQ-b2-rf10 (query)                            710.95     1_642.34     2_353.29       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b2-rf20 (query)                            710.95     1_990.63     2_701.58       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b2 (self)                                  710.95     5_312.14     6_023.09       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b4-rf0 (query)                             726.95     1_038.42     1_765.37       0.9794          1.0000            1.0000        14.75
ExhaustiveSAQ-b4-rf10 (query)                            726.95     1_504.80     2_231.75       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b4-rf20 (query)                            726.95     1_869.08     2_596.04       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b4 (self)                                  726.95     4_927.89     5_654.84       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b8-rf0 (query)                             828.58     1_597.69     2_426.27       0.9833          1.0000            1.0000        26.39
ExhaustiveSAQ-b8-rf10 (query)                            828.58     2_290.35     3_118.94       1.0000          1.0000            1.0000        26.39
ExhaustiveSAQ-b8-rf20 (query)                            828.58     2_902.47     3_731.05       1.0000          1.0000            1.0000        26.39
ExhaustiveSAQ-b8 (self)                                  828.58     7_560.05     8_388.63       1.0000          1.0000            1.0000        26.39
IVF-SAQ-nl223-b2-np11-rf0 (query)                      1_015.13       438.25     1_453.37       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np11-rf10 (query)                     1_015.13       622.96     1_638.08       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np11-rf20 (query)                     1_015.13       775.43     1_790.56       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf0 (query)                      1_015.13       431.32     1_446.45       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf10 (query)                     1_015.13       616.03     1_631.16       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf20 (query)                     1_015.13       775.04     1_790.17       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf0 (query)                      1_015.13       422.26     1_437.38       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf10 (query)                     1_015.13       628.05     1_643.18       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf20 (query)                     1_015.13       779.59     1_794.72       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2 (self)                                1_015.13     1_993.69     3_008.81       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b4-np11-rf0 (query)                      1_012.39       387.18     1_399.57       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np11-rf10 (query)                     1_012.39       608.83     1_621.22       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np11-rf20 (query)                     1_012.39       752.35     1_764.74       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf0 (query)                      1_012.39       391.57     1_403.96       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf10 (query)                     1_012.39       598.62     1_611.02       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf20 (query)                     1_012.39       746.88     1_759.28       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf0 (query)                      1_012.39       394.13     1_406.53       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf10 (query)                     1_012.39       606.77     1_619.17       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf20 (query)                     1_012.39       763.05     1_775.44       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4 (self)                                1_012.39     1_877.40     2_889.79       0.9973          1.0001            1.0000        16.79
IVF-SAQ-nl223-b8-np11-rf0 (query)                      1_098.60       445.93     1_544.53       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np11-rf10 (query)                     1_098.60       754.11     1_852.71       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np11-rf20 (query)                     1_098.60       977.17     2_075.77       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf0 (query)                      1_098.60       444.10     1_542.70       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf10 (query)                     1_098.60       759.77     1_858.37       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf20 (query)                     1_098.60       983.89     2_082.48       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf0 (query)                      1_098.60       445.35     1_543.95       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf10 (query)                     1_098.60       771.48     1_870.08       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf20 (query)                     1_098.60       981.88     2_080.48       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8 (self)                                1_098.60     2_399.27     3_497.87       0.9973          1.0001            1.0000        29.08
HnswSAQ-m16-b2-ef15 (query)                            3_219.00       193.63     3_412.63       0.9020          1.3481            1.0010        19.19
HnswSAQ-m16-b2-ef30 (query)                            3_219.00       218.87     3_437.87       0.9543          1.0026            1.0000        19.19
HnswSAQ-m16-b2-ef60 (query)                            3_219.00       259.60     3_478.60       0.9785          1.0007            1.0000        19.19
HnswSAQ-m16-b2-ef120 (query)                           3_219.00       318.33     3_537.33       0.9849          1.0003            1.0000        19.19
HnswSAQ-m16-b2 (self)                                  3_219.00     7_421.28    10_640.28       0.9877          1.0007            1.0000        19.19
HnswSAQ-m16-b4-ef15 (query)                            3_212.60       194.75     3_407.34       0.9024          1.0060            1.0010        20.56
HnswSAQ-m16-b4-ef30 (query)                            3_212.60       216.28     3_428.88       0.9546          1.0024            1.0000        20.56
HnswSAQ-m16-b4-ef60 (query)                            3_212.60       257.30     3_469.90       0.9789          1.0007            1.0000        20.56
HnswSAQ-m16-b4-ef120 (query)                           3_212.60       315.27     3_527.86       0.9850          1.0003            1.0000        20.56
HnswSAQ-m16-b4 (self)                                  3_212.60     8_977.48    12_190.08       0.9889          1.0007            1.0000        20.56
HnswSAQ-m16-b8-ef15 (query)                            3_625.48       357.61     3_983.09       0.9052          1.0070            1.0010        34.38
HnswSAQ-m16-b8-ef30 (query)                            3_625.48       401.09     4_026.57       0.9607          1.0021            1.0000        34.38
HnswSAQ-m16-b8-ef60 (query)                            3_625.48       492.77     4_118.25       0.9878          1.0008            1.0000        34.38
HnswSAQ-m16-b8-ef120 (query)                           3_625.48       605.24     4_230.72       0.9955          1.0003            1.0000        34.38
HnswSAQ-m16-b8 (self)                                  3_625.48    25_184.33    28_809.81       0.9904          1.0007            1.0000        34.38
HnswSAQ-m32-b2-ef15 (query)                            3_256.69       219.53     3_476.22       0.9482          1.0020            1.0000        25.30
HnswSAQ-m32-b2-ef30 (query)                            3_256.69       236.87     3_493.56       0.9756          1.0006            1.0000        25.30
HnswSAQ-m32-b2-ef60 (query)                            3_256.69       280.83     3_537.52       0.9842          1.0002            1.0000        25.30
HnswSAQ-m32-b2-ef120 (query)                           3_256.69       337.45     3_594.15       0.9858          1.0001            1.0000        25.30
HnswSAQ-m32-b2 (self)                                  3_256.69     9_346.61    12_603.30       0.9936          1.0002            1.0000        25.30
HnswSAQ-m32-b4-ef15 (query)                            3_260.35       212.85     3_473.20       0.9472          1.0024            1.0000        26.66
HnswSAQ-m32-b4-ef30 (query)                            3_260.35       237.73     3_498.08       0.9756          1.0007            1.0000        26.66
HnswSAQ-m32-b4-ef60 (query)                            3_260.35       278.08     3_538.43       0.9845          1.0002            1.0000        26.66
HnswSAQ-m32-b4-ef120 (query)                           3_260.35       334.60     3_594.95       0.9861          1.0001            1.0000        26.66
HnswSAQ-m32-b4 (self)                                  3_260.35    10_521.97    13_782.32       0.9950          1.0002            1.0000        26.66
HnswSAQ-m32-b8-ef15 (query)                            3_853.33       385.79     4_239.11       0.9537          1.0317            1.0000        40.48
HnswSAQ-m32-b8-ef30 (query)                            3_853.33       463.74     4_317.06       0.9850          1.0058            1.0000        40.48
HnswSAQ-m32-b8-ef60 (query)                            3_853.33       558.14     4_411.47       0.9950          1.0002            1.0000        40.48
HnswSAQ-m32-b8-ef120 (query)                           3_853.33       680.13     4_533.46       0.9968          1.0001            1.0000        40.48
HnswSAQ-m32-b8 (self)                                  3_853.33    31_995.30    35_848.62       0.9968          1.0002            1.0000        40.48
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        33.05       724.59       757.64       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         33.05     2_430.22     2_463.27       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             112.77       526.43       639.19       0.9940          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf10 (query)                            112.77       832.39       945.16       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf20 (query)                            112.77     1_088.43     1_201.19       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2 (self)                                  112.77     2_823.80     2_936.56       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b4-rf0 (query)                             123.51       739.93       863.43       0.9992          1.0000            1.0000         7.28
ExhaustiveSAQ-b4-rf10 (query)                            123.51     1_151.31     1_274.82       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b4-rf20 (query)                            123.51     1_471.22     1_594.73       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b4 (self)                                  123.51     3_858.76     3_982.27       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b8-rf0 (query)                             130.89       747.99       878.88       0.9998          1.0000            1.0000        13.38
ExhaustiveSAQ-b8-rf10 (query)                            130.89     1_313.44     1_444.33       1.0000          1.0000            1.0000        13.38
ExhaustiveSAQ-b8-rf20 (query)                            130.89     1_736.43     1_867.32       1.0000          1.0000            1.0000        13.38
ExhaustiveSAQ-b8 (self)                                  130.89     4_396.09     4_526.98       1.0000          1.0000            1.0000        13.38
IVF-SAQ-nl223-b2-np11-rf0 (query)                        217.35       106.76       324.11       0.9967          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       217.35       239.58       456.94       0.9995          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       217.35       335.44       552.79       0.9995          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        217.35       110.08       327.44       0.9970          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       217.35       249.22       466.57       0.9999          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       217.35       348.58       565.93       0.9999          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        217.35       120.13       337.48       0.9971          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       217.35       253.65       471.00       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       217.35       404.16       621.51       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  217.35       839.75     1_057.10       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        266.60       121.43       388.03       0.9988          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf10 (query)                       266.60       294.79       561.39       0.9995          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf20 (query)                       266.60       394.77       661.37       0.9995          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf0 (query)                        266.60       128.35       394.95       0.9992          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf10 (query)                       266.60       281.53       548.13       0.9999          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf20 (query)                       266.60       419.58       686.18       0.9999          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf0 (query)                        266.60       136.95       403.55       0.9993          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf10 (query)                       266.60       296.79       563.39       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf20 (query)                       266.60       448.32       714.92       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4 (self)                                  266.60       973.12     1_239.72       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b8-np11-rf0 (query)                        274.19       126.86       401.05       0.9994          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf10 (query)                       274.19       320.32       594.51       0.9995          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf20 (query)                       274.19       459.80       733.99       0.9995          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf0 (query)                        274.19       139.39       413.58       0.9998          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf10 (query)                       274.19       328.15       602.34       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf20 (query)                       274.19       479.98       754.17       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf0 (query)                        274.19       152.07       426.26       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf10 (query)                       274.19       343.39       617.58       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf20 (query)                       274.19       499.34       773.53       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8 (self)                                  274.19     1_130.36     1_404.55       1.0000          1.0000            1.0000        14.92
HnswSAQ-m16-b2-ef15 (query)                            1_135.20        44.80     1_179.99       0.9941          1.0018            1.0000        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_135.20        53.45     1_188.64       0.9966          1.0014            1.0000        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_135.20        72.07     1_207.27       0.9968          1.0011            1.0000        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_135.20       106.08     1_241.28       0.9970          1.0004            1.0000        11.15
HnswSAQ-m16-b2 (self)                                  1_135.20     1_706.71     2_841.91       0.9960          1.0014            1.0000        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_169.51        63.68     1_233.19       0.9917          1.0326            1.0000        14.33
HnswSAQ-m16-b4-ef30 (query)                            1_169.51        86.61     1_256.12       0.9954          1.0249            1.0000        14.33
HnswSAQ-m16-b4-ef60 (query)                            1_169.51       109.67     1_279.19       0.9970          1.0142            1.0000        14.33
HnswSAQ-m16-b4-ef120 (query)                           1_169.51       158.60     1_328.11       0.9981          1.0061            1.0000        14.33
HnswSAQ-m16-b4 (self)                                  1_169.51     4_303.84     5_473.35       0.9966          1.0142            1.0000        14.33
HnswSAQ-m16-b8-ef15 (query)                            1_229.06        71.13     1_300.19       0.9942          1.0204            1.0000        20.44
HnswSAQ-m16-b8-ef30 (query)                            1_229.06        90.60     1_319.66       0.9976          1.0131            1.0000        20.44
HnswSAQ-m16-b8-ef60 (query)                            1_229.06       122.97     1_352.03       0.9983          1.0088            1.0000        20.44
HnswSAQ-m16-b8-ef120 (query)                           1_229.06       183.72     1_412.77       0.9991          1.0037            1.0000        20.44
HnswSAQ-m16-b8 (self)                                  1_229.06     6_309.63     7_538.69       0.9981          1.0091            1.0000        20.44
HnswSAQ-m32-b2-ef15 (query)                            1_197.55        47.70     1_245.25       0.9950          1.0020            1.0000        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_197.55        57.77     1_255.32       0.9968          1.0012            1.0000        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_197.55        76.91     1_274.46       0.9969          1.0010            1.0000        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_197.55       114.36     1_311.92       0.9971          1.0002            1.0000        17.25
HnswSAQ-m32-b2 (self)                                  1_197.55     1_995.12     3_192.67       0.9963          1.0006            1.0000        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_220.91        73.65     1_294.56       0.9972          1.0026            1.0000        20.44
HnswSAQ-m32-b4-ef30 (query)                            1_220.91        90.17     1_311.08       0.9988          1.0020            1.0000        20.44
HnswSAQ-m32-b4-ef60 (query)                            1_220.91       118.96     1_339.87       0.9991          1.0011            1.0000        20.44
HnswSAQ-m32-b4-ef120 (query)                           1_220.91       172.66     1_393.57       0.9993          1.0004            1.0000        20.44
HnswSAQ-m32-b4 (self)                                  1_220.91     4_992.11     6_213.02       0.9984          1.0027            1.0000        20.44
HnswSAQ-m32-b8-ef15 (query)                            1_239.67        79.56     1_319.23       0.9972          1.0042            1.0000        26.54
HnswSAQ-m32-b8-ef30 (query)                            1_239.67        97.66     1_337.33       0.9991          1.0032            1.0000        26.54
HnswSAQ-m32-b8-ef60 (query)                            1_239.67       132.70     1_372.37       0.9996          1.0012            1.0000        26.54
HnswSAQ-m32-b8-ef120 (query)                           1_239.67       194.74     1_434.40       0.9998          1.0001            1.0000        26.54
HnswSAQ-m32-b8 (self)                                  1_239.67     7_313.10     8_552.77       0.9995          1.0016            1.0000        26.54
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.47     1_384.15     1_452.63       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.47     4_549.35     4_617.82       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             321.35       798.76     1_120.12       0.9992          1.0000            1.0000         8.72
ExhaustiveSAQ-b2-rf10 (query)                            321.35     1_291.89     1_613.25       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b2-rf20 (query)                            321.35     1_606.17     1_927.52       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b2 (self)                                  321.35     4_158.18     4_479.54       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b4-rf0 (query)                             381.84     1_117.22     1_499.06       0.9996          1.0000            1.0000        14.57
ExhaustiveSAQ-b4-rf10 (query)                            381.84     1_833.49     2_215.34       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b4-rf20 (query)                            381.84     2_439.11     2_820.95       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b4 (self)                                  381.84     6_050.68     6_432.52       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b8-rf0 (query)                             400.21       948.16     1_348.37       0.9997          1.0000            1.0000        26.58
ExhaustiveSAQ-b8-rf10 (query)                            400.21     1_747.29     2_147.49       1.0000          1.0000            1.0000        26.58
ExhaustiveSAQ-b8-rf20 (query)                            400.21     2_325.21     2_725.42       1.0000          1.0000            1.0000        26.58
ExhaustiveSAQ-b8 (self)                                  400.21     5_723.80     6_124.01       1.0000          1.0000            1.0000        26.58
IVF-SAQ-nl223-b2-np11-rf0 (query)                        508.59       223.66       732.25       0.9989          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf10 (query)                       508.59       388.62       897.21       0.9997          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf20 (query)                       508.59       547.09     1_055.68       0.9997          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf0 (query)                        508.59       233.56       742.15       0.9991          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf10 (query)                       508.59       394.14       902.73       0.9999          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf20 (query)                       508.59       569.57     1_078.16       0.9999          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf0 (query)                        508.59       238.96       747.55       0.9992          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf10 (query)                       508.59       418.58       927.17       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf20 (query)                       508.59       578.10     1_086.69       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2 (self)                                  508.59     1_318.36     1_826.95       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b4-np11-rf0 (query)                        572.35       252.12       824.47       0.9994          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf10 (query)                       572.35       497.69     1_070.04       0.9997          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf20 (query)                       572.35       686.60     1_258.95       0.9997          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf0 (query)                        572.35       257.13       829.48       0.9996          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf10 (query)                       572.35       496.76     1_069.11       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf20 (query)                       572.35       701.22     1_273.58       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf0 (query)                        572.35       267.78       840.13       0.9997          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf10 (query)                       572.35       513.86     1_086.21       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf20 (query)                       572.35       728.63     1_300.98       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4 (self)                                  572.35     1_650.17     2_222.53       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b8-np11-rf0 (query)                        652.45       244.70       897.15       0.9996          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf10 (query)                       652.45       498.99     1_151.44       0.9997          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf20 (query)                       652.45       719.29     1_371.74       0.9997          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf0 (query)                        652.45       252.58       905.03       0.9998          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf10 (query)                       652.45       502.24     1_154.69       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf20 (query)                       652.45       723.65     1_376.10       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf0 (query)                        652.45       264.54       916.99       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf10 (query)                       652.45       530.87     1_183.32       1.0000          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf20 (query)                       652.45       741.46     1_393.91       1.0000          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8 (self)                                  652.45     1_674.28     2_326.73       1.0000          1.0000            1.0000        28.70
HnswSAQ-m16-b2-ef15 (query)                            2_159.00       137.12     2_296.12       0.9905          1.0715            1.0000        15.16
HnswSAQ-m16-b2-ef30 (query)                            2_159.00       117.46     2_276.46       0.9943          1.0498            1.0000        15.16
HnswSAQ-m16-b2-ef60 (query)                            2_159.00       142.25     2_301.25       0.9961          1.0299            1.0000        15.16
HnswSAQ-m16-b2-ef120 (query)                           2_159.00       187.63     2_346.64       0.9973          1.0160            1.0000        15.16
HnswSAQ-m16-b2 (self)                                  2_159.00     3_598.15     5_757.15       0.9956          1.0313            1.0000        15.16
HnswSAQ-m16-b4-ef15 (query)                            2_286.04       139.95     2_425.99       0.9930          1.0522            1.0000        21.72
HnswSAQ-m16-b4-ef30 (query)                            2_286.04       156.77     2_442.81       0.9966          1.0354            1.0000        21.72
HnswSAQ-m16-b4-ef60 (query)                            2_286.04       195.35     2_481.38       0.9979          1.0181            1.0000        21.72
HnswSAQ-m16-b4-ef120 (query)                           2_286.04       260.22     2_546.26       0.9987          1.0078            1.0000        21.72
HnswSAQ-m16-b4 (self)                                  2_286.04     7_478.13     9_764.16       0.9978          1.0163            1.0000        21.72
HnswSAQ-m16-b8-ef15 (query)                            2_312.70       169.79     2_482.49       0.9880          1.1203            1.0000        34.11
HnswSAQ-m16-b8-ef30 (query)                            2_312.70       185.86     2_498.56       0.9927          1.0841            1.0000        34.11
HnswSAQ-m16-b8-ef60 (query)                            2_312.70       223.60     2_536.30       0.9955          1.0487            1.0000        34.11
HnswSAQ-m16-b8-ef120 (query)                           2_312.70       296.63     2_609.33       0.9979          1.0207            1.0000        34.11
HnswSAQ-m16-b8 (self)                                  2_312.70    11_148.45    13_461.15       0.9952          1.0535            1.0000        34.11
HnswSAQ-m32-b2-ef15 (query)                            2_277.28       114.27     2_391.56       0.9973          1.0003            1.0000        21.27
HnswSAQ-m32-b2-ef30 (query)                            2_277.28       123.49     2_400.77       0.9990          1.0001            1.0000        21.27
HnswSAQ-m32-b2-ef60 (query)                            2_277.28       148.61     2_425.89       0.9992          1.0000            1.0000        21.27
HnswSAQ-m32-b2-ef120 (query)                           2_277.28       194.44     2_471.72       0.9992          1.0000            1.0000        21.27
HnswSAQ-m32-b2 (self)                                  2_277.28     3_821.20     6_098.48       0.9988          1.0000            1.0000        21.27
HnswSAQ-m32-b4-ef15 (query)                            2_384.55       181.50     2_566.05       0.9979          1.0002            1.0000        27.82
HnswSAQ-m32-b4-ef30 (query)                            2_384.55       169.78     2_554.33       0.9996          1.0000            1.0000        27.82
HnswSAQ-m32-b4-ef60 (query)                            2_384.55       209.26     2_593.81       0.9997          1.0000            1.0000        27.82
HnswSAQ-m32-b4-ef120 (query)                           2_384.55       276.53     2_661.08       0.9997          1.0000            1.0000        27.82
HnswSAQ-m32-b4 (self)                                  2_384.55     8_698.10    11_082.66       0.9995          1.0001            1.0000        27.82
HnswSAQ-m32-b8-ef15 (query)                            2_447.88       170.16     2_618.05       0.9980          1.0004            1.0000        40.21
HnswSAQ-m32-b8-ef30 (query)                            2_447.88       193.29     2_641.18       0.9998          1.0000            1.0000        40.21
HnswSAQ-m32-b8-ef60 (query)                            2_447.88       234.57     2_682.46       0.9999          1.0000            1.0000        40.21
HnswSAQ-m32-b8-ef120 (query)                           2_447.88       310.02     2_757.91       0.9999          1.0000            1.0000        40.21
HnswSAQ-m32-b8 (self)                                  2_447.88    12_774.87    15_222.75       0.9999          1.0001            1.0000        40.21
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.14.0 (commit py-v0.7.2-32-g37a0158), run on 2026-12-04
=====================================================================================================================================================
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.15     1_945.19     2_045.34       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.15     6_578.90     6_679.05       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             759.12     1_112.77     1_871.89       0.9991          1.0000            1.0000        14.15
ExhaustiveSAQ-b2-rf10 (query)                            759.12     1_765.86     2_524.97       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b2-rf20 (query)                            759.12     2_222.32     2_981.44       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b2 (self)                                  759.12     5_830.92     6_590.03       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b4-rf0 (query)                             869.61     1_169.81     2_039.42       0.9996          1.0000            1.0000        22.86
ExhaustiveSAQ-b4-rf10 (query)                            869.61     2_022.85     2_892.46       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b4-rf20 (query)                            869.61     2_691.95     3_561.56       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b4 (self)                                  869.61     6_697.09     7_566.70       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b8-rf0 (query)                             714.48     1_335.59     2_050.06       0.9998          1.0000            1.0000        40.61
ExhaustiveSAQ-b8-rf10 (query)                            714.48     2_408.63     3_123.11       1.0000          1.0000            1.0000        40.61
ExhaustiveSAQ-b8-rf20 (query)                            714.48     3_225.57     3_940.05       1.0000          1.0000            1.0000        40.61
ExhaustiveSAQ-b8 (self)                                  714.48     7_964.46     8_678.94       1.0000          1.0000            1.0000        40.61
IVF-SAQ-nl223-b2-np11-rf0 (query)                      1_045.73       391.47     1_437.20       0.9991          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf10 (query)                     1_045.73       656.29     1_702.02       0.9999          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf20 (query)                     1_045.73       811.82     1_857.55       0.9999          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf0 (query)                      1_045.73       386.33     1_432.06       0.9992          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf10 (query)                     1_045.73       608.35     1_654.08       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf20 (query)                     1_045.73       817.96     1_863.69       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf0 (query)                      1_045.73       399.66     1_445.39       0.9992          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf10 (query)                     1_045.73       629.95     1_675.68       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf20 (query)                     1_045.73       871.40     1_917.13       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2 (self)                                1_045.73     2_012.87     3_058.60       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b4-np11-rf0 (query)                      1_163.68       393.21     1_556.89       0.9996          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf10 (query)                     1_163.68       674.68     1_838.36       0.9999          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf20 (query)                     1_163.68       899.18     2_062.86       0.9999          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf0 (query)                      1_163.68       410.60     1_574.29       0.9997          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf10 (query)                     1_163.68       668.41     1_832.09       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf20 (query)                     1_163.68       907.26     2_070.95       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf0 (query)                      1_163.68       415.61     1_579.30       0.9997          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf10 (query)                     1_163.68       694.85     1_858.54       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf20 (query)                     1_163.68       938.04     2_101.72       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4 (self)                                1_163.68     2_231.09     3_394.78       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b8-np11-rf0 (query)                      1_005.26       407.20     1_412.46       0.9998          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np11-rf10 (query)                     1_005.26       722.19     1_727.45       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np11-rf20 (query)                     1_005.26       971.78     1_977.04       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf0 (query)                      1_005.26       417.90     1_423.17       0.9998          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf10 (query)                     1_005.26       733.44     1_738.71       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf20 (query)                     1_005.26       984.93     1_990.19       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf0 (query)                      1_005.26       438.58     1_443.84       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf10 (query)                     1_005.26       755.81     1_761.07       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf20 (query)                     1_005.26     1_025.18     2_030.44       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8 (self)                                1_005.26     2_431.11     3_436.37       1.0000          1.0000            1.0000        43.68
HnswSAQ-m16-b2-ef15 (query)                            3_182.02       268.59     3_450.61       0.9956          1.0125            1.0000        21.68
HnswSAQ-m16-b2-ef30 (query)                            3_182.02       283.72     3_465.74       0.9982          1.0093            1.0000        21.68
HnswSAQ-m16-b2-ef60 (query)                            3_182.02       324.56     3_506.58       0.9989          1.0037            1.0000        21.68
HnswSAQ-m16-b2-ef120 (query)                           3_182.02       396.45     3_578.47       0.9990          1.0022            1.0000        21.68
HnswSAQ-m16-b2 (self)                                  3_182.02     7_725.92    10_907.94       0.9982          1.0069            1.0000        21.68
HnswSAQ-m16-b4-ef15 (query)                            3_318.96       287.97     3_606.93       0.9964          1.0060            1.0000        30.85
HnswSAQ-m16-b4-ef30 (query)                            3_318.96       311.53     3_630.49       0.9990          1.0055            1.0000        30.85
HnswSAQ-m16-b4-ef60 (query)                            3_318.96       353.23     3_672.19       0.9991          1.0055            1.0000        30.85
HnswSAQ-m16-b4-ef120 (query)                           3_318.96       427.17     3_746.14       0.9993          1.0041            1.0000        30.85
HnswSAQ-m16-b4 (self)                                  3_318.96    11_119.61    14_438.57       0.9991          1.0038            1.0000        30.85
HnswSAQ-m16-b8-ef15 (query)                            3_292.25       261.12     3_553.37       0.9959          1.0176            1.0000        48.22
HnswSAQ-m16-b8-ef30 (query)                            3_292.25       290.81     3_583.06       0.9983          1.0148            1.0000        48.22
HnswSAQ-m16-b8-ef60 (query)                            3_292.25       340.64     3_632.89       0.9987          1.0119            1.0000        48.22
HnswSAQ-m16-b8-ef120 (query)                           3_292.25       444.99     3_737.24       0.9991          1.0081            1.0000        48.22
HnswSAQ-m16-b8 (self)                                  3_292.25    15_241.67    18_533.92       0.9987          1.0129            1.0000        48.22
HnswSAQ-m32-b2-ef15 (query)                            3_311.95       308.61     3_620.56       0.9974          1.0011            1.0000        27.79
HnswSAQ-m32-b2-ef30 (query)                            3_311.95       296.63     3_608.58       0.9989          1.0010            1.0000        27.79
HnswSAQ-m32-b2-ef60 (query)                            3_311.95       341.57     3_653.52       0.9990          1.0010            1.0000        27.79
HnswSAQ-m32-b2-ef120 (query)                           3_311.95       421.13     3_733.08       0.9990          1.0010            1.0000        27.79
HnswSAQ-m32-b2 (self)                                  3_311.95     9_017.67    12_329.63       0.9986          1.0005            1.0000        27.79
HnswSAQ-m32-b4-ef15 (query)                            3_429.26       302.60     3_731.86       0.9979          1.0010            1.0000        36.95
HnswSAQ-m32-b4-ef30 (query)                            3_429.26       342.15     3_771.42       0.9995          1.0009            1.0000        36.95
HnswSAQ-m32-b4-ef60 (query)                            3_429.26       367.15     3_796.42       0.9996          1.0009            1.0000        36.95
HnswSAQ-m32-b4-ef120 (query)                           3_429.26       447.49     3_876.76       0.9996          1.0009            1.0000        36.95
HnswSAQ-m32-b4 (self)                                  3_429.26    12_820.11    16_249.38       0.9996          1.0004            1.0000        36.95
HnswSAQ-m32-b8-ef15 (query)                            3_279.74       282.32     3_562.06       0.9978          1.0011            1.0000        54.32
HnswSAQ-m32-b8-ef30 (query)                            3_279.74       304.35     3_584.09       0.9996          1.0009            1.0000        54.32
HnswSAQ-m32-b8-ef60 (query)                            3_279.74       357.92     3_637.66       0.9997          1.0009            1.0000        54.32
HnswSAQ-m32-b8-ef120 (query)                           3_279.74       445.19     3_724.93       0.9997          1.0009            1.0000        54.32
HnswSAQ-m32-b8 (self)                                  3_279.74    17_482.74    20_762.48       0.9998          1.0005            1.0000        54.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>


### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
