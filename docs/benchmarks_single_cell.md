## Self-kNN on single-cell PCA

What this crate was written for: you have a PCA embedding of a few million
cells and need its kNN graph for clustering, UMAP and friends, as fast as
possible. So the clock covers the whole job, build plus every cell queried
against all cells, and the question is how long it takes to reach a given
recall.

Run via the Python bindings (from `benchmarks/`):

```bash
uv run selfknn.py run --threads 10
uv run selfknn.py summarise
```

### Data

The first 32 principal components of one plate of Tahoe-100M: 2,857,393
cells, Euclidean. Real data, so the cluster structure and density variation are
what a pipeline actually sees, not a synthetic stand-in.

The file `tahoe-pca-32-euclidean.hdf5` (349 MB) carries the PCs as `train`,
plus exact ground truth for 10,000 randomly drawn cells (`test_ids`): their
100 nearest neighbours by squared Euclidean distance against all cells, self
included, computed in float64. `selfknn.py` downloads it on first use.

### Setup

- **k = 15**, the usual single-cell default. Recall@15 is the overlap of
  neighbour ids on the 10,000 ground-truth rows of the self-kNN graph, self
  included.
- **NN-Descent** rows are the graph the build converged on, read back without
  a search pass (`extract_knn`), at graph degree 15 and 30. That is the
  single-cell path. pynndescent runs exactly as `sc.pp.neighbors` drives it by
  default (UMAP's settings: degree 16 counting self, `n_trees = min(64, 5 +
  round(sqrt(n) / 20))`, `n_iters = round(log2(n))`), reading its build graph
  the same way, plus the same at degree 30. ann-search's CPU NN-Descent runs
  its defaults, which use the same tree count (64 at this n) and seed the graph
  by joining every leaf, as pynndescent does.
- **HNSW** at M = 16 and ef_construction = 100 (ann-search, hnswlib), self-query
  swept over `ef_search` 16 to 128.
- **PiPNN** at its defaults (R = 32, `leaf_k` = 3), self-query swept over
  `ef_search` 16 to 128.
- **IVF** at `nlist = sqrt(n)` (ann-search CPU, wgpu and MLX, faiss
  `IndexIVFFlat`), self-query swept over `nprobe` 4 to 32.
- **Exact** is the MLX exhaustive index, as the floor every approximate method
  has to beat on time.
- **Timing:** one untimed warm-up on 5,000 random points per method (imports,
  numba JIT, kernel compilation), then a single timed build and a single timed
  self-query per sweep point. Each method runs in its own process. *Peak* is
  the process's peak memory above the baseline taken after the data loaded.

### Results

The fastest build plus self-kNN, in seconds, at which each method reaches the
recall target. `n/a` means no point on its sweep got there.

![](figures/single_cell_self_knn.png)

| Method | Library | Peak (MiB) | Total (s) @ 0.90 | Total (s) @ 0.95 | Total (s) @ 0.99 |
|---|---|---:|---:|---:|---:|
| ivf | **ann_search_mlx** | 5,204 | 3.2 | 4.8 | 4.8 |
| ivf | **ann_search_gpu** | 4,543 | 6.1 | 9.5 | 9.5 |
| nndescent_graph | **ann_search_mlx** | 10,321 | 7.1 | 7.1 | 12.8 |
| nndescent_graph | **ann_search_gpu** | 14,599 | 7.6 | 7.6 | 18.0 |
| nndescent | **ann_search_gpu** | 13,886 | 8.3 | 8.3 | 18.3 |
| nndescent | **ann_search_mlx** | 9,997 | 9.2 | 9.2 | 17.7 |
| ivf | **ann_search** | 2,141 | 12.0 | 14.9 | 14.9 |
| pipnn | **ann_search** | 2,773 | 14.7 | 16.3 | 22.2 |
| nndescent_graph | **ann_search** | 4,622 | 17.1 | 17.1 | 17.1 |
| nndescent | **ann_search** | 8,871 | 26.2 | 26.2 | 26.2 |
| nndescent | pynndescent | 11,691 | 29.5 | 29.5 | 48.7 |
| hnsw | **ann_search** | 1,869 | 41.1 | 46.0 | 72.9 |
| hnsw | hnswlib | 2,283 | 55.4 | 62.3 | 97.9 |
| ivf | faiss | 3,146 | 56.9 | 75.4 | 117.3 |
| exhaustive | **ann_search_mlx** | 6,001 | 1934.3 | 1934.3 | 1934.3 |

### Caveats

- `ann_search_gpu` and `ann_search_mlx` run on the M1 Max's integrated GPU.
  Memory is unified, so their peak includes the device buffers.
- One timed run per point. Read small gaps as ties.

---

### Runtime info

*ann-search-rs 0.12.2 (commit v0.12.2-22-g50a9abd-dirty), run on 2026-11-13 on Apple M1 Max. Runs span commits py-v0.7.1-25-ga04e81b, v0.12.2-22-g50a9abd-dirty.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
