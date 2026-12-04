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
  `ef_search` 16 to 128. The wgpu and MLX rows build the same graph on the CPU
  and run the CAGRA beam search on the device, swept over `beam_width` 16 to
  128 with `max_beam_iters` at 3x the width.
- **IVF** at `nlist = sqrt(n)` (ann-search CPU, wgpu and MLX, faiss
  `IndexIVFFlat`), self-query swept over `nprobe` 4 to 32.
- **ZoomSQ8** (experimental, one byte per dimension): IVF-ZoomSQ8 at the IVF
  settings, and HNSW-ZoomSQ8 at the HNSW settings with its codes on
  `nlist = sqrt(n)` cells, once on the float query and once on the query
  rounded to `i16` (`zoom_sq8_i16`). Its distances are the codec's estimate,
  but recall is still scored against the exact ground truth.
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

One panel per index family. Colour and marker are the backend (CPU, wgpu, MLX,
grey for the other libraries), line style the variant within a panel. The MLX
exhaustive floor is off this scale; it is in the table.

| Method | Library | Peak (MiB) | Total (s) @ 0.90 | Total (s) @ 0.95 | Total (s) @ 0.99 |
|---|---|---:|---:|---:|---:|
| ivf | **ann_search_mlx** | 5,202 | 3.1 | 4.6 | 4.6 |
| ivf | **ann_search_gpu** | 4,542 | 5.4 | 8.8 | 8.8 |
| nndescent_graph | **ann_search_gpu** | 13,944 | 6.7 | 6.7 | 15.1 |
| nndescent_graph | **ann_search_mlx** | 10,380 | 6.8 | 6.8 | 12.6 |
| ivf_zoom_sq8 | **ann_search** | 1,271 | 7.0 | 7.8 | n/a |
| nndescent | **ann_search_gpu** | 14,048 | 7.9 | 7.9 | 17.7 |
| ivf | **ann_search** | 2,132 | 8.7 | 10.6 | 10.6 |
| nndescent | **ann_search_mlx** | 11,081 | 9.0 | 9.0 | 17.7 |
| pipnn | **ann_search_mlx** | 4,118 | 11.6 | 12.0 | 13.1 |
| pipnn | **ann_search_gpu** | 8,471 | 12.1 | 12.2 | 13.2 |
| pipnn | **ann_search** | 2,768 | 13.7 | 15.2 | 19.1 |
| nndescent_graph | **ann_search** | 4,673 | 14.9 | 14.9 | 14.9 |
| nndescent | **ann_search** | 8,609 | 18.4 | 18.4 | 18.4 |
| nndescent | pynndescent | 7,136 | 26.5 | 26.5 | 35.7 |
| hnsw | **ann_search** | 1,875 | 39.8 | 44.6 | 70.7 |
| hnsw_zoom_sq8 | **ann_search** | 1,756 | 40.8 | 52.7 | n/a |
| hnsw_zoom_sq8_i16 | **ann_search** | 1,760 | 44.0 | 53.4 | n/a |
| ivf | faiss | 3,168 | 54.3 | 72.5 | 114.1 |
| hnsw | hnswlib | 2,280 | 55.9 | 63.0 | 98.2 |
| exhaustive | **ann_search_mlx** | 6,013 | 1923.2 | 1923.2 | 1923.2 |

### Caveats

- `ann_search_gpu` and `ann_search_mlx` run on the M1 Max's integrated GPU.
  Memory is unified, so their peak includes the device buffers.
- One timed run per point. Read small gaps as ties.

---

### Runtime info

*ann-search-rs 0.14.0 (commit py-v0.7.2-7-g53cf218-dirty), run on 2026-12-03 on Apple M1 Max. Runs span commits py-v0.7.2-41-ge6c4935-dirty, py-v0.7.2-7-g53cf218-dirty. Compared against annoy 1.17.3, faiss-cpu 1.16.0, hnswlib 0.8.0, pynndescent 0.8.0, usearch 2.26.6.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
