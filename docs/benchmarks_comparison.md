## Comparison against other libraries

How does ann-search stack up against what people reach for in Python? We run
the [ann-benchmarks](https://ann-benchmarks.com) protocol on three of its
datasets and compare every library at **equal recall**, not at equal settings.
Two libraries with the same `ef_search` land at different recall, so "faster at
the same parameters" says little. Each library builds once, its search knob is
swept, and the tables give the best queries per second (QPS) it reaches at
recall@10 of 0.90, 0.95 and 0.99. GloVe is hard enough that most indices
never reach 0.95 there, so its targets are 0.70, 0.80 and 0.90.

Run via the Python bindings (from `benchmarks/`):

```bash
uv run bench.py run --dataset fashion-mnist-784-euclidean --threads 10
uv run bench.py run --dataset fashion-mnist-784-euclidean --threads 1
uv run bench.py run --dataset sift-128-euclidean --threads 10
uv run bench.py run --dataset glove-100-angular --threads 10
uv run bench.py summarise
```

### Setup

- **Datasets:** Fashion-MNIST (60,000 x 784, Euclidean), SIFT (1,000,000 x
  128, Euclidean) and GloVe (1,183,514 x 100, cosine). 10,000 held-out queries
  each, k = 10, ground truth from the HDF5 files. Recall is the overlap of
  neighbour ids.
- **Matched builds:** HNSW at M = 16 and ef_construction = 200 (ann-search,
  hnswlib, faiss `IndexHNSWFlat`, usearch at `f32`); the same graph on uniform
  8-bit codes (ann-search `HnswSq8uIndex`, faiss `IndexHNSWSQ` with
  `QT_8bit_uniform`, glass HNSW at `R = 32`, `L = 200` with `SQ8U` and no
  refine step), all building on the codes. glass has no macOS wheel, so it is
  built from source (commit `d2296ec`) with `benchmarks/glass_macos.py` and runs its NEON
  kernels, not the AVX-512 ones it is tuned for; Annoy at 50 trees (ann-search, annoy);
  NN-Descent graphs of degree 30 (ann-search, pynndescent); IVF at
  `nlist = sqrt(n)` (ann-search, faiss `IndexIVFFlat`), each with its own
  default training: 30 k-means iterations here, 10 in faiss, which is most of
  the gap in IVF build time; exact search as the baseline (ann-search, faiss `IndexFlat`); PiPNN at
  its defaults (R = 32, `leaf_k` = 3), ann-search only, built on the CPU for
  all three backends.
- **Swept at query time:** `ef_search` 10 to 640 (NN-Descent to 2,560);
  Annoy `search_k` 500 to 250,000; `nprobe` 2 to 128; pynndescent `epsilon`
  0 to 0.5; CAGRA and the device PiPNN `beam_width` 16 to 256, with
  `max_beam_iters` at 3x the width.
- **Timing:** one build, then per sweep point an untimed 100-query warm-up and
  the median of three timed calls over all 10,000 queries. pynndescent's
  `prepare()` counts towards its build, and its numba JIT is warmed beforehand.
  Its batch queries run in parallel (`parallel_batch_queries`, off by default)
  whenever more than one thread is allowed.
- **Memory:** every library and method runs in its own process, measured as
  the kernel's `phys_footprint` (what Activity Monitor shows; RSS on Linux).
  *Build peak* is the peak above the baseline before the training data was
  loaded, so it includes the input data. *Index* is what stays once the
  caller's copy of the data is freed and one 100-query batch has run, so
  buffers an index allocates on first use count too: an index that copies the
  vectors and one that keeps a reference both count them once. Freed memory the allocator
  holds on to still counts, as it does for any process that built the index.
- **Threads:** pinned through each library's own argument plus
  `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS` and friends. annoy's Python API
  queries one vector at a time, so its multi-threaded rows split the queries
  over a thread pool.

### Caveats

- The bindings build with the `accelerate` feature, so on macOS exact search
  runs through Apple Accelerate. The other docs here run on faer.
- `ann_search_gpu` rows are the wgpu indices (exhaustive, IVF, CAGRA, PiPNN) on the
  M1 Max's integrated GPU. Not apples to apples: they sit next to CPU
  libraries because wgpu runs on Metal, Vulkan and DX12, so no NVIDIA card is
  needed. Thread counts don't apply to them, so the 1-thread run leaves them
  out. Memory is unified here, so their footprint includes the device
  buffers.
- `ann_search_mlx` rows are the same four indices on the experimental MLX
  backend, which drives Metal directly. Apple Silicon only, and the binding has
  to be built with the `mlx` feature and mlx-c installed (`brew install
  mlx-c`); without it those entries fail to build. Same thread and memory
  caveats as the wgpu rows.
- Builds are a single run each. Read small gaps as ties.
- "Best QPS at or above a target" depends on where the sweep grid steps fall.
  A library whose grid point lands at 0.909 counts at 0.90; one that lands at
  0.896 has to take the next, much slower, point. The figures show the whole
  curve; check them before quoting a ratio from the tables.
- Fashion-MNIST and SIFT hold integers from 0 to 255, so uniform 8-bit codes
  are close to lossless on them and the SQ8 rows look better than they will on
  real embeddings. GloVe is the honest test.

## Table of Contents

- [Fashion-MNIST, 10 threads](#fashion-mnist-10-threads)
- [Fashion-MNIST, 1 thread](#fashion-mnist-1-thread)
- [SIFT, 10 threads](#sift-10-threads)
- [GloVe, 10 threads](#glove-10-threads)

### Fashion-MNIST, 10 threads

![](figures/comparison_fashion-mnist-784-euclidean_t10.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.90 | QPS @ 0.95 | QPS @ 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 1.5 | 942 | 942 | 23,989 | 23,989 | 11,857 |
| annoy | annoy | 4.4 | 434 | 433 | 10,438 | 6,113 | 3,439 |
| cagra | **ann_search_mlx** | 4.5 | 759 | 735 | 202,595 | 202,595 | 185,967 |
| cagra | **ann_search_gpu** | 6.2 | 1,608 | 1,508 | 166,506 | 166,506 | 148,691 |
| exhaustive | **ann_search_mlx** | 0.0 | 584 | 602 | 70,291 | 70,291 | 70,291 |
| exhaustive | **ann_search** | 0.0 | 404 | 404 | 17,483 | 17,483 | 17,483 |
| exhaustive | **ann_search_gpu** | 0.0 | 404 | 1,128 | 14,497 | 14,497 | 14,497 |
| exhaustive | faiss | 0.0 | 359 | 359 | 13,460 | 13,460 | 13,460 |
| hnsw | **ann_search_sq8** | 0.8 | 423 | 423 | 508,743 | 388,376 | 253,082 |
| hnsw | glass_sq8 | 3.1 | 246 | 246 | 496,545 | 326,197 | 125,733 |
| hnsw | faiss_sq8 | 3.3 | 233 | 233 | 176,450 | 118,886 | n/a |
| hnsw | faiss | 3.5 | 368 | 368 | 120,461 | 79,247 | 49,816 |
| hnsw | **ann_search** | 3.4 | 413 | 413 | 114,003 | 76,013 | 48,654 |
| hnsw | usearch | 6.5 | 374 | 374 | 54,941 | 41,184 | 27,473 |
| hnsw | hnswlib | 8.0 | 372 | 372 | 48,632 | 34,787 | 23,456 |
| ivf | **ann_search_mlx** | 0.2 | 1,473 | 939 | 437,130 | 437,130 | 258,712 |
| ivf | **ann_search_gpu** | 0.4 | 1,677 | 1,473 | 286,735 | 286,735 | 178,178 |
| ivf | **ann_search** | 0.3 | 625 | 625 | 166,403 | 166,403 | 132,686 |
| ivf | faiss | 0.5 | 443 | 443 | 35,462 | 17,659 | 17,659 |
| nndescent | pynndescent | 1.6 | 827 | 827 | 151,329 | 111,229 | 88,532 |
| nndescent | **ann_search** | 1.9 | 704 | 443 | 101,749 | 101,749 | 66,745 |
| pipnn | **ann_search_mlx** | 0.5 | 803 | 612 | 149,874 | 149,874 | 140,514 |
| pipnn | **ann_search_gpu** | 0.6 | 1,149 | 1,699 | 134,301 | 134,301 | 125,869 |
| pipnn | **ann_search** | 0.5 | 608 | 608 | 83,978 | 62,628 | 41,304 |

### Fashion-MNIST, 1 thread

The ann-benchmarks convention.

![](figures/comparison_fashion-mnist-784-euclidean_t1.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.90 | QPS @ 0.95 | QPS @ 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 5.7 | 928 | 928 | 4,531 | 4,531 | 2,215 |
| annoy | annoy | 17.8 | 409 | 409 | 1,445 | 791 | 435 |
| cagra | **ann_search_mlx** | 4.9 | 809 | 723 | 195,175 | 195,175 | 179,706 |
| cagra | **ann_search_gpu** | 6.7 | 1,601 | 1,496 | 177,837 | 177,837 | 140,000 |
| exhaustive | **ann_search_mlx** | 0.0 | 584 | 601 | 55,748 | 55,748 | 55,748 |
| exhaustive | **ann_search_gpu** | 0.0 | 404 | 1,127 | 13,999 | 13,999 | 13,999 |
| exhaustive | faiss | 0.0 | 359 | 359 | 8,870 | 8,870 | 8,870 |
| exhaustive | **ann_search** | 0.0 | 404 | 405 | 5,170 | 5,170 | 5,170 |
| hnsw | **ann_search_sq8** | 6.2 | 420 | 420 | 80,966 | 54,680 | 34,719 |
| hnsw | glass_sq8 | 21.1 | 245 | 245 | 72,024 | 47,512 | 17,479 |
| hnsw | faiss | 16.8 | 367 | 367 | 26,806 | 17,576 | 10,802 |
| hnsw | faiss_sq8 | 19.2 | 232 | 232 | 25,039 | 17,205 | n/a |
| hnsw | **ann_search** | 17.0 | 412 | 413 | 24,805 | 16,586 | 10,509 |
| hnsw | usearch | 53.3 | 374 | 374 | 7,223 | 5,137 | 3,412 |
| hnsw | hnswlib | 68.1 | 371 | 371 | 5,704 | 4,070 | 2,736 |
| ivf | **ann_search_mlx** | 0.2 | 1,474 | 939 | 375,125 | 375,125 | 244,329 |
| ivf | **ann_search_gpu** | 0.5 | 1,677 | 1,474 | 282,174 | 282,174 | 171,454 |
| ivf | **ann_search** | 0.4 | 598 | 598 | 36,570 | 36,570 | 31,899 |
| ivf | faiss | 0.6 | 502 | 502 | 12,695 | 6,568 | 6,568 |
| nndescent | pynndescent | 8.2 | 782 | 782 | 35,762 | 25,020 | 19,343 |
| nndescent | **ann_search** | 10.0 | 936 | 460 | 23,881 | 23,881 | 14,673 |
| pipnn | **ann_search_gpu** | 2.4 | 1,121 | 1,673 | 137,908 | 137,908 | 118,703 |
| pipnn | **ann_search_mlx** | 2.3 | 776 | 857 | 136,657 | 136,657 | 114,826 |
| pipnn | **ann_search** | 2.3 | 576 | 576 | 20,948 | 14,987 | 10,002 |

### SIFT, 10 threads

![](figures/comparison_sift-128-euclidean_t10.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.90 | QPS @ 0.95 | QPS @ 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 7.1 | 2,787 | 2,787 | 11,788 | 6,812 | 3,245 |
| annoy | annoy | 18.9 | 2,007 | 2,011 | 7,992 | 4,755 | 1,400 |
| cagra | **ann_search_mlx** | 13.2 | 4,341 | 2,685 | 314,380 | 206,465 | 58,753 |
| cagra | **ann_search_gpu** | 18.1 | 6,132 | 5,955 | 233,573 | 161,627 | 49,356 |
| exhaustive | **ann_search_mlx** | 0.1 | 1,596 | 1,977 | 11,387 | 11,387 | 11,387 |
| exhaustive | **ann_search_gpu** | 0.1 | 1,099 | 3,069 | 5,051 | 5,051 | 5,051 |
| exhaustive | **ann_search** | 0.1 | 1,099 | 1,100 | 3,471 | 3,471 | 3,471 |
| exhaustive | faiss | 0.0 | 977 | 977 | 1,021 | 1,021 | 1,021 |
| hnsw | **ann_search_sq8** | 16.5 | 1,437 | 1,437 | 308,708 | 173,509 | n/a |
| hnsw | glass_sq8 | 18.1 | 962 | 962 | 259,404 | 76,566 | n/a |
| hnsw | faiss_sq8 | 41.2 | 780 | 780 | 105,632 | 59,014 | n/a |
| hnsw | **ann_search** | 44.2 | 1,245 | 1,246 | 86,412 | 48,860 | 27,159 |
| hnsw | faiss | 47.9 | 1,149 | 1,149 | 81,893 | 44,962 | 23,492 |
| hnsw | hnswlib | 79.3 | 1,262 | 1,261 | 41,372 | 24,512 | 13,887 |
| hnsw | usearch | 102.7 | 1,237 | 1,236 | 32,240 | 17,838 | 10,001 |
| ivf | **ann_search_mlx** | 0.6 | 4,995 | 2,223 | 229,461 | 124,981 | 64,826 |
| ivf | **ann_search_gpu** | 0.9 | 4,431 | 3,922 | 127,103 | 66,686 | 31,200 |
| ivf | **ann_search** | 1.1 | 1,163 | 1,163 | 72,661 | 60,713 | 49,317 |
| ivf | faiss | 8.9 | 1,345 | 1,345 | 13,657 | 7,045 | 3,615 |
| nndescent | **ann_search** | 19.9 | 3,311 | 2,851 | 188,667 | 133,279 | 41,217 |
| nndescent | pynndescent | 16.1 | 2,715 | 2,716 | 154,077 | 119,336 | 52,375 |
| pipnn | **ann_search_mlx** | 4.6 | 2,298 | 2,541 | 320,619 | 193,780 | 101,477 |
| pipnn | **ann_search_gpu** | 4.7 | 3,437 | 5,160 | 228,222 | 145,254 | 81,507 |
| pipnn | **ann_search** | 4.6 | 2,046 | 2,047 | 85,877 | 48,291 | 28,297 |

### GloVe, 10 threads

![](figures/comparison_glove-100-angular_t10.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.70 | QPS @ 0.80 | QPS @ 0.90 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 10.5 | 2,422 | 2,422 | 6,793 | 3,052 | 1,655 |
| annoy | annoy | 25.2 | 2,540 | 2,520 | 3,806 | 1,729 | 941 |
| cagra | **ann_search_mlx** | 17.9 | 4,866 | 2,843 | 154,661 | 88,288 | n/a |
| cagra | **ann_search_gpu** | 21.9 | 6,718 | 5,864 | 140,950 | 81,371 | n/a |
| exhaustive | **ann_search_mlx** | 0.1 | 1,469 | 1,920 | 6,127 | 6,127 | 6,127 |
| exhaustive | **ann_search_gpu** | 0.1 | 1,021 | 3,295 | 5,867 | 5,867 | 5,867 |
| exhaustive | faiss | 0.1 | 1,364 | 1,364 | 3,861 | 3,861 | 3,861 |
| exhaustive | **ann_search** | 0.1 | 1,022 | 1,022 | 2,825 | 2,825 | 2,825 |
| hnsw | **ann_search_sq8** | 35.9 | 1,231 | 943 | 183,654 | 58,808 | 17,024 |
| hnsw | glass_sq8 | 26.1 | 1,463 | 1,463 | 128,035 | 69,200 | n/a |
| hnsw | **ann_search** | 75.6 | 1,195 | 1,196 | 68,985 | 40,656 | 12,358 |
| hnsw | faiss | 67.6 | 1,573 | 1,573 | 67,867 | 19,887 | 5,188 |
| hnsw | hnswlib | 110.8 | 1,238 | 1,238 | 39,406 | 13,480 | 3,991 |
| hnsw | usearch | 154.2 | 1,243 | 1,243 | 26,520 | 8,644 | 2,546 |
| hnsw | faiss_sq8 | 121.0 | 1,235 | 1,235 | 23,071 | 12,673 | 3,473 |
| ivf | **ann_search_mlx** | 0.6 | 4,589 | 2,047 | 394,186 | 251,212 | 69,187 |
| ivf | **ann_search_gpu** | 0.9 | 4,067 | 3,590 | 259,756 | 135,882 | 32,833 |
| ivf | **ann_search** | 0.8 | 1,078 | 1,078 | 111,887 | 83,992 | 52,085 |
| ivf | faiss | 6.2 | 1,707 | 1,707 | 30,446 | 15,808 | 4,280 |
| nndescent | pynndescent | 25.6 | 3,447 | 3,447 | 107,679 | 73,318 | 32,554 |
| nndescent | **ann_search** | 32.3 | 3,657 | 3,038 | 93,649 | 46,536 | 20,339 |
| pipnn | **ann_search_mlx** | 5.9 | 2,413 | 2,572 | 138,309 | 76,847 | n/a |
| pipnn | **ann_search_gpu** | 5.8 | 3,876 | 4,792 | 126,520 | 71,517 | n/a |
| pipnn | **ann_search** | 5.6 | 2,007 | 2,008 | 45,766 | 26,085 | 7,381 |

---

### Runtime info

*ann-search-rs 0.14.0 (commit v0.14.0-3-g3c737f8), run on 2026-12-05 on Apple M1 Max. Compared against annoy 1.17.3, faiss-cpu 1.16.0, hnswlib 0.8.0, pynndescent 0.8.0, usearch 2.26.6.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
