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
| annoy | **ann_search** | 1.6 | 942 | 943 | 23,264 | 23,264 | 11,254 |
| annoy | annoy | 4.4 | 436 | 435 | 10,482 | 6,325 | 3,577 |
| cagra | **ann_search_mlx** | 4.6 | 757 | 734 | 197,295 | 197,295 | 180,236 |
| cagra | **ann_search_gpu** | 6.4 | 1,609 | 1,510 | 168,665 | 168,665 | 142,978 |
| exhaustive | **ann_search_mlx** | 0.0 | 584 | 601 | 67,198 | 67,198 | 67,198 |
| exhaustive | **ann_search** | 0.0 | 404 | 404 | 17,778 | 17,778 | 17,778 |
| exhaustive | **ann_search_gpu** | 0.0 | 398 | 1,127 | 14,149 | 14,149 | 14,149 |
| exhaustive | faiss | 0.0 | 359 | 359 | 13,222 | 13,222 | 13,222 |
| hnsw | glass_sq8 | 3.0 | 246 | 246 | 519,625 | 338,003 | 130,751 |
| hnsw | **ann_search_sq8** | 1.2 | 422 | 422 | 335,888 | 220,663 | 141,250 |
| hnsw | faiss_sq8 | 3.2 | 233 | 233 | 191,526 | 127,965 | n/a |
| hnsw | faiss | 3.7 | 368 | 368 | 118,094 | 77,908 | 49,324 |
| hnsw | **ann_search** | 3.5 | 413 | 414 | 104,140 | 74,124 | 47,645 |
| hnsw | usearch | 6.8 | 375 | 375 | 52,873 | 39,405 | 26,659 |
| hnsw | hnswlib | 8.3 | 372 | 372 | 45,344 | 32,688 | 22,684 |
| ivf | **ann_search_mlx** | 0.3 | 1,473 | 939 | 438,787 | 438,787 | 255,212 |
| ivf | **ann_search_gpu** | 0.4 | 1,677 | 1,473 | 279,391 | 279,391 | 172,866 |
| ivf | **ann_search** | 0.3 | 622 | 622 | 154,195 | 154,195 | 127,619 |
| ivf | faiss | 0.5 | 438 | 438 | 37,239 | 19,271 | 19,271 |
| nndescent | pynndescent | 1.5 | 830 | 830 | 168,565 | 114,978 | 94,472 |
| nndescent | **ann_search** | 1.9 | 853 | 440 | 102,685 | 102,685 | 63,484 |
| pipnn | **ann_search_mlx** | 0.5 | 807 | 888 | 155,021 | 155,021 | 134,376 |
| pipnn | **ann_search_gpu** | 0.5 | 1,144 | 1,694 | 134,222 | 134,222 | 125,992 |
| pipnn | **ann_search** | 0.5 | 609 | 609 | 88,158 | 65,590 | 44,080 |

### Fashion-MNIST, 1 thread

The ann-benchmarks convention.

![](figures/comparison_fashion-mnist-784-euclidean_t1.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.90 | QPS @ 0.95 | QPS @ 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 5.4 | 930 | 930 | 4,711 | 4,711 | 2,305 |
| annoy | annoy | 17.7 | 409 | 409 | 1,451 | 782 | 443 |
| cagra | **ann_search_mlx** | 4.6 | 746 | 722 | 195,963 | 195,963 | 189,253 |
| cagra | **ann_search_gpu** | 6.2 | 1,601 | 1,493 | 193,815 | 193,815 | 149,222 |
| exhaustive | **ann_search_mlx** | 0.0 | 584 | 601 | 66,495 | 66,495 | 66,495 |
| exhaustive | **ann_search_gpu** | 0.0 | 398 | 1,128 | 14,477 | 14,477 | 14,477 |
| exhaustive | faiss | 0.0 | 359 | 359 | 8,910 | 8,910 | 8,910 |
| exhaustive | **ann_search** | 0.0 | 404 | 407 | 5,220 | 5,220 | 5,220 |
| hnsw | glass_sq8 | 18.8 | 245 | 245 | 77,392 | 50,892 | 19,084 |
| hnsw | **ann_search_sq8** | 9.6 | 419 | 419 | 41,669 | 30,160 | 22,135 |
| hnsw | faiss | 16.6 | 367 | 367 | 26,963 | 17,699 | 10,843 |
| hnsw | faiss_sq8 | 18.9 | 232 | 232 | 25,596 | 17,514 | n/a |
| hnsw | **ann_search** | 16.5 | 412 | 412 | 25,515 | 17,141 | 10,919 |
| hnsw | usearch | 52.8 | 374 | 374 | 7,278 | 5,166 | 3,428 |
| hnsw | hnswlib | 66.6 | 371 | 371 | 5,729 | 4,088 | 2,749 |
| ivf | **ann_search_mlx** | 0.2 | 1,473 | 939 | 361,593 | 361,593 | 254,778 |
| ivf | **ann_search_gpu** | 0.4 | 1,677 | 1,473 | 287,284 | 287,284 | 177,050 |
| ivf | **ann_search** | 0.4 | 598 | 598 | 37,203 | 37,203 | 32,019 |
| ivf | faiss | 0.6 | 434 | 434 | 12,742 | 6,592 | 6,592 |
| nndescent | pynndescent | 8.2 | 789 | 789 | 36,090 | 25,222 | 19,525 |
| nndescent | **ann_search** | 10.0 | 933 | 454 | 24,577 | 24,577 | 15,097 |
| pipnn | **ann_search** | 2.3 | 578 | 578 | 21,046 | 14,950 | 10,048 |

### SIFT, 10 threads

![](figures/comparison_sift-128-euclidean_t10.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.90 | QPS @ 0.95 | QPS @ 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 6.8 | 2,787 | 2,788 | 12,209 | 7,023 | 3,355 |
| annoy | annoy | 18.6 | 2,000 | 2,003 | 8,086 | 4,783 | 1,414 |
| cagra | **ann_search_mlx** | 13.0 | 4,342 | 2,686 | 325,336 | 210,152 | 60,129 |
| cagra | **ann_search_gpu** | 18.0 | 6,137 | 6,004 | 240,524 | 166,468 | 50,056 |
| exhaustive | **ann_search_mlx** | 0.1 | 1,596 | 1,977 | 11,514 | 11,514 | 11,514 |
| exhaustive | **ann_search_gpu** | 0.1 | 1,099 | 3,068 | 5,166 | 5,166 | 5,166 |
| exhaustive | **ann_search** | 0.1 | 1,099 | 1,100 | 3,529 | 3,529 | 3,529 |
| exhaustive | faiss | 0.0 | 977 | 977 | 1,002 | 1,002 | 1,002 |
| hnsw | glass_sq8 | 17.6 | 962 | 962 | 270,868 | 81,362 | n/a |
| hnsw | **ann_search_sq8** | 23.3 | 1,304 | 948 | 196,488 | 110,219 | n/a |
| hnsw | faiss_sq8 | 40.6 | 783 | 784 | 108,867 | 58,949 | n/a |
| hnsw | **ann_search** | 42.9 | 1,245 | 1,246 | 86,892 | 48,828 | 27,117 |
| hnsw | faiss | 46.7 | 1,151 | 1,151 | 83,230 | 45,641 | 23,874 |
| hnsw | hnswlib | 78.0 | 1,261 | 1,261 | 42,752 | 24,903 | 14,077 |
| hnsw | usearch | 101.2 | 1,237 | 1,236 | 32,266 | 18,296 | 10,240 |
| ivf | **ann_search_mlx** | 0.6 | 4,996 | 2,223 | 221,133 | 126,486 | 66,088 |
| ivf | **ann_search_gpu** | 0.9 | 4,427 | 3,919 | 130,164 | 66,845 | 31,447 |
| ivf | **ann_search** | 0.7 | 1,163 | 1,164 | 76,921 | 59,605 | 41,358 |
| ivf | faiss | 8.6 | 1,342 | 1,342 | 14,041 | 7,182 | 3,670 |
| nndescent | **ann_search** | 19.6 | 3,521 | 2,745 | 195,265 | 135,983 | 42,484 |
| nndescent | pynndescent | 14.1 | 2,711 | 2,711 | 179,836 | 125,581 | 56,661 |
| pipnn | **ann_search_mlx** | 4.7 | 2,284 | 2,527 | 311,395 | 199,532 | 104,031 |
| pipnn | **ann_search_gpu** | 4.5 | 3,437 | 5,160 | 240,534 | 154,696 | 86,901 |
| pipnn | **ann_search** | 4.7 | 2,031 | 2,031 | 87,204 | 50,684 | 28,709 |

### GloVe, 10 threads

![](figures/comparison_glove-100-angular_t10.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.70 | QPS @ 0.80 | QPS @ 0.90 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 10.6 | 2,426 | 2,426 | 7,046 | 3,110 | 1,677 |
| annoy | annoy | 26.3 | 2,525 | 2,504 | 4,007 | 1,796 | 954 |
| cagra | **ann_search_mlx** | 17.5 | 4,877 | 2,374 | 157,287 | 90,128 | n/a |
| cagra | **ann_search_gpu** | 21.5 | 6,725 | 5,865 | 143,760 | 83,394 | n/a |
| exhaustive | **ann_search_mlx** | 0.1 | 1,468 | 1,919 | 6,154 | 6,154 | 6,154 |
| exhaustive | **ann_search_gpu** | 0.1 | 1,020 | 3,296 | 5,922 | 5,922 | 5,922 |
| exhaustive | faiss | 0.1 | 1,364 | 1,364 | 3,888 | 3,888 | 3,888 |
| exhaustive | **ann_search** | 0.1 | 1,021 | 1,021 | 2,990 | 2,990 | 2,990 |
| hnsw | **ann_search_sq8** | 51.2 | 1,232 | 906 | 110,381 | 35,991 | 10,018 |
| hnsw | glass_sq8 | 27.8 | 1,464 | 1,464 | 92,203 | 62,208 | 17,845 |
| hnsw | **ann_search** | 73.1 | 1,195 | 1,196 | 71,277 | 39,701 | 12,561 |
| hnsw | faiss | 66.0 | 1,573 | 1,573 | 64,921 | 20,851 | 5,276 |
| hnsw | usearch | 149.8 | 1,243 | 1,243 | 28,398 | 9,254 | 2,650 |
| hnsw | hnswlib | 109.7 | 1,239 | 1,238 | 23,973 | 13,648 | 4,048 |
| hnsw | faiss_sq8 | 116.5 | 1,235 | 1,235 | 23,663 | 13,180 | 3,530 |
| ivf | **ann_search_mlx** | 0.6 | 4,589 | 2,047 | 405,507 | 243,814 | 69,903 |
| ivf | **ann_search_gpu** | 0.9 | 4,068 | 3,591 | 265,083 | 138,086 | 33,239 |
| ivf | **ann_search** | 0.9 | 1,078 | 1,079 | 103,474 | 77,405 | 33,365 |
| ivf | faiss | 6.3 | 1,705 | 1,705 | 29,724 | 15,467 | 4,066 |
| nndescent | pynndescent | 24.8 | 3,490 | 3,490 | 111,076 | 73,508 | 32,470 |
| nndescent | **ann_search** | 32.2 | 3,648 | 3,036 | 96,550 | 49,052 | 21,070 |
| pipnn | **ann_search_mlx** | 6.2 | 2,415 | 2,495 | 139,974 | 74,643 | n/a |
| pipnn | **ann_search_gpu** | 5.8 | 3,852 | 4,768 | 129,857 | 71,601 | n/a |
| pipnn | **ann_search** | 5.8 | 2,009 | 2,010 | 48,269 | 25,829 | 7,288 |

---

### Runtime info

*ann-search-rs 0.14.0 (commit py-v0.7.2-9-gd88a2a0), run on 2026-12-03 on Apple M1 Max. Runs span commits py-v0.7.2-20-g14eab34, py-v0.7.2-9-gd88a2a0. Compared against annoy 1.17.3, faiss-cpu 1.16.0, hnswlib 0.8.0, pynndescent 0.8.0, usearch 2.26.6.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
