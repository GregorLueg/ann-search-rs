"""MLX estimators, present only in a source build with the ``mlx`` feature.

Experimental and Apple Silicon only. MLX drives Metal directly through mlx-c
rather than going through wgpu, and comes out faster than the `ann_search.gpu`
counterparts at the same recall; the GPU page of the docs has the numbers. The
published wheel does not carry them, since it would have to bundle mlx-c.
Build from source instead::

    brew install mlx-c
    maturin develop --release --features mlx

`ann_search.mlx_available()` says whether the build picked it up.

Same constraints as the GPU estimators: float32 only (``fit`` casts), no
persistence, no Manhattan. One more on top: MLX streams are tied to the thread
that created them, so a fitted index raises if used from any other Python
thread. Host-side work inside the MLX paths uses rayon's global pool and does
not follow `ann_search.set_num_threads`.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from beartype import beartype

from . import _ann_search as _core
from ._base import BaseAnnIndex, ExtractKnnMixin
from ._metrics import NO_MANHATTAN, resolve_metric
from ._validate import check_matrix
from .knn_graph import core_k, finish

if TYPE_CHECKING:
    from ._ann_search import _GpuHandle

if not hasattr(_core, "ExhaustiveMlx"):  # pragma: no cover - build-dependent
    raise ImportError(
        "this build of ann-search has no MLX support compiled in. Build from "
        "source with `maturin develop --release --features mlx` after "
        "`brew install mlx-c`; without mlx-c the build leaves MLX out."
    )


class _BaseMlxIndex(BaseAnnIndex):
    """Shared settings for every MLX estimator, plus the thread check."""

    _SUPPORTED_METRICS: ClassVar[frozenset[str]] = NO_MANHATTAN
    _FORCE_DTYPE: ClassVar[np.dtype | None] = np.dtype(np.float32)
    _SERIALISABLE: ClassVar[bool] = False
    # Not a `_Handle`: no save/load. `_SERIALISABLE` keeps the base off those.
    _HANDLE: ClassVar[type[_GpuHandle]]  # ty: ignore[incompatible-attribute-override]

    def fit(self, X: Any, y: Any = None) -> BaseAnnIndex:
        self._thread = threading.get_ident()
        return super().fit(X, y)

    def _fitted_handle(self) -> Any:
        # Checked here because pyo3's own guard on an unsendable class raises
        # a PanicException, a BaseException that `except Exception` misses.
        if getattr(self, "_thread", None) not in (None, threading.get_ident()):
            raise RuntimeError(
                f"{type(self).__name__} was fitted on another thread; MLX "
                "streams are tied to the thread that built them. Fit and query "
                "on the same thread."
            )
        return super()._fitted_handle()


class ExhaustiveMlxIndex(_BaseMlxIndex):
    """Brute-force exact search on MLX: its GEMM plus a Metal top-k kernel.

    Recall is 1 by construction.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``.
    """

    _HANDLE = _core.ExhaustiveMlx

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.ExhaustiveMlx.build(
            x, metric=self._core_metric, verbose=self.verbose
        )


class IvfMlxIndex(_BaseMlxIndex):
    """Inverted file on MLX: k-means, the vectors and the cell scan on device.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        nlist: Number of Voronoi cells. ``None`` defaults to ``sqrt(n)``.
        nprobe: Cells visited per query, the recall knob. ``None`` defaults to
            ``sqrt(nlist)``. Search-time: override it per call as
            ``index.kneighbors(nprobe=32)``.
        nquery: Queries per device tile. ``None`` lets the library size it.
            Search-time.
        kmeans_algorithm: ``"emeans"`` (default) or ``"lloyd"``. e-means is
            mini-batch k-means with an EMA update and fitted batch and step
            laws (Bessa et al., 2026).
        kmeans_epochs: Passes over the training sample under e-means, may be
            fractional. ``None`` defaults to 5. e-means only.
        kmeans_iters: Lloyd's only. Iterations. ``None`` defaults to 30. Every one
            runs; MLX k-means has no early stop.
        kmeans_balanced: Lloyd's only. Reseed starved centroids each iteration.
        seed: Fixes k-means initialisation.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``.
    """

    _HANDLE = _core.IvfMlx
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("nprobe", "nquery")

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        nlist: int | None = None,
        nprobe: int | None = None,
        nquery: int | None = None,
        kmeans_algorithm: str = "emeans",
        kmeans_epochs: int | float | None = None,
        kmeans_iters: int | None = None,
        kmeans_balanced: bool = False,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.nlist = nlist
        self.nprobe = nprobe
        self.nquery = nquery
        self.kmeans_algorithm = kmeans_algorithm
        self.kmeans_epochs = kmeans_epochs
        self.kmeans_iters = kmeans_iters
        self.kmeans_balanced = kmeans_balanced
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.IvfMlx.build(
            x,
            metric=self._core_metric,
            nlist=self.nlist,
            kmeans_algorithm=self.kmeans_algorithm,
            kmeans_epochs=self.kmeans_epochs,
            kmeans_iters=self.kmeans_iters,
            kmeans_balanced=self.kmeans_balanced,
            seed=self.seed,
            verbose=self.verbose,
        )


class CagraMlxIndex(ExtractKnnMixin, _BaseMlxIndex):
    """CAGRA graph on MLX: NN-Descent, the prune and the beam search on device.

    Same parameters and beam semantics as `CagraGpuIndex`, minus
    ``retain_gpu``: the MLX index is resident from the build on. External
    queries pick their entry points through a random projection forest on the
    device.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`. Not the graph degree, which is `graph_degree`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        graph_degree: Neighbours stored per node. ``None`` defaults to 30.
        build_k: Working degree before pruning. ``None`` defaults to
            ``1.5 * graph_degree``.
        max_iters: Descent iteration cap. ``None`` defaults to 15.
        n_trees: Random projection trees for the initial graph. ``None``
            defaults to ``min(5 + round(n ** 0.25), 20)``.
        delta: Convergence threshold. ``None`` defaults to 0.001.
        rho: Local-join sampling rate. ``None`` defaults to 1.0.
        refine_knn: Two-hop refinement sweeps. ``None`` defaults to 0.
        beam_width: Beam width at query time, the recall knob. Search-time.
        max_beam_iters: Iteration cap on the beam search. Search-time.
        n_entry_points: Entry points per query. Search-time.
        expand_per_iter: Beam entries expanded per iteration. Search-time.
        half_vectors: Walk the beam on an fp16 copy of the vectors and rescore
            its head in float32, so returned distances stay exact. ``True`` or
            ``False`` forces it; ``None`` makes the copy on the first query only
            if it keeps the device under 80% of its memory budget. The copy
            costs half the vector bytes again on the device. Search-time.
        seed: Fixes the seed graph and the sampling.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``.

    Note:
        The four beam parameters are all-or-nothing, exactly as on
        `CagraGpuIndex`. Leave them all ``None`` and the beam is sized from
        ``k`` (``beam_width = 2 * max(k, 16)``, ``max_beam_iters =
        3 * beam_width``). Set any one and the rest fall back to flat
        constants: 16, 48, 8 entry points and 3 expansions. If you touch one,
        set `beam_width` too.
        `half_vectors` sits outside that rule: set alone, it keeps the
        ``k``-sized beam.
    """

    _HANDLE = _core.CagraMlx
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = (
        "beam_width",
        "max_beam_iters",
        "n_entry_points",
        "expand_per_iter",
        "half_vectors",
    )

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        graph_degree: int | None = None,
        build_k: int | None = None,
        max_iters: int | None = None,
        n_trees: int | None = None,
        delta: float | None = None,
        rho: float | None = None,
        refine_knn: int | None = None,
        beam_width: int | None = None,
        max_beam_iters: int | None = None,
        n_entry_points: int | None = None,
        expand_per_iter: int | None = None,
        half_vectors: bool | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.graph_degree = graph_degree
        self.build_k = build_k
        self.max_iters = max_iters
        self.n_trees = n_trees
        self.delta = delta
        self.rho = rho
        self.refine_knn = refine_knn
        self.beam_width = beam_width
        self.max_beam_iters = max_beam_iters
        self.n_entry_points = n_entry_points
        self.expand_per_iter = expand_per_iter
        self.half_vectors = half_vectors
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.CagraMlx.build(
            x,
            metric=self._core_metric,
            k=self.graph_degree,
            build_k=self.build_k,
            max_iters=self.max_iters,
            n_trees=self.n_trees,
            delta=self.delta,
            rho=self.rho,
            refine_knn=self.refine_knn,
            seed=self.seed,
            verbose=self.verbose,
        )


class PipnnMlxIndex(_BaseMlxIndex):
    """PiPNN graph built on the CPU, beam-searched on MLX.

    The build is the CPU `PipnnIndex` build; the vectors and graph then go to
    the device and stay there. Thread affine like every MLX index: build and
    query on the same thread.

    The graph and its build parameters are those of `PipnnIndex`; the search
    is the CAGRA beam, with the same four all-or-nothing knobs and
    `half_vectors`. No `extract_knn`: PiPNN keeps no kNN graph, only the
    pruned navigational one.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        r: Maximum out-degree. The memory knob.
        alpha: RobustPrune slack on squared distances.
        leaf_k: Nearest in-leaf neighbours each point sends, both ways. The
            main build-quality knob.
        c_max: Largest leaf.
        c_min: Partition children smaller than this are merged.
        l_max: Candidate reservoir slots per node, at most 255.
        fanout: Leaders each point joins at each recursion depth.
        replicas: Independent partitions streamed into the same reservoirs.
        random_links: Random candidates added to each node's final prune.
        beam_width: Beam width at query time, the recall knob. Search-time.
        max_beam_iters: Iteration cap on the beam search. Search-time.
        n_entry_points: Entry points per query. Search-time.
        expand_per_iter: Beam entries expanded per iteration. Search-time.
        half_vectors: Walk the beam on an fp16 copy of the vectors and rescore
            its head in float32, so returned distances stay exact. ``True`` or
            ``False`` forces it; ``None`` makes the copy on the first query only
            if it keeps the device under 80% of its memory budget. Search-time.
        seed: Fixes the partition and so the graph.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``.

    Note:
        The beam knobs follow the `CagraGpuIndex` rule: leave all four
        ``None`` and the beam is sized from ``k``; set any one and the rest
        fall back to flat constants. If you touch one, set `beam_width` too.
    """

    _HANDLE = _core.PipnnMlx
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = (
        "beam_width",
        "max_beam_iters",
        "n_entry_points",
        "expand_per_iter",
        "half_vectors",
    )

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        r: int = 32,
        alpha: float = 1.2,
        leaf_k: int = 3,
        c_max: int = 512,
        c_min: int = 128,
        l_max: int = 64,
        fanout: Sequence[int] = (8, 2),
        replicas: int = 1,
        random_links: int = 4,
        beam_width: int | None = None,
        max_beam_iters: int | None = None,
        n_entry_points: int | None = None,
        expand_per_iter: int | None = None,
        half_vectors: bool | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.r = r
        self.alpha = alpha
        self.leaf_k = leaf_k
        self.c_max = c_max
        self.c_min = c_min
        self.l_max = l_max
        self.fanout = fanout
        self.replicas = replicas
        self.random_links = random_links
        self.beam_width = beam_width
        self.max_beam_iters = max_beam_iters
        self.n_entry_points = n_entry_points
        self.expand_per_iter = expand_per_iter
        self.half_vectors = half_vectors
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.PipnnMlx.build(
            x,
            metric=self._core_metric,
            r=self.r,
            alpha=self.alpha,
            leaf_k=self.leaf_k,
            c_max=self.c_max,
            c_min=self.c_min,
            l_max=self.l_max,
            fanout=list(self.fanout),
            replicas=self.replicas,
            random_links=self.random_links,
            seed=self.seed,
            verbose=self.verbose,
        )


@beartype
def knn_graph_nndescent_mlx(
    X: Any,
    n_neighbors: int = 15,
    *,
    metric: str = "euclidean",
    include_self: bool = True,
    return_distance: bool = True,
    build_k: int | None = None,
    max_iters: int | None = None,
    n_trees: int | None = None,
    delta: float | None = None,
    rho: float | None = None,
    refine_knn: int | None = None,
    seed: int = 42,
    verbose: int = 0,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Self-kNN graph by NN-Descent on MLX, without building an index.

    The graph-only counterpart of `CagraMlxIndex`: no CAGRA prune, and
    nothing is kept on the device, so unlike the estimators there is no
    thread to stay on afterwards.

    Args:
        X: Samples by features. Cast to float32.
        n_neighbors: Row length, the self-edge included when `include_self`
            is set, matching `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        include_self: Whether row ``i`` starts with ``i`` at distance zero.
        return_distance: Whether to return distances alongside indices.
        build_k: Working degree the descent keeps. ``None`` defaults to
            ``1.5 * k``.
        max_iters: Descent iteration cap. ``None`` defaults to 15.
        n_trees: Random projection trees seeding the graph. ``None`` sizes
            the forest from ``n``.
        delta: Convergence threshold. ``None`` defaults to 0.001.
        rho: Local-join sampling rate. ``None`` defaults to 1.0, no sampling.
        refine_knn: Two-hop refinement sweeps. ``None`` defaults to 0.
        seed: Fixes the seed graph and the sampling.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``.

    Returns:
        ``(distances, indices)`` of shape ``(n, n_neighbors)``, or just
        ``indices`` when `return_distance` is False.
    """
    core_metric, sqrt = resolve_metric(metric, NO_MANHATTAN)
    out = _core.knn_graph_nndescent_mlx(
        check_matrix(X, dtype=np.dtype(np.float32)),
        metric=core_metric,
        k=core_k(n_neighbors, include_self),
        include_self=include_self,
        return_distance=return_distance,
        build_k=build_k,
        max_iters=max_iters,
        n_trees=n_trees,
        delta=delta,
        rho=rho,
        refine_knn=refine_knn,
        seed=seed,
        verbose=verbose,
    )
    return finish(out, sqrt)
