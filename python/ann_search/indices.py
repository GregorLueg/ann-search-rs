"""The estimators.

Each class stores its constructor arguments verbatim, names the compiled handle
it drives, and says which of its parameters are search-time knobs. Everything
else comes from `BaseAnnIndex`.

Build defaults are lifted from the crate's own gridsearch examples and parameter
defaults rather than invented; see ``examples/gridsearch_*.rs`` and
``docs/benchmarks_standard.md`` in the repository.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
from beartype import beartype

from . import _ann_search as _core
from ._base import BaseAnnIndex, ExtractKnnMixin
from ._metrics import NO_MANHATTAN

###########
# Globals #
###########

#: SOAR spilling rules. Validated here for the same reason metric names are: an
#: unrecognised value would otherwise reach the core, which only complains via
#: `println!` to the process stdout.
SOAR_RULES: frozenset[str] = frozenset({"nearest", "orthogonal", "shifted"})


class ExhaustiveIndex(BaseAnnIndex):
    """Brute-force exact search.

    Every query is scored against every point, so recall is 1 by construction.
    The usual reason to reach for it is ground truth, but it is not a naive
    scan: the core dispatches on batch size between a fused per-query SIMD scan
    and a blocked GEMM path that reuses each database tile across a tile of
    queries. On a large batch, and the self-kNN graph is the largest batch there
    is, that puts it further up the field than brute force has any right to be.
    Measure before assuming an approximate index is worth its build.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"``, ``"cosine"`` or
            ``"manhattan"``/``"l1"``.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Exhaustive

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
        return _core.Exhaustive.build(x, metric=self._core_metric, verbose=self.verbose)


class KmknnIndex(BaseAnnIndex):
    """k-means-based k-nearest-neighbours.

    Partitions the data with k-means and prunes clusters by the triangle
    inequality. Exact, and usually well ahead of brute force once the data
    clusters at all. Manhattan is not supported.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        nlist: Number of k-means clusters to partition into. ``None`` defaults
            to ``sqrt(n)``. More clusters prune harder but cost more to scan
            the centroids.
        kmeans_algorithm: ``"emeans"`` (default) or ``"lloyd"``. e-means is
            mini-batch k-means with an EMA update and fitted batch and step
            laws (Bessa et al., 2026).
        kmeans_epochs: Passes over the training sample under e-means, may be
            fractional. ``None`` defaults to 5. e-means only.
        kmeans_iters: Lloyd's only. Iterations when training the partition. ``None``
            defaults to 30.
        kmeans_balanced: Lloyd's only. Reseed starved centroids each iteration. Off by
            default because it changes the partition, and therefore the index
            built on it.
        seed: Fixes k-means initialisation.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Kmknn
    _SUPPORTED_METRICS: ClassVar[frozenset[str]] = NO_MANHATTAN

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        nlist: int | None = None,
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
        self.kmeans_algorithm = kmeans_algorithm
        self.kmeans_epochs = kmeans_epochs
        self.kmeans_iters = kmeans_iters
        self.kmeans_balanced = kmeans_balanced
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.Kmknn.build(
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


class AnnoyIndex(BaseAnnIndex):
    """Random projection forest, as in Spotify's Annoy.

    More trees means better recall and a larger index. Manhattan is not
    supported.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        n_trees: Trees in the forest. The size and build-cost knob; recall
            climbs with it and so does memory.
        search_budget: Candidates to inspect per query, the recall knob.
            ``None`` defaults to ``k * n_trees * 20``. Search-time: override it
            per call as ``index.kneighbors(search_budget=5000)``.
        seed: Fixes the random hyperplanes.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Annoy
    _SUPPORTED_METRICS: ClassVar[frozenset[str]] = NO_MANHATTAN
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("search_budget",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        n_trees: int = 25,
        search_budget: int | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.n_trees = n_trees
        self.search_budget = search_budget
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.Annoy.build(
            x,
            metric=self._core_metric,
            n_trees=self.n_trees,
            seed=self.seed,
            verbose=self.verbose,
        )


class HnswIndex(BaseAnnIndex):
    """Hierarchical navigable small world graph.

    The usual first choice: high recall at low query latency, for a graph
    roughly ``m`` edges per node wide. Raise `ef_search` for recall,
    `ef_construction` for a better graph. The second one is what the build cost
    is actually sensitive to.

    Cheapest of the graph indices here to build at its cheapest setting. That
    ordering does not survive matching on recall, where `VamanaIndex` can come
    out ahead.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"``, ``"cosine"`` or
            ``"manhattan"``/``"l1"``.
        m: Edges per node on the upper layers, ``2 * m`` on layer 0. The memory
            knob. 16 suits most data; 32 to 48 helps in high dimensions.
        ef_construction: Candidate list width during the build. Higher means a
            better graph and a slower build, and it does not cost anything at
            query time.
        ef_search: Beam width at query time, the recall knob. Raised to ``k``
            if you ask for less, since a beam narrower than the answer cannot
            fill it. Search-time: override it per call as
            ``index.kneighbors(ef_search=200)``.
        seed: Fixes the layer assignment.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Hnsw
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("ef_search",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.Hnsw.build(
            x,
            m=self.m,
            ef_construction=self.ef_construction,
            metric=self._core_metric,
            seed=self.seed,
            verbose=self.verbose,
        )


class IvfIndex(BaseAnnIndex):
    """Inverted file index over k-means Voronoi cells.

    Cheap to build and easy to tune: `nlist` sets how finely the space is cut,
    `nprobe` how many cells a query visits. Both default to the crate's own
    heuristics when left as ``None``. The smallest of the approximate
    unquantised indices: it holds the vectors and a permutation, and little
    else. Manhattan is not supported.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        nlist: Number of Voronoi cells to cut the space into. ``None`` defaults
            to ``sqrt(n)``. More cells means less work per probe and a longer
            build.
        nprobe: Cells visited per query, the recall knob. ``None`` defaults to
            ``sqrt(nlist)``, and anything above `nlist` is capped there.
            Search-time: override it per call as
            ``index.kneighbors(nprobe=32)``.
        kmeans_algorithm: ``"emeans"`` (default) or ``"lloyd"``. e-means is
            mini-batch k-means with an EMA update and fitted batch and step
            laws (Bessa et al., 2026).
        kmeans_epochs: Passes over the training sample under e-means, may be
            fractional. ``None`` defaults to 5. e-means only.
        kmeans_iters: Lloyd's only. Iterations when training the cells. ``None``
            defaults to 30.
        kmeans_balanced: Lloyd's only. Reseed starved centroids each
            iteration. Evens out the posting lists, at the cost of a partition
            that no longer matches an unbalanced run.
        seed: Fixes k-means initialisation.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Ivf
    _SUPPORTED_METRICS: ClassVar[frozenset[str]] = NO_MANHATTAN
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("nprobe",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        nlist: int | None = None,
        nprobe: int | None = None,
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
        self.kmeans_algorithm = kmeans_algorithm
        self.kmeans_epochs = kmeans_epochs
        self.kmeans_iters = kmeans_iters
        self.kmeans_balanced = kmeans_balanced
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.Ivf.build(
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


class NNDescentIndex(ExtractKnnMixin, BaseAnnIndex):
    """NN-Descent kNN graph.

    Builds the neighbour graph directly by iterative local join. `n_neighbors`
    is used at build time as well as at query time, so changing it means
    rebuilding.

    Whether it is the quickest route to a self-kNN graph depends on the shape.
    On the benchmark runs it wins at 128 dimensions, where `extract_knn`
    reaches recall 1.0 in roughly half the time `KmknnIndex` needs. At 32
    dimensions `KmknnIndex` and `IvfIndex` get there first, exactly. Measure
    both on your data.

    `diversify_prob` prunes redundant edges from the graph queries walk:
    ``0.0`` disables it, ``1.0`` prunes whenever the rule fires. On the
    ann-benchmarks runs ``1.0`` gives 2.7x the queries per second at equal
    recall on SIFT and GloVe; on easy low-dimensional data it buys nothing and
    costs ~15% more build time.

    `extract_knn` hands back the converged graph instead of searching for it
    again, which is far cheaper than ``kneighbors(None)``. It reads the full
    kNN graph whatever `diversify_prob` is.

    Args:
        n_neighbors: Neighbours per node in the graph being built, and the
            default ``k`` for `kneighbors`. A build parameter here, unlike
            every other index: changing it means rebuilding.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"``, ``"cosine"`` or
            ``"manhattan"``/``"l1"``.
        delta: Convergence threshold. Descent stops once the fraction of
            updated edges falls below it.
        diversify_prob: Probability of pruning an edge the occlusion rule
            fires on, in the query graph only. ``0.0`` disables pruning,
            ``1.0`` prunes every time.
        max_iter: Descent iteration cap. ``None`` defaults to
            ``max(round(log2(n)), 5)``.
        max_candidates: Neighbours sampled per node per local join. ``None``
            defaults to ``min(n_neighbors, 60)``. The main quality-versus-time
            knob on the build; 30 to 60 is the useful range.
        n_trees: Random projection trees used to seed the initial graph.
            ``None`` defaults to ``min(5 + round(sqrt(n) / 20), 64)``, scanpy's
            setting.
        epsilon: Search bound relaxation at query time, the recall knob. The
            walk stops once no candidate is within the current kth distance
            relaxed by ``epsilon``; ``0.0`` is greedy. ``None`` defaults to
            ``0.2``. Search-time: override it per call as
            ``index.kneighbors(epsilon=0.3)``. Irrelevant to `extract_knn`,
            which does not search.
        seed: Fixes the seed graph and the sampling.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.NnDescent
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("epsilon",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        delta: float = 0.001,
        diversify_prob: float = 1.0,
        max_iter: int | None = None,
        max_candidates: int | None = None,
        n_trees: int | None = None,
        epsilon: float | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.delta = delta
        self.diversify_prob = diversify_prob
        self.max_iter = max_iter
        self.max_candidates = max_candidates
        self.n_trees = n_trees
        self.epsilon = epsilon
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.NnDescent.build(
            x,
            metric=self._core_metric,
            delta=self.delta,
            diversify_prob=self.diversify_prob,
            k=self.n_neighbors,
            max_iter=self.max_iter,
            max_candidates=self.max_candidates,
            n_trees=self.n_trees,
            seed=self.seed,
            verbose=self.verbose,
        )


class VamanaIndex(BaseAnnIndex):
    """Vamana graph, as in DiskANN.

    A single flat graph of out-degree `r`, pruned in two passes with the
    relaxed-neighbour rule. Builds slower than HNSW at its cheapest setting,
    though the gap closes once you match on recall. The index runs a few per
    cent smaller than HNSW's, and `NsgIndex` is smaller than both.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"``, ``"cosine"`` or
            ``"manhattan"``/``"l1"``.
        r: Maximum out-degree. The memory knob, and the ceiling on how much the
            beam can expand per hop.
        l_build: Candidate list width during the build, the analogue of HNSW's
            ``ef_construction``.
        alpha_pass1: Relaxed-neighbour factor on the first pruning pass. ``1.0``
            is the plain rule.
        alpha_pass2: Same on the second pass. Above 1 keeps longer edges, which
            is what makes the graph navigable from far away.
        ef_search: Beam width at query time, the recall knob. ``None`` defaults
            to 75, and any value is raised to ``k``. Search-time: override it
            per call as ``index.kneighbors(ef_search=200)``.
        seed: Fixes the entry point and the pruning order.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Vamana
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("ef_search",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        r: int = 48,
        l_build: int = 100,
        alpha_pass1: float = 1.0,
        alpha_pass2: float = 1.2,
        ef_search: int | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.r = r
        self.l_build = l_build
        self.alpha_pass1 = alpha_pass1
        self.alpha_pass2 = alpha_pass2
        self.ef_search = ef_search
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.Vamana.build(
            x,
            metric=self._core_metric,
            r=self.r,
            l_build=self.l_build,
            alpha_pass1=self.alpha_pass1,
            alpha_pass2=self.alpha_pass2,
            seed=self.seed,
            verbose=self.verbose,
        )


class NsgIndex(BaseAnnIndex):
    """Navigating spreading-out graph.

    Refines a kNN graph into a sparse monotonic one. `knn_k` sizes the
    NN-Descent graph it builds internally first, so it is a build cost rather
    than a query knob.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"``, ``"cosine"`` or
            ``"manhattan"``/``"l1"``.
        r: Maximum out-degree of the refined graph. The memory knob.
        l_build: Candidate list width while refining.
        c: Candidate pool size per node before pruning. Larger means a better
            choice of edges and a slower build.
        knn_k: Degree of the NN-Descent graph built first, which NSG then
            prunes. Wants to be comfortably above `r`.
        ef_search: Beam width at query time, the recall knob. ``None`` defaults
            to 100, and any value is raised to ``k``. Search-time: override it
            per call as ``index.kneighbors(ef_search=200)``.
        seed: Fixes the initial graph and the navigating node.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Nsg
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("ef_search",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        r: int = 32,
        l_build: int = 100,
        c: int = 500,
        knn_k: int = 64,
        ef_search: int | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.r = r
        self.l_build = l_build
        self.c = c
        self.knn_k = knn_k
        self.ef_search = ef_search
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.Nsg.build(
            x,
            metric=self._core_metric,
            r=self.r,
            l_build=self.l_build,
            c=self.c,
            knn_k=self.knn_k,
            seed=self.seed,
            verbose=self.verbose,
        )


class PipnnIndex(BaseAnnIndex):
    """PiPNN graph: a flat navigable graph built without beam searches.

    Ball carving splits the data into overlapping leaves, one GEMM per leaf
    links each point to its nearest in-leaf neighbours, HashPrune keeps a
    bounded candidate reservoir per node and a final RobustPrune leaves at most
    `r` edges. The build is deterministic for a seed. Queries walk the graph
    like `VamanaIndex`. Manhattan is not supported.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        r: Maximum out-degree. The memory knob.
        alpha: RobustPrune slack on squared distances. Above 1 keeps longer
            edges, which is what makes the graph navigable from far away.
        leaf_k: Nearest in-leaf neighbours each point sends, both ways. The
            main build-quality knob.
        c_max: Largest leaf. Bigger leaves mean bigger GEMMs and more candidate
            pairs per point.
        c_min: Partition children smaller than this are merged.
        l_max: Candidate reservoir slots per node, at most 255.
        fanout: Leaders each point joins at each recursion depth. More overlap
            between leaves buys recall for build time.
        replicas: Independent partitions streamed into the same reservoirs.
        random_links: Random candidates added to each node's final prune, so
            well-separated clusters stay connected.
        ef_search: Beam width at query time, the recall knob. ``None`` defaults
            to 75, and any value is raised to ``k``. Search-time: override it
            per call as ``index.kneighbors(ef_search=200)``.
        seed: Fixes the partition and so the graph.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Pipnn
    _SUPPORTED_METRICS: ClassVar[frozenset[str]] = NO_MANHATTAN
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("ef_search",)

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
        ef_search: int | None = None,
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
        self.ef_search = ef_search
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.Pipnn.build(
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


class BallTreeIndex(BaseAnnIndex):
    """Metric tree of nested hyperspheres.

    Prunes by the triangle inequality, which pays off when the data has genuine
    cluster structure and the dimensionality is moderate. `search_budget`
    defaults to 5% of the indexed points, so the defaults are approximate;
    raise it for recall. Manhattan is not supported.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        search_budget: Points to inspect per query, the recall knob. ``None``
            defaults to 5% of the indexed points. That holds up at 32
            dimensions and goes thin higher up, where it drops to about 0.91
            recall and 10% is the better starting point. Past 10% recall
            plateaus and query time does not fall.
            Search-time: override it per call as
            ``index.kneighbors(search_budget=5000)``.
        seed: Fixes the pivot choice at each split.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.BallTree
    _SUPPORTED_METRICS: ClassVar[frozenset[str]] = NO_MANHATTAN
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("search_budget",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        search_budget: int | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.search_budget = search_budget
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.BallTree.build(
            x, metric=self._core_metric, seed=self.seed, verbose=self.verbose
        )


class KdTreeIndex(BaseAnnIndex):
    """Forest of randomised kd spill-trees.

    Same trade as Annoy, with axis-aligned splits instead of random
    hyperplanes: more trees means better recall and a larger index. The one
    tree index here that supports Manhattan.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"``, ``"cosine"`` or
            ``"manhattan"``/``"l1"``.
        n_trees: Trees in the forest. The size and build-cost knob; recall
            climbs with it and so does memory.
        search_budget: Candidates to inspect per query, the recall knob.
            ``None`` defaults to ``k * n_trees * 20``. Search-time: override it
            per call as ``index.kneighbors(search_budget=5000)``.
        seed: Fixes the split dimensions and the spill overlap.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.

    Note:
        The trees are spill-trees: points near a split land in both children,
        at the crate's fixed 5% overlap. That is what lets a single descent
        recover neighbours a hard split would have separated. The overlap is
        not exposed here.
    """

    _HANDLE = _core.KdTree
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("search_budget",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        n_trees: int = 25,
        search_budget: int | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.n_trees = n_trees
        self.search_budget = search_budget
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.KdTree.build(
            x,
            metric=self._core_metric,
            n_trees=self.n_trees,
            seed=self.seed,
            verbose=self.verbose,
        )


class LshIndex(BaseAnnIndex):
    """Multi-probe locality-sensitive hashing over random projections.

    The cheapest index to build here by a wide margin, and the weakest on
    recall for the query time it costs. Lower `bits_per_hash` widens the
    buckets, trading query time for recall; `num_tables` trades index size for
    recall. `n_probe` defaults to one probe per projection. Manhattan is not
    supported.

    It is also the one index here whose query can come out slower than brute
    force, so time it rather than assuming.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        num_tables: Independent hash tables. Trades index size for recall.
        bits_per_hash: Total bits in a bucket code. Fewer bits means wider
            buckets, so more candidates and better recall per probe.
        slot_bits: Bits each quantised projection contributes, so the table
            holds ``bits_per_hash // slot_bits`` projections. ``None`` defaults
            to 1 for cosine and 2 otherwise, clamped into
            ``1..=bits_per_hash``.
        n_probe: Buckets probed per table, the recall knob. ``None`` defaults
            to one probe per projection, i.e. ``bits_per_hash // slot_bits``.
            Search-time: override it per call as
            ``index.kneighbors(n_probe=32)``.
        max_candidates: Cap on candidates scored per query. ``None`` means no
            cap, so every point the probes turned up gets scored. Search-time.
        seed: Fixes the random projections.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.Lsh
    _SUPPORTED_METRICS: ClassVar[frozenset[str]] = NO_MANHATTAN
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("n_probe", "max_candidates")

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        num_tables: int = 8,
        bits_per_hash: int = 12,
        slot_bits: int | None = None,
        n_probe: int | None = None,
        max_candidates: int | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.num_tables = num_tables
        self.bits_per_hash = bits_per_hash
        self.slot_bits = slot_bits
        self.n_probe = n_probe
        self.max_candidates = max_candidates
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.Lsh.build(
            x,
            metric=self._core_metric,
            num_tables=self.num_tables,
            bits_per_hash=self.bits_per_hash,
            slot_bits=self.slot_bits,
            seed=self.seed,
            verbose=self.verbose,
        )


class SoarIndex(BaseAnnIndex):
    """IVF with spilling, as in Google's SOAR.

    Every point also lands in a second cell, picked by a rule that accounts for
    the residual it already carries in its primary cell. That buys recall at a
    given `nprobe` over plain IVF, for twice the posting-list entries.

    Read that trade against query time, not against `nprobe`. At a fixed
    `nprobe` a spilled index scans about twice the candidates, so comparing at
    equal `nprobe` flatters it and answers nothing.

    `rule` is one of ``"nearest"``, ``"shifted"`` or ``"orthogonal"``, and
    ``None`` lets the core choose per metric: orthogonal for cosine, shifted
    otherwise. `rule_param` is ``mu`` for shifted and ``lambda`` for
    orthogonal, and ``None`` takes the core's own value. Manhattan is not
    supported.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        nlist: Number of Voronoi cells to cut the space into. ``None`` defaults
            to ``sqrt(n)``. Spilling doubles the posting-list *entries* on top
            of this, which is a few per cent of index size rather than double:
            the vectors are stored once either way.
        nprobe: Cells visited per query, the recall knob. ``None`` defaults to
            ``sqrt(nlist)``. Search-time: override it per call as
            ``index.kneighbors(nprobe=32)``.
        rule: Secondary-assignment rule, one of ``"nearest"``, ``"shifted"`` or
            ``"orthogonal"``. ``None`` picks orthogonal for cosine and shifted
            otherwise.
        rule_param: ``mu`` for the shifted rule, ``lambda`` for the orthogonal
            one, ignored by ``"nearest"``. ``None`` takes the crate's values:
            ``mu = 0.5``, ``lambda = 1.0``.
        kmeans_algorithm: ``"emeans"`` (default) or ``"lloyd"``. e-means is
            mini-batch k-means with an EMA update and fitted batch and step
            laws (Bessa et al., 2026).
        kmeans_epochs: Passes over the training sample under e-means, may be
            fractional. ``None`` defaults to 5. e-means only.
        kmeans_iters: Lloyd's only. Iterations when training the cells. ``None``
            defaults to 30.
        kmeans_balanced: Lloyd's only. Reseed starved centroids each iteration.
        seed: Fixes k-means initialisation.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.

    Raises:
        ValueError: On `fit`, if `rule` is not one of the three names.
    """

    _HANDLE = _core.Soar
    _SUPPORTED_METRICS: ClassVar[frozenset[str]] = NO_MANHATTAN
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("nprobe",)

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        nlist: int | None = None,
        nprobe: int | None = None,
        rule: str | None = None,
        rule_param: float | None = None,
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
        self.rule = rule
        self.rule_param = rule_param
        self.kmeans_algorithm = kmeans_algorithm
        self.kmeans_epochs = kmeans_epochs
        self.kmeans_iters = kmeans_iters
        self.kmeans_balanced = kmeans_balanced
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        if self.rule is not None and self.rule not in SOAR_RULES:
            allowed = ", ".join(sorted(SOAR_RULES))
            raise ValueError(
                f"unknown SOAR rule {self.rule!r}; expected one of: {allowed}"
            )
        return _core.Soar.build(
            x,
            metric=self._core_metric,
            nlist=self.nlist,
            rule=self.rule,
            rule_param=self.rule_param,
            kmeans_algorithm=self.kmeans_algorithm,
            kmeans_epochs=self.kmeans_epochs,
            kmeans_iters=self.kmeans_iters,
            kmeans_balanced=self.kmeans_balanced,
            seed=self.seed,
            verbose=self.verbose,
        )


class RnnDescentIndex(BaseAnnIndex):
    """Relative NN-Descent graph.

    Builds and prunes in one pass, reaching a sparse navigable graph without
    the separate NSG-style refinement step. That saves it the double build
    `NsgIndex` pays, though `HnswIndex` still builds faster. `r` caps the
    out-degree and is the main size knob; `ef_search` is the main recall knob.

    On the benchmark gaussian runs it tops out around 0.97 recall, so check it
    reaches what you need before committing to it.

    Args:
        n_neighbors: Neighbours per query, and the default ``k`` for
            `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"``, ``"cosine"`` or
            ``"manhattan"``/``"l1"``.
        s: Neighbours sampled per node per local join during descent.
        r: Maximum out-degree after pruning. The memory knob.
        t1: Outer iterations, each of which rebuilds the candidate graph.
        t2: Inner descent iterations per outer one.
        n_trees: Random projection trees used to seed the initial graph.
            ``None`` defaults to ``min(5 + n ** 0.25 / 2, 16)``.
        ef_search: Beam width at query time, the recall knob. ``None`` defaults
            to 100, and any value is raised to ``k``. Search-time: override it
            per call as ``index.kneighbors(ef_search=200)``.
        k_search: Neighbours expanded per hop during the search. ``None``
            defaults to 32, capped at `r`. Search-time.
        seed: Fixes the seed graph and the sampling.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``; in Jupyter that is the
            terminal running the kernel.
    """

    _HANDLE = _core.RnnDescent
    _SEARCH_KNOBS: ClassVar[tuple[str, ...]] = ("ef_search", "k_search")

    @beartype
    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "euclidean",
        s: int = 20,
        r: int = 96,
        t1: int = 4,
        t2: int = 15,
        n_trees: int | None = None,
        ef_search: int | None = None,
        k_search: int | None = None,
        seed: int = 42,
        verbose: int = 0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.s = s
        self.r = r
        self.t1 = t1
        self.t2 = t2
        self.n_trees = n_trees
        self.ef_search = ef_search
        self.k_search = k_search
        self.seed = seed
        self.verbose = verbose

    def _build(self, x: np.ndarray) -> Any:
        return _core.RnnDescent.build(
            x,
            metric=self._core_metric,
            s=self.s,
            r=self.r,
            t1=self.t1,
            t2=self.t2,
            n_trees=self.n_trees,
            seed=self.seed,
            verbose=self.verbose,
        )
