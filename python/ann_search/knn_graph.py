"""Graph-out kNN builders: data in, self-kNN graph out, no index kept.

These wrap the core's direct graph builds, which skip everything an index
needs for later queries. When the self-kNN graph is all you want, they are the
cheapest route to it; the NN-Descent one also takes a faster build path than
`NNDescentIndex` (rows reordered along tree leaves, batched seed trees).

The output matches `kneighbors()` on a fitted index: ``(distances, indices)``,
row ``i`` starting with ``i`` at distance zero when `include_self` is set,
``-1`` indices and infinite distances in any slot the build could not fill.

The GPU and MLX counterparts live in `ann_search.gpu` and `ann_search.mlx`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from beartype import beartype

from . import _ann_search as _core
from ._metrics import ALL_METRICS, NO_MANHATTAN, resolve_metric
from ._validate import check_matrix

###########
# Globals #
###########

#: How PiPNN turns its build into a kNN graph.
PIPNN_REFINE: frozenset[str] = frozenset({"beam", "reservoir"})


###########
# Helpers #
###########


@beartype
def core_k(n_neighbors: int, include_self: bool) -> int:
    """Translate a row length into the core's ``k``, which excludes the self-edge.

    Args:
        n_neighbors: Total row length, the self-edge included when
            `include_self` is set.
        include_self: Whether row ``i`` starts with ``i``.

    Returns:
        Neighbours the core has to find.

    Raises:
        ValueError: If that leaves no neighbours to find.
    """
    k = n_neighbors - int(include_self)
    if k < 1:
        raise ValueError(
            f"n_neighbors={n_neighbors} leaves no neighbours to find"
            + (" besides the point itself" if include_self else "")
        )
    return k


@beartype
def finish(
    out: tuple[np.ndarray, np.ndarray | None], sqrt: bool
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Put the core's output into `kneighbors` order and units.

    Args:
        out: ``(indices, distances)`` from the core, distances ``None`` when
            skipped.
        sqrt: Whether the distances are squared Euclidean and need a root.

    Returns:
        ``(distances, indices)``, or ``indices`` alone when no distances came
        back.
    """
    ind, dist = out
    if dist is None:
        return ind
    np.maximum(dist, 0.0, out=dist)
    if sqrt:
        np.sqrt(dist, out=dist)
    return dist, ind


##########
# Builds #
##########


@beartype
def knn_graph_nndescent(
    X: Any,
    n_neighbors: int = 15,
    *,
    metric: str = "euclidean",
    include_self: bool = True,
    return_distance: bool = True,
    delta: float = 0.001,
    max_iter: int | None = None,
    max_candidates: int | None = None,
    n_trees: int | None = None,
    seed: int = 42,
    verbose: int = 0,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Self-kNN graph by NN-Descent, without building an index.

    Args:
        X: Samples by features. float32 and float64 are used as they are,
            other numeric types are promoted to float64.
        n_neighbors: Row length, the self-edge included when `include_self`
            is set, matching `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"``, ``"cosine"`` or
            ``"manhattan"``/``"l1"``.
        include_self: Whether row ``i`` starts with ``i`` at distance zero.
        return_distance: Whether to return distances alongside indices.
        delta: Convergence threshold. Descent stops once the fraction of
            updated edges falls below it.
        max_iter: Descent iteration cap. ``None`` defaults to
            ``max(round(log2(n)), 5)``.
        max_candidates: Neighbours sampled per node per local join. ``None``
            defaults to ``min(k, 60)``.
        n_trees: Random projection trees seeding the graph. ``None`` defaults
            to ``min(5 + round(sqrt(n) / 20), 64)``.
        seed: Fixes the seed graph and the sampling.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``.

    Returns:
        ``(distances, indices)`` of shape ``(n, n_neighbors)``, or just
        ``indices`` when `return_distance` is False.
    """
    core_metric, sqrt = resolve_metric(metric, ALL_METRICS)
    if not np.isfinite(delta):
        raise ValueError("delta must be finite")
    out = _core.knn_graph_nndescent(
        check_matrix(X),
        metric=core_metric,
        k=core_k(n_neighbors, include_self),
        include_self=include_self,
        return_distance=return_distance,
        delta=delta,
        max_iter=max_iter,
        max_candidates=max_candidates,
        n_trees=n_trees,
        seed=seed,
        verbose=verbose,
    )
    return finish(out, sqrt)


@beartype
def knn_graph_pipnn(
    X: Any,
    n_neighbors: int = 15,
    *,
    metric: str = "euclidean",
    include_self: bool = True,
    return_distance: bool = True,
    refine: str = "beam",
    ef_search: int = 64,
    hops: int = 8,
    r: int = 32,
    alpha: float = 1.2,
    leaf_k: int = 3,
    c_max: int = 512,
    c_min: int = 128,
    l_max: int = 64,
    fanout: Sequence[int] = (8, 2),
    replicas: int = 1,
    random_links: int = 4,
    seed: int = 42,
    verbose: int = 0,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Self-kNN graph by PiPNN, without keeping the index.

    Two ways from the build to the graph. ``"beam"`` builds the full PiPNN
    graph and beam-searches every point through it. ``"reservoir"`` skips the
    final prune and the searches: each point's neighbours are an exact re-rank
    of its own candidate reservoir plus those of its `hops` nearest reservoir
    candidates. Manhattan is not supported.

    Args:
        X: Samples by features. float32 and float64 are used as they are,
            other numeric types are promoted to float64.
        n_neighbors: Row length, the self-edge included when `include_self`
            is set, matching `kneighbors`.
        metric: ``"euclidean"``/``"l2"``, ``"sqeuclidean"`` or ``"cosine"``.
        include_self: Whether row ``i`` starts with ``i`` at distance zero.
        return_distance: Whether to return distances alongside indices.
        refine: ``"beam"`` or ``"reservoir"``.
        ef_search: Beam width for ``"beam"``, raised to at least ``k + 1``.
            The recall knob. Ignored by ``"reservoir"``.
        hops: Neighbouring reservoirs merged per point for ``"reservoir"``.
            Ignored by ``"beam"``.
        r: Maximum out-degree of the pruned graph.
        alpha: RobustPrune slack on squared distances.
        leaf_k: Nearest in-leaf neighbours each point sends, both ways.
        c_max: Largest leaf.
        c_min: Partition children smaller than this are merged.
        l_max: Candidate reservoir slots per node, at most 255.
        fanout: Leaders each point joins at each recursion depth.
        replicas: Independent partitions streamed into the same reservoirs.
        random_links: Random candidates added to each node's final prune.
        seed: Fixes the partition and so the graph.
        verbose: ``0`` quiet, ``1`` normal, ``2`` detailed. Prints to the
            process stdout, not ``sys.stdout``.

    Returns:
        ``(distances, indices)`` of shape ``(n, n_neighbors)``, or just
        ``indices`` when `return_distance` is False.

    Raises:
        ValueError: If `refine` is not one of `PIPNN_REFINE`.
    """
    core_metric, sqrt = resolve_metric(metric, NO_MANHATTAN)
    match refine:
        case "beam":
            width = ef_search
        case "reservoir":
            width = hops
        case _:
            allowed = ", ".join(sorted(PIPNN_REFINE))
            raise ValueError(f"refine must be one of {allowed}, got {refine!r}")
    out = _core.knn_graph_pipnn(
        check_matrix(X),
        metric=core_metric,
        k=core_k(n_neighbors, include_self),
        include_self=include_self,
        return_distance=return_distance,
        refine=refine,
        refine_width=width,
        r=r,
        alpha=alpha,
        leaf_k=leaf_k,
        c_max=c_max,
        c_min=c_min,
        l_max=l_max,
        fanout=list(fanout),
        replicas=replicas,
        random_links=random_links,
        seed=seed,
        verbose=verbose,
    )
    return finish(out, sqrt)
