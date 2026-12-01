"""Graph-out kNN builders, CPU and, where the build and machine carry them, GPU
and MLX."""

import numpy as np
import pytest
from conftest import recall

import ann_search as ann

###########
# Globals #
###########

_GPU = ann.gpu_available() and hasattr(ann, "knn_graph_nndescent_gpu")
_MLX = ann.mlx_available() and hasattr(ann, "knn_graph_nndescent_mlx")

#: Every builder with its recall floor on `clustered` at k=10, set below what
#: the fixture produces so they catch a broken build, not noise.
BUILDERS = [
    pytest.param(ann.knn_graph_nndescent, 0.95, id="nndescent"),
    pytest.param(
        getattr(ann, "knn_graph_nndescent_gpu", None),
        0.95,
        id="nndescent-gpu",
        marks=pytest.mark.skipif(not _GPU, reason="no GPU build or adapter"),
    ),
    pytest.param(
        getattr(ann, "knn_graph_nndescent_mlx", None),
        0.95,
        id="nndescent-mlx",
        marks=pytest.mark.skipif(not _MLX, reason="no MLX build"),
    ),
]


@pytest.mark.parametrize(("build", "floor"), BUILDERS)
def test_recall_against_exhaustive(build, floor, clustered, truth):
    dist, ind = build(clustered, 10)
    assert ind.shape == dist.shape == (len(clustered), 10)
    assert ind.dtype == np.int64
    assert (ind[:, 0] == np.arange(len(clustered))).all()
    assert recall(ind, truth) >= floor


@pytest.mark.parametrize(("build", "floor"), BUILDERS)
def test_distances_are_true_euclidean_and_sorted(build, floor, clustered):
    dist, ind = build(clustered, 10)
    ok = ind >= 0
    rows = np.broadcast_to(np.arange(len(clustered))[:, None], ind.shape)
    exact = np.linalg.norm(clustered[rows[ok]] - clustered[ind[ok]], axis=1)
    np.testing.assert_allclose(dist[ok], exact, rtol=1e-3, atol=1e-3)
    assert (np.diff(dist, axis=1) >= -1e-5).all()


@pytest.mark.parametrize(("build", "floor"), BUILDERS)
def test_without_self_or_distances(build, floor, clustered):
    ind = build(clustered, 10, include_self=False, return_distance=False)
    assert isinstance(ind, np.ndarray)
    assert ind.shape == (len(clustered), 10)
    assert (ind != np.arange(len(clustered))[:, None]).all()


@pytest.mark.parametrize(("build", "floor"), BUILDERS)
def test_self_only_row_is_rejected(build, floor, clustered):
    with pytest.raises(ValueError, match="no neighbours"):
        build(clustered, 1)


def test_cpu_keeps_float64(clustered):
    dist, _ = ann.knn_graph_nndescent(clustered.astype(np.float64), 5)
    assert dist.dtype == np.float64


def test_cosine_distances_are_in_range(clustered):
    dist, _ = ann.knn_graph_nndescent(clustered, 10, metric="cosine")
    assert (dist >= 0.0).all() and (dist <= 2.0).all()
