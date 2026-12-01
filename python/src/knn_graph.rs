//! Graph-out kNN builders: matrix in, kNN graph out, no index kept.
//!
//! These are the crate's direct paths (`build_knn_graph_*`), which skip the
//! query graph, the diversification and any search state, so they are the
//! cheapest route to a self-kNN graph the crate has. Every function returns
//! the same dense `(n, k)` shape as a `query_self`: `int64` ids with `-1` for
//! slots the build could not fill and `+inf` distances in those slots.
//!
//! `k` here is the crate's `k`, the self-edge not counted. The Python layer
//! translates from its own `n_neighbors`, which counts it.

use ann_search_rs::cpu::nndescent::NNDescentKnnParams;
use ann_search_rs::cpu::pipnn::{PipnnKnnRefine, PipnnParams};
use ann_search_rs::parse_annsearch_verbosity;
use ann_search_rs::prelude::{KnnGraph, KNN_GRAPH_EMPTY};
use ann_search_rs::{build_knn_graph_nndescent, build_knn_graph_pipnn};
use numpy::{Element, IntoPyArray, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::dispatch::QueryOut;

#[cfg(feature = "gpu")]
use ann_search_rs::build_knn_graph_nndescent_gpu;
#[cfg(feature = "gpu")]
use ann_search_rs::gpu::clustered_nndescent_gpu::ClusteredBuildParams;
#[cfg(feature = "gpu")]
use ann_search_rs::gpu::nndescent_gpu::NNDescentGpuKnnParams;

#[cfg(mlx_available)]
use ann_search_rs::build_knn_graph_mlx;

/////////////
// Packing //
/////////////

/// A [`KnnGraph`] converted for numpy, still free of the interpreter.
struct FlatGraph<T> {
    /// Neighbour ids, `n * k`, `-1` in empty slots
    ids: Vec<i64>,
    /// Distances aligned with `ids`, `+inf` in empty slots
    dists: Option<Vec<T>>,
    /// Number of rows
    n: usize,
    /// Row length
    k: usize,
}

/// Map the crate's padding onto the bindings' convention.
///
/// The crate pads ids with [`KNN_GRAPH_EMPTY`] and distances with
/// `T::max_value()`. Both are swapped for what every `query_self` hands back:
/// `-1` and `+inf`, so the Python layer's sqrt leaves padding alone and rows
/// stay sorted. Runs without the GIL; the copy is `n * k` and parallel.
///
/// ### Params
///
/// * `g` - The crate's flat graph
///
/// ### Returns
///
/// The converted graph.
fn flatten<T>(g: KnnGraph<T>) -> FlatGraph<T>
where
    T: num_traits::Float + Send + Sync,
{
    let KnnGraph {
        indices,
        distances,
        n,
        k,
    } = g;
    let ids = indices
        .par_iter()
        .map(|&v| if v == KNN_GRAPH_EMPTY { -1 } else { v as i64 })
        .collect();
    let dists = distances.map(|mut d| {
        d.par_iter_mut()
            .zip(indices.par_iter())
            .for_each(|(d, &v)| {
                if v == KNN_GRAPH_EMPTY {
                    *d = T::infinity();
                }
            });
        d
    });
    FlatGraph { ids, dists, n, k }
}

/// Move a [`FlatGraph`] into numpy without copying.
///
/// ### Params
///
/// * `py` - Attached interpreter token
/// * `g` - The converted graph
///
/// ### Returns
///
/// `(indices, distances)` as `(n, k)` arrays, distances `None` when skipped.
fn to_numpy<'py, T>(py: Python<'py>, g: FlatGraph<T>) -> PyResult<QueryOut<'py>>
where
    T: Element,
{
    let ids = g.ids.into_pyarray(py).reshape([g.n, g.k])?;
    let dists = match g.dists {
        Some(d) => Some(d.into_pyarray(py).reshape([g.n, g.k])?.into_any()),
        None => None,
    };
    Ok((ids, dists))
}

/// Run a CPU graph builder on whichever float type `x` holds.
///
/// `$mk` is a closure `|data, n, dim| -> Result<KnnGraph<T>, _>`, expanded
/// once per float type so each arm infers its own `T`, as in
/// [`crate::dispatch`].
macro_rules! graph_dispatch {
    ($py:ident, $x:ident, $mk:expr) => {{
        if let Ok(a) = $x.extract::<::numpy::PyReadonlyArray2<'_, f32>>() {
            let (data, n, dim) = crate::convert::flat(&a)?;
            let f = $mk;
            let g = $py
                .detach(|| crate::pool::run(|| f(data, n, dim).map(flatten)))
                .map_err(crate::error::AnnErr)?;
            to_numpy($py, g)
        } else if let Ok(a) = $x.extract::<::numpy::PyReadonlyArray2<'_, f64>>() {
            let (data, n, dim) = crate::convert::flat(&a)?;
            let f = $mk;
            let g = $py
                .detach(|| crate::pool::run(|| f(data, n, dim).map(flatten)))
                .map_err(crate::error::AnnErr)?;
            to_numpy($py, g)
        } else {
            Err(PyTypeError::new_err(
                "X must be a 2-D numpy array of dtype float32 or float64",
            ))
        }
    }};
}

/////////
// CPU //
/////////

/// kNN graph by NN-Descent, without keeping an index.
///
/// Takes the graph-only build: rows reordered along a tree's leaves and
/// batched seed trees, neither of which the index path does.
///
/// ### Params
///
/// * `x` - Samples by features, C-contiguous float32 or float64
/// * `metric` - Already validated by the Python layer
/// * `k` - Neighbours per point, the self-edge not counted
/// * `include_self` - Prepend `(i, 0)` to row `i`
/// * `return_distance` - Keep the distances
/// * `delta` - Convergence threshold on the fraction of updated edges
/// * `max_iter` - Descent iterations, or `None` for the crate default
/// * `max_candidates` - Candidate cap per node, or `None`
/// * `n_trees` - Seeding trees, or `None`
/// * `seed` - Fixes the initialisation and sampling
/// * `verbose` - `0` quiet, `1` normal, `2` detailed
///
/// ### Returns
///
/// `(indices, distances)`, `(n, k + include_self)`.
#[pyfunction]
#[pyo3(signature = (
    x, *, metric, k, include_self, return_distance, delta, max_iter = None,
    max_candidates = None, n_trees = None, seed = 42, verbose = 0
))]
#[allow(clippy::too_many_arguments)]
pub fn knn_graph_nndescent<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    metric: String,
    k: usize,
    include_self: bool,
    return_distance: bool,
    delta: f64,
    max_iter: Option<usize>,
    max_candidates: Option<usize>,
    n_trees: Option<usize>,
    seed: usize,
    verbose: usize,
) -> PyResult<QueryOut<'py>> {
    let params = NNDescentKnnParams::new(
        k,
        max_iter,
        max_candidates,
        n_trees,
        delta,
        include_self,
        return_distance,
    );
    graph_dispatch!(py, x, |data, n, dim| {
        build_knn_graph_nndescent(
            (data, n, dim),
            &metric,
            Some(params),
            seed,
            parse_annsearch_verbosity(verbose),
        )
    })
}

/// kNN graph by PiPNN, without keeping an index.
///
/// ### Params
///
/// * `x` - Samples by features, C-contiguous float32 or float64
/// * `metric` - Already validated by the Python layer; never Manhattan
/// * `k` - Neighbours per point, the self-edge not counted
/// * `include_self` - Prepend `(i, 0)` to row `i`
/// * `return_distance` - Keep the distances
/// * `refine` - `"beam"` or `"reservoir"`
/// * `refine_width` - Beam width for `"beam"`, reservoir hops for
///   `"reservoir"`
/// * `r` - Maximum out-degree of the pruned graph
/// * `alpha` - RobustPrune slack on squared distances
/// * `leaf_k` - Nearest in-leaf neighbours each point sends, both ways
/// * `c_max` - Largest leaf
/// * `c_min` - Partition children below this are merged
/// * `l_max` - HashPrune reservoir slots per node, at most 255
/// * `fanout` - Leaders each point joins, per recursion depth
/// * `replicas` - Independent partitions streamed into the reservoirs
/// * `random_links` - Random candidates added to each final prune pool
/// * `seed` - Fixes the partition and so the graph
/// * `verbose` - `0` quiet, `1` normal, `2` detailed
///
/// ### Returns
///
/// `(indices, distances)`, `(n, k + include_self)`, or a `ValueError` for an
/// unknown `refine`.
#[pyfunction]
#[pyo3(signature = (
    x, *, metric, k, include_self, return_distance, refine, refine_width, r, alpha,
    leaf_k, c_max, c_min, l_max, fanout, replicas, random_links, seed = 42, verbose = 0
))]
#[allow(clippy::too_many_arguments)]
pub fn knn_graph_pipnn<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    metric: String,
    k: usize,
    include_self: bool,
    return_distance: bool,
    refine: &str,
    refine_width: usize,
    r: usize,
    alpha: f32,
    leaf_k: usize,
    c_max: usize,
    c_min: usize,
    l_max: usize,
    fanout: Vec<usize>,
    replicas: usize,
    random_links: usize,
    seed: usize,
    verbose: usize,
) -> PyResult<QueryOut<'py>> {
    let refine = match refine {
        "beam" => PipnnKnnRefine::Beam(refine_width),
        "reservoir" => PipnnKnnRefine::Reservoir(refine_width),
        other => {
            return Err(PyValueError::new_err(format!(
                "refine must be 'beam' or 'reservoir', got '{other}'"
            )))
        }
    };
    let params = PipnnParams {
        r,
        alpha,
        leaf_k,
        c_max,
        c_min,
        l_max,
        fanout,
        replicas,
        random_links,
        ..PipnnParams::default()
    };
    graph_dispatch!(py, x, |data, n, dim| {
        build_knn_graph_pipnn(
            (data, n, dim),
            k,
            Some(params.clone()),
            refine,
            &metric,
            include_self,
            return_distance,
            seed,
            parse_annsearch_verbosity(verbose),
        )
    })
}

/////////
// GPU //
/////////

/// kNN graph by NN-Descent on the wgpu device, without keeping an index.
///
/// Datasets past the per-binding limit are split into overlapping k-means
/// clusters and descended per cluster; below it the build runs in one piece.
///
/// ### Params
///
/// * `x` - Samples by features, C-contiguous float32
/// * `metric` - Already validated by the Python layer; never Manhattan
/// * `k` - Neighbours per point, the self-edge not counted
/// * `include_self` - Prepend `(i, 0)` to row `i`
/// * `return_distance` - Keep the distances
/// * `build_k` - Working degree, or `None` for `1.5 * k`
/// * `max_iters` - Descent iteration cap, or `None`
/// * `n_trees` - Init forest size, or `None`
/// * `delta` - Convergence threshold, or `None`
/// * `rho` - Local-join sampling rate, or `None`
/// * `refine_knn` - Two-hop refinement sweeps, or `None`
/// * `n_clusters` - Clusters for the batched build, or `None` to plan from
///   the device limits
/// * `sample_frac` - Fraction of the data the cluster centroids train on, or
///   `None`
/// * `n_assign` - Clusters each point joins, or `None`
/// * `seed` - Fixes the seed graph
/// * `verbose` - `0` quiet, `1` normal, `2` detailed
///
/// ### Returns
///
/// `(indices, distances)`, `(n, k + include_self)`.
#[cfg(feature = "gpu")]
#[pyfunction]
#[pyo3(signature = (
    x, *, metric, k, include_self, return_distance, build_k = None, max_iters = None,
    n_trees = None, delta = None, rho = None, refine_knn = None, n_clusters = None,
    sample_frac = None, n_assign = None, seed = 42, verbose = 0
))]
#[allow(clippy::too_many_arguments)]
pub fn knn_graph_nndescent_gpu<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    metric: String,
    k: usize,
    include_self: bool,
    return_distance: bool,
    build_k: Option<usize>,
    max_iters: Option<usize>,
    n_trees: Option<usize>,
    delta: Option<f32>,
    rho: Option<f32>,
    refine_knn: Option<usize>,
    n_clusters: Option<usize>,
    sample_frac: Option<f32>,
    n_assign: Option<usize>,
    seed: usize,
    verbose: usize,
) -> PyResult<QueryOut<'py>> {
    let a = crate::gpu_handle::f32_array!(x);
    let (data, n, dim) = crate::convert::flat(&a)?;
    let params = NNDescentGpuKnnParams::new(
        k,
        build_k,
        max_iters,
        n_trees,
        delta,
        rho,
        refine_knn,
        include_self,
        return_distance,
    );
    let cluster =
        (n_clusters.is_some() || sample_frac.is_some() || n_assign.is_some()).then(|| {
            let d = ClusteredBuildParams::default();
            ClusteredBuildParams {
                n_clusters,
                sample_frac: sample_frac.unwrap_or(d.sample_frac),
                n_assign: n_assign.unwrap_or(d.n_assign),
                ..d
            }
        });
    let g = py
        .detach(|| {
            crate::pool::run(|| {
                build_knn_graph_nndescent_gpu::<f32>(
                    (data, n, dim),
                    &metric,
                    Some(params),
                    cluster,
                    seed,
                    parse_annsearch_verbosity(verbose),
                    crate::gpu_handle::default_device(),
                )
                .map(flatten)
            })
        })
        .map_err(crate::error::AnnErr)?;
    to_numpy(py, g)
}

/////////
// MLX //
/////////

/// kNN graph by NN-Descent on MLX, without keeping an index.
///
/// Runs on the calling thread, like every MLX path; see
/// [`crate::mlx_handle`].
///
/// ### Params
///
/// * `x` - Samples by features, C-contiguous float32
/// * `metric` - Already validated by the Python layer; never Manhattan
/// * `k` - Neighbours per point, the self-edge not counted
/// * `include_self` - Prepend `(i, 0)` to row `i`
/// * `return_distance` - Keep the distances
/// * `build_k` - Working degree, or `None` for `1.5 * k`
/// * `max_iters` - Descent iteration cap, or `None`
/// * `n_trees` - Init forest size, or `None`
/// * `delta` - Convergence threshold, or `None`
/// * `rho` - Local-join sampling rate, or `None`
/// * `refine_knn` - Two-hop refinement sweeps, or `None`
/// * `seed` - Fixes the seed graph
/// * `verbose` - `0` quiet, `1` normal, `2` detailed
///
/// ### Returns
///
/// `(indices, distances)`, `(n, k + include_self)`.
#[cfg(mlx_available)]
#[pyfunction]
#[pyo3(signature = (
    x, *, metric, k, include_self, return_distance, build_k = None, max_iters = None,
    n_trees = None, delta = None, rho = None, refine_knn = None, seed = 42, verbose = 0
))]
#[allow(clippy::too_many_arguments)]
pub fn knn_graph_nndescent_mlx<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    metric: String,
    k: usize,
    include_self: bool,
    return_distance: bool,
    build_k: Option<usize>,
    max_iters: Option<usize>,
    n_trees: Option<usize>,
    delta: Option<f32>,
    rho: Option<f32>,
    refine_knn: Option<usize>,
    seed: usize,
    verbose: usize,
) -> PyResult<QueryOut<'py>> {
    let a = crate::mlx_handle::f32_array(x)?;
    let (data, n, dim) = crate::convert::flat(&a)?;
    let g = crate::mlx_handle::detach(py, || {
        build_knn_graph_mlx(
            (data, n, dim),
            &metric,
            Some(k),
            build_k,
            max_iters,
            n_trees,
            delta,
            rho,
            refine_knn,
            seed,
            parse_annsearch_verbosity(verbose),
        )
        .map(|g| {
            flatten(KnnGraph::from_rows(
                &g.knn_graph,
                g.n,
                g.k,
                include_self,
                return_distance,
            ))
        })
    })
    .map_err(crate::error::AnnErr)?;
    to_numpy(py, g)
}
