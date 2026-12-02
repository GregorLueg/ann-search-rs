//! PiPNN handle.
//!
//! A flat graph built without beam searches: overlapping leaves from ball
//! carving, one GEMM per leaf, HashPrune reservoirs and a final RobustPrune.
//! Only the knobs worth turning are exposed; the rest stay at the crate's
//! defaults. The alpha is `f32` in the library regardless of the index element
//! type, so no cast is needed here.

use ann_search_rs::cpu::pipnn::{PipnnIndex, PipnnParams};
use ann_search_rs::parse_annsearch_verbosity;
use ann_search_rs::{build_pipnn_index, query_pipnn_index, query_pipnn_self};
use pyo3::prelude::*;

use crate::dispatch::{build_dispatch, query_arm, self_arm, QueryOut};
use crate::handle::ann_handle;

ann_handle!(PyPipnn, PipnnInner, PipnnIndex, "Pipnn", {
    /// Partition, link the leaves and prune.
    ///
    /// ### Params
    ///
    /// * `x` - Samples by features, C-contiguous float32 or float64.
    /// * `metric` - Already validated by the Python layer; never Manhattan.
    /// * `r` - Maximum out-degree.
    /// * `alpha` - RobustPrune slack on squared distances.
    /// * `leaf_k` - Nearest in-leaf neighbours each point sends, both ways.
    /// * `c_max` - Largest leaf.
    /// * `c_min` - Partition children below this are merged.
    /// * `l_max` - HashPrune reservoir slots per node, at most 255.
    /// * `fanout` - Leaders each point joins, per recursion depth.
    /// * `replicas` - Independent partitions streamed into the reservoirs.
    /// * `random_links` - Random candidates added to each final prune pool.
    /// * `seed` - Fixes the partition and so the graph.
    /// * `verbose` - `0` quiet, `1` normal, `2` detailed. Prints to the process
    ///   stdout, not `sys.stdout`.
    ///
    /// ### Returns
    ///
    /// The built handle, or the library's error for a bad parameter or input.
    #[staticmethod]
    #[pyo3(signature = (
        x, *, metric, r, alpha, leaf_k, c_max, c_min, l_max, fanout, replicas,
        random_links, seed = 42, verbose = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn build(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        metric: String,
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
    ) -> PyResult<Self> {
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
        build_dispatch!(py, x, PipnnInner, |data, n, dim| {
            build_pipnn_index(
                (data, n, dim),
                Some(params.clone()),
                &metric,
                seed,
                parse_annsearch_verbosity(verbose),
            )
        })
    }

    /// Beam search from the entry point for external queries.
    ///
    /// ### Params
    ///
    /// * `q` - Queries by features, matching the index's float type.
    /// * `k` - Neighbours per query.
    /// * `ef_search` - Beam width, or `None` for the library default. Raise
    ///   for recall.
    /// * `return_distance` - Skips the copy into numpy, not the computation.
    /// * `verbose` - `0` quiet, `1` normal, `2` detailed. Prints to the process
    ///   stdout, not `sys.stdout`.
    ///
    /// ### Returns
    ///
    /// `(indices, distances)`, dense and padded. See [`QueryOut`].
    #[pyo3(signature = (q, k, *, ef_search = None, return_distance = true, verbose = 0))]
    fn query<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'py, PyAny>,
        k: usize,
        ef_search: Option<usize>,
        return_distance: bool,
        verbose: usize,
    ) -> PyResult<QueryOut<'py>> {
        match &self.inner {
            PipnnInner::F32(idx) => query_arm!(py, q, k, f32, "float32", |data, n, dim| {
                query_pipnn_index(
                    (data, n, dim),
                    idx,
                    k,
                    ef_search,
                    return_distance,
                    parse_annsearch_verbosity(verbose),
                )
            }),
            PipnnInner::F64(idx) => query_arm!(py, q, k, f64, "float64", |data, n, dim| {
                query_pipnn_index(
                    (data, n, dim),
                    idx,
                    k,
                    ef_search,
                    return_distance,
                    parse_annsearch_verbosity(verbose),
                )
            }),
        }
    }

    /// Full kNN graph over the indexed data.
    ///
    /// ### Params
    ///
    /// * `k` - Neighbours per point.
    /// * `ef_search` - Beam width, or `None` for the library default.
    /// * `return_distance` - Skips the copy into numpy, not the computation.
    /// * `verbose` - `0` quiet, `1` normal, `2` detailed. Prints to the process
    ///   stdout, not `sys.stdout`.
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` for every indexed point. See [`QueryOut`].
    #[pyo3(signature = (k, *, ef_search = None, return_distance = true, verbose = 0))]
    fn query_self<'py>(
        &self,
        py: Python<'py>,
        k: usize,
        ef_search: Option<usize>,
        return_distance: bool,
        verbose: usize,
    ) -> PyResult<QueryOut<'py>> {
        match &self.inner {
            PipnnInner::F32(idx) => self_arm!(py, k, || query_pipnn_self(
                idx,
                k,
                ef_search,
                return_distance,
                parse_annsearch_verbosity(verbose)
            )),
            PipnnInner::F64(idx) => self_arm!(py, k, || query_pipnn_self(
                idx,
                k,
                ef_search,
                return_distance,
                parse_annsearch_verbosity(verbose)
            )),
        }
    }
});
