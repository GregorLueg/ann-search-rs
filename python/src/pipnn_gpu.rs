//! PiPNN GPU handle.
//!
//! The graph is built on the CPU exactly as for `Pipnn`, then the vectors and
//! graph move to the device and queries run the CAGRA beam search over them.
//! Queries take `&self`, so unlike `CagraGpu` the handle can be shared across
//! threads.

use ann_search_rs::cpu::pipnn::PipnnParams;
use ann_search_rs::gpu::pipnn_gpu::PipnnIndexGpu;
use ann_search_rs::parse_annsearch_verbosity;
use ann_search_rs::{build_pipnn_index_gpu, query_pipnn_index_gpu, query_pipnn_index_gpu_self};
use pyo3::prelude::*;

use crate::cagra_gpu::cagra_params;
use crate::dispatch::QueryOut;
use crate::gpu_handle::{default_device, f32_array, gpu_handle};

gpu_handle!(PyPipnnGpu, PipnnIndexGpu, "PipnnGpu", {
    /// Build the graph on the CPU and upload it with the vectors.
    ///
    /// ### Params
    ///
    /// * `x` - Samples by features, C-contiguous float32.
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
        let a = f32_array!(x);
        let (data, n, dim) = crate::convert::flat(&a)?;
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
        let inner = py
            .detach(|| {
                crate::pool::run(|| {
                    build_pipnn_index_gpu::<f32>(
                        (data, n, dim),
                        Some(params),
                        &metric,
                        seed,
                        parse_annsearch_verbosity(verbose),
                        default_device(),
                    )
                })
            })
            .map_err(crate::error::AnnErr)?;
        Ok(Self { inner, n, dim })
    }

    /// Beam-search the graph for external queries.
    ///
    /// ### Params
    ///
    /// * `q` - Queries by features, C-contiguous float32.
    /// * `k` - Neighbours per query.
    /// * `beam_width` - Beam width, or `None` to size it from `k`.
    /// * `max_beam_iters` - Iteration cap, or `None`.
    /// * `n_entry_points` - Graph entry points, or `None`.
    /// * `expand_per_iter` - Neighbours explored per iteration, or `None`.
    /// * `half_vectors` - fp16 walk with f32 rescoring, or `None` to decide
    ///   from the device memory budget.
    /// * `return_distance` - Skips the copy into numpy, not the computation.
    /// * `verbose` - `0` quiet, `1` normal, `2` detailed. Prints to the process
    ///   stdout, not `sys.stdout`.
    ///
    /// ### Returns
    ///
    /// `(indices, distances)`, dense and padded. See [`QueryOut`].
    #[pyo3(signature = (
        q, k, *, beam_width = None, max_beam_iters = None, n_entry_points = None,
        expand_per_iter = None, half_vectors = None, return_distance = true, verbose = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn query<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'py, PyAny>,
        k: usize,
        beam_width: Option<usize>,
        max_beam_iters: Option<usize>,
        n_entry_points: Option<usize>,
        expand_per_iter: Option<usize>,
        half_vectors: Option<bool>,
        return_distance: bool,
        verbose: usize,
    ) -> PyResult<QueryOut<'py>> {
        let a = f32_array!(q);
        let (data, n, dim) = crate::convert::flat(&a)?;
        let params = cagra_params(
            k,
            beam_width,
            max_beam_iters,
            n_entry_points,
            expand_per_iter,
            half_vectors,
        );
        let idx = &self.inner;
        let (ids, dists) = py
            .detach(|| {
                crate::pool::run(|| {
                    query_pipnn_index_gpu(
                        (data, n, dim),
                        idx,
                        k,
                        params,
                        return_distance,
                        parse_annsearch_verbosity(verbose),
                    )
                })
            })
            .map_err(crate::error::AnnErr)?;
        crate::dispatch::pack(py, ids, dists, k)
    }

    /// Full kNN graph over the indexed data via the beam search.
    ///
    /// ### Params
    ///
    /// * `k` - Neighbours per point.
    /// * `beam_width` - Beam width, or `None` to size it from `k`.
    /// * `max_beam_iters` - Iteration cap, or `None`.
    /// * `n_entry_points` - Graph entry points, or `None`.
    /// * `expand_per_iter` - Neighbours explored per iteration, or `None`.
    /// * `half_vectors` - fp16 walk with f32 rescoring, or `None` to decide
    ///   from the device memory budget.
    /// * `return_distance` - Skips the copy into numpy, not the computation.
    /// * `verbose` - `0` quiet, `1` normal, `2` detailed. Prints to the process
    ///   stdout, not `sys.stdout`.
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` for every indexed point. See [`QueryOut`].
    #[pyo3(signature = (
        k, *, beam_width = None, max_beam_iters = None, n_entry_points = None,
        expand_per_iter = None, half_vectors = None, return_distance = true, verbose = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn query_self<'py>(
        &self,
        py: Python<'py>,
        k: usize,
        beam_width: Option<usize>,
        max_beam_iters: Option<usize>,
        n_entry_points: Option<usize>,
        expand_per_iter: Option<usize>,
        half_vectors: Option<bool>,
        return_distance: bool,
        verbose: usize,
    ) -> PyResult<QueryOut<'py>> {
        let params = cagra_params(
            k,
            beam_width,
            max_beam_iters,
            n_entry_points,
            expand_per_iter,
            half_vectors,
        );
        let idx = &self.inner;
        let (ids, dists) = py
            .detach(|| {
                crate::pool::run(|| {
                    query_pipnn_index_gpu_self(
                        idx,
                        k,
                        params,
                        return_distance,
                        parse_annsearch_verbosity(verbose),
                    )
                })
            })
            .map_err(crate::error::AnnErr)?;
        crate::dispatch::pack(py, ids, dists, k)
    }
});
