//! HNSW-ZoomSQ8 handle.
//!
//! An HNSW linked on exact distances and searched on cell-residual 8-bit
//! codes, one step size per k-means cell. Vectors that do not fit their cell's
//! grid are kept exactly.

use ann_search_rs::parse_annsearch_verbosity;
use ann_search_rs::quantised::zoom_sq_codec::HnswZoomSqIndex;
use ann_search_rs::{build_hnsw_zoom_sq_index, query_hnsw_zoom_sq_index, query_hnsw_zoom_sq_self};
use pyo3::prelude::*;

use crate::dispatch::{build_dispatch, query_arm, self_arm, QueryOut};
use crate::handle::ann_handle;

ann_handle!(
    PyHnswZoomSq,
    HnswZoomSqInner,
    HnswZoomSqIndex,
    "HnswZoomSq",
    method,
    {
        /// Cluster, encode the residuals and build the graph.
        ///
        /// ### Params
        ///
        /// * `x` - Samples by features, C-contiguous float32 or float64.
        /// * `m` - Edges per node on the upper layers; the base layer gets
        ///   `2 * m`.
        /// * `ef_construction` - Candidate list size during insertion.
        /// * `metric` - Already validated by the Python layer. Manhattan is not
        ///   supported and the library rejects it.
        /// * `nlist` - Cells for the codes, or `None` for `sqrt(n)`.
        /// * `step_trim` - Fraction of each cell's pooled `|residual|` values
        ///   allowed past the code range, or `None` for the crate default.
        /// * `int_query` - Score on the query rounded to `i16` instead of the
        ///   float query.
        /// * `seed` - Fixes the level assignment and the k-means
        ///   initialisation.
        /// * `verbose` - `0` quiet, `1` normal, `2` detailed. Prints to the
        ///   process stdout, not `sys.stdout`.
        ///
        /// ### Returns
        ///
        /// The built handle, or a clustering, parameter or unsupported-metric
        /// error.
        #[staticmethod]
        #[pyo3(signature = (
            x, *, m, ef_construction, metric, nlist = None, step_trim = None,
            int_query = false, seed = 42, verbose = 0
        ))]
        #[allow(clippy::too_many_arguments)]
        fn build(
            py: Python<'_>,
            x: &Bound<'_, PyAny>,
            m: usize,
            ef_construction: usize,
            metric: String,
            nlist: Option<usize>,
            step_trim: Option<f64>,
            int_query: bool,
            seed: usize,
            verbose: usize,
        ) -> PyResult<Self> {
            build_dispatch!(py, x, HnswZoomSqInner, |data, n, dim| {
                build_hnsw_zoom_sq_index(
                    (data, n, dim),
                    m,
                    ef_construction,
                    &metric,
                    nlist,
                    step_trim,
                    int_query,
                    seed,
                    parse_annsearch_verbosity(verbose),
                )
            })
        }

        /// Search the graph for external queries.
        ///
        /// ### Params
        ///
        /// * `q` - Queries by features, matching the index's float type.
        /// * `k` - Neighbours per query.
        /// * `ef_search` - Candidate list size. Raise for recall.
        /// * `return_distance` - Skips the copy into numpy, not the computation.
        /// * `verbose` - `0` quiet, `1` normal, `2` detailed.
        ///
        /// ### Returns
        ///
        /// `(indices, distances)`. Distances are the codec's estimate. See
        /// [`QueryOut`].
        #[pyo3(signature = (q, k, *, ef_search, return_distance = true, verbose = 0))]
        fn query<'py>(
            &self,
            py: Python<'py>,
            q: &Bound<'py, PyAny>,
            k: usize,
            ef_search: usize,
            return_distance: bool,
            verbose: usize,
        ) -> PyResult<QueryOut<'py>> {
            match &self.inner {
                HnswZoomSqInner::F32(idx) => {
                    query_arm!(py, q, k, f32, "float32", |data, n, dim| {
                        query_hnsw_zoom_sq_index(
                            (data, n, dim),
                            idx,
                            k,
                            ef_search,
                            return_distance,
                            parse_annsearch_verbosity(verbose),
                        )
                    })
                }
                HnswZoomSqInner::F64(idx) => {
                    query_arm!(py, q, k, f64, "float64", |data, n, dim| {
                        query_hnsw_zoom_sq_index(
                            (data, n, dim),
                            idx,
                            k,
                            ef_search,
                            return_distance,
                            parse_annsearch_verbosity(verbose),
                        )
                    })
                }
            }
        }

        /// Full kNN graph over the indexed data.
        ///
        /// ### Params
        ///
        /// * `k` - Neighbours per point.
        /// * `ef_search` - Candidate list size. Raise for recall.
        /// * `return_distance` - Skips the copy into numpy, not the computation.
        /// * `verbose` - `0` quiet, `1` normal, `2` detailed.
        ///
        /// ### Returns
        ///
        /// `(indices, distances)` for every indexed point. See [`QueryOut`].
        #[pyo3(signature = (k, *, ef_search, return_distance = true, verbose = 0))]
        fn query_self<'py>(
            &self,
            py: Python<'py>,
            k: usize,
            ef_search: usize,
            return_distance: bool,
            verbose: usize,
        ) -> PyResult<QueryOut<'py>> {
            match &self.inner {
                HnswZoomSqInner::F32(idx) => self_arm!(py, k, || query_hnsw_zoom_sq_self(
                    idx,
                    k,
                    ef_search,
                    return_distance,
                    parse_annsearch_verbosity(verbose)
                )),
                HnswZoomSqInner::F64(idx) => self_arm!(py, k, || query_hnsw_zoom_sq_self(
                    idx,
                    k,
                    ef_search,
                    return_distance,
                    parse_annsearch_verbosity(verbose)
                )),
            }
        }
    }
);
