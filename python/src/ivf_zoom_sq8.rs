//! IVF-ZoomSQ8 handle.
//!
//! Inverted file with each posting list held as signed 8-bit codes of the
//! residual to its centroid, one step size per cell. Vectors that do not fit
//! their cell's grid are kept exactly.

use ann_search_rs::parse_annsearch_verbosity;
use ann_search_rs::prelude::DimensionValidation;
use ann_search_rs::quantised::ivf_zoom_sq8::IvfZoomSq8Index;
use ann_search_rs::{build_ivf_zoom_sq8_index, query_ivf_zoom_sq8_index, query_ivf_zoom_sq8_self};
use pyo3::prelude::*;

use crate::dispatch::{build_dispatch, query_arm, self_arm, QueryOut};
use crate::handle::ann_handle;
use crate::kmeans::kmeans_params;

ann_handle!(
    PyIvfZoomSq8,
    IvfZoomSq8Inner,
    IvfZoomSq8Index,
    "IvfZoomSq8",
    method,
    {
        /// Cluster the data and encode each list's residuals.
        ///
        /// ### Params
        ///
        /// * `x` - Samples by features, C-contiguous float32 or float64.
        /// * `metric` - Already validated by the Python layer. Manhattan is not
        ///   supported and the library rejects it.
        /// * `nlist` - Voronoi cells, or `None` for `sqrt(n)`.
        /// * `kmeans_algorithm` - `"emeans"` (default) or `"lloyd"`.
        /// * `kmeans_epochs` - e-means epochs, or `None` for the crate default.
        /// * `kmeans_iters` - Lloyd iterations, or `None` for 30. Lloyd's only.
        /// * `kmeans_balanced` - Reseed starved centroids each iteration. Lloyd's
        ///   only.
        /// * `step_trim` - Fraction of each cell's pooled `|residual|` values
        ///   allowed past the code range, or `None` for the crate default.
        /// * `seed` - Fixes the k-means initialisation.
        /// * `verbose` - `0` quiet, `1` normal, `2` detailed. Prints to the process
        ///   stdout, not `sys.stdout`.
        ///
        /// ### Returns
        ///
        /// The built handle, or a clustering, parameter or unsupported-metric
        /// error.
        #[staticmethod]
        #[pyo3(signature = (
            x, *, metric, nlist = None, kmeans_algorithm = String::from("emeans"), kmeans_epochs = None, kmeans_iters = None, kmeans_balanced = false,
            step_trim = None, seed = 42, verbose = 0
        ))]
        #[allow(clippy::too_many_arguments)]
        fn build(
            py: Python<'_>,
            x: &Bound<'_, PyAny>,
            metric: String,
            nlist: Option<usize>,
            kmeans_algorithm: String,
            kmeans_epochs: Option<f64>,
            kmeans_iters: Option<usize>,
            kmeans_balanced: bool,
            step_trim: Option<f64>,
            seed: usize,
            verbose: usize,
        ) -> PyResult<Self> {
            let kmp = kmeans_params(
                &kmeans_algorithm,
                kmeans_epochs,
                kmeans_iters,
                kmeans_balanced,
            )?;
            build_dispatch!(py, x, IvfZoomSq8Inner, |data, n, dim| {
                build_ivf_zoom_sq8_index(
                    (data, n, dim),
                    nlist,
                    kmp,
                    &metric,
                    seed,
                    step_trim,
                    parse_annsearch_verbosity(verbose),
                )
            })
        }

        /// Probe the nearest cells for external queries.
        ///
        /// ### Params
        ///
        /// * `q` - Queries by features, matching the index's float type.
        /// * `k` - Neighbours per query.
        /// * `nprobe` - Cells to visit, or `None` for `sqrt(nlist)`.
        /// * `return_distance` - Skips the copy into numpy, not the computation.
        /// * `verbose` - `0` quiet, `1` normal, `2` detailed.
        ///
        /// ### Returns
        ///
        /// `(indices, distances)`, dense and padded. See [`QueryOut`].
        #[pyo3(signature = (q, k, *, nprobe = None, return_distance = true, verbose = 0))]
        fn query<'py>(
            &self,
            py: Python<'py>,
            q: &Bound<'py, PyAny>,
            k: usize,
            nprobe: Option<usize>,
            return_distance: bool,
            verbose: usize,
        ) -> PyResult<QueryOut<'py>> {
            match &self.inner {
                IvfZoomSq8Inner::F32(idx) => {
                    query_arm!(py, q, k, f32, "float32", |data, n, dim| {
                        query_ivf_zoom_sq8_index(
                            (data, n, dim),
                            idx,
                            k,
                            nprobe,
                            return_distance,
                            parse_annsearch_verbosity(verbose),
                        )
                    })
                }
                IvfZoomSq8Inner::F64(idx) => {
                    query_arm!(py, q, k, f64, "float64", |data, n, dim| {
                        query_ivf_zoom_sq8_index(
                            (data, n, dim),
                            idx,
                            k,
                            nprobe,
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
        /// * `nprobe` - Cells to visit, or `None` for the heuristic.
        /// * `return_distance` - Skips the copy into numpy, not the computation.
        /// * `verbose` - `0` quiet, `1` normal, `2` detailed.
        ///
        /// ### Returns
        ///
        /// `(indices, distances)` for every indexed point. See [`QueryOut`].
        #[pyo3(signature = (k, *, nprobe = None, return_distance = true, verbose = 0))]
        fn query_self<'py>(
            &self,
            py: Python<'py>,
            k: usize,
            nprobe: Option<usize>,
            return_distance: bool,
            verbose: usize,
        ) -> PyResult<QueryOut<'py>> {
            match &self.inner {
                IvfZoomSq8Inner::F32(idx) => self_arm!(py, k, || query_ivf_zoom_sq8_self(
                    idx,
                    k,
                    nprobe,
                    return_distance,
                    parse_annsearch_verbosity(verbose)
                )),
                IvfZoomSq8Inner::F64(idx) => self_arm!(py, k, || query_ivf_zoom_sq8_self(
                    idx,
                    k,
                    nprobe,
                    return_distance,
                    parse_annsearch_verbosity(verbose)
                )),
            }
        }
    }
);
