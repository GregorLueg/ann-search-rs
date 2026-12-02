//! PiPNN graph searched on MLX: the CPU build ([`PipnnIndex`]), then the
//! graph, the vectors and a host-built forest router go to the device and
//! queries run through the CAGRA beam search in [`crate::mlx::cagra_mlx`].
//! f32 only.

use crate::cpu::pipnn::{PipnnIndex, PipnnParams};
use crate::mlx::cagra_mlx::*;
use crate::prelude::*;
use crate::utils::rp_forest::host_forest_router;
use crate::utils::verbosity::BuildLog;
use crate::utils::DimensionValidation;
use std::time::Instant;

/// Router leaf size the forest depth aims for, as the MLX NN-Descent forest
const ROUTER_TARGET_LEAF: usize = 64;

/// Marks an empty slot in the device graph
const SENTINEL: u32 = 0x7FFF_FFFF;

/// PiPNN graph index searched on MLX. f32 only.
///
/// Holds an MLX stream, which is thread affine: build and query on the same
/// thread. The raw handles keep this type `!Send` and `!Sync`.
pub struct PipnnIndexMlx {
    /// Number of vectors
    pub n: usize,
    /// Dimensionality
    pub dim: usize,
    /// Distance metric
    metric: Dist,
    /// Graph degree
    r: usize,
    /// Host copy of the graph, stored order, for self-query entries
    graph: Vec<u32>,
    /// Stored row to input row
    original_ids: Vec<u32>,
    /// Device searcher over the stored order
    searcher: CagraSearchMlx,
}

impl DimensionValidation for PipnnIndexMlx {
    fn dim(&self) -> usize {
        self.dim
    }
}

impl PipnnIndexMlx {
    /// Build the PiPNN graph on the CPU and move it to MLX for searching.
    ///
    /// ### Params
    ///
    /// * `data` - Vectors, `n x dim`
    /// * `metric` - Euclidean or Cosine
    /// * `params` - PiPNN build parameters
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start and end at `Normal`, stages at `Detailed`
    ///
    /// ### Returns
    ///
    /// The index, or an error for Manhattan, a bad parameter or an empty input
    pub fn build(
        data: impl AnnMatrix<f32>,
        metric: Dist,
        params: &PipnnParams,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("PiPNN-MLX index", verbosity);
        let start = Instant::now();
        let cpu = PipnnIndex::<f32>::build(data, metric, params, seed, Verbosity::Quiet)?;
        if verbosity.detailed_verbosity() {
            println!(" Built PiPNN graph (CPU) in {:.2?}", start.elapsed());
        }
        let n = cpu.n;
        let dim = cpu.dim;
        let (vectors, mut graph, r, entry, original_ids) = cpu.into_parts();
        graph
            .iter_mut()
            .filter(|x| **x == u32::MAX)
            .for_each(|x| *x = SENTINEL);

        let start = Instant::now();
        let router = host_forest_router(&vectors, n, dim, ROUTER_TARGET_LEAF, seed);
        // Stored vectors are unit length under Cosine, so the kernel's
        // `1 - cos` is PiPNN's reported distance.
        let mut searcher =
            CagraSearchMlx::new(&vectors, n, dim, metric, graph.clone(), r, entry)?;
        searcher.attach_router(&router)?;
        if verbosity.detailed_verbosity() {
            println!(" Router and device upload in {:.2?}", start.elapsed());
        }
        log.finish();
        Ok(Self {
            n,
            dim,
            metric,
            r,
            graph,
            original_ids,
            searcher,
        })
    }

    /// Query the index.
    ///
    /// ### Params
    ///
    /// * `queries_flat` - Row-major queries, `n_queries * dim`
    /// * `n_queries` - Number of queries
    /// * `k` - Neighbours per query
    /// * `query_params` - Beam parameters; `None` scales them to `k`
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` per query, ascending, in input ids
    pub fn query_batch(
        &self,
        queries_flat: &[f32],
        n_queries: usize,
        k: usize,
        query_params: Option<CagraMlxSearchParams>,
    ) -> KnnResult<f32> {
        let (mut idx, dist) =
            self.searcher
                .search(queries_flat, n_queries, k, query_params, None, 0)?;
        for row in idx.iter_mut() {
            row.iter_mut()
                .for_each(|j| *j = self.original_ids[*j] as usize);
        }
        Ok((idx, dist))
    }

    /// kNN of every stored vector, each search starting at the point itself
    /// and strided picks from its graph row.
    ///
    /// ### Params
    ///
    /// * `k` - Neighbours per point, the point itself included
    /// * `query_params` - Beam parameters; `None` scales them to `k`
    /// * `seed` - Seed for the entry top-up
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` per point in input order, ascending
    pub fn self_query(
        &self,
        k: usize,
        query_params: Option<CagraMlxSearchParams>,
        seed: usize,
    ) -> KnnResult<f32> {
        let params = query_params.unwrap_or_else(|| CagraMlxSearchParams::from_k(k));
        let entries = self_entry_points(&self.graph, self.r, self.n, params.get_n_entry(), seed);
        let (idx, dist) = self
            .searcher
            .self_search(k, Some(params), Some(&entries), seed)?;
        let mut out_idx = vec![Vec::new(); self.n];
        let mut out_dist = vec![Vec::new(); self.n];
        for (i, (row, d)) in idx.into_iter().zip(dist).enumerate() {
            let o = self.original_ids[i] as usize;
            out_idx[o] = row
                .into_iter()
                .map(|j| self.original_ids[j] as usize)
                .collect();
            out_dist[o] = d;
        }
        Ok((out_idx, out_dist))
    }

    /// Distance metric the index was built with.
    ///
    /// ### Returns
    ///
    /// The metric
    pub fn metric(&self) -> Dist {
        self.metric
    }

    /// Size of the index in bytes, host plus device copies.
    ///
    /// ### Returns
    ///
    /// Number of bytes used
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.graph.capacity() * size_of::<u32>()
            + self.original_ids.capacity() * size_of::<u32>()
            + self.searcher.memory_usage_bytes()
    }
}
