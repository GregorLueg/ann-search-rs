//! PiPNN graph searched on the GPU: the CPU build ([`PipnnIndex`]), then the
//! graph and vectors go to the device and queries run through the CAGRA beam
//! search in [`crate::gpu::cagra_gpu_search`], entered from a host-built
//! forest router.

use cubecl::prelude::Client;
use cubecl::Device;
use cubecl_utils_rs::prelude::*;
use std::sync::Mutex;
use std::time::Instant;

use crate::cpu::pipnn::{PipnnIndex, PipnnParams};
use crate::gpu::cagra_gpu_search::*;
use crate::gpu::nndescent_gpu::device_rows;
use crate::prelude::*;
use crate::utils::rp_forest::{host_forest_router, router_entry_points, self_entry_points, ForestRouter};
use crate::utils::verbosity::BuildLog;
use crate::utils::DimensionValidation;

/// Router leaf size the forest depth aims for
const ROUTER_TARGET_LEAF: usize = 64;

/// Marks an empty slot in the device graph
const SENTINEL: u32 = 0x7FFF_FFFF;

/// PiPNN graph index searched on the GPU.
pub struct PipnnIndexGpu<T: AnnSearchFloat + CubeclFloat> {
    /// Number of vectors
    pub n: usize,
    /// Dimensionality
    pub dim: usize,
    /// Distance metric
    metric: Dist,
    /// Graph degree
    r: usize,
    /// Fixed entry, always the first of each query's entries
    entry: u32,
    /// Vectors in stored order, unit length under Cosine
    vectors_flat: Vec<T>,
    /// Host copy of the graph, stored order, `SENTINEL` in empty slots
    graph: Vec<u32>,
    /// Stored row to input row
    original_ids: Vec<u32>,
    /// Query entry router over the stored vectors
    router: ForestRouter<T>,
    /// CubeCL device
    device: Device,
    /// Device vectors, `[n, dim_padded]`
    vectors_gpu: GpuTensor<T>,
    /// fp16 copy of `vectors_gpu` for the walk, made on first use
    half_rows: Mutex<HalfRows>,
    /// Device graph, `[n, r]`
    graph_gpu: GpuTensor<u32>,
    /// Device copy of `router`, `None` when it has no levels
    router_gpu: Option<RouterGpu<T>>,
}

impl<T: AnnSearchFloat + CubeclFloat> DimensionValidation for PipnnIndexGpu<T> {
    fn dim(&self) -> usize {
        self.dim
    }
}

impl<T> PipnnIndexGpu<T>
where
    T: AnnSearchFloat + CubeclFloat + ThreadLocalSearchState,
{
    /// Build the PiPNN graph on the CPU and move it to the GPU for searching.
    ///
    /// ### Params
    ///
    /// * `data` - Vectors, `n x dim`
    /// * `metric` - Euclidean or Cosine
    /// * `params` - PiPNN build parameters
    /// * `seed` - Random seed
    /// * `device` - CubeCL device
    /// * `verbosity` - Prints start and end at `Normal`, stages at `Detailed`
    ///
    /// ### Returns
    ///
    /// The index, or an error for Manhattan, a bad parameter or an empty input
    pub fn build(
        data: impl AnnMatrix<T>,
        metric: Dist,
        params: &PipnnParams,
        seed: usize,
        device: Device,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("PiPNN-GPU index", verbosity);
        let start = Instant::now();
        let cpu = PipnnIndex::<T>::build(data, metric, params, seed, Verbosity::Quiet)?;
        if verbosity.detailed_verbosity() {
            println!(" Built PiPNN graph (CPU) in {:.2?}", start.elapsed());
        }
        let n = cpu.n;
        let dim = cpu.dim;
        let (vectors_flat, mut graph, r, entry, original_ids) = cpu.into_parts();
        graph
            .iter_mut()
            .filter(|x| **x == u32::MAX)
            .for_each(|x| *x = SENTINEL);

        let start = Instant::now();
        let router = host_forest_router(&vectors_flat, n, dim, ROUTER_TARGET_LEAF, seed);
        let client = device.client();
        let dim_padded = dim.next_multiple_of(LINE_SIZE);
        let rows = device_rows(&vectors_flat, n, dim, dim_padded, metric);
        let vectors_gpu = GpuTensor::<T>::from_slice(&rows, vec![n, dim_padded], &client)?;
        drop(rows);
        let graph_gpu = GpuTensor::<u32>::from_slice(&graph, vec![n, r], &client)?;
        let router_gpu = RouterGpu::new(&router, dim, &client)?;
        if verbosity.detailed_verbosity() {
            println!(" Router and device upload in {:.2?}", start.elapsed());
        }
        log.finish();
        Ok(Self {
            n,
            dim,
            metric,
            r,
            entry,
            vectors_flat,
            graph,
            original_ids,
            router,
            device,
            vectors_gpu,
            half_rows: Mutex::new(HalfRows::Untried),
            graph_gpu,
            router_gpu,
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
    /// * `seed` - Seed for the kernel's entry top-up
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` per query, ascending, in input ids
    pub fn query_batch(
        &self,
        queries_flat: &[T],
        n_queries: usize,
        k: usize,
        query_params: Option<CagraGpuSearchParams>,
        seed: usize,
    ) -> KnnResult<T> {
        self.check_dim(queries_flat.len() / n_queries.max(1))?;
        let params = query_params.unwrap_or_else(|| CagraGpuSearchParams::from_k(k));
        let client = self.device.client();
        // The plane kernel routes on the device; the host walk is the
        // fallback for the serial kernel.
        let routed = self
            .router_gpu
            .as_ref()
            .filter(|_| plane_search_available(&GpuLimits::from_client(&client)))
            .map(|r| (r, self.entry));
        let entries = if routed.is_some() {
            Vec::new()
        } else {
            router_entry_points(
                &self.router,
                &self.vectors_flat,
                None,
                self.dim,
                self.metric,
                self.entry,
                queries_flat,
                n_queries,
                params.get_n_entry(),
            )
        };
        let half = self.half_rows(params.half_vectors, &client)?;
        let (mut idx, dist) = cagra_search_batch_gpu(
            queries_flat,
            n_queries,
            self.dim,
            &self.vectors_gpu,
            half.as_ref(),
            &self.graph_gpu,
            self.n,
            self.r,
            k,
            self.metric == Dist::Cosine,
            seed,
            &params,
            Some(&entries),
            routed,
            &client,
        )?;
        for row in idx.iter_mut() {
            row.iter_mut()
                .for_each(|j| *j = self.original_ids[*j] as usize);
        }
        Ok((idx, dist))
    }

    /// The fp16 copy this search walks on, made on first use.
    ///
    /// ### Params
    ///
    /// * `choice` - `half_vectors` from the search parameters
    /// * `client` - GPU compute client
    ///
    /// ### Returns
    ///
    /// The fp16 tensor, or `None` to walk on f32
    fn half_rows(
        &self,
        choice: Option<bool>,
        client: &Client,
    ) -> Result<Option<GpuTensor<half::f16>>, AnnSearchErrors> {
        let dim_padded = self.dim.next_multiple_of(LINE_SIZE);
        resolve_half_rows(
            &self.half_rows,
            choice,
            || device_rows(&self.vectors_flat, self.n, self.dim, dim_padded, self.metric).into_owned(),
            self.n,
            dim_padded,
            client,
        )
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
        query_params: Option<CagraGpuSearchParams>,
        seed: usize,
    ) -> KnnResult<T> {
        let params = query_params.unwrap_or_else(|| CagraGpuSearchParams::from_k(k));
        let entries = self_entry_points(
            &self.graph,
            self.r,
            self.n,
            params.get_n_entry(),
            seed,
        );
        let client = self.device.client();
        let half = self.half_rows(params.half_vectors, &client)?;
        let (idx, dist) = cagra_search_batch_gpu(
            &self.vectors_flat,
            self.n,
            self.dim,
            &self.vectors_gpu,
            half.as_ref(),
            &self.graph_gpu,
            self.n,
            self.r,
            k,
            self.metric == Dist::Cosine,
            seed,
            &params,
            Some(&entries),
            None,
            &client,
        )?;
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

    /// Host memory of the index in bytes; device copies not counted.
    ///
    /// ### Returns
    ///
    /// Number of bytes used
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.vectors_flat.capacity() * size_of::<T>()
            + (self.graph.capacity() + self.original_ids.capacity()) * size_of::<u32>()
    }
}
