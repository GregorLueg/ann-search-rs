//! Exhaustive SAQ index. Rotates the data into its principal components,
//! splits them into segments with their own code widths, and encodes each
//! segment with CAQ. See [`crate::binary::saq`].
//!
//! The PCA mean is the only centre: every vector is coded against it and the
//! whole dataset is one cell, block-scanned as in
//! [`crate::binary::saq::scan`]. An optional vector store reranks the best
//! estimates exactly.

use bytemuck::Pod;
use faer::Par;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::num::NonZero;
use std::path::Path;
use std::time::Instant;
use thousands::*;

use crate::binary::rabitq::fastscan::BLOCKED_ARCH;
use crate::binary::saq::scan::*;
use crate::binary::saq::space::*;
use crate::binary::saq::*;
use crate::binary::vec_store::*;
use crate::prelude::*;
use crate::utils::pack_knn_results;
use crate::utils::verbosity::{BuildLog, QueryProgress};

/// Queries prepared together on the batch path: one GEMM each for the PCA
/// projection and the segment rotations, then a parallel scan. Bounds the
/// prepared buffers. Not tuned.
const QUERY_TILE: usize = 1024;

/// One query's result: neighbour indices and their distances.
type QueryHit<T> = (Vec<usize>, Vec<T>);

/////////////////////////
// ExhaustiveIndexSaq //
/////////////////////////

/// Exhaustive index with SAQ quantisation
///
/// Scans every code, optionally reranked from a vector store.
// `bound` is pinned because the skipped `vector_store` field makes serde
// infer a spurious `T: Default`
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: AnnSearchFloat")
)]
pub struct ExhaustiveIndexSaq<T> {
    /// PCA mean, `dim`
    mean: Vec<T>,
    /// Principal axes as rows, `dim * dim`, by decreasing variance
    components: Vec<T>,
    /// Input dimensionality
    dim: usize,
    /// `dim` rounded up to [`SEGMENT_UNIT`]
    padded_dim: usize,
    /// Distance metric
    metric: Dist,
    /// Per-dimension variance in PCA space, `padded_dim`
    variance: Vec<T>,
    /// One store per planned segment, vectors in input order
    segments: Vec<SegmentStore<T>>,
    /// Width of the variance-only bound
    var_bound_m: T,
    /// Number of vectors
    n: usize,
    /// [`BLOCKED_ARCH`] the sign planes were packed for
    blocked_arch: u8,
    /// Optional vector store that is saved in binary on disk
    #[cfg_attr(feature = "serialise", serde(skip))]
    vector_store: Option<VectorStore<T>>,
    /// Fingerprint of `vector_store`, checked when it is re-opened after a
    /// load. Only read by the `serialise` feature.
    #[cfg_attr(not(feature = "serialise"), allow(dead_code))]
    store_fingerprint: Option<u64>,
}

impl<T> ExhaustiveIndexSaq<T>
where
    T: AnnSearchFloat + Pod,
{
    /// Build an exhaustive SAQ index
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix (n × dim)
    /// * `metric` - Distance metric, squared Euclidean or cosine
    /// * `params` - Quantiser parameters, see [`SaqParams`]
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start, stages and end
    ///
    /// ### Returns
    ///
    /// Initialised self
    pub fn build(
        data: impl AnnMatrix<T>,
        metric: Dist,
        params: SaqParams,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        Self::build_inner(data, metric, params, seed, verbosity, None)
    }

    /// Build an exhaustive SAQ index with a vector store for reranking
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix (n × dim)
    /// * `metric` - Distance metric, squared Euclidean or cosine
    /// * `params` - Quantiser parameters, see [`SaqParams`]
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start, stages and end
    /// * `save_path` - Directory for the vector store
    /// * `store_encoding` - Precision the store keeps the rows at
    ///
    /// ### Returns
    ///
    /// Initialised self
    pub fn build_with_vector_store(
        data: impl AnnMatrix<T>,
        metric: Dist,
        params: SaqParams,
        seed: usize,
        verbosity: Verbosity,
        save_path: impl AsRef<Path>,
        store_encoding: StoreEncoding,
    ) -> Result<Self, AnnSearchErrors> {
        Self::build_inner(
            data,
            metric,
            params,
            seed,
            verbosity,
            Some((save_path.as_ref(), store_encoding)),
        )
    }

    /// Shared build path.
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix (n × dim)
    /// * `metric` - Distance metric
    /// * `params` - Quantiser parameters
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start, stages and end
    /// * `store` - Directory and encoding for a vector store, if any
    ///
    /// ### Returns
    ///
    /// Initialised self
    fn build_inner(
        data: impl AnnMatrix<T>,
        metric: Dist,
        params: SaqParams,
        seed: usize,
        verbosity: Verbosity,
        store: Option<(&Path, StoreEncoding)>,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("Exhaustive-SAQ index", verbosity);
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }
        validate_params(&params)?;
        let (mut vectors, n, dim) = data.into_row_major();
        let padded_dim = dim.next_multiple_of(SEGMENT_UNIT);

        // The store keeps the raw rows, so it is written before cosine
        // normalises them in place.
        let vector_store = match store {
            Some((path, encoding)) => {
                let norms: Vec<T> = vectors.par_chunks(dim).map(compute_l2_norm).collect();
                Some(VectorStore::create(
                    path, &vectors, &norms, n, dim, encoding,
                )?)
            }
            None => None,
        };
        let store_fingerprint = vector_store.as_ref().map(|s| s.fingerprint());
        if metric == Dist::Cosine {
            normalise_rows(&mut vectors, dim);
        }

        let (space, pca) = fit_space(&vectors, n, dim, &params, seed, verbosity);
        drop(vectors);

        let start = Instant::now();
        let offsets = [0, n as u32];
        let segments = space
            .plan
            .iter()
            .enumerate()
            .map(|(s, &seg)| {
                encode_segment(
                    seg,
                    &pca,
                    padded_dim,
                    &[],
                    &offsets,
                    None,
                    &params,
                    seed as u64 + SEGMENT_SEED_STRIDE * (s as u64 + 1),
                )
            })
            .collect();
        if verbosity.detailed_verbosity() {
            println!(
                " Encoded {} vectors in {:.2?}",
                n.separate_with_underscores(),
                start.elapsed()
            );
        }

        log.finish();

        Ok(Self {
            mean: space.mean,
            components: space.components,
            dim,
            padded_dim,
            metric,
            variance: space.variance,
            segments,
            var_bound_m: T::from_f32(params.var_bound_m).unwrap(),
            n,
            blocked_arch: BLOCKED_ARCH,
            vector_store,
            store_fingerprint,
        })
    }

    /// The segment plan the index was built with.
    ///
    /// ### Returns
    ///
    /// Segments in dimension order
    pub fn plan(&self) -> Vec<SaqSegment> {
        self.segments.iter().map(|s| s.seg).collect()
    }

    /// Query for k nearest neighbours on the SAQ estimate alone
    ///
    /// ### Params
    ///
    /// * `query_vec` - Query vector
    /// * `k` - Number of neighbours to return
    ///
    /// ### Returns
    ///
    /// Tuple of (indices, estimated distances): squared Euclidean, or the
    /// cosine distance
    pub fn query(
        &self,
        query_vec: &[T],
        k: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        Ok(estimates(self.metric, self.scan(query_vec, k)?))
    }

    /// Query with exact reranking of the best `rerank_factor * k` estimates
    ///
    /// ### Params
    ///
    /// * `query_vec` - Query vector
    /// * `k` - Number of neighbours to return
    /// * `rerank_factor` - Shortlist size as a multiple of `k`
    ///
    /// ### Returns
    ///
    /// Tuple of (indices, exact distances)
    pub fn query_reranking(
        &self,
        query_vec: &[T],
        k: usize,
        rerank_factor: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        let candidates = self.scan(query_vec, k * rerank_factor.max(1))?;
        self.rerank(query_vec, candidates, k)
    }

    /// Query a batch on the tiled path
    ///
    /// Per tile of [`QUERY_TILE`] queries, the PCA projection and the segment
    /// rotations are one GEMM each, then the queries scan in parallel. Same
    /// results as [`Self::query`] and [`Self::query_reranking`] up to float
    /// rounding.
    ///
    /// ### Params
    ///
    /// * `queries` - Row-major queries
    /// * `dim` - Columns of `queries`
    /// * `k` - Number of neighbours
    /// * `rerank_factor` - `Some(f)` reranks the `f * k` best estimates
    ///   exactly, `None` returns the estimates
    /// * `return_dist` - Whether to return distances
    /// * `verbosity` - Prints start, progress and end
    ///
    /// ### Returns
    ///
    /// Tuple of (knn_indices, optional distances)
    pub fn query_batch(
        &self,
        queries: &[T],
        dim: usize,
        k: usize,
        rerank_factor: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<T> {
        if dim != self.dim {
            return Err(AnnSearchErrors::DimensionMismatch {
                index_dim: self.dim,
                query_dim: dim,
            });
        }
        if rerank_factor.is_some() && self.vector_store.is_none() {
            return Err(AnnSearchErrors::VectorStoreNotAvailable);
        }
        let nq = queries.len() / dim;
        let progress = QueryProgress::new("Exhaustive-SAQ index", nq, false, verbosity);
        let mut results = Vec::with_capacity(nq);
        for tile in queries.chunks(QUERY_TILE * dim) {
            results.extend(self.query_tile(tile, k, rerank_factor, &progress)?);
        }
        progress.finish();
        Ok(pack_knn_results(results, return_dist))
    }

    /// kNN graph over the indexed vectors, queried from the vector store
    ///
    /// ### Params
    ///
    /// * `k` - Number of neighbours
    /// * `rerank_factor` - `Some(f)` reranks the `f * k` best estimates
    ///   exactly, `None` returns the estimates
    /// * `return_dist` - Whether to return distances
    /// * `verbosity` - Prints start, progress and end
    ///
    /// ### Returns
    ///
    /// Tuple of (knn_indices, optional distances)
    pub fn generate_knn(
        &self,
        k: usize,
        rerank_factor: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<T> {
        let store = self
            .vector_store
            .as_ref()
            .ok_or(AnnSearchErrors::VectorStoreNotAvailable)?;
        let progress = QueryProgress::new("Exhaustive-SAQ index", self.n, true, verbosity);

        let mut results = Vec::with_capacity(self.n);
        let mut rows = vec![T::zero(); QUERY_TILE.min(self.n) * self.dim];
        for lo in (0..self.n).step_by(QUERY_TILE) {
            let hi = (lo + QUERY_TILE).min(self.n);
            let tile = &mut rows[..(hi - lo) * self.dim];
            tile.par_chunks_mut(self.dim)
                .enumerate()
                .for_each(|(j, r)| r.copy_from_slice(&store.row(lo + j)));
            results.extend(self.query_tile(tile, k, rerank_factor, &progress)?);
        }
        progress.finish();

        Ok(pack_knn_results(results, return_dist))
    }

    /// Returns the size of the index in bytes, vector store excluded
    ///
    /// ### Returns
    ///
    /// The memory footprint in bytes
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + (self.mean.capacity() + self.components.capacity() + self.variance.capacity())
                * std::mem::size_of::<T>()
            + self
                .segments
                .iter()
                .map(|s| s.memory_usage_bytes())
                .sum::<usize>()
    }

    /// One tile of [`Self::query_batch`].
    ///
    /// ### Params
    ///
    /// * `rows` - Row-major queries, `dim` per row
    /// * `k` - Number of neighbours
    /// * `rerank_factor` - Rerank shortlist as a multiple of `k`, if any
    /// * `progress` - Ticked once per query
    ///
    /// ### Returns
    ///
    /// Per query, (indices, distances)
    fn query_tile(
        &self,
        rows: &[T],
        k: usize,
        rerank_factor: Option<usize>,
        progress: &QueryProgress,
    ) -> Result<Vec<QueryHit<T>>, AnnSearchErrors> {
        let (dim, pd) = (self.dim, self.padded_dim);
        let nt = rows.len() / dim;
        let k_scan = (k * rerank_factor.unwrap_or(1).max(1)).min(self.n);
        let par = Par::Rayon(NonZero::new(rayon::current_num_threads().max(1)).unwrap());

        let mut normed = rows.to_vec();
        if self.metric == Dist::Cosine {
            normalise_rows(&mut normed, dim);
        }
        let q_pca = project_all(&normed, nt, dim, pd, &self.mean, &self.components);
        let q_rot = rotate_tile(&self.segments, &q_pca, nt, par);

        (0..nt)
            .into_par_iter()
            .map(|i| {
                let rot: Vec<&[T]> = self
                    .segments
                    .iter()
                    .zip(&q_rot)
                    .map(|(s, r)| &r[i * s.seg.dim..(i + 1) * s.seg.dim])
                    .collect();
                let cands = self.scan_prepared(&q_pca[i * pd..(i + 1) * pd], &rot, k_scan)?;
                progress.tick();
                match rerank_factor {
                    Some(_) => self.rerank(&rows[i * dim..(i + 1) * dim], cands, k),
                    None => Ok(estimates(self.metric, cands)),
                }
            })
            .collect()
    }

    /// Exact distances from the vector store for a shortlist, best `k` kept.
    fn rerank(
        &self,
        query_vec: &[T],
        candidates: Vec<Candidate<T>>,
        k: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        rerank(
            self.vector_store.as_ref(),
            self.metric,
            query_vec,
            candidates,
            k,
        )
    }

    /// Re-pack the sign planes if they were saved on another architecture.
    #[cfg_attr(not(feature = "serialise"), allow(dead_code))]
    fn reblock_for_this_arch(&mut self) {
        if self.blocked_arch == BLOCKED_ARCH {
            return;
        }
        let offsets = [0, self.n as u32];
        for seg in self.segments.iter_mut() {
            seg.reblock(&offsets, self.blocked_arch);
        }
        self.blocked_arch = BLOCKED_ARCH;
    }

    /// Best `k` estimates over every vector.
    ///
    /// ### Params
    ///
    /// * `query_vec` - Query vector
    /// * `k` - Number of neighbours
    ///
    /// ### Returns
    ///
    /// `(estimated squared distance, original index)` pairs, ascending
    fn scan(&self, query_vec: &[T], k: usize) -> Result<Vec<Candidate<T>>, AnnSearchErrors> {
        if query_vec.len() != self.dim {
            return Err(AnnSearchErrors::DimensionMismatch {
                index_dim: self.dim,
                query_dim: query_vec.len(),
            });
        }
        let mut q = query_vec.to_vec();
        if self.metric == Dist::Cosine {
            normalise_rows(&mut q, self.dim);
        }
        let q_pca = project_one(&q, &self.mean, &self.components, self.padded_dim);
        let q_rot: Vec<Vec<T>> = self
            .segments
            .iter()
            .map(|s| {
                s.rotator
                    .rotate(&q_pca[s.seg.start..s.seg.start + s.seg.dim])
            })
            .collect();
        let rot: Vec<&[T]> = q_rot.iter().map(|r| r.as_slice()).collect();
        self.scan_prepared(&q_pca, &rot, k.min(self.n))
    }

    /// The scan once the query is projected and rotated.
    ///
    /// ### Params
    ///
    /// * `q_pca` - Query in PCA coordinates, `padded_dim` long
    /// * `q_rot` - Rotated query per segment
    /// * `k` - Number of neighbours, at most `n`
    ///
    /// ### Returns
    ///
    /// `(estimated squared distance, original index)` pairs, ascending
    fn scan_prepared(
        &self,
        q_pca: &[T],
        q_rot: &[&[T]],
        k: usize,
    ) -> Result<Vec<Candidate<T>>, AnnSearchErrors> {
        let sq: Vec<SegmentQuery<T>> = self
            .segments
            .iter()
            .zip(q_rot)
            .map(|(s, r)| segment_query(s, q_pca, r, &self.variance, self.var_bound_m))
            .collect::<Result<_, _>>()?;
        let q2: Vec<T> = sq.iter().map(|q| q.norm_sq()).collect();

        let mut heap: BinaryHeap<Candidate<T>> = BinaryHeap::with_capacity(k + 1);
        scan_cell(&self.segments, &sq, &q2, 0, 0, self.n, None, k, &mut heap);
        Ok(heap.into_sorted_vec())
    }
}

/////////////
// IndexIo //
/////////////

#[cfg(feature = "serialise")]
use crate::utils::staging::StagedFiles;

#[cfg(feature = "serialise")]
impl<T> IndexIo for ExhaustiveIndexSaq<T>
where
    T: AnnSearchFloat + Pod,
{
    type Elem = T;

    const KIND: &'static str = "exhaustive_saq";

    fn stage_aux(&self, dir: &Path, staged: &mut StagedFiles) -> Result<(), AnnSearchErrors> {
        match &self.vector_store {
            Some(store) => store.stage_copy_into(dir, staged),
            None => Ok(()),
        }
    }

    fn load_aux(&mut self, dir: &Path) -> Result<(), AnnSearchErrors> {
        self.vector_store = VectorStore::open_for(dir, self.store_fingerprint, self.n, self.dim)?;
        self.reblock_for_this_arch();
        Ok(())
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::exhaustive::ExhaustiveIndex;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use rand_distr::StandardNormal;
    use std::collections::HashSet;

    /// Low-rank Gaussian data with a decaying spectrum, `n * dim`.
    fn decaying_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut out = Vec::with_capacity(n * dim);
        for _ in 0..n {
            for d in 0..dim {
                let z: f64 = rng.sample(StandardNormal);
                out.push((z / (1.0 + d as f64 / 8.0)) as f32);
            }
        }
        out
    }

    /// Mean recall@k against exact search.
    fn recall(
        index: &ExhaustiveIndexSaq<f32>,
        data: &[f32],
        dim: usize,
        k: usize,
        rerank: Option<usize>,
    ) -> f64 {
        let n = data.len() / dim;
        let exact = ExhaustiveIndex::new((data, n, dim), Dist::SquaredEuclidean, Verbosity::Quiet);
        let n_q = 100;
        let mut hits = 0usize;
        for i in 0..n_q {
            let q = &data[i * dim..(i + 1) * dim];
            let (truth, _) = exact.query(q, k).unwrap();
            let (got, _) = match rerank {
                Some(f) => index.query_reranking(q, k, f).unwrap(),
                None => index.query(q, k).unwrap(),
            };
            let truth: HashSet<_> = truth.into_iter().collect();
            hits += got.iter().filter(|i| truth.contains(i)).count();
        }
        hits as f64 / (n_q * k) as f64
    }

    /// More bits must buy recall, with and without segmentation.
    #[test]
    fn test_recall_rises_with_bits() {
        let (n, dim) = (4_000, 128);
        let data = decaying_data(n, dim, 3);
        for segmentation in [true, false] {
            let r: Vec<f64> = [2.0, 6.0]
                .iter()
                .map(|&b| {
                    let index = ExhaustiveIndexSaq::build(
                        (&data[..], n, dim),
                        Dist::SquaredEuclidean,
                        SaqParams::new(b, segmentation),
                        42,
                        Verbosity::Quiet,
                    )
                    .unwrap();
                    recall(&index, &data, dim, 10, None)
                })
                .collect();
            assert!(r[1] > r[0], "segmentation {segmentation}: {r:?}");
            assert!(r[1] > 0.8, "segmentation {segmentation}: {r:?}");
        }
    }

    #[test]
    fn test_rerank_recovers_exact_neighbours() {
        let (n, dim) = (2_000, 64);
        let data = decaying_data(n, dim, 4);
        let dir = tempfile::tempdir().unwrap();
        let index = ExhaustiveIndexSaq::build_with_vector_store(
            (&data[..], n, dim),
            Dist::SquaredEuclidean,
            SaqParams::new(4.0, true),
            42,
            Verbosity::Quiet,
            dir.path(),
            StoreEncoding::Full,
        )
        .unwrap();
        assert!(recall(&index, &data, dim, 10, Some(10)) > 0.98);
    }

    /// GEMM against per-row dot products can flip near ties, so the batch
    /// path is held to near-identical neighbours, not bit equality.
    #[test]
    fn test_batch_path_matches_single_queries() {
        let (n, dim) = (2_000, 128);
        let data = decaying_data(n, dim, 6);
        let dir = tempfile::tempdir().unwrap();
        for metric in [Dist::SquaredEuclidean, Dist::Cosine] {
            let index = ExhaustiveIndexSaq::build_with_vector_store(
                (&data[..], n, dim),
                metric,
                SaqParams::new(4.0, true),
                42,
                Verbosity::Quiet,
                dir.path(),
                StoreEncoding::Full,
            )
            .unwrap();
            let queries = &data[..300 * dim];
            for rerank in [None, Some(10)] {
                let (batch, _) = index
                    .query_batch(queries, dim, 10, rerank, false, Verbosity::Quiet)
                    .unwrap();
                let mut same = 0;
                for (q, b) in queries.chunks_exact(dim).zip(&batch) {
                    let single = match rerank {
                        Some(f) => index.query_reranking(q, 10, f),
                        None => index.query(q, 10),
                    }
                    .unwrap()
                    .0;
                    same += single.iter().filter(|i| b.contains(i)).count();
                }
                assert!(
                    same as f64 / 3_000.0 > 0.99,
                    "{metric:?} {rerank:?}: {same}"
                );
            }
        }
    }

    #[test]
    fn test_cosine_self_query_finds_itself() {
        let (n, dim) = (2_000, 64);
        let data = decaying_data(n, dim, 5);
        let dir = tempfile::tempdir().unwrap();
        let index = ExhaustiveIndexSaq::build_with_vector_store(
            (&data[..], n, dim),
            Dist::Cosine,
            SaqParams::new(6.0, true),
            42,
            Verbosity::Quiet,
            dir.path(),
            StoreEncoding::Full,
        )
        .unwrap();
        let (knn, _) = index
            .generate_knn(5, Some(10), false, Verbosity::Quiet)
            .unwrap();
        let found = knn
            .iter()
            .enumerate()
            .filter(|(i, row)| row[0] == *i)
            .count();
        assert!(found as f64 > 0.95 * n as f64, "{found}");
    }

    #[test]
    fn test_dimension_padding_and_wrong_query_dim() {
        let (n, dim) = (1_000, 50);
        let data = decaying_data(n, dim, 7);
        let index = ExhaustiveIndexSaq::build(
            (&data[..], n, dim),
            Dist::SquaredEuclidean,
            SaqParams::new(4.0, true),
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        assert_eq!(index.plan().iter().map(|s| s.dim).sum::<usize>(), 64);
        let (idx, dist) = index.query(&data[..dim], 5).unwrap();
        assert_eq!(idx.len(), 5);
        assert!(dist.windows(2).all(|w| w[0] <= w[1]));
        assert!(matches!(
            index.query(&data[..dim - 1], 5),
            Err(AnnSearchErrors::DimensionMismatch { .. })
        ));
    }
}
