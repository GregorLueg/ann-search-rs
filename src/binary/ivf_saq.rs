//! Inverted file SAQ index. Rotates the data into its principal components,
//! splits them into segments with their own code widths, and encodes each
//! IVF residual segment with CAQ. See [`crate::binary::saq`].
//!
//! The scan follows the reference, see [`crate::binary::saq::scan`]. Unlike
//! the reference, an optional vector store reranks the best estimates exactly.

use bytemuck::Pod;
use faer::{Accum, Mat, MatRef, Par};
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
use crate::utils::gemm::gemm;
use crate::utils::k_means_utils::*;
use crate::utils::pack_knn_results;
use crate::utils::verbosity::{BuildLog, QueryProgress};

////////////
// Consts //
////////////

/// Queries prepared together on the batch path: one GEMM each for the PCA
/// projection, the segment rotations and the centroid distances, then a
/// parallel scan. Bounds the prepared buffers. Not tuned.
const QUERY_TILE: usize = 1024;

/// One query's result: neighbour indices and their distances.
type QueryHit<T> = (Vec<usize>, Vec<T>);

/// Most rows k-means trains on.
const MAX_K_MEANS_SAMPLES: usize = 250_000;

/// k-means training rows per centroid.
const K_MEANS_SAMPLES_PER_CENTROID: usize = 256;

/////////////////
// IvfIndexSaq //
/////////////////

/// IVF index with SAQ quantisation
///
/// Two-stage search: IVF routing on float centroids in PCA space, then SAQ
/// distance estimation within the probed clusters, optionally reranked from
/// a vector store.
// `bound` is pinned because the skipped `vector_store` field makes serde
// infer a spurious `T: Default`
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: AnnSearchFloat")
)]
pub struct IvfIndexSaq<T> {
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
    /// One store per planned segment
    segments: Vec<SegmentStore<T>>,
    /// Centroids in PCA space, `nlist * padded_dim`
    centroids: Vec<T>,
    /// Centroid norms, for the shared probing code
    centroids_norm: Vec<T>,
    /// Number of IVF cells
    nlist: usize,
    /// CSR offsets into the cluster-ordered vectors, `nlist + 1`
    offsets: Vec<u32>,
    /// Original row index per CSR position
    vector_indices: Vec<u32>,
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

impl<T> CentroidDistance<T> for IvfIndexSaq<T>
where
    T: AnnSearchFloat,
{
    fn centroids(&self) -> &[T] {
        &self.centroids
    }

    /// Padded: the centroids live in the padded PCA space.
    #[allow(clippy::misnamed_getters)]
    fn dim(&self) -> usize {
        self.padded_dim
    }

    fn nlist(&self) -> usize {
        self.nlist
    }

    /// Always squared Euclidean: cosine data is normalised before the PCA,
    /// where it no longer has unit norm but the distance order is the same.
    fn metric(&self) -> Dist {
        Dist::SquaredEuclidean
    }

    fn centroids_norm(&self) -> &[T] {
        &self.centroids_norm
    }
}

impl<T> IvfIndexSaq<T>
where
    T: AnnSearchFloat + Pod,
{
    /// Build an IVF-SAQ index
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix (n × dim)
    /// * `metric` - Distance metric, squared Euclidean or cosine
    /// * `nlist` - Number of IVF cells (defaults to sqrt(n))
    /// * `k_means_params` - Optional k-means training parameters, see
    ///   [KMeansTrainingParams]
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
        nlist: Option<usize>,
        k_means_params: Option<KMeansTrainingParams>,
        params: SaqParams,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        Self::build_inner(
            data,
            metric,
            nlist,
            k_means_params,
            params,
            seed,
            verbosity,
            None,
        )
    }

    /// Build an IVF-SAQ index with a vector store for reranking
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix (n × dim)
    /// * `metric` - Distance metric, squared Euclidean or cosine
    /// * `nlist` - Number of IVF cells (defaults to sqrt(n))
    /// * `k_means_params` - Optional k-means training parameters, see
    ///   [KMeansTrainingParams]
    /// * `params` - Quantiser parameters, see [`SaqParams`]
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start, stages and end
    /// * `save_path` - Directory for the vector store
    /// * `store_encoding` - Precision the store keeps the rows at
    ///
    /// ### Returns
    ///
    /// Initialised self
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_vector_store(
        data: impl AnnMatrix<T>,
        metric: Dist,
        nlist: Option<usize>,
        k_means_params: Option<KMeansTrainingParams>,
        params: SaqParams,
        seed: usize,
        verbosity: Verbosity,
        save_path: impl AsRef<Path>,
        store_encoding: StoreEncoding,
    ) -> Result<Self, AnnSearchErrors> {
        Self::build_inner(
            data,
            metric,
            nlist,
            k_means_params,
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
    /// * `nlist` - Number of IVF cells (defaults to sqrt(n))
    /// * `k_means_params` - Optional k-means training parameters
    /// * `params` - Quantiser parameters
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start, stages and end
    /// * `store` - Directory and encoding for a vector store, if any
    ///
    /// ### Returns
    ///
    /// Initialised self
    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        data: impl AnnMatrix<T>,
        metric: Dist,
        nlist: Option<usize>,
        k_means_params: Option<KMeansTrainingParams>,
        params: SaqParams,
        seed: usize,
        verbosity: Verbosity,
        store: Option<(&Path, StoreEncoding)>,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("IVF-SAQ index", verbosity);
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }
        validate_params(&params)?;
        let (mut vectors, n, dim) = data.into_row_major();
        let padded_dim = dim.next_multiple_of(SEGMENT_UNIT);

        let norms: Vec<T> = vectors.par_chunks(dim).map(compute_l2_norm).collect();

        // The store keeps the raw rows, so it is written before cosine
        // normalises them in place.
        let vector_store = match store {
            Some((path, encoding)) => Some(VectorStore::create(
                path, &vectors, &norms, n, dim, encoding,
            )?),
            None => None,
        };
        let store_fingerprint = vector_store.as_ref().map(|s| s.fingerprint());

        if metric == Dist::Cosine {
            vectors
                .par_chunks_mut(dim)
                .zip(norms.par_iter())
                .for_each(|(v, &norm)| {
                    if norm > T::epsilon() {
                        v.iter_mut().for_each(|x| *x /= norm);
                    }
                });
        }
        drop(norms);

        let (space, pca) = fit_space(&vectors, n, dim, &params, seed, verbosity);
        drop(vectors);

        // IVF
        let nlist = nlist.unwrap_or((n as f32).sqrt() as usize).max(1);
        let n_train = (K_MEANS_SAMPLES_PER_CENTROID * nlist)
            .min(MAX_K_MEANS_SAMPLES)
            .min(n)
            .max(1);
        let start = Instant::now();
        let (training, _) = sample_vectors(&pca, padded_dim, n, n_train, seed);
        let centroids = train_centroids(
            &training,
            padded_dim,
            n_train,
            nlist,
            &Dist::SquaredEuclidean,
            k_means_params,
            seed,
            Verbosity::Quiet,
        )?;
        drop(training);
        if verbosity.detailed_verbosity() {
            println!(
                " Trained k-means ({} centroids, {} samples) in {:.2?}",
                nlist.separate_with_underscores(),
                n_train.separate_with_underscores(),
                start.elapsed()
            );
        }
        let centroids_norm: Vec<T> = centroids
            .chunks_exact(padded_dim)
            .map(compute_l2_norm)
            .collect();
        let assignments = assign_all_parallel(
            &pca,
            &[],
            padded_dim,
            n,
            &centroids,
            &centroids_norm,
            nlist,
            &Dist::SquaredEuclidean,
        );
        let (offsets, vector_indices) = build_csr(&assignments, nlist);
        drop(assignments);

        // Encode
        let start = Instant::now();
        let segments = space
            .plan
            .iter()
            .enumerate()
            .map(|(s, &seg)| {
                encode_segment(
                    seg,
                    &pca,
                    padded_dim,
                    &centroids,
                    &offsets,
                    Some(&vector_indices),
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
            centroids,
            centroids_norm,
            nlist,
            offsets,
            vector_indices,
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
    /// * `nprobe` - Number of IVF cells to probe. If None, uses sqrt(nlist)
    ///
    /// ### Returns
    ///
    /// Tuple of (indices, estimated distances): squared Euclidean, or the
    /// cosine distance
    pub fn query(
        &self,
        query_vec: &[T],
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        Ok(self.estimates(self.scan(query_vec, k, nprobe)?))
    }

    /// Query with exact reranking of the best `rerank_factor * k` estimates
    ///
    /// ### Params
    ///
    /// * `query_vec` - Query vector
    /// * `k` - Number of neighbours to return
    /// * `nprobe` - Number of IVF cells to probe. If None, uses sqrt(nlist)
    /// * `rerank_factor` - Shortlist size as a multiple of `k`
    ///
    /// ### Returns
    ///
    /// Tuple of (indices, exact distances)
    pub fn query_reranking(
        &self,
        query_vec: &[T],
        k: usize,
        nprobe: Option<usize>,
        rerank_factor: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        let candidates = self.scan(query_vec, k * rerank_factor.max(1), nprobe)?;
        self.rerank(query_vec, candidates, k)
    }

    /// Query a batch on the tiled path
    ///
    /// Per tile of [`QUERY_TILE`] queries, the PCA projection, the segment
    /// rotations and the centroid distances are one GEMM each, then the
    /// queries scan in parallel. Same results as [`Self::query`] and
    /// [`Self::query_reranking`] up to float rounding.
    ///
    /// ### Params
    ///
    /// * `queries` - Row-major queries
    /// * `dim` - Columns of `queries`
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of IVF cells to probe. If None, uses sqrt(nlist)
    /// * `rerank_factor` - `Some(f)` reranks the `f * k` best estimates
    ///   exactly, `None` returns the estimates
    /// * `return_dist` - Whether to return distances
    /// * `verbosity` - Prints start, progress and end
    ///
    /// ### Returns
    ///
    /// Tuple of (knn_indices, optional distances)
    #[allow(clippy::too_many_arguments)]
    pub fn query_batch(
        &self,
        queries: &[T],
        dim: usize,
        k: usize,
        nprobe: Option<usize>,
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
        let progress = QueryProgress::new("IVF-SAQ index", nq, false, verbosity);
        let mut results = Vec::with_capacity(nq);
        for tile in queries.chunks(QUERY_TILE * dim) {
            results.extend(self.query_tile(tile, k, nprobe, rerank_factor, &progress)?);
        }
        progress.finish();
        Ok(pack_knn_results(results, return_dist))
    }

    /// One tile of [`Self::query_batch`].
    ///
    /// ### Params
    ///
    /// * `rows` - Row-major queries, `dim` per row
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of IVF cells to probe. If None, uses sqrt(nlist)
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
        nprobe: Option<usize>,
        rerank_factor: Option<usize>,
        progress: &QueryProgress,
    ) -> Result<Vec<QueryHit<T>>, AnnSearchErrors> {
        let (dim, pd) = (self.dim, self.padded_dim);
        let nt = rows.len() / dim;
        let nprobe = self.resolve_nprobe(nprobe);
        let k_scan = (k * rerank_factor.unwrap_or(1).max(1)).min(self.n);
        let par = Par::Rayon(NonZero::new(rayon::current_num_threads().max(1)).unwrap());

        let mut normed = rows.to_vec();
        if self.metric == Dist::Cosine {
            normalise_rows(&mut normed, dim);
        }
        let q_pca = project_all(&normed, nt, dim, pd, &self.mean, &self.components);
        let q_pca_mat = MatRef::from_row_major_slice(&q_pca, nt, pd);

        let q_rot = rotate_tile(&self.segments, &q_pca, nt, par);

        // |c|^2 - 2 <q, c>: the centroid ranking without the |q|^2 constant
        let cent = MatRef::from_row_major_slice(&self.centroids, self.nlist, pd);
        let mut dots = Mat::<T>::zeros(nt, self.nlist);
        gemm(
            dots.as_mut(),
            Accum::Replace,
            q_pca_mat,
            cent.transpose(),
            T::one(),
            par,
        );
        let two = T::one() + T::one();

        (0..nt)
            .into_par_iter()
            .map(|i| {
                let mut cluster_dists: Vec<(T, usize)> = (0..self.nlist)
                    .map(|c| {
                        let n = self.centroids_norm[c];
                        (n * n - two * dots[(i, c)], c)
                    })
                    .collect();
                let rot: Vec<&[T]> = self
                    .segments
                    .iter()
                    .zip(&q_rot)
                    .map(|(s, r)| &r[i * s.seg.dim..(i + 1) * s.seg.dim])
                    .collect();
                let cands = self.scan_prepared(
                    &q_pca[i * pd..(i + 1) * pd],
                    &rot,
                    &mut cluster_dists,
                    k_scan,
                    nprobe,
                )?;
                progress.tick();
                match rerank_factor {
                    Some(_) => self.rerank(&rows[i * dim..(i + 1) * dim], cands, k),
                    None => Ok(self.estimates(cands)),
                }
            })
            .collect()
    }

    /// Estimates as returned to the caller.
    fn estimates(&self, cands: Vec<Candidate<T>>) -> (Vec<usize>, Vec<T>) {
        estimates(self.metric, cands)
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

    /// kNN graph over the indexed vectors, queried from the vector store
    ///
    /// ### Params
    ///
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of IVF cells to probe. If None, uses sqrt(nlist)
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
        nprobe: Option<usize>,
        rerank_factor: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<T> {
        let store = self
            .vector_store
            .as_ref()
            .ok_or(AnnSearchErrors::VectorStoreNotAvailable)?;
        let progress = QueryProgress::new("IVF-SAQ index", self.n, true, verbosity);

        let mut results = Vec::with_capacity(self.n);
        let mut rows = vec![T::zero(); QUERY_TILE.min(self.n) * self.dim];
        for lo in (0..self.n).step_by(QUERY_TILE) {
            let hi = (lo + QUERY_TILE).min(self.n);
            let tile = &mut rows[..(hi - lo) * self.dim];
            tile.par_chunks_mut(self.dim)
                .enumerate()
                .for_each(|(j, r)| r.copy_from_slice(&store.row(lo + j)));
            results.extend(self.query_tile(tile, k, nprobe, rerank_factor, &progress)?);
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
        let t = std::mem::size_of::<T>();
        std::mem::size_of_val(self)
            + (self.mean.capacity()
                + self.components.capacity()
                + self.variance.capacity()
                + self.centroids.capacity()
                + self.centroids_norm.capacity())
                * t
            + (self.offsets.capacity() + self.vector_indices.capacity()) * 4
            + self
                .segments
                .iter()
                .map(|s| s.memory_usage_bytes())
                .sum::<usize>()
    }

    /// Re-pack the sign planes if they were saved on another architecture.
    #[cfg_attr(not(feature = "serialise"), allow(dead_code))]
    fn reblock_for_this_arch(&mut self) {
        if self.blocked_arch == BLOCKED_ARCH {
            return;
        }
        for seg in self.segments.iter_mut() {
            seg.reblock(&self.offsets, self.blocked_arch);
        }
        self.blocked_arch = BLOCKED_ARCH;
    }

    //////////
    // Scan //
    //////////

    /// Best `k` estimates over the probed cells.
    ///
    /// ### Params
    ///
    /// * `query_vec` - Query vector
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of IVF cells to probe. If None, uses sqrt(nlist)
    ///
    /// ### Returns
    ///
    /// `(estimated squared distance, original index)` pairs, ascending
    fn scan(
        &self,
        query_vec: &[T],
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<Vec<Candidate<T>>, AnnSearchErrors> {
        if query_vec.len() != self.dim {
            return Err(AnnSearchErrors::DimensionMismatch {
                index_dim: self.dim,
                query_dim: query_vec.len(),
            });
        }
        let nprobe = self.resolve_nprobe(nprobe);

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
        let mut cluster_dists = self.get_centroids_prenorm(&q_pca, nprobe);
        self.scan_prepared(&q_pca, &rot, &mut cluster_dists, k.min(self.n), nprobe)
    }

    /// `nprobe` as given, else `sqrt(nlist)`, capped at `nlist`.
    ///
    /// ### Params
    ///
    /// * `nprobe` - Requested cells, if any
    ///
    /// ### Returns
    ///
    /// Cells to probe
    fn resolve_nprobe(&self, nprobe: Option<usize>) -> usize {
        nprobe
            .unwrap_or_else(|| ((self.nlist as f64).sqrt() as usize).max(1))
            .min(self.nlist)
    }

    /// The scan once the query is projected, rotated and ranked against the
    /// centroids.
    ///
    /// ### Params
    ///
    /// * `q_pca` - Query in PCA coordinates, `padded_dim` long
    /// * `q_rot` - Rotated query per segment
    /// * `cluster_dists` - `(rank key, cluster)` for every cluster
    /// * `k` - Number of neighbours, at most `n`
    /// * `nprobe` - Cells to probe
    ///
    /// ### Returns
    ///
    /// `(estimated squared distance, original index)` pairs, ascending
    fn scan_prepared(
        &self,
        q_pca: &[T],
        q_rot: &[&[T]],
        cluster_dists: &mut [(T, usize)],
        k: usize,
        nprobe: usize,
    ) -> Result<Vec<Candidate<T>>, AnnSearchErrors> {
        let sq: Vec<SegmentQuery<T>> = self
            .segments
            .iter()
            .zip(q_rot)
            .map(|(s, r)| segment_query(s, q_pca, r, &self.variance, self.var_bound_m))
            .collect::<Result<_, _>>()?;

        let probed = select_probed_clusters(cluster_dists, &self.offsets, nprobe, k);

        let mut heap: BinaryHeap<Candidate<T>> = BinaryHeap::with_capacity(k + 1);
        let mut q2 = vec![T::zero(); self.segments.len()];
        for c in probed {
            for ((d, s), q) in q2.iter_mut().zip(&self.segments).zip(&sq) {
                *d = q.dist_to_centroid(s, c);
            }
            let base = self.offsets[c] as usize;
            let size = self.offsets[c + 1] as usize - base;
            scan_cell(
                &self.segments,
                &sq,
                &q2,
                c,
                base,
                size,
                Some(&self.vector_indices),
                k,
                &mut heap,
            );
        }
        Ok(heap.into_sorted_vec())
    }
}

/////////////
// Helpers //
/////////////

/// CSR layout of the cluster assignments.
///
/// ### Params
///
/// * `assignments` - Cluster per vector
/// * `nlist` - Number of clusters
///
/// ### Returns
///
/// `(offsets, vector_indices)`: cluster `c` holds
/// `vector_indices[offsets[c]..offsets[c + 1]]`
fn build_csr(assignments: &[u32], nlist: usize) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0u32; nlist + 1];
    for &a in assignments {
        offsets[a as usize + 1] += 1;
    }
    for c in 0..nlist {
        offsets[c + 1] += offsets[c];
    }
    let mut fill = offsets.clone();
    let mut vector_indices = vec![0u32; assignments.len()];
    for (i, &a) in assignments.iter().enumerate() {
        vector_indices[fill[a as usize] as usize] = i as u32;
        fill[a as usize] += 1;
    }
    (offsets, vector_indices)
}

/////////////
// IndexIo //
/////////////

#[cfg(feature = "serialise")]
use crate::utils::staging::StagedFiles;

#[cfg(feature = "serialise")]
impl<T> IndexIo for IvfIndexSaq<T>
where
    T: AnnSearchFloat + Pod,
{
    type Elem = T;

    const KIND: &'static str = "ivf_saq";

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

    /// Mean recall@k of the index against exact search.
    fn recall(
        index: &IvfIndexSaq<f32>,
        data: &[f32],
        dim: usize,
        k: usize,
        nprobe: usize,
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
                Some(f) => index.query_reranking(q, k, Some(nprobe), f).unwrap(),
                None => index.query(q, k, Some(nprobe)).unwrap(),
            };
            let truth: HashSet<_> = truth.into_iter().collect();
            hits += got.iter().filter(|i| truth.contains(i)).count();
        }
        hits as f64 / (n_q * k) as f64
    }

    #[test]
    fn test_csr_groups_every_vector_once() {
        let (offsets, idx) = build_csr(&[2, 0, 2, 1, 0], 3);
        assert_eq!(offsets, vec![0, 2, 3, 5]);
        assert_eq!(idx, vec![1, 4, 3, 0, 2]);
    }

    #[test]
    fn test_query_returns_k_sorted_results() {
        let (n, dim) = (3_000, 128);
        let data = decaying_data(n, dim, 2);
        let index = IvfIndexSaq::build(
            (&data[..], n, dim),
            Dist::SquaredEuclidean,
            Some(16),
            None,
            SaqParams::default(),
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let (idx, dist) = index.query(&data[..dim], 10, Some(4)).unwrap();
        assert_eq!(idx.len(), 10);
        assert!(dist.windows(2).all(|w| w[0] <= w[1]));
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
                    let index = IvfIndexSaq::build(
                        (&data[..], n, dim),
                        Dist::SquaredEuclidean,
                        Some(8),
                        None,
                        SaqParams::new(b, segmentation),
                        42,
                        Verbosity::Quiet,
                    )
                    .unwrap();
                    recall(&index, &data, dim, 10, 8, None)
                })
                .collect();
            assert!(r[1] > r[0], "segmentation {segmentation}: {r:?}");
            assert!(r[1] > 0.8, "segmentation {segmentation}: {r:?}");
        }
    }

    /// The scan with every cell probed and a full rerank is exact.
    #[test]
    fn test_rerank_recovers_exact_neighbours() {
        let (n, dim) = (2_000, 64);
        let data = decaying_data(n, dim, 4);
        let dir = tempfile::tempdir().unwrap();
        let index = IvfIndexSaq::build_with_vector_store(
            (&data[..], n, dim),
            Dist::SquaredEuclidean,
            Some(8),
            None,
            SaqParams::new(4.0, true),
            42,
            Verbosity::Quiet,
            dir.path(),
            StoreEncoding::Full,
        )
        .unwrap();
        assert!(recall(&index, &data, dim, 10, 8, Some(10)) > 0.98);
    }

    /// GEMM against per-row dot products can flip near ties, so the batch
    /// path is held to near-identical neighbours, not bit equality.
    #[test]
    fn test_batch_path_matches_single_queries() {
        let (n, dim) = (2_000, 128);
        let data = decaying_data(n, dim, 6);
        let dir = tempfile::tempdir().unwrap();
        for metric in [Dist::SquaredEuclidean, Dist::Cosine] {
            let index = IvfIndexSaq::build_with_vector_store(
                (&data[..], n, dim),
                metric,
                Some(16),
                None,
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
                    .query_batch(queries, dim, 10, Some(4), rerank, false, Verbosity::Quiet)
                    .unwrap();
                let mut same = 0;
                for (q, b) in queries.chunks_exact(dim).zip(&batch) {
                    let single = match rerank {
                        Some(f) => index.query_reranking(q, 10, Some(4), f),
                        None => index.query(q, 10, Some(4)),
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
        let index = IvfIndexSaq::build_with_vector_store(
            (&data[..], n, dim),
            Dist::Cosine,
            Some(8),
            None,
            SaqParams::new(6.0, true),
            42,
            Verbosity::Quiet,
            dir.path(),
            StoreEncoding::Full,
        )
        .unwrap();
        let (knn, _) = index
            .generate_knn(5, Some(8), Some(10), false, Verbosity::Quiet)
            .unwrap();
        let found = knn
            .iter()
            .enumerate()
            .filter(|(i, row)| row[0] == *i)
            .count();
        assert!(found as f64 > 0.95 * n as f64, "{found}");
    }

    #[test]
    fn test_invalid_bits_is_an_error() {
        let data = decaying_data(100, 64, 6);
        let res = IvfIndexSaq::build(
            (&data[..], 100, 64),
            Dist::SquaredEuclidean,
            Some(2),
            None,
            SaqParams::new(14.0, true),
            42,
            Verbosity::Quiet,
        );
        assert!(matches!(res, Err(AnnSearchErrors::InvalidSaqParam { .. })));
    }

    #[test]
    fn test_dimension_padding_and_wrong_query_dim() {
        let (n, dim) = (1_000, 50);
        let data = decaying_data(n, dim, 7);
        let index = IvfIndexSaq::build(
            (&data[..], n, dim),
            Dist::SquaredEuclidean,
            Some(4),
            None,
            SaqParams::new(4.0, true),
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        assert_eq!(index.plan().iter().map(|s| s.dim).sum::<usize>(), 64);
        assert!(index.query(&data[..dim], 5, None).is_ok());
        assert!(matches!(
            index.query(&data[..dim - 1], 5, None),
            Err(AnnSearchErrors::DimensionMismatch { .. })
        ));
    }
}
