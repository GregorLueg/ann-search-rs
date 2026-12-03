//! Inverted file SAQ index. Rotates the data into its principal components,
//! splits them into segments with their own code widths, and encodes each
//! IVF residual segment with CAQ. See [`crate::binary::saq`].
//!
//! The scan follows the reference: per block of 32 vectors, a variance-only
//! lower bound, then the one-bit fast-scan estimate segment by segment, then
//! the full-width estimate segment by segment, each stage stopping as soon as
//! the block or the candidate cannot beat the current `k`-th distance. Unlike
//! the reference, an optional vector store reranks the best estimates exactly.

use bytemuck::Pod;
use faer::{Accum, Mat, MatRef, Par, Side};
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::num::NonZero;
use std::path::Path;
use std::time::Instant;
use thousands::*;

use crate::binary::binariser::{feature_mean, gram_matrix, training_sample_indices};
use crate::binary::rabitq::fastscan::{
    blocked_sign_ip, build_sign_lut, build_sign_sums, pack_rabitq_blocked, score_sign_block,
    unpack_rabitq_blocked, BLOCKED_ARCH,
};
use crate::binary::rabitq::rotator::DenseRotator;
use crate::binary::saq::*;
use crate::binary::turboquant::pack::{BlockedCodes, BLOCK};
use crate::binary::turboquant::search::QueryLut;
use crate::binary::vec_store::*;
use crate::prelude::*;
use crate::utils::gemm::gemm;
use crate::utils::k_means_utils::*;
use crate::utils::pack_knn_results;
use crate::utils::verbosity::{BuildLog, QueryProgress};

////////////
// Consts //
////////////

/// Expected `<o, o_a>` cosine the reference's one-bit estimate assumes.
const ONE_BIT_IP_O_OA: f64 = 0.8;

/// Error margin of the reference's one-bit estimate, in units of `|q|`. A
/// fixed constant there too (its TODO is to replace it with the per-vector
/// error factor), so the one-bit stage is a heuristic bound, not a proven one.
const ONE_BIT_BOUND: f64 = 0.58;

/// Rows projected per GEMM tile in the PCA transform.
const PROJECT_TILE: usize = 4096;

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

/// Mixed into the seed per segment so every segment gets its own rotation.
const SEGMENT_SEED_STRIDE: u64 = 7919;

///////////////
// SaqParams //
///////////////

/// Parameters of the SAQ quantiser.
#[cfg_attr(feature = "serialise", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug)]
pub struct SaqParams {
    /// Average bits per dimension, `(0, 13]`. Includes the plan's charge for
    /// the per-segment factors.
    pub avg_bits: f32,
    /// Split the principal components into variance-planned segments.
    /// `false` is plain CAQ: one segment at `floor(avg_bits)` bits.
    pub segmentation: bool,
    /// Code-adjustment round limit; zero skips the adjustment
    pub adjust_rounds: usize,
    /// Relative slack an adjustment step must clear
    pub adjust_eps: f64,
    /// Width of the variance-only bound, in standard deviations of
    /// `<o, q>`. Larger prunes less and is more accurate.
    pub var_bound_m: f32,
}

impl SaqParams {
    /// Parameters with the reference's defaults except `avg_bits`.
    ///
    /// ### Params
    ///
    /// * `avg_bits` - Average bits per dimension, `(0, 13]`
    /// * `segmentation` - Plan segments from the variance, or one segment
    ///
    /// ### Returns
    ///
    /// The parameters
    pub fn new(avg_bits: f32, segmentation: bool) -> Self {
        Self {
            avg_bits,
            segmentation,
            ..Self::default()
        }
    }
}

impl Default for SaqParams {
    /// Four bits per dimension, segmentation on, six adjustment rounds,
    /// `eps = 1e-8` and a bound of four standard deviations, the reference's
    /// values apart from the bit budget.
    fn default() -> Self {
        Self {
            avg_bits: 4.0,
            segmentation: true,
            adjust_rounds: 6,
            adjust_eps: 1e-8,
            var_bound_m: 4.0,
        }
    }
}

//////////////////
// SegmentStore //
//////////////////

/// Codes and factors of one segment for every vector, in CSR order.
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: AnnSearchFloat")
)]
struct SegmentStore<T> {
    /// Which dimensions and how many bits
    seg: SaqSegment,
    /// The segment's random rotation
    rotator: DenseRotator<T>,
    /// Rotated centroid segments, `nlist * seg.dim`
    centroids_rot: Vec<T>,
    /// Fast-scan sign planes, one per cluster; empty at zero bits
    blocked: Vec<BlockedCodes>,
    /// `|o|` per vector, then one block of zero padding so a block can be
    /// read whole
    norms: Vec<T>,
    /// CAQ rescale factor per vector; empty at zero bits
    rescale: Vec<T>,
    /// `<2 x_b - 1, c>` per vector: the sign plane against its own rotated
    /// centroid, so the fast-scan table can be built on the query alone.
    /// Empty at zero bits.
    cent_sign: Vec<T>,
    /// `<o_a, c>` per vector on the normalised grid, the same correction for
    /// the full-width estimate. Empty at zero bits.
    cent_ip: Vec<T>,
    /// Packed low bits, `long_bytes` per vector, plus [`LONG_CODE_PAD`]
    long_codes: Vec<u8>,
    /// Bytes per long code; zero below two bits
    long_bytes: usize,
}

impl<T: AnnSearchFloat> SegmentStore<T> {
    /// Bytes per sign plane row.
    fn sign_bytes(&self) -> usize {
        self.seg.dim / 8
    }

    /// Bytes held by the segment.
    fn memory_usage_bytes(&self) -> usize {
        let t = std::mem::size_of::<T>();
        std::mem::size_of_val(self)
            + self.rotator.memory_usage_bytes()
            + self.centroids_rot.capacity() * t
            + self
                .blocked
                .iter()
                .map(|b| b.data.capacity() + std::mem::size_of::<BlockedCodes>())
                .sum::<usize>()
            + (self.norms.capacity()
                + self.rescale.capacity()
                + self.cent_sign.capacity()
                + self.cent_ip.capacity())
                * t
            + self.long_codes.capacity()
    }
}

/// Query state of one segment, shared by every probed cluster.
///
/// Both estimates are linear in the query, so they are taken against the
/// rotated query itself and the cluster enters through the per-vector
/// centroid terms (`cent_sign`, `cent_ip`) and `|q - c|^2`. The reference
/// rebuilds its tables on `q - c` per cluster instead.
struct SegmentQuery<T> {
    /// Rotated query segment
    q_rot: Vec<T>,
    /// `sum(q_rot)`
    sum: T,
    /// Width of the variance-only bound
    bound: T,
    /// Fast-scan table; `None` at zero bits
    lut: Option<QueryLut>,
    /// Exact sign sums for the full-width estimate; empty at zero bits
    sign_sums: Vec<T>,
}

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

        // PCA
        let start = Instant::now();
        let (mean, components) = fit_pca(&vectors, n, dim, seed);
        let pca = project_all(&vectors, n, dim, padded_dim, &mean, &components);
        drop(vectors);
        let variance = column_variance(&pca, n, padded_dim);
        if verbosity.detailed_verbosity() {
            println!(" Fitted PCA ({dim} dims) in {:.2?}", start.elapsed());
        }

        let plan = if params.segmentation {
            plan_segments(&variance, params.avg_bits)
        } else {
            single_segment_plan(padded_dim, params.avg_bits as usize)
        };
        if verbosity.detailed_verbosity() {
            let shape: Vec<String> = plan
                .iter()
                .map(|s| format!("{}x{}b", s.dim, s.bits))
                .collect();
            println!(" Segment plan: {}", shape.join(" "));
        }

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
        let segments = plan
            .iter()
            .enumerate()
            .map(|(s, &seg)| {
                encode_segment(
                    seg,
                    &pca,
                    padded_dim,
                    &centroids,
                    nlist,
                    &offsets,
                    &vector_indices,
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
            mean,
            components,
            dim,
            padded_dim,
            metric,
            variance: variance.iter().map(|&v| T::from_f64(v).unwrap()).collect(),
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
            normed.chunks_exact_mut(dim).for_each(|q| {
                let norm = compute_l2_norm(q);
                if norm > T::epsilon() {
                    q.iter_mut().for_each(|x| *x /= norm);
                }
            });
        }
        let q_pca = project_all(&normed, nt, dim, pd, &self.mean, &self.components);
        let q_pca_mat = MatRef::from_row_major_slice(&q_pca, nt, pd);

        // Per segment, the rotated queries, `nt * seg.dim`
        let q_rot: Vec<Vec<T>> = self
            .segments
            .iter()
            .map(|s| {
                let d = s.seg.dim;
                let rot = MatRef::from_row_major_slice(s.rotator.matrix(), d, d);
                let mut out = Mat::<T>::zeros(nt, d);
                gemm(
                    out.as_mut(),
                    Accum::Replace,
                    q_pca_mat.subcols(s.seg.start, d),
                    rot.transpose(),
                    T::one(),
                    par,
                );
                let mut flat = Vec::with_capacity(nt * d);
                for i in 0..nt {
                    flat.extend((0..d).map(|j| out[(i, j)]));
                }
                flat
            })
            .collect();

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

    /// Estimates as returned to the caller: clamped at zero, halved for cosine.
    ///
    /// ### Params
    ///
    /// * `cands` - `(estimate, index)` pairs, ascending
    ///
    /// ### Returns
    ///
    /// Tuple of (indices, distances)
    fn estimates(&self, cands: Vec<(OrderedFloat<T>, usize)>) -> (Vec<usize>, Vec<T>) {
        let two = T::one() + T::one();
        cands
            .into_iter()
            .map(|(d, i)| {
                let d = d.0.max(T::zero());
                match self.metric {
                    Dist::Cosine => (i, d / two),
                    _ => (i, d),
                }
            })
            .unzip()
    }

    /// Exact distances from the vector store for a shortlist, best `k` kept.
    ///
    /// ### Params
    ///
    /// * `query_vec` - The query as given
    /// * `candidates` - Shortlist from the scan
    /// * `k` - Number of neighbours
    ///
    /// ### Returns
    ///
    /// Tuple of (indices, exact distances)
    fn rerank(
        &self,
        query_vec: &[T],
        candidates: Vec<(OrderedFloat<T>, usize)>,
        k: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        let store = self
            .vector_store
            .as_ref()
            .ok_or(AnnSearchErrors::VectorStoreNotAvailable)?;
        let query_norm = compute_l2_norm(query_vec);

        let mut scored: Vec<(T, usize)> = candidates
            .into_iter()
            .map(|(_, idx)| {
                let d = match self.metric {
                    Dist::Cosine => store.cosine_distance_to_query(idx, query_vec, query_norm),
                    _ => store.euclidean_distance_to_query(idx, query_vec),
                };
                (d, idx)
            })
            .collect();
        scored.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        Ok(scored.into_iter().map(|(d, i)| (i, d)).unzip())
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
        let src = self.blocked_arch;
        for seg in self.segments.iter_mut().filter(|s| s.seg.bits > 0) {
            let n_bytes = seg.sign_bytes();
            for c in 0..self.nlist {
                let size = (self.offsets[c + 1] - self.offsets[c]) as usize;
                let raw = unpack_rabitq_blocked(&seg.blocked[c].data, size, n_bytes, src);
                seg.blocked[c] = pack_rabitq_blocked(&raw, size, n_bytes);
            }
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
    ) -> Result<Vec<(OrderedFloat<T>, usize)>, AnnSearchErrors> {
        if query_vec.len() != self.dim {
            return Err(AnnSearchErrors::DimensionMismatch {
                index_dim: self.dim,
                query_dim: query_vec.len(),
            });
        }
        let nprobe = self.resolve_nprobe(nprobe);

        let mut q = query_vec.to_vec();
        if self.metric == Dist::Cosine {
            let norm = compute_l2_norm(&q);
            if norm > T::epsilon() {
                q.iter_mut().for_each(|x| *x /= norm);
            }
        }
        let q_pca = self.project(&q);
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
    ) -> Result<Vec<(OrderedFloat<T>, usize)>, AnnSearchErrors> {
        let sq: Vec<SegmentQuery<T>> = self
            .segments
            .iter()
            .zip(q_rot)
            .map(|(s, r)| segment_query(s, q_pca, r, &self.variance, self.var_bound_m))
            .collect::<Result<_, _>>()?;

        let probed = select_probed_clusters(cluster_dists, &self.offsets, nprobe, k);

        let mut heap: BinaryHeap<(OrderedFloat<T>, usize)> = BinaryHeap::with_capacity(k + 1);
        let mut q2 = vec![T::zero(); self.segments.len()];
        for c in probed {
            for ((d, s), q) in q2.iter_mut().zip(&self.segments).zip(&sq) {
                let dim = s.seg.dim;
                *d = T::euclidean_simd(&q.q_rot, &s.centroids_rot[c * dim..(c + 1) * dim]);
            }
            if self.segments.len() == 1 {
                self.scan_cluster_single(c, &sq[0], q2[0], k, &mut heap);
            } else {
                self.scan_cluster(c, &sq, &q2, k, &mut heap);
            }
        }
        Ok(heap.into_sorted_vec())
    }

    /// One-segment scan, the reference `scanCluster`: one-bit estimate per
    /// block, full-width estimate for every lane under the block's start
    /// threshold.
    ///
    /// The reference skips the last block whenever the cluster size is a
    /// multiple of 32; here every block is scanned.
    ///
    /// ### Params
    ///
    /// * `c` - Cluster
    /// * `sq` - Query state of the segment
    /// * `q2` - `|q - c|^2` over the segment
    /// * `k` - Number of neighbours
    /// * `heap` - Max-heap of the best `k` so far
    fn scan_cluster_single(
        &self,
        c: usize,
        sq: &SegmentQuery<T>,
        q2: T,
        k: usize,
        heap: &mut BinaryHeap<(OrderedFloat<T>, usize)>,
    ) {
        let s = &self.segments[0];
        let base = self.offsets[c] as usize;
        let size = self.offsets[c + 1] as usize - base;
        let mut fast = [T::zero(); BLOCK];
        for blk in 0..size.div_ceil(BLOCK) {
            let valid = (size - blk * BLOCK).min(BLOCK);
            fast_block(s, sq, q2, c, base, blk, valid, &mut fast);
            let distk = kth(heap, k);
            for j in 0..valid {
                if fast[j] < distk {
                    let local = blk * BLOCK + j;
                    let d = accurate(s, sq, q2, c, base, local);
                    push(heap, k, d, self.vector_indices[base + local] as usize);
                }
            }
        }
    }

    /// Multi-segment scan, the reference `searchCluster`.
    ///
    /// ### Params
    ///
    /// * `c` - Cluster
    /// * `sq` - Query state per segment
    /// * `q2` - `|q - c|^2` per segment
    /// * `k` - Number of neighbours
    /// * `heap` - Max-heap of the best `k` so far
    fn scan_cluster(
        &self,
        c: usize,
        sq: &[SegmentQuery<T>],
        q2: &[T],
        k: usize,
        heap: &mut BinaryHeap<(OrderedFloat<T>, usize)>,
    ) {
        let two = T::one() + T::one();
        let n_seg = self.segments.len();
        let base = self.offsets[c] as usize;
        let size = self.offsets[c + 1] as usize - base;

        // Per segment, the current lane estimates; `cur` is their sum.
        let mut cd = vec![[T::zero(); BLOCK]; n_seg];
        let mut cur = [T::zero(); BLOCK];
        let mut fast = [T::zero(); BLOCK];

        for blk in 0..size.div_ceil(BLOCK) {
            let valid = (size - blk * BLOCK).min(BLOCK);
            let mut distk = kth(heap, k);
            let lane_min = |cur: &[T; BLOCK]| {
                cur.iter()
                    .fold(T::infinity(), |m, &x| if x < m { x } else { m })
            };

            // 1. variance-only lower bound. Every lane is computed so the
            // loops vectorise; lanes past `valid` read padding and are then
            // held at infinity, which no later stage can lower.
            let off = base + blk * BLOCK;
            cur.fill(T::zero());
            for (s, seg) in self.segments.iter().enumerate() {
                let shift = q2[s] - two * sq[s].bound;
                for ((c, d), &nrm) in cur
                    .iter_mut()
                    .zip(cd[s].iter_mut())
                    .zip(&seg.norms[off..off + BLOCK])
                {
                    *d = (nrm * nrm + shift).max(T::zero());
                    *c += *d;
                }
            }
            cur[valid..].fill(T::infinity());
            if lane_min(&cur) > distk {
                continue;
            }

            // 2. one-bit estimate, segment by segment
            let mut alive = true;
            for (s, seg) in self.segments.iter().enumerate() {
                if seg.seg.bits == 0 {
                    continue;
                }
                fast_block(seg, &sq[s], q2[s], c, base, blk, valid, &mut fast);
                for ((c, d), &f) in cur.iter_mut().zip(cd[s].iter_mut()).zip(&fast) {
                    *c += f - *d;
                    *d = f;
                }
                if lane_min(&cur) > distk {
                    alive = false;
                    break;
                }
            }
            if !alive {
                continue;
            }

            // 3. full-width estimate, segment by segment per surviving lane
            for j in 0..valid {
                if cur[j] >= distk {
                    continue;
                }
                let local = blk * BLOCK + j;
                let mut acc = cur[j];
                for (s, seg) in self.segments.iter().enumerate() {
                    acc += accurate(seg, &sq[s], q2[s], c, base, local) - cd[s][j];
                    if acc >= distk {
                        break;
                    }
                }
                if acc < distk {
                    push(heap, k, acc, self.vector_indices[base + local] as usize);
                    distk = kth(heap, k);
                }
            }
        }
    }

    /// PCA coordinates of one (already normalised) query.
    ///
    /// ### Params
    ///
    /// * `q` - Query, `dim` long
    ///
    /// ### Returns
    ///
    /// `padded_dim` coordinates, zero past `dim`
    fn project(&self, q: &[T]) -> Vec<T> {
        let centred: Vec<T> = q.iter().zip(&self.mean).map(|(&x, &m)| x - m).collect();
        let mut out = vec![T::zero(); self.padded_dim];
        for (o, row) in out.iter_mut().zip(self.components.chunks_exact(self.dim)) {
            *o = T::dot_simd(row, &centred);
        }
        out
    }
}

/////////////
// Helpers //
/////////////

/// Reject parameters the quantiser cannot honour.
///
/// ### Params
///
/// * `params` - Quantiser parameters
///
/// ### Returns
///
/// `Ok` or the first offending parameter
fn validate_params(params: &SaqParams) -> Result<(), AnnSearchErrors> {
    let bits = params.avg_bits;
    if !(bits > 0.0 && bits <= MAX_SEGMENT_BITS as f32) {
        return Err(AnnSearchErrors::InvalidSaqParam {
            name: "avg_bits",
            value: bits as f64,
            reason: "must lie in (0, 13]",
        });
    }
    if !params.segmentation && bits < 1.0 {
        return Err(AnnSearchErrors::InvalidSaqParam {
            name: "avg_bits",
            value: bits as f64,
            reason: "must be at least 1 without segmentation",
        });
    }
    if params.var_bound_m.is_nan() || params.var_bound_m < 0.0 {
        return Err(AnnSearchErrors::InvalidSaqParam {
            name: "var_bound_m",
            value: params.var_bound_m as f64,
            reason: "must be non-negative",
        });
    }
    Ok(())
}

/// Fit a full-rank PCA on a subsample.
///
/// ### Params
///
/// * `data` - Rows, row-major, `n * dim`
/// * `n` - Number of rows
/// * `dim` - Dimensionality
/// * `seed` - Subsampling seed
///
/// ### Returns
///
/// `(mean, components)`, components as `dim` rows of length `dim` by
/// decreasing eigenvalue
fn fit_pca<T: AnnSearchFloat>(data: &[T], n: usize, dim: usize, seed: usize) -> (Vec<T>, Vec<T>) {
    let idx = training_sample_indices(n, seed);
    let mean = feature_mean(data, dim, &idx);
    let mut sample = Vec::with_capacity(idx.len() * dim);
    for &i in &idx {
        sample.extend_from_slice(&data[i * dim..(i + 1) * dim]);
    }
    let gram = gram_matrix(&sample, &mean, dim);

    // An eigendecomposition failure leaves the identity: the plan then runs
    // on the raw coordinates, which is still a valid (if unordered) basis.
    let mut components = vec![T::zero(); dim * dim];
    match gram.as_ref().self_adjoint_eigen(Side::Lower) {
        Ok(eigen) => {
            let u = eigen.U();
            for j in 0..dim {
                let col = dim - 1 - j;
                for i in 0..dim {
                    components[j * dim + i] = T::from_f64(u[(i, col)]).unwrap();
                }
            }
        }
        Err(_) => (0..dim).for_each(|j| components[j * dim + j] = T::one()),
    }
    (mean, components)
}

/// Project every row into PCA space, padded with zeros.
///
/// ### Params
///
/// * `data` - Rows, row-major, `n * dim`
/// * `n` - Number of rows
/// * `dim` - Dimensionality
/// * `padded_dim` - Output row length
/// * `mean` - PCA mean
/// * `components` - Principal axes as rows
///
/// ### Returns
///
/// Row-major `n * padded_dim`
fn project_all<T: AnnSearchFloat>(
    data: &[T],
    n: usize,
    dim: usize,
    padded_dim: usize,
    mean: &[T],
    components: &[T],
) -> Vec<T> {
    let comp = MatRef::from_row_major_slice(components, dim, dim);
    let mut out = vec![T::zero(); n * padded_dim];
    out.par_chunks_mut(PROJECT_TILE * padded_dim)
        .zip(data.par_chunks(PROJECT_TILE * dim))
        .for_each(|(out_tile, rows)| {
            let r = rows.len() / dim;
            let mut centred = Vec::with_capacity(rows.len());
            for row in rows.chunks_exact(dim) {
                centred.extend(row.iter().zip(mean).map(|(&x, &m)| x - m));
            }
            let tile = MatRef::from_row_major_slice(&centred, r, dim);
            let mut prod = Mat::<T>::zeros(r, dim);
            gemm(
                prod.as_mut(),
                Accum::Replace,
                tile,
                comp.transpose(),
                T::one(),
                Par::Seq,
            );
            for (i, o) in out_tile.chunks_exact_mut(padded_dim).enumerate() {
                for j in 0..dim {
                    o[j] = prod[(i, j)];
                }
            }
        });
    out
}

/// Per-column variance, accumulated in `f64`.
///
/// ### Params
///
/// * `data` - Rows, row-major, `n * dim`
/// * `n` - Number of rows
/// * `dim` - Row length
///
/// ### Returns
///
/// Population variance per column
fn column_variance<T: AnnSearchFloat>(data: &[T], n: usize, dim: usize) -> Vec<f64> {
    // Fixed tiles summed in index order, so a seed reproduces the plan.
    let partials: Vec<(Vec<f64>, Vec<f64>)> = data
        .par_chunks(PROJECT_TILE * dim)
        .map(|rows| {
            let (mut s1, mut s2) = (vec![0.0; dim], vec![0.0; dim]);
            for row in rows.chunks_exact(dim) {
                for (j, &x) in row.iter().enumerate() {
                    let x = x.to_f64().unwrap();
                    s1[j] += x;
                    s2[j] += x * x;
                }
            }
            (s1, s2)
        })
        .collect();
    let (mut s1, mut s2) = (vec![0.0; dim], vec![0.0; dim]);
    for (a, b) in &partials {
        for j in 0..dim {
            s1[j] += a[j];
            s2[j] += b[j];
        }
    }
    let nf = n.max(1) as f64;
    (0..dim)
        .map(|j| {
            let m = s1[j] / nf;
            (s2[j] / nf - m * m).max(0.0)
        })
        .collect()
}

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

/// Encode one segment of every vector.
///
/// ### Params
///
/// * `seg` - The segment
/// * `pca` - PCA coordinates, row-major `n * padded_dim`
/// * `padded_dim` - Row length of `pca` and `centroids`
/// * `centroids` - Centroids in PCA space
/// * `nlist` - Number of clusters
/// * `offsets` - CSR offsets
/// * `vector_indices` - Original row per CSR position
/// * `params` - Quantiser parameters
/// * `seed` - Rotation seed
///
/// ### Returns
///
/// The segment's store
#[allow(clippy::too_many_arguments)]
fn encode_segment<T: AnnSearchFloat>(
    seg: SaqSegment,
    pca: &[T],
    padded_dim: usize,
    centroids: &[T],
    nlist: usize,
    offsets: &[u32],
    vector_indices: &[u32],
    params: &SaqParams,
    seed: u64,
) -> SegmentStore<T> {
    let d = seg.dim;
    let n = vector_indices.len();
    let rotator = DenseRotator::new(d, seed);
    let centroids_rot: Vec<T> = centroids
        .chunks_exact(padded_dim)
        .flat_map(|c| rotator.rotate(&c[seg.start..seg.start + d]))
        .collect();

    // Cluster of every CSR position, so the encode can run flat over them.
    let mut cluster_of = vec![0u32; n];
    for c in 0..nlist {
        cluster_of[offsets[c] as usize..offsets[c + 1] as usize].fill(c as u32);
    }

    let sign_bytes = d / 8;
    let long_width = seg.bits.saturating_sub(1);
    let long_bytes = long_code_bytes(d, long_width);
    let mut signs = vec![0u8; if seg.bits > 0 { n * sign_bytes } else { 0 }];
    let mut long_codes = vec![0u8; n * long_bytes + LONG_CODE_PAD];

    // Residual of CSR position `p`, rotated, in f32 as CAQ wants it.
    let residual = |p: usize, rot: &mut [T], out: &mut [f32]| {
        let i = vector_indices[p] as usize;
        let c = cluster_of[p] as usize;
        let row = &pca[i * padded_dim + seg.start..i * padded_dim + seg.start + d];
        rotator.rotate_into(row, rot);
        let cent = &centroids_rot[c * d..(c + 1) * d];
        for ((o, &r), &m) in out.iter_mut().zip(rot.iter()).zip(cent) {
            *o = (r - m).to_f32().unwrap();
        }
    };

    let encode = |p: usize,
                  scratch: &mut (Vec<T>, Vec<f32>),
                  sign: &mut [u8],
                  long: Option<&mut [u8]>|
     -> [T; 4] {
        let (rot, res) = scratch;
        residual(p, rot, res);
        let mut caq = caq_encode(res, seg.bits, params.adjust_rounds, params.adjust_eps);
        let top = seg.bits - 1;
        let cent = &centroids_rot[cluster_of[p] as usize * d..(cluster_of[p] as usize + 1) * d];
        let (mut cent_sign, mut cent_ip) = (0.0f64, 0.0f64);
        for (dd, c) in caq.codes.iter_mut().enumerate() {
            let m = cent[dd].to_f64().unwrap();
            let msb = (*c >> top) & 1;
            cent_sign += if msb == 1 { m } else { -m };
            cent_ip += ((*c as f64 + 0.5) * caq.delta - 1.0) * m;
            sign[dd / 8] |= (msb as u8) << (dd % 8);
            *c &= (1u16 << top) - 1;
        }
        if let Some(long) = long {
            pack_long_code(&caq.codes, long_width, long);
        }
        [caq.o_l2norm, caq.fac_rescale, cent_sign, cent_ip].map(|x| T::from_f64(x).unwrap())
    };
    let init = || (vec![T::zero(); d], vec![0.0f32; d]);

    let factors: Vec<[T; 4]> = if seg.bits == 0 {
        let norms = (0..n)
            .into_par_iter()
            .map_init(init, |(rot, res), p| {
                residual(p, rot, res);
                let sq: f64 = res.iter().map(|&x| x as f64 * x as f64).sum();
                T::from_f64(sq.sqrt()).unwrap()
            })
            .collect::<Vec<T>>();
        norms
            .into_iter()
            .map(|x| [x, T::zero(), T::zero(), T::zero()])
            .collect()
    } else if long_bytes > 0 {
        // Zipped only when non-empty: `par_chunks_mut` on an empty buffer
        // yields no chunks and would silently skip every vector.
        signs
            .par_chunks_mut(sign_bytes)
            .zip(long_codes[..n * long_bytes].par_chunks_mut(long_bytes))
            .enumerate()
            .map_init(init, |scratch, (p, (sign, long))| {
                encode(p, scratch, sign, Some(long))
            })
            .collect()
    } else {
        signs
            .par_chunks_mut(sign_bytes)
            .enumerate()
            .map_init(init, |scratch, (p, sign)| encode(p, scratch, sign, None))
            .collect()
    };
    let column = |j: usize| -> Vec<T> {
        if j > 0 && seg.bits == 0 {
            Vec::new()
        } else {
            factors.iter().map(|f| f[j]).collect()
        }
    };
    let (mut norms, rescale, cent_sign, cent_ip) = (column(0), column(1), column(2), column(3));
    norms.resize(n + BLOCK, T::zero());

    let blocked = if seg.bits > 0 {
        (0..nlist)
            .into_par_iter()
            .map(|c| {
                let (lo, hi) = (offsets[c] as usize, offsets[c + 1] as usize);
                pack_rabitq_blocked(
                    &signs[lo * sign_bytes..hi * sign_bytes],
                    hi - lo,
                    sign_bytes,
                )
            })
            .collect()
    } else {
        Vec::new()
    };

    SegmentStore {
        seg,
        rotator,
        centroids_rot,
        blocked,
        norms,
        rescale,
        cent_sign,
        cent_ip,
        long_codes,
        long_bytes,
    }
}

/// Query state of one segment.
///
/// ### Params
///
/// * `s` - The segment
/// * `q_pca` - Query in PCA coordinates, `padded_dim` long
/// * `q_rot` - The segment of `q_pca`, rotated
/// * `variance` - Per-dimension variance in PCA space
/// * `var_bound_m` - Width of the variance-only bound
///
/// ### Returns
///
/// The state, or an error from the table builder
fn segment_query<T: AnnSearchFloat>(
    s: &SegmentStore<T>,
    q_pca: &[T],
    q_rot: &[T],
    variance: &[T],
    var_bound_m: T,
) -> Result<SegmentQuery<T>, AnnSearchErrors> {
    let range = s.seg.start..s.seg.start + s.seg.dim;
    // The reference takes the bound on the PCA query, not its residual.
    let vars = q_pca[range.clone()]
        .iter()
        .zip(&variance[range.clone()])
        .fold(T::zero(), |a, (&x, &v)| a + v * x * x);
    let q_rot = q_rot.to_vec();
    let sum = q_rot.iter().fold(T::zero(), |a, &x| a + x);
    let (lut, sign_sums) = if s.seg.bits > 0 {
        (Some(build_sign_lut(&q_rot)?), build_sign_sums(&q_rot))
    } else {
        (None, Vec::new())
    };
    Ok(SegmentQuery {
        q_rot,
        sum,
        bound: var_bound_m * vars.sqrt(),
        lut,
        sign_sums,
    })
}

/// One-bit estimates of one block, the reference `compFastDist`.
///
/// `|o|^2 + |q|^2 - (4 / 0.8 / sqrt(D)) |o| (<x_b, q> - sum(q) / 2 +
/// 0.58 |q|)`, clamped at zero, where `<x_b, q> - sum(q) / 2` is half the
/// signed fast-scan product.
///
/// ### Params
///
/// * `s` - The segment, `bits > 0`
/// * `sq` - Its query state
/// * `q2` - `|q - c|^2` over the segment
/// * `c` - Cluster
/// * `base` - CSR offset of the cluster
/// * `blk` - Block within the cluster
/// * `valid` - Lanes holding a vector
/// * `out` - Per-lane estimates
#[allow(clippy::too_many_arguments)]
#[inline]
fn fast_block<T: AnnSearchFloat>(
    s: &SegmentStore<T>,
    sq: &SegmentQuery<T>,
    q2: T,
    c: usize,
    base: usize,
    blk: usize,
    valid: usize,
    out: &mut [T; BLOCK],
) {
    let mut lanes = [0.0f32; BLOCK];
    let lut = sq
        .lut
        .as_ref()
        .expect("one-bit table exists above zero bits");
    score_sign_block(lut, &s.blocked[c].data, blk, &mut lanes);
    let scale = T::from_f64(4.0 / ONE_BIT_IP_O_OA / (s.seg.dim as f64).sqrt()).unwrap();
    let margin = T::from_f64(ONE_BIT_BOUND).unwrap() * q2.sqrt();
    let half = T::from_f64(0.5).unwrap();
    for j in 0..valid {
        let p = base + blk * BLOCK + j;
        let nrm = s.norms[p];
        let signed = T::from_f32(lanes[j]).unwrap() - s.cent_sign[p];
        let ip2 = scale * nrm * (half * signed + margin);
        out[j] = (nrm * nrm + q2 - ip2).max(T::zero());
    }
}

/// Full-width estimate of one vector's segment, the reference
/// `compAccurateDist`.
///
/// `<q, o> ~ rescale * (<x_b, q> + delta <low, q> + (delta / 2 - 1) sum(q))`
/// with `delta = 2 / 2^bits`. `<x_b, q>` is read exactly from the sign
/// plane; the reference reuses its 16-bit fast-scan value. A zero-bit segment
/// contributes `|o|^2 + |q|^2`, its unbiased estimate.
///
/// ### Params
///
/// * `s` - The segment
/// * `sq` - Its query state
/// * `q2` - `|q - c|^2` over the segment
/// * `c` - Cluster
/// * `base` - CSR offset of the cluster
/// * `local` - Position within the cluster
///
/// ### Returns
///
/// Estimated squared distance over the segment
#[inline]
fn accurate<T: AnnSearchFloat>(
    s: &SegmentStore<T>,
    sq: &SegmentQuery<T>,
    q2: T,
    c: usize,
    base: usize,
    local: usize,
) -> T {
    let p = base + local;
    let nrm = s.norms[p];
    if s.seg.bits == 0 {
        return nrm * nrm + q2;
    }
    let two = T::one() + T::one();
    let delta = two / T::from_u32(1u32 << s.seg.bits).unwrap();
    let ip_b = blocked_sign_ip(&sq.sign_sums, &s.blocked[c].data, s.sign_bytes(), local);
    let ip_low = if s.long_bytes > 0 {
        let code = &s.long_codes[p * s.long_bytes..];
        long_inner_product(&sq.q_rot, code, s.seg.bits - 1)
    } else {
        T::zero()
    };
    let ip_q = ip_b + delta * ip_low + (delta / two - T::one()) * sq.sum;
    let ip = s.rescale[p] * (ip_q - s.cent_ip[p]);
    nrm * nrm + q2 - two * ip
}

/// Current `k`-th best estimate, infinity while the heap is short.
///
/// ### Params
///
/// * `heap` - Max-heap of the best so far
/// * `k` - Target size
///
/// ### Returns
///
/// The admission threshold
#[inline]
fn kth<T: AnnSearchFloat>(heap: &BinaryHeap<(OrderedFloat<T>, usize)>, k: usize) -> T {
    if heap.len() < k {
        T::infinity()
    } else {
        heap.peek().map_or(T::infinity(), |t| t.0 .0)
    }
}

/// Admit a candidate if it beats the current `k`-th.
///
/// ### Params
///
/// * `heap` - Max-heap of the best so far
/// * `k` - Target size
/// * `d` - Candidate estimate
/// * `idx` - Candidate original index
#[inline]
fn push<T: AnnSearchFloat>(
    heap: &mut BinaryHeap<(OrderedFloat<T>, usize)>,
    k: usize,
    d: T,
    idx: usize,
) {
    if heap.len() < k {
        heap.push((OrderedFloat(d), idx));
    } else if d < kth(heap, k) {
        heap.pop();
        heap.push((OrderedFloat(d), idx));
    }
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
    fn test_pca_orders_components_by_variance() {
        let (n, dim) = (2_000, 16);
        let data = decaying_data(n, dim, 1);
        let (mean, comp) = fit_pca(&data, n, dim, 0);
        let pca = project_all(&data, n, dim, 64, &mean, &comp);
        let var = column_variance(&pca, n, 64);
        for j in 1..dim {
            assert!(var[j] <= var[j - 1] * 1.0001, "dim {j}");
        }
        assert!(var[dim..].iter().all(|&v| v == 0.0));
        let total_in: f64 = column_variance(&data, n, dim).iter().sum();
        let total_out: f64 = var.iter().sum();
        assert!((total_in - total_out).abs() < 1e-3 * total_in);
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
