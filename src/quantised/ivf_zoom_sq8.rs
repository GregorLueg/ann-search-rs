//! IVF with ZoomSQ8 lists: each vector stored as a signed 8-bit code of its
//! residual to the cell centroid, on a grid with one step per cell (see
//! [`CellScaledQuantiser`]). Vectors that do not fit their cell's grid are
//! escapes and are kept exactly.
//!
//! The query is scored asymmetrically: per probed cell it is moved into that
//! cell's code units once, then compared against the codes as floats. Two
//! codes from the same cell therefore compare as an exact integer distance
//! times the cell's squared step.

use faer::RowRef;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use thousands::*;

use crate::prelude::*;
use crate::quantised::cell_scaled_quant::*;
use crate::utils::k_means_utils::*;
use crate::utils::permute_rows_in_place;
use crate::utils::verbosity::{BuildLog, QueryProgress};
use std::time::Instant;

/// One cell's encoded rows: codes and ids of the coded rows, then the exact
/// vectors and ids of the escapes.
type CellParts<T> = (Vec<i8>, Vec<u32>, Vec<T>, Vec<u32>);

/// Squared distance between a query residual in code units and a code.
#[inline]
fn sq_dist_code<T: AnnSearchFloat>(qr: &[T], code: &[i8]) -> T {
    let mut acc = T::zero();
    for j in 0..qr.len() {
        let d = qr[j] - T::from_i8(code[j]).unwrap();
        acc += d * d;
    }
    acc
}

/////////////////////
// IvfZoomSq8Index //
/////////////////////

/// IVF index with cell-residual 8-bit codes and an exact escape list.
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
pub struct IvfZoomSq8Index<T>
where
    T: AnnSearchFloat,
{
    /// Per-cell step sizes.
    quantiser: CellScaledQuantiser<T>,
    /// Codes of the coded rows, in internal order, `dim` bytes each.
    codes: Vec<i8>,
    /// Escaped rows, in internal order, `dim` values each.
    escapes: Vec<T>,
    /// First escaped internal id of each cell; coded rows precede it.
    esc_begin: Vec<u32>,
    /// Escapes in all cells before each cell, length `nlist + 1`.
    esc_prefix: Vec<u32>,
    /// Dimensionality.
    dim: usize,
    /// Number of samples in the index.
    n: usize,
    /// Distance metric.
    metric: Dist,
    /// Row-major centroids.
    centroids: Vec<T>,
    /// Centroid norms, unused here; the trait wants a slice.
    centroids_norm: Vec<T>,
    /// CSR offsets of the cells over the internal ids, length `nlist + 1`.
    offsets: Vec<u32>,
    /// Number of cells.
    nlist: usize,
    /// Original id of each internal id.
    original_ids: Vec<u32>,
}

impl<T> DimensionValidation for IvfZoomSq8Index<T>
where
    T: AnnSearchFloat,
{
    fn dim(&self) -> usize {
        self.dim
    }
}

impl<T> CentroidDistance<T> for IvfZoomSq8Index<T>
where
    T: AnnSearchFloat,
{
    fn centroids(&self) -> &[T] {
        &self.centroids
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Dist {
        self.metric
    }

    fn nlist(&self) -> usize {
        self.nlist
    }

    fn centroids_norm(&self) -> &[T] {
        &self.centroids_norm
    }
}

impl<T> IvfZoomSq8Index<T>
where
    T: AnnSearchFloat,
{
    /// Build an IVF index with cell-residual 8-bit codes.
    ///
    /// ### Workflow
    ///
    /// 1. Normalises vectors if using Cosine distance
    /// 2. Trains `nlist` centroids on a subsample and assigns every vector
    /// 3. Reorders the vectors into cell order
    /// 4. Fixes one step per cell from its pooled residual quantile
    /// 5. Encodes each residual; a vector that does not fit is an escape and
    ///    is stored exactly at the end of its cell
    ///
    /// ### Params
    ///
    /// * `data` - Matrix with vectors as rows (n × dim)
    /// * `nlist` - Optional number of cells. Defaults to `sqrt(n)`.
    /// * `metric` - Euclidean or Cosine
    /// * `k_means_params` - Optional k-means training parameters, see
    ///   [`KMeansTrainingParams`]
    /// * `seed` - Random seed
    /// * `step_trim` - Fraction of each cell's pooled `|residual|` values
    ///   allowed past the code range, in `[0, 0.5)`. `None` for
    ///   [`DEFAULT_STEP_TRIM`]. Larger values give a finer grid and more
    ///   escapes.
    /// * `verbosity` - Prints start, stages and end at `Detailed`
    ///
    /// ### Returns
    ///
    /// The index, or an error on Manhattan distance, invalid `step_trim` or a
    /// k-means failure
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        data: impl AnnMatrix<T>,
        nlist: Option<usize>,
        metric: Dist,
        k_means_params: Option<KMeansTrainingParams>,
        seed: usize,
        step_trim: Option<f64>,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("IVF-ZoomSQ8 index", verbosity);
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }

        let (mut vectors_flat, n, dim) = data.into_row_major();
        let nlist = nlist
            .unwrap_or((n as f32).sqrt() as usize)
            .clamp(1, n.max(1));

        if metric == Dist::Cosine {
            vectors_flat
                .par_chunks_mut(dim)
                .for_each(|chunk| normalise_vector(chunk));
        }

        let n_train = (256 * nlist).min(250_000).min(n).max(1);
        let (training_data, _) = sample_vectors(&vectors_flat, dim, n, n_train, seed);
        let start = Instant::now();
        let mut centroids = train_centroids(
            &training_data,
            dim,
            n_train,
            nlist,
            &metric,
            k_means_params,
            seed,
            Verbosity::Quiet,
        )?;
        drop(training_data);
        if verbosity.detailed_verbosity() {
            println!(
                " Trained k-means ({} centroids, {} samples) in {:.2?}",
                nlist.separate_with_underscores(),
                n_train.separate_with_underscores(),
                start.elapsed()
            );
        }
        if metric == Dist::Cosine {
            centroids
                .par_chunks_mut(dim)
                .for_each(|chunk| normalise_vector(chunk));
        }

        let data_norms = vec![T::one(); n];
        let centroid_norms = vec![T::one(); nlist];
        let assignments = assign_all_parallel(
            &vectors_flat,
            &data_norms,
            dim,
            n,
            &centroids,
            &centroid_norms,
            nlist,
            &metric,
        );
        let (all_indices, offsets) = build_csr_layout(assignments, n, nlist);
        let mut cell_order: Vec<u32> = Vec::with_capacity(n);
        for c in 0..nlist {
            cell_order
                .extend_from_slice(&all_indices[offsets[c] as usize..offsets[c + 1] as usize]);
        }
        drop(all_indices);
        permute_rows_in_place(&mut vectors_flat, dim, &cell_order);

        let start = Instant::now();
        let cells: Vec<u32> = (0..nlist as u32)
            .flat_map(|c| {
                std::iter::repeat_n(c, (offsets[c as usize + 1] - offsets[c as usize]) as usize)
            })
            .collect();
        let quantiser = CellScaledQuantiser::train(
            &vectors_flat,
            &cells,
            &centroids,
            dim,
            step_trim.unwrap_or(DEFAULT_STEP_TRIM),
        )?;

        // Per cell: coded rows first, escapes after, each keeping its id.
        let per_cell: Vec<CellParts<T>> = (0..nlist)
            .into_par_iter()
            .map(|c| {
                let mu = &centroids[c * dim..(c + 1) * dim];
                let mut code = vec![0i8; dim];
                let (mut codes, mut coded_ids) = (Vec::new(), Vec::new());
                let (mut esc, mut esc_ids) = (Vec::new(), Vec::new());
                for i in offsets[c] as usize..offsets[c + 1] as usize {
                    let row = &vectors_flat[i * dim..(i + 1) * dim];
                    if quantiser.encode_into(row, mu, c, &mut code) {
                        codes.extend_from_slice(&code);
                        coded_ids.push(cell_order[i]);
                    } else {
                        esc.extend_from_slice(row);
                        esc_ids.push(cell_order[i]);
                    }
                }
                (codes, coded_ids, esc, esc_ids)
            })
            .collect();
        drop(vectors_flat);

        let n_esc: usize = per_cell.iter().map(|p| p.3.len()).sum();
        let mut codes = Vec::with_capacity((n - n_esc) * dim);
        let mut escapes = Vec::with_capacity(n_esc * dim);
        let mut original_ids = Vec::with_capacity(n);
        let mut esc_begin = Vec::with_capacity(nlist);
        let mut esc_prefix = Vec::with_capacity(nlist + 1);
        esc_prefix.push(0u32);
        for (c_codes, c_ids, c_esc, c_esc_ids) in per_cell {
            codes.extend_from_slice(&c_codes);
            escapes.extend_from_slice(&c_esc);
            original_ids.extend_from_slice(&c_ids);
            esc_begin.push(original_ids.len() as u32);
            original_ids.extend_from_slice(&c_esc_ids);
            esc_prefix.push(esc_prefix.last().unwrap() + c_esc_ids.len() as u32);
        }
        if verbosity.detailed_verbosity() {
            println!(
                " Encoded residuals ({} escapes) in {:.2?}",
                n_esc.separate_with_underscores(),
                start.elapsed()
            );
        }
        log.finish();

        Ok(Self {
            quantiser,
            codes,
            escapes,
            esc_begin,
            esc_prefix,
            dim,
            n,
            metric,
            centroids,
            centroids_norm: Vec::new(),
            offsets,
            nlist,
            original_ids,
        })
    }

    /// Number of indexed samples.
    ///
    /// ### Returns
    ///
    /// The row count the index was built from
    pub fn n(&self) -> usize {
        self.n
    }

    /// Number of vectors stored exactly because they did not fit their cell's
    /// grid.
    ///
    /// ### Returns
    ///
    /// The escape count
    pub fn n_escapes(&self) -> usize {
        *self.esc_prefix.last().unwrap() as usize
    }

    /// Query the index for approximate nearest neighbours.
    ///
    /// ### Params
    ///
    /// * `query_vec` - Query vector (must match index dimensionality)
    /// * `k` - Number of neighbours to return
    /// * `nprobe` - Number of cells to search. Defaults to `sqrt(nlist)`.
    ///
    /// ### Returns
    ///
    /// Tuple of `(indices, distances)` sorted by distance (nearest first)
    pub fn query(
        &self,
        query_vec: &[T],
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        self.check_dim(query_vec.len())?;
        let mut q = query_vec.to_vec();
        if self.metric == Dist::Cosine {
            normalise_vector(&mut q);
        }
        Ok(self.search(&q, k, nprobe))
    }

    /// Query using a matrix row reference.
    ///
    /// ### Params
    ///
    /// * `query_row` - Row reference
    /// * `k` - Number of neighbours to return
    /// * `nprobe` - Number of cells to search
    ///
    /// ### Returns
    ///
    /// Tuple of `(indices, distances)` sorted by distance (nearest first)
    pub fn query_row(
        &self,
        query_row: RowRef<T>,
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        let q: Vec<T> = query_row.iter().cloned().collect();
        self.query(&q, k, nprobe)
    }

    /// Probe and scan for an already-normalised query.
    ///
    /// ### Params
    ///
    /// * `q` - Query in the index's space
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of cells to search
    ///
    /// ### Returns
    ///
    /// Tuple of `(original indices, distances)`, nearest first
    fn search(&self, q: &[T], k: usize, nprobe: Option<usize>) -> (Vec<usize>, Vec<T>) {
        let dim = self.dim;
        let nprobe = nprobe
            .unwrap_or_else(|| ((self.nlist as f64).sqrt() as usize).max(1))
            .min(self.nlist);
        let k = k.min(self.n);

        let mut cluster_scores = self.get_centroids_prenorm(q, nprobe);
        let probed = select_probed_clusters(&mut cluster_scores, &self.offsets, nprobe, k);

        let mut heap: BinaryHeap<(OrderedFloat<T>, usize)> = BinaryHeap::with_capacity(k + 1);
        let mut push = |s: T, id: usize| {
            if heap.len() < k {
                heap.push((OrderedFloat(s), id));
            } else if s < heap.peek().unwrap().0 .0 {
                heap.pop();
                heap.push((OrderedFloat(s), id));
            }
        };

        let mut qr = vec![T::zero(); dim];
        for &c in &probed {
            let mu = &self.centroids[c * dim..(c + 1) * dim];
            let step = self.quantiser.step(c);
            let inv = T::one() / step;
            for j in 0..dim {
                qr[j] = (q[j] - mu[j]) * inv;
            }
            let step_sq = step * step;
            let (lo, mid, hi) = (
                self.offsets[c] as usize,
                self.esc_begin[c] as usize,
                self.offsets[c + 1] as usize,
            );
            let code_base = lo - self.esc_prefix[c] as usize;
            for id in lo..mid {
                let at = (code_base + id - lo) * dim;
                push(sq_dist_code(&qr, &self.codes[at..at + dim]) * step_sq, id);
            }
            let esc_base = self.esc_prefix[c] as usize;
            for id in mid..hi {
                let at = (esc_base + id - mid) * dim;
                push(T::euclidean_simd(q, &self.escapes[at..at + dim]), id);
            }
        }

        let mut out = heap.into_vec();
        out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let half = T::from_f64(0.5).unwrap();
        out.into_iter()
            .map(|(OrderedFloat(s), i)| {
                // Unit rows: |a - b|^2 = 2 - 2 cos.
                let d = if self.metric == Dist::Cosine {
                    s * half
                } else {
                    s
                };
                (self.original_ids[i] as usize, d)
            })
            .unzip()
    }

    /// Reconstruct a stored vector: the decoded code, or the exact escape.
    ///
    /// ### Params
    ///
    /// * `id` - Internal id
    ///
    /// ### Returns
    ///
    /// The vector in the index's space
    fn decode(&self, id: usize) -> Vec<T> {
        let dim = self.dim;
        let c = self.offsets.partition_point(|&o| o as usize <= id) - 1;
        let mut out = vec![T::zero(); dim];
        if id < self.esc_begin[c] as usize {
            let at = (id - self.esc_prefix[c] as usize) * dim;
            self.quantiser.decode_into(
                &self.codes[at..at + dim],
                &self.centroids[c * dim..(c + 1) * dim],
                c,
                &mut out,
            );
        } else {
            let at = (self.esc_prefix[c] as usize + id - self.esc_begin[c] as usize) * dim;
            out.copy_from_slice(&self.escapes[at..at + dim]);
        }
        out
    }

    /// Generate the kNN graph over the stored vectors.
    ///
    /// Each stored vector is reconstructed and queried, so pairs within one
    /// cell compare as exact code distances.
    ///
    /// ### Params
    ///
    /// * `k` - Number of neighbours per vector
    /// * `nprobe` - Number of cells to search, `None` for `sqrt(nlist)`
    /// * `return_dist` - Whether to return distances
    /// * `verbosity` - Prints start, progress and end at `Normal`
    ///
    /// ### Returns
    ///
    /// Tuple of `(knn_indices, optional distances)` in original row order
    pub fn generate_knn(
        &self,
        k: usize,
        nprobe: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> (Vec<Vec<usize>>, Option<Vec<Vec<T>>>) {
        let progress = QueryProgress::new("IVF-ZoomSQ8 index", self.n, true, verbosity);
        let results: Vec<(usize, Vec<usize>, Vec<T>)> = (0..self.n)
            .into_par_iter()
            .map(|i| {
                progress.tick();
                let (idx, d) = self.search(&self.decode(i), k, nprobe);
                (self.original_ids[i] as usize, idx, d)
            })
            .collect();
        progress.finish();

        let mut indices = vec![Vec::new(); self.n];
        let mut dists = return_dist.then(|| vec![Vec::new(); self.n]);
        for (orig, idx, d) in results {
            indices[orig] = idx;
            if let Some(ref mut fd) = dists {
                fd[orig] = d;
            }
        }
        fix_neg_dist(&mut dists);
        (indices, dists)
    }

    /// Returns the size of the index in bytes
    ///
    /// ### Returns
    ///
    /// Number of bytes used by the index
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.quantiser.memory_usage_bytes()
            + self.codes.capacity()
            + (self.escapes.capacity() + self.centroids.capacity() + self.centroids_norm.capacity())
                * std::mem::size_of::<T>()
            + (self.esc_begin.capacity()
                + self.esc_prefix.capacity()
                + self.offsets.capacity()
                + self.original_ids.capacity())
                * std::mem::size_of::<u32>()
    }
}

/////////////
// IndexIo //
/////////////

#[cfg(feature = "serialise")]
impl<T> IndexIo for IvfZoomSq8Index<T>
where
    T: AnnSearchFloat,
{
    type Elem = T;

    const KIND: &'static str = "ivf_zoom_sq8";
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// Gaussian-ish blobs at very different spreads, plus a few far outliers.
    fn blobs(n: usize, dim: usize, seed: u64) -> Mat<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        Mat::from_fn(n, dim, |i, _| {
            let blob = (i % 4) as f32;
            let spread = [0.01, 0.1, 1.0, 5.0][i % 4];
            let x: f32 = (0..4).map(|_| rng.random::<f32>() - 0.5).sum();
            if i.is_multiple_of(997) {
                100.0 + x
            } else {
                blob * 20.0 + spread * x
            }
        })
    }

    fn exact_knn(data: &Mat<f32>, q: &[f32], k: usize) -> Vec<usize> {
        let mut d: Vec<(f32, usize)> = (0..data.nrows())
            .map(|i| {
                let s: f32 = (0..data.ncols())
                    .map(|j| (data[(i, j)] - q[j]).powi(2))
                    .sum();
                (s, i)
            })
            .collect();
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        d.into_iter().take(k).map(|x| x.1).collect()
    }

    fn build(data: &Mat<f32>, metric: Dist, trim: Option<f64>) -> IvfZoomSq8Index<f32> {
        IvfZoomSq8Index::build(
            data.as_ref(),
            Some(16),
            metric,
            Some(KMeansTrainingParams::new(10, None, None)),
            42,
            trim,
            Verbosity::Quiet,
        )
        .unwrap()
    }

    #[test]
    fn test_layout_accounts_for_every_row() {
        let data = blobs(2_000, 8, 1);
        let idx = build(&data, Dist::SquaredEuclidean, Some(0.01));
        assert!(idx.n_escapes() > 0);
        assert_eq!(idx.codes.len(), (idx.n - idx.n_escapes()) * 8);
        assert_eq!(idx.escapes.len(), idx.n_escapes() * 8);
        let mut ids = idx.original_ids.clone();
        ids.sort_unstable();
        assert_eq!(ids, (0..2_000u32).collect::<Vec<_>>());
    }

    #[test]
    fn test_decode_close_and_escapes_exact() {
        let data = blobs(2_000, 8, 2);
        let idx = build(&data, Dist::SquaredEuclidean, Some(0.01));
        for i in 0..idx.n {
            let orig = idx.original_ids[i] as usize;
            let c = idx.offsets.partition_point(|&o| o as usize <= i) - 1;
            let dec = idx.decode(i);
            let bound = if i < idx.esc_begin[c] as usize {
                0.5 * idx.quantiser.step(c) * 1.001
            } else {
                0.0
            };
            for j in 0..8 {
                assert!((dec[j] - data[(orig, j)]).abs() <= bound);
            }
        }
    }

    #[test]
    fn test_query_recall_full_probe() {
        let data = blobs(3_000, 16, 3);
        let idx = build(&data, Dist::SquaredEuclidean, None);
        let mut hits = 0;
        for qi in (0..3_000).step_by(37) {
            let q: Vec<f32> = (0..16).map(|j| data[(qi, j)]).collect();
            let (found, dist) = idx.query(&q, 10, Some(16)).unwrap();
            assert!(dist.windows(2).all(|w| w[0] <= w[1]));
            let truth = exact_knn(&data, &q, 10);
            hits += found.iter().filter(|f| truth.contains(f)).count();
        }
        let recall = hits as f64 / (82.0 * 10.0);
        assert!(recall > 0.95, "recall {recall}");
    }

    #[test]
    fn test_self_knn_finds_self_first() {
        let data = blobs(1_000, 8, 4);
        let idx = build(&data, Dist::SquaredEuclidean, None);
        let (nn, d) = idx.generate_knn(5, Some(16), true, Verbosity::Quiet);
        let d = d.unwrap();
        for i in 0..1_000 {
            assert_eq!(nn[i].len(), 5);
            assert!(d[i][0] < 1e-6);
            assert!(nn[i].contains(&i) || d[i][1] < 1e-6);
        }
    }

    #[test]
    fn test_cosine_distances_in_range() {
        let data = blobs(1_000, 8, 5);
        let idx = build(&data, Dist::Cosine, None);
        let q: Vec<f32> = (0..8).map(|j| data[(10, j)]).collect();
        let (found, dist) = idx.query(&q, 5, Some(16)).unwrap();
        assert_eq!(found.len(), 5);
        assert!(dist.iter().all(|&d| (0.0..=2.0).contains(&d)));
    }

    #[test]
    fn test_manhattan_and_bad_trim_rejected() {
        let data = blobs(200, 4, 6);
        let km = Some(KMeansTrainingParams::new(5, None, None));
        assert!(matches!(
            IvfZoomSq8Index::build(
                data.as_ref(),
                Some(4),
                Dist::Manhattan,
                km,
                1,
                None,
                Verbosity::Quiet
            ),
            Err(AnnSearchErrors::DistanceNotSupported(_))
        ));
        assert!(matches!(
            IvfZoomSq8Index::build(
                data.as_ref(),
                Some(4),
                Dist::SquaredEuclidean,
                km,
                1,
                Some(0.7),
                Verbosity::Quiet
            ),
            Err(AnnSearchErrors::InvalidDropRatio { .. })
        ));
    }
}
