//! IVF with ZoomSQ8 lists: each vector stored as a signed 8-bit code of its
//! residual to the cell centroid, on a grid with one step per cell (see
//! [`CellScaledQuantiser`]). Vectors that do not fit their cell's grid are
//! escapes and are kept exactly.
//!
//! The query is scored asymmetrically: per probed cell it is moved into that
//! cell's code units once, then compared against the codes as floats. Two
//! codes from the same cell therefore compare as an exact integer distance
//! times the cell's squared step.

use faer::{Accum, MatMut, MatRef, Par, RowRef};
use rayon::prelude::*;
use thousands::*;

use crate::prelude::*;
use crate::quantised::cell_scaled_quant::*;
use crate::utils::gemm::gemm;
use crate::utils::heap_structs::BoundedMaxHeap;
use crate::utils::k_means_utils::*;
use crate::utils::verbosity::{BuildLog, QueryProgress};
use crate::utils::{pack_knn_results, permute_rows_in_place};
use std::time::Instant;

/// One cell's encoded rows: codes and ids of the coded rows, then the exact
/// vectors and ids of the escapes.
type CellParts<T> = (Vec<i8>, Vec<u32>, Vec<T>, Vec<u32>);

/// One block of the batched search: `(query index, original ids, distances)`.
type BlockResult<T> = Vec<(u32, Vec<usize>, Vec<T>)>;

////////////
// Consts //
////////////

/// Code rows widened to `T` at a time on the per-query scan.
const SCAN_TILE: usize = 64;

/// Bounds on the queries per block of the batched search; see the IVF index.
const MIN_QUERY_BLOCK: usize = 256;
/// See [`MIN_QUERY_BLOCK`].
const MAX_QUERY_BLOCK: usize = 4096;

/// Fewest queries sharing a cell in a block before that cell is scored with a
/// GEMM; smaller groups take the per-query scan.
const GEMM_MIN_GROUP: usize = 8;

/// Fewest queries for which [`IvfZoomSq8Index::query_batch`] takes the batched
/// path.
const BATCH_MIN_QUERIES: usize = 1024;

/// Extra candidates kept per query on the batched path and rescored in the
/// direct form, covering misranks of the `|a|^2 + |b|^2 - 2 a.b` expansion.
const RERANK_EXTRA: usize = 8;

/// Most queries of one cell group per GEMM.
const GEMM_QUERY_TILE: usize = 256;

/// Code rows per GEMM tile.
const CELL_ROW_TILE: usize = 512;

/// Per-thread scratch of the batched search: block queries, probe CSR,
/// `(cell, query)` pairs, residual tile and norms, widened code tile and
/// norms, GEMM output, and the per-query scan and probe buffers.
struct BatchScratch<T> {
    q_block: Vec<T>,
    probe_off: Vec<usize>,
    probe_cells: Vec<usize>,
    pairs: Vec<u64>,
    q_tile: Vec<T>,
    q_sq: Vec<T>,
    w_tile: Vec<T>,
    w_sq: Vec<T>,
    d_tile: Vec<T>,
    qr: Vec<T>,
    cd: Vec<(T, usize)>,
}

impl<T> Default for BatchScratch<T> {
    fn default() -> Self {
        Self {
            q_block: Vec::new(),
            probe_off: Vec::new(),
            probe_cells: Vec::new(),
            pairs: Vec::new(),
            q_tile: Vec::new(),
            q_sq: Vec::new(),
            w_tile: Vec::new(),
            w_sq: Vec::new(),
            d_tile: Vec::new(),
            qr: Vec::new(),
            cd: Vec::new(),
        }
    }
}

/// Push one GEMM row of a cell tile into a query's heap.
///
/// Scores are `|qr|^2 + |u|^2 - 2 qr.u` in code units. Eight at a time are
/// tested against the heap threshold, divided into code units, with a
/// branch-free OR so the common all-miss chunk vectorises; only a chunk with a
/// hit is pushed element by element.
///
/// ### Params
///
/// * `dots` - `qr.u` for each row of the tile
/// * `w_sq` - `|u|^2` for each row of the tile
/// * `q_sq` - `|qr|^2`
/// * `step_sq` - `s_c^2`, from code units to the index's space
/// * `r0` - Internal id of the tile's first row
/// * `heap` - Receives `(squared distance, internal id)`
// Kept out of line: inlined into the batched search's closure it compiled
// to a slower loop.
#[inline(never)]
fn score_rows<T: AnnSearchFloat>(
    dots: &[T],
    w_sq: &[T],
    q_sq: T,
    step_sq: T,
    r0: usize,
    heap: &mut BoundedMaxHeap<T>,
) {
    const W: usize = 8;
    let two = T::one() + T::one();
    let inv = T::one() / step_sq;
    let mut thr = heap.threshold() * inv;
    let mut v = [T::zero(); W];
    let w_sq = &w_sq[..dots.len()];
    let full = dots.len() / W * W;
    for (c, (d8, w8)) in dots
        .as_chunks::<W>()
        .0
        .iter()
        .zip(w_sq.as_chunks::<W>().0)
        .enumerate()
    {
        let mut hit = false;
        for o in 0..W {
            v[o] = q_sq + w8[o] - two * d8[o];
            hit |= v[o] < thr;
        }
        if hit {
            for o in 0..W {
                if v[o] < thr {
                    heap.push(v[o] * step_sq, r0 + c * W + o);
                    thr = heap.threshold() * inv;
                }
            }
        }
    }
    for j in full..dots.len() {
        let d = q_sq + w_sq[j] - two * dots[j];
        if d < thr {
            heap.push(d * step_sq, r0 + j);
            thr = heap.threshold() * inv;
        }
    }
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

    /// Query a batch of vectors.
    ///
    /// From [`BATCH_MIN_QUERIES`] queries up, runs the cell-grouped batched
    /// search, otherwise one [`IvfZoomSq8Index::query`] per query in parallel.
    ///
    /// ### Params
    ///
    /// * `queries` - Row-major queries, `nq * query_dim`
    /// * `query_dim` - Query dimensionality, must match the index
    /// * `k` - Number of neighbours to return
    /// * `nprobe` - Number of cells to search. Defaults to `sqrt(nlist)`.
    /// * `return_dist` - Whether to return distances
    /// * `verbosity` - Prints start, progress and end at `Normal`
    ///
    /// ### Returns
    ///
    /// Tuple of `(knn_indices, optional distances)`, one row per query
    pub fn query_batch(
        &self,
        queries: &[T],
        query_dim: usize,
        k: usize,
        nprobe: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<T> {
        self.check_dim(query_dim)?;
        let dim = self.dim;
        let nq = queries.len() / dim;
        let progress = QueryProgress::new("IVF-ZoomSQ8 index", nq, false, verbosity);
        let results = if nq >= BATCH_MIN_QUERIES {
            let cosine = self.metric == Dist::Cosine;
            let nprobe = self.resolve_nprobe(nprobe);
            let kk = k.min(self.n);
            let c_sq = self.centroid_sq();
            let probes: Vec<Vec<usize>> = queries
                .par_chunks(GEMM_QUERY_TILE * dim)
                .flat_map_iter(|chunk| {
                    let mut qs = chunk.to_vec();
                    if cosine {
                        qs.chunks_exact_mut(dim).for_each(normalise_vector);
                    }
                    let (mut d, mut cd, mut cells, mut off) =
                        (Vec::new(), Vec::new(), Vec::new(), vec![0]);
                    self.probe_many(
                        &qs, nprobe, kk, &c_sq, &mut d, &mut cd, &mut cells, &mut off,
                    );
                    off.windows(2)
                        .map(|w| cells[w[0]..w[1]].to_vec())
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut order: Vec<u32> = (0..nq as u32).collect();
            order.par_sort_by_key(|&i| probes[i as usize][0]);
            self.search_batched(
                &order,
                |i, out| {
                    out.copy_from_slice(&queries[i * dim..(i + 1) * dim]);
                    if cosine {
                        normalise_vector(out);
                    }
                },
                Some(&probes),
                k,
                nprobe,
                &progress,
            )
        } else {
            queries
                .par_chunks_exact(dim)
                .map(|q| {
                    progress.tick();
                    self.query(q, k, nprobe)
                })
                .collect::<Result<Vec<_>, AnnSearchErrors>>()?
        };
        progress.finish();
        Ok(pack_knn_results(results, return_dist))
    }

    /// `nprobe` with its default applied, capped at `nlist`.
    fn resolve_nprobe(&self, nprobe: Option<usize>) -> usize {
        nprobe
            .unwrap_or_else(|| ((self.nlist as f64).sqrt() as usize).max(1))
            .min(self.nlist)
    }

    /// Probed cells of a query, nearest first.
    fn probe(&self, q: &[T], nprobe: usize, k: usize) -> Vec<usize> {
        let mut cluster_scores = self.get_centroids_prenorm(q, nprobe);
        select_probed_clusters(&mut cluster_scores, &self.offsets, nprobe, k)
    }

    /// `|c|^2` per centroid.
    fn centroid_sq(&self) -> Vec<T> {
        self.centroids
            .chunks_exact(self.dim)
            .map(|c| T::dot_simd(c, c))
            .collect()
    }

    /// Probe a run of queries with GEMMs against the centroids, ranking the
    /// cells by `|c|^2 - 2 q.c`, which orders them as `|q - c|^2` does.
    ///
    /// ### Params
    ///
    /// * `qs` - Row-major queries in the index's space
    /// * `nprobe` - Number of cells to search, already resolved
    /// * `k` - Number of neighbours the probes must be able to reach
    /// * `c_sq` - `|c|^2` per centroid
    /// * `d_tile` - Scratch for the GEMM output
    /// * `cd` - Scratch for one query's cell scores
    /// * `cells` - Receives the probed cells of each query, nearest first
    /// * `off` - Receives the end of each query's run in `cells`
    #[allow(clippy::too_many_arguments)]
    fn probe_many(
        &self,
        qs: &[T],
        nprobe: usize,
        k: usize,
        c_sq: &[T],
        d_tile: &mut Vec<T>,
        cd: &mut Vec<(T, usize)>,
        cells: &mut Vec<usize>,
        off: &mut Vec<usize>,
    ) {
        let (dim, nlist) = (self.dim, self.nlist);
        let two = T::one() + T::one();
        let c_mat = MatRef::from_row_major_slice(&self.centroids, nlist, dim);
        for tile in qs.chunks(GEMM_QUERY_TILE * dim) {
            let g = tile.len() / dim;
            d_tile.resize(g * nlist, T::zero());
            gemm(
                MatMut::from_row_major_slice_mut(d_tile, g, nlist),
                Accum::Replace,
                MatRef::from_row_major_slice(tile, g, dim),
                c_mat.transpose(),
                T::one(),
                Par::Seq,
            );
            for dots in d_tile.chunks_exact(nlist) {
                cd.clear();
                cd.extend(
                    dots.iter()
                        .zip(c_sq)
                        .enumerate()
                        .map(|(c, (&d, &cs))| (cs - two * d, c)),
                );
                cells.extend(select_probed_clusters(cd, &self.offsets, nprobe, k));
                off.push(cells.len());
            }
        }
    }

    /// Move a query into cell `c`'s code units.
    ///
    /// ### Params
    ///
    /// * `q` - Query in the index's space
    /// * `c` - Cell
    /// * `qr` - Receives `(q - mu_c) / s_c`
    ///
    /// ### Returns
    ///
    /// `s_c^2`, which turns a code-unit distance back into the index's space
    #[inline]
    fn residual(&self, q: &[T], c: usize, qr: &mut [T]) -> T {
        let dim = self.dim;
        let mu = &self.centroids[c * dim..(c + 1) * dim];
        let step = self.quantiser.step(c);
        let inv = T::one() / step;
        for j in 0..dim {
            qr[j] = (q[j] - mu[j]) * inv;
        }
        step * step
    }

    /// Widen code rows `[r0, r1)` into `out` as `T`, row-major.
    #[inline]
    fn widen(&self, r0: usize, r1: usize, out: &mut Vec<T>) {
        out.clear();
        out.extend(
            self.codes[r0 * self.dim..r1 * self.dim]
                .iter()
                .map(|&c| T::from_i8(c).unwrap()),
        );
    }

    /// Internal ids of cell `c`: coded rows are `lo..mid`, escapes `mid..hi`.
    #[inline]
    fn cell_bounds(&self, c: usize) -> (usize, usize, usize) {
        (
            self.offsets[c] as usize,
            self.esc_begin[c] as usize,
            self.offsets[c + 1] as usize,
        )
    }

    /// Score every escape of cell `c` exactly into the heap.
    #[inline]
    fn scan_escapes(&self, c: usize, q: &[T], heap: &mut BoundedMaxHeap<T>) {
        let dim = self.dim;
        let (_, mid, hi) = self.cell_bounds(c);
        let base = self.esc_prefix[c] as usize;
        for id in mid..hi {
            let at = (base + id - mid) * dim;
            heap.push(T::euclidean_simd(q, &self.escapes[at..at + dim]), id);
        }
    }

    /// Score every row of cell `c` against one query: the codes on widened
    /// tiles, four rows at a time, then the escapes exactly.
    ///
    /// ### Params
    ///
    /// * `c` - Cell
    /// * `q` - Query in the index's space
    /// * `qr` - Scratch for the query residual, `dim` long
    /// * `wide` - Scratch for the widened codes
    /// * `heap` - Receives `(squared distance, internal id)`
    fn scan_cell(
        &self,
        c: usize,
        q: &[T],
        qr: &mut [T],
        wide: &mut Vec<T>,
        heap: &mut BoundedMaxHeap<T>,
    ) {
        let dim = self.dim;
        let step_sq = self.residual(q, c, qr);
        let (lo, mid, _) = self.cell_bounds(c);
        let shift = self.esc_prefix[c] as usize;
        for t0 in (lo..mid).step_by(SCAN_TILE) {
            let t1 = (t0 + SCAN_TILE).min(mid);
            self.widen(t0 - shift, t1 - shift, wide);
            let rows = t1 - t0;
            let tail = rows / 4 * 4;
            let row = |r: usize| &wide[r * dim..(r + 1) * dim];
            for r in (0..tail).step_by(4) {
                let d = T::euclidean_simd_batch_4(qr, [row(r), row(r + 1), row(r + 2), row(r + 3)]);
                for o in 0..4 {
                    heap.push(d[o] * step_sq, t0 + r + o);
                }
            }
            for r in tail..rows {
                heap.push(T::euclidean_simd(qr, row(r)) * step_sq, t0 + r);
            }
        }
        self.scan_escapes(c, q, heap);
    }

    /// Distance from a query to one stored row in the direct form: the code
    /// residual for a coded row, exact for an escape.
    fn exact_dist(&self, q: &[T], id: usize, qr: &mut [T], wide: &mut Vec<T>) -> T {
        let dim = self.dim;
        let c = self.offsets.partition_point(|&o| o as usize <= id) - 1;
        let (_, mid, _) = self.cell_bounds(c);
        let shift = self.esc_prefix[c] as usize;
        if id < mid {
            let step_sq = self.residual(q, c, qr);
            self.widen(id - shift, id - shift + 1, wide);
            T::euclidean_simd(qr, wide) * step_sq
        } else {
            let at = (shift + id - mid) * dim;
            T::euclidean_simd(q, &self.escapes[at..at + dim])
        }
    }

    /// Sort a heap and map it to original ids and distances in the metric.
    fn finish(&self, mut out: Vec<(T, usize)>) -> (Vec<usize>, Vec<T>) {
        out.sort_unstable_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        let half = T::from_f64(0.5).unwrap();
        out.into_iter()
            .map(|(s, i)| {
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
        let nprobe = self.resolve_nprobe(nprobe);
        let k = k.min(self.n);
        let mut heap = BoundedMaxHeap::new(k);
        let mut qr = vec![T::zero(); self.dim];
        let mut wide = Vec::with_capacity(SCAN_TILE * self.dim);
        for c in self.probe(q, nprobe, k) {
            self.scan_cell(c, q, &mut qr, &mut wide, &mut heap);
        }
        let out = heap
            .dists()
            .iter()
            .copied()
            .zip(heap.ids().iter().copied())
            .collect();
        self.finish(out)
    }

    /// Batched search over queries supplied by index.
    ///
    /// Works through `order` in blocks. Within a block the `(cell, query)`
    /// pairs are sorted by cell, so each probed cell is visited once. A cell
    /// wanted by at least [`GEMM_MIN_GROUP`] queries is scored with GEMMs of
    /// the queries' residuals in that cell's units against widened code tiles,
    /// `|qr|^2 + |u|^2 - 2 qr.u`; smaller groups take the per-query scan.
    /// Escapes are always scored exactly. [`RERANK_EXTRA`] candidates past `k`
    /// are kept and rescored in the direct form before cutting to `k`.
    ///
    /// ### Params
    ///
    /// * `order` - Query indices, grouped so neighbours in the order share
    ///   cells
    /// * `fetch` - Writes query `i`, in the index's space, into the slice
    /// * `probes` - Probed cells per query, or `None` to probe in the block
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of cells to search, already resolved
    /// * `progress` - Ticked once per query
    ///
    /// ### Returns
    ///
    /// Per query index, `(original ids, distances)` nearest first
    #[allow(clippy::too_many_arguments)]
    fn search_batched(
        &self,
        order: &[u32],
        fetch: impl Fn(usize, &mut [T]) + Sync,
        probes: Option<&[Vec<usize>]>,
        k: usize,
        nprobe: usize,
        progress: &QueryProgress,
    ) -> Vec<(Vec<usize>, Vec<T>)> {
        let dim = self.dim;
        let nq = order.len();
        let k = k.min(self.n);
        let k_heap = (k + RERANK_EXTRA).min(self.n);
        let block_size =
            (nq / rayon::current_num_threads().max(1)).clamp(MIN_QUERY_BLOCK, MAX_QUERY_BLOCK);
        let c_sq = if probes.is_none() {
            self.centroid_sq()
        } else {
            Vec::new()
        };

        let block_results: Vec<BlockResult<T>> = order
            .par_chunks(block_size)
            .map_init(BatchScratch::<T>::default, |s, block| {
                let nb = block.len();
                s.q_block.resize(nb * dim, T::zero());
                s.qr.resize(dim, T::zero());
                for (bi, &qi) in block.iter().enumerate() {
                    fetch(qi as usize, &mut s.q_block[bi * dim..(bi + 1) * dim]);
                }

                s.probe_off.clear();
                s.probe_cells.clear();
                s.probe_off.push(0);
                match probes {
                    Some(p) => {
                        for &qi in block {
                            s.probe_cells.extend_from_slice(&p[qi as usize]);
                            s.probe_off.push(s.probe_cells.len());
                        }
                    }
                    None => self.probe_many(
                        &s.q_block,
                        nprobe,
                        k,
                        &c_sq,
                        &mut s.d_tile,
                        &mut s.cd,
                        &mut s.probe_cells,
                        &mut s.probe_off,
                    ),
                }

                // Each query's nearest cell sorts into a first pass, so its
                // heap threshold is tight before the farther cells arrive.
                s.pairs.clear();
                for bi in 0..nb {
                    let cells = &s.probe_cells[s.probe_off[bi]..s.probe_off[bi + 1]];
                    for (rank, &c) in cells.iter().enumerate() {
                        let pass = ((rank > 0) as u64) << 63;
                        s.pairs.push(pass | ((c as u64) << 32) | bi as u64);
                    }
                }
                s.pairs.sort_unstable();

                let mut heaps: Vec<BoundedMaxHeap<T>> =
                    (0..nb).map(|_| BoundedMaxHeap::new(k_heap)).collect();

                let mut g0 = 0;
                while g0 < s.pairs.len() {
                    let key = s.pairs[g0] >> 32;
                    let cell = (key & 0x7FFF_FFFF) as usize;
                    let mut g1 = g0 + 1;
                    while g1 < s.pairs.len() && s.pairs[g1] >> 32 == key {
                        g1 += 1;
                    }

                    if g1 - g0 < GEMM_MIN_GROUP {
                        for gi in g0..g1 {
                            let bi = (s.pairs[gi] & 0xFFFF_FFFF) as usize;
                            self.scan_cell(
                                cell,
                                &s.q_block[bi * dim..(bi + 1) * dim],
                                &mut s.qr,
                                &mut s.w_tile,
                                &mut heaps[bi],
                            );
                        }
                        g0 = g1;
                        continue;
                    }

                    let (lo, mid, _) = self.cell_bounds(cell);
                    let shift = self.esc_prefix[cell] as usize;
                    for sub0 in (g0..g1).step_by(GEMM_QUERY_TILE) {
                        let sub1 = (sub0 + GEMM_QUERY_TILE).min(g1);
                        let g = sub1 - sub0;
                        s.q_tile.resize(g * dim, T::zero());
                        s.q_sq.clear();
                        let mut step_sq = T::one();
                        for gi in 0..g {
                            let bi = (s.pairs[sub0 + gi] & 0xFFFF_FFFF) as usize;
                            let row = &mut s.q_tile[gi * dim..(gi + 1) * dim];
                            step_sq =
                                self.residual(&s.q_block[bi * dim..(bi + 1) * dim], cell, row);
                            s.q_sq.push(T::dot_simd(row, row));
                        }
                        let q_mat = MatRef::from_row_major_slice(&s.q_tile, g, dim);

                        for r0 in (lo..mid).step_by(CELL_ROW_TILE) {
                            let r1 = (r0 + CELL_ROW_TILE).min(mid);
                            let rows = r1 - r0;
                            self.widen(r0 - shift, r1 - shift, &mut s.w_tile);
                            s.w_sq.clear();
                            s.w_sq
                                .extend(s.w_tile.chunks_exact(dim).map(|w| T::dot_simd(w, w)));
                            s.d_tile.resize(g * rows, T::zero());
                            gemm(
                                MatMut::from_row_major_slice_mut(&mut s.d_tile, g, rows),
                                Accum::Replace,
                                q_mat,
                                MatRef::from_row_major_slice(&s.w_tile, rows, dim).transpose(),
                                T::one(),
                                Par::Seq,
                            );
                            for gi in 0..g {
                                let bi = (s.pairs[sub0 + gi] & 0xFFFF_FFFF) as usize;
                                let heap = &mut heaps[bi];
                                let qs = s.q_sq[gi];
                                let dots = &s.d_tile[gi * rows..(gi + 1) * rows];
                                score_rows(dots, &s.w_sq, qs, step_sq, r0, heap);
                            }
                        }
                        for gi in sub0..sub1 {
                            let bi = (s.pairs[gi] & 0xFFFF_FFFF) as usize;
                            self.scan_escapes(
                                cell,
                                &s.q_block[bi * dim..(bi + 1) * dim],
                                &mut heaps[bi],
                            );
                        }
                    }
                    g0 = g1;
                }

                block
                    .iter()
                    .zip(heaps)
                    .enumerate()
                    .map(|(bi, (&qi, heap))| {
                        progress.tick();
                        let q = &s.q_block[bi * dim..(bi + 1) * dim];
                        let mut out: Vec<(T, usize)> = heap
                            .ids()
                            .iter()
                            .map(|&id| (self.exact_dist(q, id, &mut s.qr, &mut s.w_tile), id))
                            .collect();
                        out.sort_unstable_by(|a, b| {
                            a.0.partial_cmp(&b.0)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then(a.1.cmp(&b.1))
                        });
                        out.truncate(k);
                        let (ids, dists) = self.finish(out);
                        (qi, ids, dists)
                    })
                    .collect()
            })
            .collect();

        let mut results = vec![(Vec::new(), Vec::new()); nq];
        for block in block_results {
            for (qi, ids, dists) in block {
                results[qi as usize] = (ids, dists);
            }
        }
        results
    }

    /// Reconstruct a stored vector: the decoded code, or the exact escape.
    ///
    /// ### Params
    ///
    /// * `id` - Internal id
    /// * `out` - Receives the vector in the index's space
    fn decode_into(&self, id: usize, out: &mut [T]) {
        let dim = self.dim;
        let c = self.offsets.partition_point(|&o| o as usize <= id) - 1;
        if id < self.esc_begin[c] as usize {
            let at = (id - self.esc_prefix[c] as usize) * dim;
            self.quantiser.decode_into(
                &self.codes[at..at + dim],
                &self.centroids[c * dim..(c + 1) * dim],
                c,
                out,
            );
        } else {
            let at = (self.esc_prefix[c] as usize + id - self.esc_begin[c] as usize) * dim;
            out.copy_from_slice(&self.escapes[at..at + dim]);
        }
    }

    /// Generate the kNN graph over the stored vectors.
    ///
    /// Each stored vector is reconstructed and queried through the batched
    /// search, in cell order, so a block's queries share their probed cells.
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
        let order: Vec<u32> = (0..self.n as u32).collect();
        let results = self.search_batched(
            &order,
            |i, out| self.decode_into(i, out),
            None,
            k,
            self.resolve_nprobe(nprobe),
            &progress,
        );
        progress.finish();

        let mut indices = vec![Vec::new(); self.n];
        let mut dists = return_dist.then(|| vec![Vec::new(); self.n]);
        for (i, (idx, d)) in results.into_iter().enumerate() {
            let orig = self.original_ids[i] as usize;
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
            let mut dec = vec![0.0f32; 8];
            idx.decode_into(i, &mut dec);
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
