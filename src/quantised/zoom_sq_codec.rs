//! ZoomSQ8 codec for the quantised graph index.
//!
//! Every vertex is a signed 8-bit code of its residual to the nearest of
//! `nlist` k-means centroids, on a grid with one step per cell (see
//! [`CellScaledQuantiser`]). Vertices that do not fit their cell's grid are
//! escapes and are stored exactly.
//!
//! ### The score
//!
//! A graph walk visits vertices from many cells, so the query is not moved
//! into each cell's units. With `x = mu_c + s_c u`,
//! `|q - x|^2 = |q - mu_c|^2 + (s_c^2 |u|^2 + 2 s_c <mu_c, u>) - 2 s_c <q, u>`.
//! The bracket is one stored factor per vertex, `|q - mu_c|^2` is one value per
//! cell per query, and the per-vertex work is one `<q, u>` over the codes.
//! That inner product runs either on the float query or on the query rounded
//! to `i16` with one scale; [`ZoomSqCodec::encode`] picks which.

use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use thousands::*;

use crate::prelude::*;
use crate::quantised::cell_scaled_quant::*;
use crate::quantised::hnsw_quantised::codec::GraphCodec;
use crate::quantised::hnsw_quantised::index::HnswQuantisedIndex;
use crate::utils::graph_utils::ThreadLocalSearchState;
use crate::utils::hnsw_graph::build::GraphBuildParams;
use crate::utils::k_means_utils::{assign_all_parallel, sample_vectors, train_centroids};
use crate::utils::prefetch_read;
use crate::utils::validate_dim;
use crate::utils::verbosity::BuildLog;

/// Training vectors drawn per centroid.
const TRAIN_PER_CENTROID: usize = 256;

/// Upper bound on the k-means training set.
const MAX_TRAIN: usize = 250_000;

/// Marks an escaped vertex in [`ZoomSqCodec::cell`].
const ESC_BIT: u32 = 1 << 31;

/// Largest magnitude of an `i16` query coordinate.
const Q16_MAX: f64 = 32_767.0;

/// Float query against `i8` codes.
#[inline(always)]
fn dot_f_i8<T: AnnSearchFloat>(q: &[T], code: &[i8]) -> T {
    let mut acc = T::zero();
    for j in 0..q.len() {
        acc += q[j] * T::from_i8(code[j]).unwrap();
    }
    acc
}

/// `i16` query against `i8` codes, exact in `i32` up to 2^16 / 4 dimensions.
#[inline(always)]
fn dot_i16_i8(q: &[i16], code: &[i8]) -> i32 {
    let mut acc = 0i32;
    for j in 0..q.len() {
        acc += q[j] as i32 * code[j] as i32;
    }
    acc
}

////////////////
// ZoomSqQuery //
////////////////

/// A query prepared once and scored against many vertices.
pub struct ZoomSqQuery<T> {
    /// The query, unit length for cosine
    q: Vec<T>,
    /// The query rounded to `i16`, integer mode only
    q16: Vec<i16>,
    /// Data units per `q16` unit
    q16_scale: T,
    /// `|q - mu_c|^2` per cell as `f64` bits, filled on first touch: a walk
    /// reaches a small fraction of the cells. Atomic only because the trait
    /// wants `Sync` queries; each query is scored on one thread.
    g: Vec<AtomicU64>,
}

/// Unfilled slot in [`ZoomSqQuery::g`].
const G_UNSET: u64 = u64::MAX;

/////////////////
// ZoomSqCodec //
/////////////////

/// Vector storage for a graph index, as cell-residual 8-bit codes.
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
pub struct ZoomSqCodec<T>
where
    T: AnnSearchFloat,
{
    /// Per-cell step sizes
    quantiser: CellScaledQuantiser<T>,
    /// Row-major centroids, `nlist * dim`
    centroids: Vec<T>,
    /// Cell of each vertex, [`ESC_BIT`] set for an escape
    cell: Vec<u32>,
    /// Codes, `dim` per vertex; all zero for an escape
    codes: Vec<i8>,
    /// Per vertex `s_c^2 |u|^2 + 2 s_c <mu_c, u>`, then `2 s_c`
    factors: Vec<T>,
    /// Escaped vertex ids, ascending
    escaped: Vec<u32>,
    /// Escaped vectors in the order of `escaped`
    escape_vecs: Vec<T>,
    /// Score `<q, u>` on the `i16` query rather than the float one
    int_query: bool,
    /// Number of vertices
    n: usize,
    /// Dimensionality
    dim: usize,
    /// The metric the index answers in
    metric: Dist,
}

impl<T> ZoomSqCodec<T>
where
    T: AnnSearchFloat,
{
    /// Cluster and encode a dataset.
    ///
    /// ### Params
    ///
    /// * `vectors_flat` - Row-major vectors, already normalised when the metric
    ///   is cosine
    /// * `n` - Number of vectors
    /// * `dim` - Number of features
    /// * `metric` - Distance metric; Manhattan is not supported
    /// * `nlist` - Cell count, `None` picks `sqrt(n)`
    /// * `step_trim` - Fraction of each cell's pooled `|residual|` values
    ///   allowed past the code range, `None` for [`DEFAULT_STEP_TRIM`]
    /// * `int_query` - Score on the query rounded to `i16` instead of the
    ///   float query
    /// * `k_means_params` - Optional k-means settings
    /// * `seed` - Random seed
    /// * `verbosity` - Prints the stage lines at `Detailed`
    ///
    /// ### Returns
    ///
    /// The codec, or an error on an unsupported metric, invalid `step_trim`
    /// or a k-means failure
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        vectors_flat: &[T],
        n: usize,
        dim: usize,
        metric: Dist,
        nlist: Option<usize>,
        step_trim: Option<f64>,
        int_query: bool,
        k_means_params: Option<KMeansTrainingParams>,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }
        let nlist = nlist
            .unwrap_or((n as f32).sqrt() as usize)
            .clamp(1, n.max(1));
        let n_train = (TRAIN_PER_CENTROID * nlist).min(MAX_TRAIN).min(n).max(1);
        let start = Instant::now();
        let (training, _) = sample_vectors(vectors_flat, dim, n, n_train, seed);
        // Residuals are Euclidean whatever the metric; cosine rows are unit.
        let centroids = train_centroids(
            &training,
            dim,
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
        let centroid_norms: Vec<T> = centroids
            .chunks_exact(dim)
            .map(T::calculate_l2_norm)
            .collect();
        let mut cell = assign_all_parallel(
            vectors_flat,
            &[],
            dim,
            n,
            &centroids,
            &centroid_norms,
            nlist,
            &Dist::SquaredEuclidean,
        );

        let start = Instant::now();
        let quantiser = CellScaledQuantiser::train(
            vectors_flat,
            &cell,
            &centroids,
            dim,
            step_trim.unwrap_or(DEFAULT_STEP_TRIM),
        )?;
        let two = T::one() + T::one();
        let mut codes = vec![0i8; n * dim];
        let mut factors = vec![T::zero(); n * 2];
        let fits: Vec<bool> = codes
            .par_chunks_mut(dim)
            .zip(factors.par_chunks_mut(2))
            .enumerate()
            .map(|(i, (code, fac))| {
                let c = cell[i] as usize;
                let mu = &centroids[c * dim..(c + 1) * dim];
                if !quantiser.encode_into(&vectors_flat[i * dim..(i + 1) * dim], mu, c, code) {
                    code.iter_mut().for_each(|v| *v = 0);
                    return false;
                }
                let s = quantiser.step(c);
                let norm: i32 = code.iter().map(|&v| v as i32 * v as i32).sum();
                let mu_u = dot_f_i8(mu, code);
                fac[0] = s * s * T::from_i32(norm).unwrap() + two * s * mu_u;
                fac[1] = two * s;
                true
            })
            .collect();
        let escaped: Vec<u32> = (0..n as u32).filter(|&i| !fits[i as usize]).collect();
        let mut escape_vecs = Vec::with_capacity(escaped.len() * dim);
        for &i in &escaped {
            let i = i as usize;
            escape_vecs.extend_from_slice(&vectors_flat[i * dim..(i + 1) * dim]);
            cell[i] |= ESC_BIT;
        }
        if verbosity.detailed_verbosity() {
            println!(
                " Encoded {} vectors ({} escapes) in {:.2?}",
                n.separate_with_underscores(),
                escaped.len().separate_with_underscores(),
                start.elapsed()
            );
        }

        Ok(Self {
            quantiser,
            centroids,
            cell,
            codes,
            factors,
            escaped,
            escape_vecs,
            int_query,
            n,
            dim,
            metric,
        })
    }

    /// Number of vertices stored exactly.
    ///
    /// ### Returns
    ///
    /// The escape count
    pub fn n_escapes(&self) -> usize {
        self.escaped.len()
    }

    /// Bytes held by the codec.
    ///
    /// ### Returns
    ///
    /// Memory usage in bytes
    pub fn memory_usage_bytes(&self) -> usize {
        let t = std::mem::size_of::<T>();
        std::mem::size_of_val(self)
            + self.quantiser.memory_usage_bytes()
            + (self.centroids.capacity() + self.factors.capacity() + self.escape_vecs.capacity())
                * t
            + (self.cell.capacity() + self.escaped.capacity()) * std::mem::size_of::<u32>()
            + self.codes.capacity()
    }

    /// Code of a vertex.
    #[inline(always)]
    fn code(&self, id: usize) -> &[i8] {
        &self.codes[id * self.dim..(id + 1) * self.dim]
    }

    /// Exact vector of an escaped vertex.
    fn escape(&self, id: usize) -> &[T] {
        let at = self.escaped.binary_search(&(id as u32)).unwrap();
        &self.escape_vecs[at * self.dim..(at + 1) * self.dim]
    }

    /// Reconstruct a vertex: the decoded code, or the exact escape.
    fn decode(&self, id: usize) -> Vec<T> {
        let c = self.cell[id];
        if c & ESC_BIT != 0 {
            return self.escape(id).to_vec();
        }
        let c = c as usize;
        let mut out = vec![T::zero(); self.dim];
        self.quantiser.decode_into(
            self.code(id),
            &self.centroids[c * self.dim..(c + 1) * self.dim],
            c,
            &mut out,
        );
        out
    }

    /// Prepare a vector already in the index's space.
    fn prepare(&self, q: Vec<T>) -> ZoomSqQuery<T> {
        let g = (0..self.centroids.len() / self.dim)
            .map(|_| AtomicU64::new(G_UNSET))
            .collect();
        let (q16, q16_scale) = if self.int_query {
            let max = q.iter().fold(T::zero(), |a, &x| a.max(x.abs()));
            let scale = if max > T::zero() {
                max / T::from_f64(Q16_MAX).unwrap()
            } else {
                T::one()
            };
            let inv = T::one() / scale;
            let q16 = q
                .iter()
                .map(|&x| (x * inv).round().to_i16().unwrap())
                .collect();
            (q16, scale)
        } else {
            (Vec::new(), T::one())
        };
        ZoomSqQuery {
            q,
            q16,
            q16_scale,
            g,
        }
    }
}

////////////////
// GraphCodec //
////////////////

impl<T> GraphCodec<T> for ZoomSqCodec<T>
where
    T: AnnSearchFloat,
{
    type Query = ZoomSqQuery<T>;

    const INDEX_NAME: &'static str = "HNSW-ZoomSQ8 index";

    fn n(&self) -> usize {
        self.n
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Dist {
        self.metric
    }

    fn encode_query(&self, query: &[T]) -> Result<Self::Query, AnnSearchErrors> {
        validate_dim(query.len(), self.dim)?;
        let mut q = query.to_vec();
        if self.metric == Dist::Cosine {
            normalise_vector(&mut q);
        }
        Ok(self.prepare(q))
    }

    #[inline(always)]
    fn score(&self, query: &Self::Query, id: usize) -> T {
        let c = self.cell[id];
        if c & ESC_BIT != 0 {
            return T::euclidean_simd(&query.q, self.escape(id));
        }
        let code = self.code(id);
        let ip = if self.int_query {
            T::from_i32(dot_i16_i8(&query.q16, code)).unwrap() * query.q16_scale
        } else {
            dot_f_i8(&query.q, code)
        };
        let c = c as usize;
        let bits = query.g[c].load(Ordering::Relaxed);
        let g = if bits != G_UNSET {
            T::from_f64(f64::from_bits(bits)).unwrap()
        } else {
            let v = T::euclidean_simd(&query.q, &self.centroids[c * self.dim..(c + 1) * self.dim]);
            query.g[c].store(v.to_f64().unwrap().to_bits(), Ordering::Relaxed);
            v
        };
        g + self.factors[2 * id] - self.factors[2 * id + 1] * ip
    }

    #[inline(always)]
    fn prefetch(&self, id: usize) {
        let row = self.code(id);
        let start = row.as_ptr() as usize & !63;
        let end = (row.as_ptr() as usize + row.len() - 1) & !63;
        prefetch_read(start as *const u8);
        if end != start {
            prefetch_read(end as *const u8);
        }
        prefetch_read(unsafe { self.factors.as_ptr().add(2 * id) });
        prefetch_read(unsafe { self.cell.as_ptr().add(id) });
    }

    fn encode_stored(&self, id: usize) -> Option<Self::Query> {
        Some(self.prepare(self.decode(id)))
    }

    fn score_sym(&self, a: usize, b: usize) -> T {
        T::euclidean_simd(&self.decode(a), &self.decode(b))
    }

    #[inline]
    fn finalise(&self, score: T) -> T {
        // The factored form can dip just below zero for a vertex on the query.
        let clamped = if score < T::zero() { T::zero() } else { score };
        match self.metric {
            // Unit rows: |a - b|^2 = 2 - 2 cos.
            Dist::Cosine => clamped / (T::one() + T::one()),
            _ => clamped,
        }
    }
}

/////////////////////
// HnswZoomSqIndex //
/////////////////////

/// A quantised HNSW over ZoomSQ8 codes.
pub type HnswZoomSqIndex<T> = HnswQuantisedIndex<T, ZoomSqCodec<T>>;

impl<T> HnswQuantisedIndex<T, ZoomSqCodec<T>>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    /// Encode and build in one step.
    ///
    /// The graph is linked on exact distances and the float vectors are
    /// dropped afterwards, as for the HNSW-SAQ and HNSW-RaBitQ indices.
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix, rows are samples
    /// * `m` - Base connectivity; layer 0 gets `2 * m` slots per vertex
    /// * `ef_construction` - Construction beam width
    /// * `metric` - Distance metric; Manhattan is not supported
    /// * `nlist` - Cell count for the codes, `None` picks `sqrt(n)`
    /// * `step_trim` - See [`ZoomSqCodec::encode`]
    /// * `int_query` - See [`ZoomSqCodec::encode`]
    /// * `k_means_params` - Optional k-means settings
    /// * `seed` - Random seed
    /// * `verbosity` - `Normal` prints start and end, `Detailed` adds the
    ///   encoding and the per-layer insertion
    ///
    /// ### Returns
    ///
    /// The built index, or an error on an unsupported metric, invalid
    /// `step_trim` or a k-means failure
    #[allow(clippy::too_many_arguments)]
    pub fn build_zoom_sq(
        data: impl AnnMatrix<T>,
        m: usize,
        ef_construction: usize,
        metric: Dist,
        nlist: Option<usize>,
        step_trim: Option<f64>,
        int_query: bool,
        k_means_params: Option<KMeansTrainingParams>,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("HNSW-ZoomSQ8 index", verbosity);
        let (mut flat, n, dim) = data.into_row_major();
        if metric == Dist::Cosine {
            flat.par_chunks_mut(dim).for_each(normalise_vector);
        }

        let codec = ZoomSqCodec::encode(
            &flat,
            n,
            dim,
            metric,
            nlist,
            step_trim,
            int_query,
            k_means_params,
            seed,
            verbosity,
        )?;

        let params = GraphBuildParams::new(m, ef_construction, seed, verbosity);
        let (graph, hierarchy) = Self::build_topology(&codec, &params, |a, b| {
            T::euclidean_simd(&flat[a * dim..(a + 1) * dim], &flat[b * dim..(b + 1) * dim])
        });
        drop(flat);

        let index = Self::from_parts(codec, graph, hierarchy, &params);
        log.finish();
        Ok(index)
    }

    /// Bytes held by the index.
    ///
    /// ### Returns
    ///
    /// Memory usage in bytes
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.codec().memory_usage_bytes()
            + self.graph().memory_usage_bytes()
            + self.hierarchy().memory_usage_bytes()
            + std::mem::size_of_val(self.original_ids())
    }
}

/////////////
// IndexIo //
/////////////

#[cfg(feature = "serialise")]
impl<T> IndexIo for HnswZoomSqIndex<T>
where
    T: AnnSearchFloat,
{
    type Elem = T;

    const KIND: &'static str = "hnsw_zoom_sq8";
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Blobs at very different spreads plus a few far outliers, `n * dim`.
    fn blobs(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n * dim)
            .map(|k| {
                let i = k / dim;
                let spread = [0.01, 0.1, 1.0, 5.0][i % 4];
                let x: f32 = (0..4).map(|_| rng.random::<f32>() - 0.5).sum();
                if i.is_multiple_of(997) {
                    100.0 + x
                } else {
                    (i % 4) as f32 * 20.0 + spread * x
                }
            })
            .collect()
    }

    fn exact_knn(data: &[f32], dim: usize, q: &[f32], k: usize) -> Vec<usize> {
        let mut d: Vec<(f32, usize)> = data
            .chunks_exact(dim)
            .enumerate()
            .map(|(i, r)| (f32::euclidean_simd(r, q), i))
            .collect();
        d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        d.into_iter().take(k).map(|(_, i)| i).collect()
    }

    fn codec(data: &[f32], n: usize, dim: usize, trim: f64, int_query: bool) -> ZoomSqCodec<f32> {
        ZoomSqCodec::encode(
            data,
            n,
            dim,
            Dist::SquaredEuclidean,
            Some(16),
            Some(trim),
            int_query,
            Some(KMeansTrainingParams::new(10, None, None)),
            42,
            Verbosity::Quiet,
        )
        .unwrap()
    }

    /// The factored score must equal the distance to the decoded vertex.
    #[test]
    fn test_score_matches_decoded_distance() {
        let (n, dim) = (2_000, 16);
        let data = blobs(n, dim, 1);
        for int_query in [false, true] {
            let c = codec(&data, n, dim, 1e-2, int_query);
            assert!(c.n_escapes() > 0);
            for qi in (0..n).step_by(97) {
                let q = c.encode_query(&data[qi * dim..(qi + 1) * dim]).unwrap();
                for id in (0..n).step_by(13) {
                    let want = f32::euclidean_simd(&q.q, &c.decode(id));
                    let got = c.score(&q, id);
                    // Rounding the query moves `<q, u>` by at most half a
                    // `q16` unit per coordinate times `|u|_1`.
                    let l1: f32 = c.code(id).iter().map(|&v| (v as f32).abs()).sum();
                    let q16_err = if int_query && c.cell[id] & ESC_BIT == 0 {
                        c.factors[2 * id + 1] * 0.5 * q.q16_scale * l1
                    } else {
                        0.0
                    };
                    let tol = 1e-3 * (1.0 + want) + q16_err;
                    assert!(
                        (got - want).abs() <= tol,
                        "{got} vs {want} (int {int_query})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_escapes_are_exact() {
        let (n, dim) = (2_000, 16);
        let data = blobs(n, dim, 2);
        let c = codec(&data, n, dim, 1e-2, false);
        for &i in &c.escaped {
            let i = i as usize;
            assert_eq!(c.decode(i), &data[i * dim..(i + 1) * dim]);
        }
    }

    #[test]
    fn test_hnsw_recall_and_self_query() {
        let (n, dim) = (3_000, 16);
        let data = blobs(n, dim, 3);
        let index = HnswZoomSqIndex::build_zoom_sq(
            (&data[..], n, dim),
            16,
            100,
            Dist::SquaredEuclidean,
            Some(32),
            None,
            false,
            None,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let mut hits = 0;
        for qi in (0..n).step_by(30) {
            let q = &data[qi * dim..(qi + 1) * dim];
            let (got, d) = index.query(q, 10, 100).unwrap();
            assert!(d.windows(2).all(|w| w[0] <= w[1]));
            let truth = exact_knn(&data, dim, q, 10);
            hits += got.iter().filter(|g| truth.contains(g)).count();
        }
        let recall = hits as f64 / 1_000.0;
        assert!(recall > 0.9, "recall {recall}");

        let (nn, _) = index.generate_knn(5, 100, false, Verbosity::Quiet).unwrap();
        let found_self = (0..n).filter(|&i| nn[i].contains(&i)).count();
        assert!(found_self as f64 / n as f64 > 0.95);
    }

    #[test]
    fn test_manhattan_rejected() {
        let data = blobs(200, 4, 4);
        assert!(matches!(
            ZoomSqCodec::encode(
                &data,
                200,
                4,
                Dist::Manhattan,
                Some(4),
                None,
                false,
                None,
                1,
                Verbosity::Quiet
            ),
            Err(AnnSearchErrors::DistanceNotSupported(_))
        ));
    }
}
