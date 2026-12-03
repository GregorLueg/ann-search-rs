//! SAQ codec for the quantised graph index.
//!
//! Implements [`GraphCodec`] over SAQ codes, so
//! [`HnswQuantisedIndex`] serves SAQ the same way it serves RaBitQ. Every
//! vector is coded as its residual to the nearest of `nlist` k-means
//! centroids in PCA space, as in IVF-SAQ.
//!
//! The block-scanned layout of [`crate::binary::saq::scan`] splits each code
//! into a sign plane interleaved across 32 vectors and the packed low bits.
//! A graph walk reads one vector at a time, where that layout touches a line
//! per few dimensions, so here every vector's full-width codes sit in one
//! contiguous row, all segments back to back, read by one inner product per
//! segment.
//!
//! ### The estimate
//!
//! With `o = x - c`, `|x - q|^2 = |o|^2 + |q - c|^2 - 2 <q - c, o>`, and per
//! coded segment `<v, o> ~ rescale * <v, o_a>` for the code's grid point
//! `o_a`. The query-independent part, `|o|^2 + 2 sum_s rescale_s <c_s,
//! o_a,s>`, is one stored factor; `|q - c|^2` is one per cell per query.
//!
//! ### Reconstruction for the symmetric score
//!
//! The estimate is linear in the query, so a vertex reconstructs as `c +
//! rescale * o_a` in each coded segment. Dropped segments keep only the
//! centroid plus the residual's stored squared norm, which shifts every
//! score from that vertex by the same amount and so leaves its ranking alone.

use rayon::prelude::*;

use crate::binary::rabitq::rotator::DenseRotator;
use crate::binary::saq::space::*;
use crate::binary::saq::*;
use crate::prelude::*;
use crate::quantised::hnsw_quantised::build::GraphBuildParams;
use crate::quantised::hnsw_quantised::codec::GraphCodec;
use crate::quantised::hnsw_quantised::index::HnswQuantisedIndex;
use crate::utils::graph_utils::ThreadLocalSearchState;
use crate::utils::k_means_utils::{assign_all_parallel, sample_vectors, train_centroids};
use crate::utils::prefetch_read;
use crate::utils::verbosity::BuildLog;
use std::time::Instant;
use thousands::*;

/// Training vectors drawn per centroid, matching [`crate::binary::ivf_saq`].
const TRAIN_PER_CENTROID: usize = 256;

/// Upper bound on the k-means training set.
const MAX_TRAIN: usize = 250_000;

/// Factors ahead of the per-segment rescales: the query-independent term
/// and the squared residual norm over dropped segments.
const LEAD_FACTORS: usize = 2;

//////////////////
// CodedSegment //
//////////////////

/// Where one coded segment lives in a vertex's row.
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: AnnSearchFloat")
)]
struct CodedSegment<T> {
    /// Which dimensions and how many bits, `bits > 0`
    seg: SaqSegment,
    /// The segment's random rotation
    rotator: DenseRotator<T>,
    /// Rotated centroid segments, `nlist * seg.dim`
    centroids_rot: Vec<T>,
    /// Byte offset of the segment's code within a row
    offset: usize,
}

impl<T: AnnSearchFloat> CodedSegment<T> {
    /// Grid step, `2 / 2^bits`.
    fn delta(&self) -> T {
        T::from_f64(2.0 / (1u64 << self.seg.bits) as f64).unwrap()
    }

    /// One rotated centroid segment.
    fn centroid(&self, c: usize) -> &[T] {
        &self.centroids_rot[c * self.seg.dim..(c + 1) * self.seg.dim]
    }
}

///////////////////
// SaqCodecQuery //
///////////////////

/// A query prepared once and scored against many vertices.
pub struct SaqCodecQuery<T> {
    /// Rotated query per coded segment, scaled by the segment's `delta`, back
    /// to back
    q_scaled: Vec<T>,
    /// Per coded segment, `(delta / 2 - 1) * sum(q_rot)`: the grid offset's
    /// contribution to `<q, o_a>`
    offset: Vec<T>,
    /// `|q - c|^2` per centroid
    g_add: Vec<T>,
}

//////////////
// SaqCodec //
//////////////

/// Vector storage for a graph index, as SAQ codes.
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: AnnSearchFloat")
)]
pub struct SaqCodec<T> {
    /// PCA mean, `dim`
    mean: Vec<T>,
    /// Principal axes as rows, `dim * dim`, by decreasing variance
    components: Vec<T>,
    /// Segments with at least one bit
    segments: Vec<CodedSegment<T>>,
    /// Every segment, dropped ones included
    plan: Vec<SaqSegment>,
    /// Centroids in PCA space, `nlist * padded_dim`
    centroids: Vec<T>,
    /// Number of centroids
    nlist: usize,
    /// Centroid each vertex was coded against
    cluster: Vec<u32>,
    /// Full-width levels, `row_bytes` per vertex, plus [`LONG_CODE_PAD`]
    codes: Vec<u8>,
    /// Bytes per vertex row
    row_bytes: usize,
    /// Per vertex, `|o|^2 + 2 sum_s rescale_s <c_s, o_a,s>`, the squared
    /// residual norm over dropped segments, then the rescale factor of every
    /// coded segment
    factors: Vec<T>,
    /// Input dimensionality
    dim: usize,
    /// `dim` rounded up to [`SEGMENT_UNIT`]
    padded_dim: usize,
    /// Number of vectors
    n: usize,
    /// The metric the index answers in
    metric: Dist,
}

impl<T> SaqCodec<T>
where
    T: AnnSearchFloat,
{
    /// Encode a dataset.
    ///
    /// ### Params
    ///
    /// * `vectors_flat` - Row-major vectors, already normalised when the metric
    ///   is cosine
    /// * `n` - Number of vectors
    /// * `dim` - Number of features
    /// * `metric` - Distance metric the index answers in
    /// * `params` - Quantiser parameters
    /// * `nlist` - Centroid count, `None` picks `sqrt(n)`
    /// * `k_means_params` - Optional k-means settings
    /// * `seed` - Random seed
    /// * `verbosity` - Prints the stage lines at `Detailed`
    ///
    /// ### Returns
    ///
    /// The codec, or an error on an unsupported metric or parameters
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        vectors_flat: &[T],
        n: usize,
        dim: usize,
        metric: Dist,
        params: SaqParams,
        nlist: Option<usize>,
        k_means_params: Option<KMeansTrainingParams>,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }
        validate_params(&params)?;
        let pd = dim.next_multiple_of(SEGMENT_UNIT);
        let (space, pca) = fit_space(vectors_flat, n, dim, &params, seed, verbosity);

        // Clustering runs in the space the walk searches, so always squared
        // Euclidean, as in IVF-SAQ.
        let nlist = nlist
            .unwrap_or((n as f32).sqrt() as usize)
            .clamp(1, n.max(1));
        let n_train = (TRAIN_PER_CENTROID * nlist).min(MAX_TRAIN).min(n).max(1);
        let start = Instant::now();
        let (training, _) = sample_vectors(&pca, pd, n, n_train, seed);
        let centroids = train_centroids(
            &training,
            pd,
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
        let centroid_norms: Vec<T> = centroids.chunks_exact(pd).map(compute_l2_norm).collect();
        let cluster = assign_all_parallel(
            &pca,
            &[],
            pd,
            n,
            &centroids,
            &centroid_norms,
            nlist,
            &Dist::SquaredEuclidean,
        );

        let start = Instant::now();
        let mut offset = 0;
        let segments: Vec<CodedSegment<T>> = space
            .plan
            .iter()
            .enumerate()
            .filter(|(_, s)| s.bits > 0)
            .map(|(s, &seg)| {
                let rotator =
                    DenseRotator::new(seg.dim, seed as u64 + SEGMENT_SEED_STRIDE * (s as u64 + 1));
                let centroids_rot = centroids
                    .chunks_exact(pd)
                    .flat_map(|c| rotator.rotate(&c[seg.start..seg.start + seg.dim]))
                    .collect();
                let coded = CodedSegment {
                    seg,
                    rotator,
                    centroids_rot,
                    offset,
                };
                offset += long_code_bytes(seg.dim, seg.bits);
                coded
            })
            .collect();
        let dropped: Vec<SaqSegment> = space
            .plan
            .iter()
            .filter(|s| s.bits == 0)
            .copied()
            .collect();
        let row_bytes = offset;
        let n_fac = LEAD_FACTORS + segments.len();

        let mut codes = vec![0u8; n * row_bytes + LONG_CODE_PAD];
        let mut factors = vec![T::zero(); n * n_fac];
        let encode = |i: usize, row: &mut [u8], fac: &mut [T]| {
            let c = cluster[i] as usize;
            let o: Vec<T> = pca[i * pd..(i + 1) * pd]
                .iter()
                .zip(&centroids[c * pd..(c + 1) * pd])
                .map(|(&x, &m)| x - m)
                .collect();
            let unc = dropped
                .iter()
                .map(|s| {
                    let r = &o[s.start..s.start + s.dim];
                    T::dot_simd(r, r)
                })
                .fold(T::zero(), |a, b| a + b);
            let mut f_add = T::dot_simd(&o, &o).to_f64().unwrap();
            for (s, cs) in segments.iter().enumerate() {
                let rot = cs
                    .rotator
                    .rotate(&o[cs.seg.start..cs.seg.start + cs.seg.dim]);
                let r32: Vec<f32> = rot.iter().map(|v| v.to_f32().unwrap()).collect();
                let caq = caq_encode(&r32, cs.seg.bits, params.adjust_rounds, params.adjust_eps);
                let cent_ip: f64 = caq
                    .codes
                    .iter()
                    .zip(cs.centroid(c))
                    .map(|(&l, &m)| ((l as f64 + 0.5) * caq.delta - 1.0) * m.to_f64().unwrap())
                    .sum();
                f_add += 2.0 * caq.fac_rescale * cent_ip;
                let len = long_code_bytes(cs.seg.dim, cs.seg.bits);
                pack_long_code(
                    &caq.codes,
                    cs.seg.bits,
                    &mut row[cs.offset..cs.offset + len],
                );
                fac[LEAD_FACTORS + s] = T::from_f64(caq.fac_rescale).unwrap();
            }
            fac[0] = T::from_f64(f_add).unwrap();
            fac[1] = unc;
        };
        if row_bytes == 0 {
            factors
                .par_chunks_mut(n_fac)
                .enumerate()
                .for_each(|(i, fac)| encode(i, &mut [], fac));
        } else {
            codes[..n * row_bytes]
                .par_chunks_mut(row_bytes)
                .zip(factors.par_chunks_mut(n_fac))
                .enumerate()
                .for_each(|(i, (row, fac))| encode(i, row, fac));
        }
        if verbosity.detailed_verbosity() {
            println!(
                " Encoded {} vectors in {:.2?}",
                n.separate_with_underscores(),
                start.elapsed()
            );
        }

        Ok(Self {
            mean: space.mean,
            components: space.components,
            segments,
            plan: space.plan,
            centroids,
            nlist,
            cluster,
            codes,
            row_bytes,
            factors,
            dim,
            padded_dim: pd,
            n,
            metric,
        })
    }

    /// The segment plan the codec was built with.
    ///
    /// ### Returns
    ///
    /// Segments in dimension order
    pub fn plan(&self) -> &[SaqSegment] {
        &self.plan
    }

    /// Number of centroids the codes were taken against.
    ///
    /// ### Returns
    ///
    /// Centroid count
    pub fn nlist(&self) -> usize {
        self.nlist
    }

    /// Bytes held by the codec.
    ///
    /// ### Returns
    ///
    /// Memory usage in bytes
    pub fn memory_usage_bytes(&self) -> usize {
        let t = std::mem::size_of::<T>();
        std::mem::size_of_val(self)
            + (self.mean.capacity()
                + self.components.capacity()
                + self.centroids.capacity()
                + self.factors.capacity())
                * t
            + self
                .segments
                .iter()
                .map(|s| s.rotator.memory_usage_bytes() + s.centroids_rot.capacity() * t)
                .sum::<usize>()
            + self.cluster.capacity() * std::mem::size_of::<u32>()
            + self.codes.capacity()
    }

    /// Scale rotated query segments by `delta` and take their offsets.
    ///
    /// ### Params
    ///
    /// * `rotated` - Rotated query per coded segment, back to back, scaled
    ///   in place
    ///
    /// ### Returns
    ///
    /// The per-segment offsets
    fn scale(&self, rotated: &mut [T]) -> Vec<T> {
        let half = T::from_f64(0.5).unwrap();
        let mut at = 0;
        self.segments
            .iter()
            .map(|cs| {
                let q = &mut rotated[at..at + cs.seg.dim];
                at += cs.seg.dim;
                let delta = cs.delta();
                let sum = q.iter().fold(T::zero(), |a, &x| a + x);
                q.iter_mut().for_each(|x| *x *= delta);
                (delta * half - T::one()) * sum
            })
            .collect()
    }

    /// The estimate without `|q - c|^2`: `|o|^2 - 2 <q - c, o>`.
    ///
    /// ### Params
    ///
    /// * `q_scaled` - Scaled rotated query, see [`Self::scale`]
    /// * `offset` - Its per-segment offsets
    /// * `id` - Vertex
    ///
    /// ### Returns
    ///
    /// The vertex's part of the estimate
    #[inline]
    fn partial(&self, q_scaled: &[T], offset: &[T], id: usize) -> T {
        let n_fac = LEAD_FACTORS + self.segments.len();
        let fac = &self.factors[id * n_fac..(id + 1) * n_fac];
        let row = &self.codes[id * self.row_bytes..];
        let mut ip = T::zero();
        let mut at = 0;
        for (s, cs) in self.segments.iter().enumerate() {
            let q = &q_scaled[at..at + cs.seg.dim];
            at += cs.seg.dim;
            let lev = long_inner_product(q, &row[cs.offset..], cs.seg.bits);
            ip += fac[LEAD_FACTORS + s] * (lev + offset[s]);
        }
        fac[0] - (ip + ip)
    }

    /// Reconstruct a vertex's coded segments in their rotated frames.
    ///
    /// ### Params
    ///
    /// * `id` - Vertex
    ///
    /// ### Returns
    ///
    /// `c + rescale * o_a` per coded segment, back to back
    fn reconstruct(&self, id: usize) -> Vec<T> {
        let n_fac = LEAD_FACTORS + self.segments.len();
        let c = self.cluster[id] as usize;
        let row = &self.codes[id * self.row_bytes..];
        let mut out = Vec::with_capacity(self.segments.iter().map(|s| s.seg.dim).sum());
        for (s, cs) in self.segments.iter().enumerate() {
            let rescale = self.factors[id * n_fac + LEAD_FACTORS + s]
                .to_f64()
                .unwrap();
            let delta = 2.0 / (1u64 << cs.seg.bits) as f64;
            let w = cs.seg.bits;
            let mask = (1u32 << w) - 1;
            for (d, &m) in cs.centroid(c).iter().enumerate() {
                // Levels pack eight to a `w`-byte group, little-endian.
                let (g, j) = (d / 8, d % 8);
                let at = cs.offset + g * w;
                let mut word = 0u128;
                for (b, &byte) in row[at..at + w].iter().enumerate() {
                    word |= (byte as u128) << (8 * b);
                }
                let level = ((word >> (j * w)) as u32 & mask) as f64;
                let v = rescale * ((level + 0.5) * delta - 1.0);
                out.push(m + T::from_f64(v).unwrap());
            }
        }
        out
    }
}

////////////////
// GraphCodec //
////////////////

impl<T> GraphCodec<T> for SaqCodec<T>
where
    T: AnnSearchFloat,
{
    type Query = SaqCodecQuery<T>;

    const INDEX_NAME: &'static str = "HNSW-SAQ index";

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
        if query.len() != self.dim {
            return Err(AnnSearchErrors::DimensionMismatch {
                index_dim: self.dim,
                query_dim: query.len(),
            });
        }
        let mut q = query.to_vec();
        if self.metric == Dist::Cosine {
            normalise_rows(&mut q, self.dim);
        }
        let q_pca = project_one(&q, &self.mean, &self.components, self.padded_dim);
        let mut q_scaled = Vec::with_capacity(self.segments.iter().map(|s| s.seg.dim).sum());
        for cs in &self.segments {
            q_scaled.extend(
                cs.rotator
                    .rotate(&q_pca[cs.seg.start..cs.seg.start + cs.seg.dim]),
            );
        }
        let offset = self.scale(&mut q_scaled);
        // The rotations are orthogonal, so `|q - c|^2` is taken in PCA space.
        let g_add = self
            .centroids
            .chunks_exact(self.padded_dim)
            .map(|c| T::euclidean_simd(&q_pca, c))
            .collect();
        Ok(SaqCodecQuery {
            q_scaled,
            offset,
            g_add,
        })
    }

    #[inline]
    fn score(&self, query: &Self::Query, id: usize) -> T {
        query.g_add[self.cluster[id] as usize] + self.partial(&query.q_scaled, &query.offset, id)
    }

    #[inline(always)]
    fn prefetch(&self, id: usize) {
        // Whole row up to 16 lines, else the first 8 and the hardware
        // prefetcher streams the rest.
        let row = &self.codes[id * self.row_bytes..(id + 1) * self.row_bytes];
        if !row.is_empty() {
            let start = row.as_ptr() as usize & !63;
            let lines = (row.as_ptr() as usize + row.len() - 1 - start) / 64 + 1;
            let take = if lines <= 16 { lines } else { 8 };
            for l in 0..take {
                prefetch_read((start + l * 64) as *const u8);
            }
        }
        prefetch_read(self.factors[id * (LEAD_FACTORS + self.segments.len())..].as_ptr());
        prefetch_read(&self.cluster[id] as *const u32);
    }

    fn score_sym(&self, a: usize, b: usize) -> T {
        let (ca, cb) = (self.cluster[a] as usize, self.cluster[b] as usize);
        let mut rec = self.reconstruct(a);

        // `|a - c_b|^2`: coded segments from the reconstruction, dropped
        // segments from the centroids plus `a`'s own residual norm there.
        let mut g = self.factors[a * (LEAD_FACTORS + self.segments.len()) + 1];
        let mut at = 0;
        for cs in &self.segments {
            g += T::euclidean_simd(&rec[at..at + cs.seg.dim], cs.centroid(cb));
            at += cs.seg.dim;
        }
        let pd = self.padded_dim;
        let (cent_a, cent_b) = (
            &self.centroids[ca * pd..(ca + 1) * pd],
            &self.centroids[cb * pd..(cb + 1) * pd],
        );
        for s in self.plan.iter().filter(|s| s.bits == 0) {
            let r = s.start..s.start + s.dim;
            g += T::euclidean_simd(&cent_a[r.clone()], &cent_b[r]);
        }

        let offset = self.scale(&mut rec);
        g + self.partial(&rec, &offset, b)
    }

    #[inline]
    fn finalise(&self, score: T) -> T {
        // Squared Euclidean on unit vectors is twice the cosine distance; an
        // estimate can dip below zero for a vertex on the query.
        let clamped = if score < T::zero() { T::zero() } else { score };
        match self.metric {
            Dist::Cosine => clamped / (T::one() + T::one()),
            _ => clamped,
        }
    }
}

//////////////////
// HnswSaqIndex //
//////////////////

/// A quantised HNSW over SAQ codes.
pub type HnswSaqIndex<T> = HnswQuantisedIndex<T, SaqCodec<T>>;

impl<T> HnswQuantisedIndex<T, SaqCodec<T>>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    /// Encode and build in one step.
    ///
    /// The graph is linked on **exact** distances and the float vectors are
    /// dropped afterwards, as for
    /// [`crate::binary::rabitq::codec::HnswRaBitQIndex`].
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix, rows are samples
    /// * `m` - Base connectivity; layer 0 gets `2 * m` slots per vertex
    /// * `ef_construction` - Construction beam width
    /// * `metric` - Distance metric; Manhattan is not supported
    /// * `params` - Quantiser parameters, see [`SaqParams`]
    /// * `nlist` - Centroid count for the codes, `None` picks `sqrt(n)`
    /// * `k_means_params` - Optional k-means settings
    /// * `seed` - Random seed, for reproducibility
    /// * `verbosity` - `Normal` prints start and end, `Detailed` adds the
    ///   encoding and the per-layer insertion
    ///
    /// ### Returns
    ///
    /// The built index, or an error on an unsupported metric or parameters
    #[allow(clippy::too_many_arguments)]
    pub fn build_saq(
        data: impl AnnMatrix<T>,
        m: usize,
        ef_construction: usize,
        metric: Dist,
        params: SaqParams,
        nlist: Option<usize>,
        k_means_params: Option<KMeansTrainingParams>,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("HNSW-SAQ index", verbosity);
        let (mut flat, n, dim) = data.into_row_major();
        if metric == Dist::Cosine {
            normalise_rows(&mut flat, dim);
        }

        let codec = SaqCodec::encode(
            &flat,
            n,
            dim,
            metric,
            params,
            nlist,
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
    }
}

/////////////
// IndexIo //
/////////////

#[cfg(feature = "serialise")]
impl<T> IndexIo for HnswSaqIndex<T>
where
    T: AnnSearchFloat,
{
    type Elem = T;

    const KIND: &'static str = "hnsw_saq";
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use rand_distr::StandardNormal;

    /// Low-rank Gaussian data with a decaying spectrum, `n * dim`.
    fn decaying_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n * dim)
            .map(|i| {
                let z: f64 = rng.sample(StandardNormal);
                (z / (1.0 + (i % dim) as f64 / 8.0)) as f32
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

    fn build(data: &[f32], n: usize, dim: usize, bits: f32, metric: Dist) -> HnswSaqIndex<f32> {
        HnswSaqIndex::build_saq(
            (data, n, dim),
            16,
            200,
            metric,
            SaqParams::new(bits, true),
            None,
            None,
            42,
            Verbosity::Quiet,
        )
        .unwrap()
    }

    fn recall(index: &HnswSaqIndex<f32>, data: &[f32], dim: usize, k: usize) -> f64 {
        let mut hits = 0;
        for i in 0..100 {
            let q = &data[i * dim..(i + 1) * dim];
            let truth = exact_knn(data, dim, q, k);
            let (got, _) = index.query(q, k, 128).unwrap();
            hits += got.iter().filter(|i| truth.contains(i)).count();
        }
        hits as f64 / (100 * k) as f64
    }

    /// At many bits both scores must sit close to the exact distance, across
    /// cells: the dataset is split into eight.
    #[test]
    fn test_estimate_tracks_exact_distance_at_high_bits() {
        let (n, dim) = (1_000, 64);
        let data = decaying_data(n, dim, 1);
        let codec = SaqCodec::encode(
            &data,
            n,
            dim,
            Dist::SquaredEuclidean,
            SaqParams::new(10.0, true),
            Some(8),
            None,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let q = codec.encode_query(&data[..dim]).unwrap();
        for id in [1usize, 17, 500, 999] {
            let exact = f32::euclidean_simd(&data[..dim], &data[id * dim..(id + 1) * dim]);
            let est = codec.score(&q, id);
            assert!(
                (est - exact).abs() < 0.02 * exact.max(1.0),
                "{id}: {est} vs {exact}"
            );
            let sym = codec.score_sym(0, id);
            assert!(
                (sym - exact).abs() < 0.05 * exact.max(1.0),
                "{id}: sym {sym} vs {exact}"
            );
        }
    }

    #[test]
    fn test_recall_rises_with_bits() {
        let (n, dim) = (4_000, 128);
        let data = decaying_data(n, dim, 3);
        let lo = recall(
            &build(&data, n, dim, 1.0, Dist::SquaredEuclidean),
            &data,
            dim,
            10,
        );
        let hi = recall(
            &build(&data, n, dim, 6.0, Dist::SquaredEuclidean),
            &data,
            dim,
            10,
        );
        assert!(hi > lo, "{lo} vs {hi}");
        assert!(hi > 0.9, "{hi}");
    }

    #[test]
    fn test_cosine_and_self_knn() {
        let (n, dim) = (2_000, 64);
        let data = decaying_data(n, dim, 5);
        let index = build(&data, n, dim, 6.0, Dist::Cosine);
        let (knn, _) = index.generate_knn(5, 64, false, Verbosity::Quiet).unwrap();
        let found = knn
            .iter()
            .enumerate()
            .filter(|(i, row)| row[0] == *i)
            .count();
        assert!(found as f64 > 0.95 * n as f64, "{found}");
    }

    #[test]
    fn test_index_holds_no_float_vectors() {
        let (n, dim) = (4_000, 128);
        let data = decaying_data(n, dim, 9);
        let index = build(&data, n, dim, 4.0, Dist::SquaredEuclidean);
        let floats = n * dim * 4;
        assert!(index.codec().memory_usage_bytes() * 3 < floats);
    }
}
