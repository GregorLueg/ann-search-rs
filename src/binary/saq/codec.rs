//! SAQ codec for the quantised graph index.
//!
//! Implements [`GraphCodec`] over SAQ codes, so
//! [`HnswQuantisedIndex`] serves SAQ the same way it serves RaBitQ. The PCA
//! mean is the only centre, as in the exhaustive index.
//!
//! The block-scanned layout of [`crate::binary::saq::scan`] splits each code
//! into a sign plane interleaved across 32 vectors and the packed low bits.
//! A graph walk reads one vector at a time, where that layout touches a line
//! per few dimensions, so here every vector's full-width codes sit in one
//! contiguous row, all segments back to back, read by one inner product per
//! segment.
//!
//! ### Reconstruction for the symmetric score
//!
//! Per segment the estimate is `<q, o> ~ rescale * <q, o_a>` with `o_a` the
//! grid point of the code, linear in `q`, so a vertex reconstructs as
//! `rescale * o_a` in each coded segment and zero in the dropped ones. Its
//! squared norm is stored exactly, which is what stands in for `|q|^2`.

use rayon::prelude::*;

use crate::binary::rabitq::rotator::DenseRotator;
use crate::binary::saq::space::*;
use crate::binary::saq::*;
use crate::prelude::*;
use crate::quantised::hnsw_quantised::build::GraphBuildParams;
use crate::quantised::hnsw_quantised::codec::GraphCodec;
use crate::quantised::hnsw_quantised::index::HnswQuantisedIndex;
use crate::utils::graph_utils::ThreadLocalSearchState;
use crate::utils::prefetch_read;
use crate::utils::verbosity::BuildLog;
use std::time::Instant;
use thousands::*;

/////////////////
// CodedSegment //
/////////////////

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
    /// Byte offset of the segment's code within a row
    offset: usize,
}

impl<T: AnnSearchFloat> CodedSegment<T> {
    /// Grid step, `2 / 2^bits`.
    fn delta(&self) -> T {
        T::from_f64(2.0 / (1u64 << self.seg.bits) as f64).unwrap()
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
    /// `|q|^2`
    q2: T,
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
    /// Full-width levels, `row_bytes` per vertex, plus [`LONG_CODE_PAD`]
    codes: Vec<u8>,
    /// Bytes per vertex row
    row_bytes: usize,
    /// Per vertex, `|o|^2` then the rescale factor of every coded segment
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
    /// * `seed` - Random seed
    /// * `verbosity` - Prints the stage lines at `Detailed`
    ///
    /// ### Returns
    ///
    /// The codec, or an error on an unsupported metric or parameters
    pub fn encode(
        vectors_flat: &[T],
        n: usize,
        dim: usize,
        metric: Dist,
        params: SaqParams,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }
        validate_params(&params)?;
        let padded_dim = dim.next_multiple_of(SEGMENT_UNIT);
        let (space, pca) = fit_space(vectors_flat, n, dim, &params, seed, verbosity);

        let start = Instant::now();
        let mut offset = 0;
        let segments: Vec<CodedSegment<T>> = space
            .plan
            .iter()
            .enumerate()
            .filter(|(_, s)| s.bits > 0)
            .map(|(s, &seg)| {
                let coded = CodedSegment {
                    seg,
                    rotator: DenseRotator::new(
                        seg.dim,
                        seed as u64 + SEGMENT_SEED_STRIDE * (s as u64 + 1),
                    ),
                    offset,
                };
                offset += long_code_bytes(seg.dim, seg.bits);
                coded
            })
            .collect();
        let row_bytes = offset;
        let n_fac = 1 + segments.len();

        let mut codes = vec![0u8; n * row_bytes + LONG_CODE_PAD];
        let mut factors = vec![T::zero(); n * n_fac];
        // A zero-width row still needs one chunk per vertex for the zip.
        let stride = row_bytes.max(1);
        let mut scratch_codes = if row_bytes == 0 {
            vec![0u8; n]
        } else {
            Vec::new()
        };
        let code_rows = if row_bytes == 0 {
            &mut scratch_codes[..]
        } else {
            &mut codes[..n * row_bytes]
        };
        code_rows
            .par_chunks_mut(stride)
            .zip(factors.par_chunks_mut(n_fac))
            .enumerate()
            .for_each(|(i, (row, fac))| {
                let x = &pca[i * padded_dim..(i + 1) * padded_dim];
                fac[0] = T::dot_simd(x, x);
                for (s, cs) in segments.iter().enumerate() {
                    let rot = cs
                        .rotator
                        .rotate(&x[cs.seg.start..cs.seg.start + cs.seg.dim]);
                    let o: Vec<f32> = rot.iter().map(|v| v.to_f32().unwrap()).collect();
                    let caq = caq_encode(&o, cs.seg.bits, params.adjust_rounds, params.adjust_eps);
                    let len = long_code_bytes(cs.seg.dim, cs.seg.bits);
                    pack_long_code(
                        &caq.codes,
                        cs.seg.bits,
                        &mut row[cs.offset..cs.offset + len],
                    );
                    fac[1 + s] = T::from_f64(caq.fac_rescale).unwrap();
                }
            });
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
            codes,
            row_bytes,
            factors,
            dim,
            padded_dim,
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

    /// Bytes held by the codec.
    ///
    /// ### Returns
    ///
    /// Memory usage in bytes
    pub fn memory_usage_bytes(&self) -> usize {
        let t = std::mem::size_of::<T>();
        std::mem::size_of_val(self)
            + (self.mean.capacity() + self.components.capacity() + self.factors.capacity()) * t
            + self
                .segments
                .iter()
                .map(|s| s.rotator.memory_usage_bytes())
                .sum::<usize>()
            + self.codes.capacity()
    }

    /// Prepare a query from its rotated segments.
    ///
    /// ### Params
    ///
    /// * `rotated` - Rotated query per coded segment, back to back
    /// * `q2` - `|q|^2`
    ///
    /// ### Returns
    ///
    /// The prepared query
    fn prepare(&self, mut rotated: Vec<T>, q2: T) -> SaqCodecQuery<T> {
        let half = T::from_f64(0.5).unwrap();
        let mut at = 0;
        let offset = self
            .segments
            .iter()
            .map(|cs| {
                let q = &mut rotated[at..at + cs.seg.dim];
                at += cs.seg.dim;
                let delta = cs.delta();
                let sum = q.iter().fold(T::zero(), |a, &x| a + x);
                q.iter_mut().for_each(|x| *x *= delta);
                (delta * half - T::one()) * sum
            })
            .collect();
        SaqCodecQuery {
            q_scaled: rotated,
            offset,
            q2,
        }
    }

    /// Estimated squared distance from a prepared query to one vertex.
    ///
    /// ### Params
    ///
    /// * `query` - Prepared query
    /// * `id` - Vertex
    ///
    /// ### Returns
    ///
    /// `|o|^2 + |q|^2 - 2 sum_s rescale_s <q_s, o_a,s>`
    #[inline]
    fn estimate(&self, query: &SaqCodecQuery<T>, id: usize) -> T {
        let n_fac = 1 + self.segments.len();
        let fac = &self.factors[id * n_fac..(id + 1) * n_fac];
        let row = &self.codes[id * self.row_bytes..];
        let mut ip = T::zero();
        let mut at = 0;
        for (s, cs) in self.segments.iter().enumerate() {
            let q = &query.q_scaled[at..at + cs.seg.dim];
            at += cs.seg.dim;
            let lev = long_inner_product(q, &row[cs.offset..], cs.seg.bits);
            ip += fac[1 + s] * (lev + query.offset[s]);
        }
        fac[0] + query.q2 - (ip + ip)
    }

    /// Reconstruct a vertex in the rotated segment frames.
    ///
    /// ### Params
    ///
    /// * `id` - Vertex
    ///
    /// ### Returns
    ///
    /// `rescale * o_a` per coded segment, back to back
    fn reconstruct(&self, id: usize) -> Vec<T> {
        let n_fac = 1 + self.segments.len();
        let row = &self.codes[id * self.row_bytes..];
        let mut out = Vec::with_capacity(self.segments.iter().map(|s| s.seg.dim).sum());
        for (s, cs) in self.segments.iter().enumerate() {
            let rescale = self.factors[id * n_fac + 1 + s].to_f64().unwrap();
            let delta = 2.0 / (1u64 << cs.seg.bits) as f64;
            let w = cs.seg.bits;
            let mask = (1u32 << w) - 1;
            for d in 0..cs.seg.dim {
                // Levels pack eight to a `w`-byte group, little-endian.
                let (g, j) = (d / 8, d % 8);
                let at = cs.offset + g * w;
                let mut word = 0u128;
                for (b, &byte) in row[at..at + w].iter().enumerate() {
                    word |= (byte as u128) << (8 * b);
                }
                let level = ((word >> (j * w)) as u32 & mask) as f64;
                out.push(T::from_f64(rescale * ((level + 0.5) * delta - 1.0)).unwrap());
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
        let mut rotated = Vec::with_capacity(self.segments.iter().map(|s| s.seg.dim).sum());
        for cs in &self.segments {
            rotated.extend(
                cs.rotator
                    .rotate(&q_pca[cs.seg.start..cs.seg.start + cs.seg.dim]),
            );
        }
        Ok(self.prepare(rotated, T::dot_simd(&q_pca, &q_pca)))
    }

    #[inline]
    fn score(&self, query: &Self::Query, id: usize) -> T {
        self.estimate(query, id)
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
        prefetch_read(self.factors[id * (1 + self.segments.len())..].as_ptr());
    }

    fn score_sym(&self, a: usize, b: usize) -> T {
        let q2 = self.factors[a * (1 + self.segments.len())];
        let query = self.prepare(self.reconstruct(a), q2);
        self.estimate(&query, b)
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
    /// dropped afterwards, as for [`crate::binary::rabitq::codec::HnswRaBitQIndex`].
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix, rows are samples
    /// * `m` - Base connectivity; layer 0 gets `2 * m` slots per vertex
    /// * `ef_construction` - Construction beam width
    /// * `metric` - Distance metric; Manhattan is not supported
    /// * `params` - Quantiser parameters, see [`SaqParams`]
    /// * `seed` - Random seed, for reproducibility
    /// * `verbosity` - `Normal` prints start and end, `Detailed` adds the
    ///   encoding and the per-layer insertion
    ///
    /// ### Returns
    ///
    /// The built index, or an error on an unsupported metric or parameters
    pub fn build_saq(
        data: impl AnnMatrix<T>,
        m: usize,
        ef_construction: usize,
        metric: Dist,
        params: SaqParams,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("HNSW-SAQ index", verbosity);
        let (mut flat, n, dim) = data.into_row_major();
        if metric == Dist::Cosine {
            normalise_rows(&mut flat, dim);
        }

        let codec = SaqCodec::encode(&flat, n, dim, metric, params, seed, verbosity)?;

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

    /// The codec estimate equals the IVF-SAQ formula on the dequantised grid:
    /// against the exact distance it must be close at many bits.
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
