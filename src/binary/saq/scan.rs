//! Block-scanned SAQ storage, shared by the exhaustive and IVF indices.
//!
//! Vectors sit in cells (IVF clusters, or one cell for the exhaustive index)
//! in blocks of 32. Per block: a variance-only lower bound, then the one-bit
//! fast-scan estimate segment by segment, then the full-width estimate
//! segment by segment, each stage stopping as soon as the block or the
//! candidate cannot beat the current `k`-th distance.

use faer::{Accum, Mat, MatRef, Par};
use rayon::prelude::*;
use std::collections::BinaryHeap;

use crate::binary::rabitq::fastscan::{
    blocked_sign_ip, build_sign_lut, build_sign_sums, pack_rabitq_blocked, score_sign_block,
    unpack_rabitq_blocked,
};
use crate::binary::rabitq::rotator::DenseRotator;
use crate::binary::saq::*;
use crate::binary::turboquant::pack::{BlockedCodes, BLOCK};
use crate::binary::turboquant::search::QueryLut;
use crate::binary::vec_store::*;
use crate::prelude::*;
use crate::utils::gemm::gemm;

////////////
// Consts //
////////////

/// Expected `<o, o_a>` cosine the reference's one-bit estimate assumes.
const ONE_BIT_IP_O_OA: f64 = 0.8;

/// Error margin of the reference's one-bit estimate, in units of `|q|`. A
/// fixed constant there too (its TODO is to replace it with the per-vector
/// error factor), so the one-bit stage is a heuristic bound, not a proven one.
const ONE_BIT_BOUND: f64 = 0.58;

/// `(estimate, original index)`, ordered by the estimate.
pub(crate) type Candidate<T> = (OrderedFloat<T>, usize);

//////////////////
// SegmentStore //
//////////////////

/// Codes and factors of one segment for every vector, in cell order.
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: AnnSearchFloat")
)]
pub(crate) struct SegmentStore<T> {
    /// Which dimensions and how many bits
    pub seg: SaqSegment,
    /// The segment's random rotation
    pub rotator: DenseRotator<T>,
    /// Rotated centroid segments, `nlist * seg.dim`; empty without centroids
    pub centroids_rot: Vec<T>,
    /// Fast-scan sign planes, one per cell; empty at zero bits
    pub blocked: Vec<BlockedCodes>,
    /// `|o|` per vector, then one block of zero padding so a block can be
    /// read whole
    pub norms: Vec<T>,
    /// CAQ rescale factor per vector; empty at zero bits
    pub rescale: Vec<T>,
    /// `<2 x_b - 1, c>` per vector: the sign plane against its own rotated
    /// centroid, so the fast-scan table can be built on the query alone.
    /// Empty at zero bits and without centroids, where it is zero.
    pub cent_sign: Vec<T>,
    /// `<o_a, c>` per vector on the normalised grid, the same correction for
    /// the full-width estimate. Empty where `cent_sign` is.
    pub cent_ip: Vec<T>,
    /// Packed low bits, `long_bytes` per vector, plus [`LONG_CODE_PAD`]
    pub long_codes: Vec<u8>,
    /// Bytes per long code; zero below two bits
    pub long_bytes: usize,
}

impl<T: AnnSearchFloat> SegmentStore<T> {
    /// Bytes per sign plane row.
    pub fn sign_bytes(&self) -> usize {
        self.seg.dim / 8
    }

    /// Bytes held by the segment.
    pub fn memory_usage_bytes(&self) -> usize {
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

    /// Re-pack the sign planes from another architecture's layout.
    ///
    /// ### Params
    ///
    /// * `offsets` - Cell offsets, `cells + 1`
    /// * `src` - The layout the planes were packed for
    pub fn reblock(&mut self, offsets: &[u32], src: u8) {
        if self.seg.bits == 0 {
            return;
        }
        let n_bytes = self.sign_bytes();
        for (c, w) in offsets.windows(2).enumerate() {
            let size = (w[1] - w[0]) as usize;
            let raw = unpack_rabitq_blocked(&self.blocked[c].data, size, n_bytes, src);
            self.blocked[c] = pack_rabitq_blocked(&raw, size, n_bytes);
        }
    }
}

/// Query state of one segment, shared by every scanned cell.
///
/// Both estimates are linear in the query, so they are taken against the
/// rotated query itself and the cell enters through the per-vector centroid
/// terms (`cent_sign`, `cent_ip`) and `|q - c|^2`. The reference rebuilds its
/// tables on `q - c` per cell instead.
pub(crate) struct SegmentQuery<T> {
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

impl<T: AnnSearchFloat> SegmentQuery<T> {
    /// `|q|^2` over the segment, the `|q - c|^2` of a cell without centroid.
    pub fn norm_sq(&self) -> T {
        T::dot_simd(&self.q_rot, &self.q_rot)
    }

    /// `|q - c|^2` over the segment against one rotated centroid.
    ///
    /// ### Params
    ///
    /// * `s` - The segment
    /// * `c` - Cell
    pub fn dist_to_centroid(&self, s: &SegmentStore<T>, c: usize) -> T {
        let d = s.seg.dim;
        T::euclidean_simd(&self.q_rot, &s.centroids_rot[c * d..(c + 1) * d])
    }
}

////////////
// Encode //
////////////

/// Encode one segment of every vector.
///
/// ### Params
///
/// * `seg` - The segment
/// * `pca` - PCA coordinates, row-major `n * padded_dim`
/// * `padded_dim` - Row length of `pca` and `centroids`
/// * `centroids` - Centroids in PCA space, one per cell, or empty to encode
///   the PCA coordinates themselves (the PCA mean is the only centre)
/// * `offsets` - Cell offsets, `cells + 1`
/// * `vector_indices` - Original row per cell position, `None` for identity
/// * `params` - Quantiser parameters
/// * `seed` - Rotation seed
///
/// ### Returns
///
/// The segment's store
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_segment<T: AnnSearchFloat>(
    seg: SaqSegment,
    pca: &[T],
    padded_dim: usize,
    centroids: &[T],
    offsets: &[u32],
    vector_indices: Option<&[u32]>,
    params: &SaqParams,
    seed: u64,
) -> SegmentStore<T> {
    let d = seg.dim;
    let n = *offsets.last().unwrap() as usize;
    let n_cells = offsets.len() - 1;
    let has_cent = !centroids.is_empty();
    let rotator = DenseRotator::new(d, seed);
    let centroids_rot: Vec<T> = centroids
        .chunks_exact(padded_dim)
        .flat_map(|c| rotator.rotate(&c[seg.start..seg.start + d]))
        .collect();

    // Cell of every position, so the encode can run flat over them.
    let mut cell_of = vec![0u32; if has_cent { n } else { 0 }];
    if has_cent {
        for c in 0..n_cells {
            cell_of[offsets[c] as usize..offsets[c + 1] as usize].fill(c as u32);
        }
    }
    let row_of = |p: usize| vector_indices.map_or(p, |v| v[p] as usize);
    let cent_of = |p: usize| -> Option<&[T]> {
        has_cent.then(|| {
            let c = cell_of[p] as usize;
            &centroids_rot[c * d..(c + 1) * d]
        })
    };

    let sign_bytes = d / 8;
    let long_width = seg.bits.saturating_sub(1);
    let long_bytes = long_code_bytes(d, long_width);
    let mut signs = vec![0u8; if seg.bits > 0 { n * sign_bytes } else { 0 }];
    let mut long_codes = vec![0u8; n * long_bytes + LONG_CODE_PAD];

    // Residual of position `p`, rotated, in f32 as CAQ wants it.
    let residual = |p: usize, rot: &mut [T], out: &mut [f32]| {
        let i = row_of(p);
        let row = &pca[i * padded_dim + seg.start..i * padded_dim + seg.start + d];
        rotator.rotate_into(row, rot);
        match cent_of(p) {
            Some(cent) => {
                for ((o, &r), &m) in out.iter_mut().zip(rot.iter()).zip(cent) {
                    *o = (r - m).to_f32().unwrap();
                }
            }
            None => {
                for (o, &r) in out.iter_mut().zip(rot.iter()) {
                    *o = r.to_f32().unwrap();
                }
            }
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
        let cent = cent_of(p);
        let (mut cent_sign, mut cent_ip) = (0.0f64, 0.0f64);
        for (dd, c) in caq.codes.iter_mut().enumerate() {
            let msb = (*c >> top) & 1;
            if let Some(cent) = cent {
                let m = cent[dd].to_f64().unwrap();
                cent_sign += if msb == 1 { m } else { -m };
                cent_ip += ((*c as f64 + 0.5) * caq.delta - 1.0) * m;
            }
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
        (0..n)
            .into_par_iter()
            .map_init(init, |(rot, res), p| {
                residual(p, rot, res);
                let sq: f64 = res.iter().map(|&x| x as f64 * x as f64).sum();
                let z = T::zero();
                [T::from_f64(sq.sqrt()).unwrap(), z, z, z]
            })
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
    let column = |j: usize, keep: bool| -> Vec<T> {
        if keep {
            factors.iter().map(|f| f[j]).collect()
        } else {
            Vec::new()
        }
    };
    let coded = seg.bits > 0;
    let mut norms = column(0, true);
    norms.resize(n + BLOCK, T::zero());
    let rescale = column(1, coded);
    let cent_sign = column(2, coded && has_cent);
    let cent_ip = column(3, coded && has_cent);

    let blocked = if coded {
        (0..n_cells)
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

/////////////////
// Query setup //
/////////////////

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
pub(crate) fn segment_query<T: AnnSearchFloat>(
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

/// Rotate a tile of PCA-space queries into every segment, one GEMM each.
///
/// ### Params
///
/// * `segments` - The segments
/// * `q_pca` - Queries in PCA coordinates, row-major `nt * padded_dim`
/// * `nt` - Number of queries
/// * `par` - GEMM parallelism
///
/// ### Returns
///
/// Per segment, the rotated queries, row-major `nt * seg.dim`
pub(crate) fn rotate_tile<T: AnnSearchFloat>(
    segments: &[SegmentStore<T>],
    q_pca: &[T],
    nt: usize,
    par: Par,
) -> Vec<Vec<T>> {
    let pd = q_pca.len() / nt.max(1);
    let q_pca_mat = MatRef::from_row_major_slice(q_pca, nt, pd);
    segments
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
        .collect()
}

//////////
// Scan //
//////////

/// Scan one cell into the running best `k`.
///
/// ### Params
///
/// * `segments` - The segments
/// * `sq` - Query state per segment
/// * `q2` - `|q - c|^2` per segment
/// * `c` - Cell
/// * `base` - Position of the cell's first vector
/// * `size` - Vectors in the cell
/// * `ids` - Original index per position, `None` for identity
/// * `k` - Number of neighbours
/// * `heap` - Max-heap of the best `k` so far
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_cell<T: AnnSearchFloat>(
    segments: &[SegmentStore<T>],
    sq: &[SegmentQuery<T>],
    q2: &[T],
    c: usize,
    base: usize,
    size: usize,
    ids: Option<&[u32]>,
    k: usize,
    heap: &mut BinaryHeap<Candidate<T>>,
) {
    let id = |p: usize| ids.map_or(p, |v| v[p] as usize);
    if segments.len() == 1 {
        scan_cell_single(&segments[0], &sq[0], q2[0], c, base, size, id, k, heap);
    } else {
        scan_cell_multi(segments, sq, q2, c, base, size, id, k, heap);
    }
}

/// One-segment scan, the reference `scanCluster`: one-bit estimate per
/// block, full-width estimate for every lane under the block's start
/// threshold.
///
/// The reference skips the last block whenever the cluster size is a
/// multiple of 32; here every block is scanned.
#[allow(clippy::too_many_arguments)]
fn scan_cell_single<T: AnnSearchFloat>(
    s: &SegmentStore<T>,
    sq: &SegmentQuery<T>,
    q2: T,
    c: usize,
    base: usize,
    size: usize,
    id: impl Fn(usize) -> usize,
    k: usize,
    heap: &mut BinaryHeap<Candidate<T>>,
) {
    let mut fast = [T::zero(); BLOCK];
    for blk in 0..size.div_ceil(BLOCK) {
        let valid = (size - blk * BLOCK).min(BLOCK);
        fast_block(s, sq, q2, c, base, blk, valid, &mut fast);
        let distk = kth(heap, k);
        for j in 0..valid {
            if fast[j] < distk {
                let local = blk * BLOCK + j;
                let d = accurate(s, sq, q2, c, base, local);
                push(heap, k, d, id(base + local));
            }
        }
    }
}

/// Multi-segment scan, the reference `searchCluster`.
#[allow(clippy::too_many_arguments)]
fn scan_cell_multi<T: AnnSearchFloat>(
    segments: &[SegmentStore<T>],
    sq: &[SegmentQuery<T>],
    q2: &[T],
    c: usize,
    base: usize,
    size: usize,
    id: impl Fn(usize) -> usize,
    k: usize,
    heap: &mut BinaryHeap<Candidate<T>>,
) {
    let two = T::one() + T::one();
    let n_seg = segments.len();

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
        for (s, seg) in segments.iter().enumerate() {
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
        for (s, seg) in segments.iter().enumerate() {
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
            for (s, seg) in segments.iter().enumerate() {
                acc += accurate(seg, &sq[s], q2[s], c, base, local) - cd[s][j];
                if acc >= distk {
                    break;
                }
            }
            if acc < distk {
                push(heap, k, acc, id(base + local));
                distk = kth(heap, k);
            }
        }
    }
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
/// * `c` - Cell
/// * `base` - Position of the cell's first vector
/// * `blk` - Block within the cell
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
    let off = base + blk * BLOCK;
    let has_cent = !s.cent_sign.is_empty();
    for j in 0..valid {
        let nrm = s.norms[off + j];
        let mut signed = T::from_f32(lanes[j]).unwrap();
        if has_cent {
            signed -= s.cent_sign[off + j];
        }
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
/// * `c` - Cell
/// * `base` - Position of the cell's first vector
/// * `local` - Position within the cell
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
    let mut ip_q = ip_b + delta * ip_low + (delta / two - T::one()) * sq.sum;
    if !s.cent_ip.is_empty() {
        ip_q -= s.cent_ip[p];
    }
    nrm * nrm + q2 - two * s.rescale[p] * ip_q
}

/// Current `k`-th best estimate, infinity while the heap is short.
#[inline]
fn kth<T: AnnSearchFloat>(heap: &BinaryHeap<Candidate<T>>, k: usize) -> T {
    if heap.len() < k {
        T::infinity()
    } else {
        heap.peek().map_or(T::infinity(), |t| t.0 .0)
    }
}

/// Admit a candidate if it beats the current `k`-th.
#[inline]
fn push<T: AnnSearchFloat>(heap: &mut BinaryHeap<Candidate<T>>, k: usize, d: T, idx: usize) {
    if heap.len() < k {
        heap.push((OrderedFloat(d), idx));
    } else if d < kth(heap, k) {
        heap.pop();
        heap.push((OrderedFloat(d), idx));
    }
}

////////////
// Output //
////////////

/// Estimates as returned to the caller: clamped at zero, halved for cosine.
///
/// ### Params
///
/// * `metric` - The index's metric
/// * `cands` - Candidates, ascending
///
/// ### Returns
///
/// Tuple of (indices, distances)
pub(crate) fn estimates<T: AnnSearchFloat>(
    metric: Dist,
    cands: Vec<Candidate<T>>,
) -> (Vec<usize>, Vec<T>) {
    let two = T::one() + T::one();
    cands
        .into_iter()
        .map(|(d, i)| {
            let d = d.0.max(T::zero());
            match metric {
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
/// * `store` - The vector store, if the index has one
/// * `metric` - The index's metric
/// * `query_vec` - The query as given
/// * `candidates` - Shortlist from the scan
/// * `k` - Number of neighbours
///
/// ### Returns
///
/// Tuple of (indices, exact distances)
pub(crate) fn rerank<T: AnnSearchFloat + bytemuck::Pod>(
    store: Option<&VectorStore<T>>,
    metric: Dist,
    query_vec: &[T],
    candidates: Vec<Candidate<T>>,
    k: usize,
) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
    let store = store.ok_or(AnnSearchErrors::VectorStoreNotAvailable)?;
    let query_norm = compute_l2_norm(query_vec);

    let mut scored: Vec<(T, usize)> = candidates
        .into_iter()
        .map(|(_, idx)| {
            let d = match metric {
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
