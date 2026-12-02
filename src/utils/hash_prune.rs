//! HashPrune: a bounded, history-independent per-node candidate reservoir,
//! the pruning step inside PiPNN's construction.
//!
//! Each node keeps at most `l_max` candidates, bucketed by an `m`-bit LSH hash
//! of the residual `c - p`: one survivor per bucket (the nearest), and the
//! farthest survivor evicted once the reservoir is full. The final contents are
//! the `l_max` nearest bucket representatives whatever order the candidates
//! arrive in, which is what lets the build stream edges in any order and stay
//! deterministic.
//!
//! The residual hash comes from a sketch `S = X H^T` computed once: bit `i` of
//! `h_p(c)` is `S_c[i] >= S_p[i]`, the side of hyperplane `i` that `c - p`
//! falls on.
//!
//! A slot is 8 bytes, stored structure-of-arrays so the bucket scan reads only
//! the hashes: a `u32` id, a `u16` hash and the distance as the top 16 bits of
//! its `f32` pattern. For non-negative floats that truncation is monotone, so
//! the `u16`s compare directly. Ties break on the id, a total order, which the
//! history independence needs.

use faer::{Accum, Mat, MatRef, Par};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::prelude::*;
use crate::utils::gemm::gemm;
use crate::utils::nndescent_utils::Update;

////////////
// Consts //
////////////

/// Rows per GEMM tile when computing the sketch. Not tuned.
const SKETCH_TILE: usize = 4096;

/// Largest hash width; the hash is held in a `u16`.
pub const MAX_HASH_BITS: usize = 16;

/// Largest reservoir; its fill count is held in a `u8`.
pub const MAX_L_MAX: usize = 255;

////////////
// Sketch //
////////////

/// Random hyperplane projections of every point, `n * m` row-major.
///
/// ### Params
///
/// * `data` - Row-major vectors, `n * dim`
/// * `n` - Number of vectors
/// * `dim` - Dimensionality
/// * `m` - Number of hyperplanes, at most [`MAX_HASH_BITS`]
/// * `seed` - Seed for the hyperplanes
///
/// ### Returns
///
/// The sketch `S = X H^T`
pub fn sketch<T: AnnSearchFloat>(data: &[T], n: usize, dim: usize, m: usize, seed: u64) -> Vec<T> {
    let mut rng = StdRng::seed_from_u64(seed);
    let planes: Vec<T> = (0..m * dim)
        .map(|_| T::from_f64(rng.sample::<f64, _>(StandardNormal)).unwrap())
        .collect();
    let planes_mat = MatRef::from_row_major_slice(&planes, m, dim);

    let mut out = vec![T::zero(); n * m];
    out.par_chunks_mut(SKETCH_TILE * m)
        .zip(data.par_chunks(SKETCH_TILE * dim))
        .for_each_init(Mat::<T>::new, |proj, (out_chunk, rows_flat)| {
            let rows = rows_flat.len() / dim;
            if proj.nrows() != m || proj.ncols() != rows {
                *proj = Mat::<T>::zeros(m, rows);
            }
            let rows_mat = MatRef::from_row_major_slice(rows_flat, rows, dim);
            gemm(
                proj.as_mut(),
                Accum::Replace,
                planes_mat,
                rows_mat.transpose(),
                T::one(),
                Par::Seq,
            );
            for r in 0..rows {
                out_chunk[r * m..(r + 1) * m].copy_from_slice(proj.col_as_slice(r));
            }
        });
    out
}

/// Residual hash `h_p(c)` from the two sketch rows.
///
/// ### Params
///
/// * `sp` - Sketch row of the reservoir's owner `p`
/// * `sc` - Sketch row of the candidate `c`
///
/// ### Returns
///
/// One bit per hyperplane, set when `c - p` is on its non-negative side
#[inline(always)]
pub fn residual_hash<T: PartialOrd + Copy>(sp: &[T], sc: &[T]) -> u16 {
    let mut h = 0u16;
    for (i, (&a, &b)) in sp.iter().zip(sc).enumerate() {
        h |= ((b >= a) as u16) << i;
    }
    h
}

/// Distance as the top 16 bits of its `f32` pattern.
///
/// Monotone for non-negative values, so the codes order like the distances.
/// Negative input (GEMM cancellation on near-duplicates) is clamped to 0.
///
/// ### Params
///
/// * `d` - Squared distance
///
/// ### Returns
///
/// The 16-bit code
#[inline(always)]
pub fn dist_code<T: AnnSearchFloat>(d: T) -> u16 {
    let f = d.to_f32().unwrap_or(f32::INFINITY).max(0.0);
    (f.to_bits() >> 16) as u16
}

/// Pack a distance code and a hash into an update's payload.
///
/// ### Params
///
/// * `dist` - Distance code
/// * `hash` - Residual hash
///
/// ### Returns
///
/// `dist << 16 | hash`
#[inline(always)]
pub fn pack(dist: u16, hash: u16) -> u32 {
    ((dist as u32) << 16) | hash as u32
}

////////////////
// Reservoirs //
////////////////

/// All nodes' HashPrune reservoirs, `l_max` slots each, structure-of-arrays.
pub struct Reservoirs {
    /// Slots per node
    pub l_max: usize,
    /// Candidate ids, `n * l_max`; slots past a node's fill are stale
    pub ids: Vec<u32>,
    /// Residual hashes, `n * l_max`
    pub hashes: Vec<u16>,
    /// Distance codes, `n * l_max`
    pub dists: Vec<u16>,
    /// Filled slots per node
    pub lens: Vec<u8>,
}

impl Reservoirs {
    /// Empty reservoirs.
    ///
    /// ### Params
    ///
    /// * `n` - Number of nodes
    /// * `l_max` - Slots per node, at most [`MAX_L_MAX`]
    ///
    /// ### Returns
    ///
    /// Reservoirs with every node empty
    pub fn new(n: usize, l_max: usize) -> Self {
        Self {
            l_max,
            ids: vec![0; n * l_max],
            hashes: vec![0; n * l_max],
            dists: vec![0; n * l_max],
            lens: vec![0; n],
        }
    }

    /// Candidate ids held by one node.
    ///
    /// ### Params
    ///
    /// * `i` - Node
    ///
    /// ### Returns
    ///
    /// The filled slots' ids, in slot order (not sorted)
    #[inline]
    pub fn candidates(&self, i: usize) -> &[u32] {
        let b = i * self.l_max;
        &self.ids[b..b + self.lens[i] as usize]
    }

    /// Insert a grouped batch of edges, one task per node, no locks.
    ///
    /// ### Params
    ///
    /// * `grouped` - Edges grouped by target, payload from [`pack`]
    /// * `ends` - Segment end per target, as from
    ///   [`UpdateGrouper::grouped_with_ends`](crate::utils::nndescent_utils::UpdateGrouper::grouped_with_ends)
    pub fn apply(&mut self, grouped: &[Update<u32>], ends: &[AtomicU32]) {
        let l = self.l_max;
        self.ids
            .par_chunks_mut(l)
            .zip(self.hashes.par_chunks_mut(l))
            .zip(self.dists.par_chunks_mut(l))
            .zip(self.lens.par_iter_mut())
            .enumerate()
            .with_min_len(256)
            .for_each(|(t, (((ids, hashes), dists), len))| {
                let start = if t == 0 {
                    0
                } else {
                    ends[t - 1].load(Ordering::Relaxed) as usize
                };
                let end = ends[t].load(Ordering::Relaxed) as usize;
                let mut slot = Slot {
                    ids,
                    hashes,
                    dists,
                    len,
                    worst: None,
                };
                for u in &grouped[start..end] {
                    slot.insert(u.source, (u.dist & 0xFFFF) as u16, (u.dist >> 16) as u16);
                }
            });
    }
}

/// One node's reservoir during an insert run.
struct Slot<'a> {
    /// Candidate ids
    ids: &'a mut [u32],
    /// Residual hashes
    hashes: &'a mut [u16],
    /// Distance codes
    dists: &'a mut [u16],
    /// Filled slots
    len: &'a mut u8,
    /// Cached position of the farthest slot, `None` when it may have moved
    worst: Option<usize>,
}

impl Slot<'_> {
    /// Total order over candidates: distance code, then id.
    ///
    /// ### Params
    ///
    /// * `dist` - Distance code
    /// * `id` - Candidate id
    ///
    /// ### Returns
    ///
    /// The sort key
    #[inline(always)]
    fn key(dist: u16, id: u32) -> u64 {
        ((dist as u64) << 32) | id as u64
    }

    /// HashPrune insertion.
    ///
    /// A candidate whose bucket is occupied replaces the occupant only if
    /// nearer. Otherwise it fills a free slot, or once full evicts the
    /// farthest occupant if it is nearer than that. A repeat of a held id lands
    /// in its own bucket at the same key and changes nothing.
    ///
    /// ### Params
    ///
    /// * `id` - Candidate id
    /// * `hash` - Its residual hash
    /// * `dist` - Its distance code
    #[inline]
    fn insert(&mut self, id: u32, hash: u16, dist: u16) {
        let len = *self.len as usize;
        let key = Self::key(dist, id);

        if let Some(j) = self.hashes[..len].iter().position(|&h| h == hash) {
            if key < Self::key(self.dists[j], self.ids[j]) {
                self.ids[j] = id;
                self.dists[j] = dist;
                if self.worst == Some(j) {
                    self.worst = None;
                }
            }
            return;
        }

        if len < self.ids.len() {
            self.ids[len] = id;
            self.hashes[len] = hash;
            self.dists[len] = dist;
            *self.len += 1;
            return;
        }

        let w = match self.worst {
            Some(w) => w,
            None => {
                let mut w = 0;
                let mut wk = Self::key(self.dists[0], self.ids[0]);
                for j in 1..len {
                    let k = Self::key(self.dists[j], self.ids[j]);
                    if k > wk {
                        w = j;
                        wk = k;
                    }
                }
                self.worst = Some(w);
                w
            }
        };
        if key < Self::key(self.dists[w], self.ids[w]) {
            self.ids[w] = id;
            self.hashes[w] = hash;
            self.dists[w] = dist;
            self.worst = None;
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::nndescent_utils::UpdateGrouper;
    use rand::seq::SliceRandom;

    /// Insert a stream into a one-node reservoir and return its sorted contents.
    fn run(stream: &[(u32, u16, u16)], l_max: usize) -> Vec<(u16, u32, u16)> {
        let mut res = Reservoirs::new(1, l_max);
        let mut grouper = UpdateGrouper::<u32>::new();
        grouper.reset_counts(1);
        let counts = grouper.counts(1);
        let batch: Vec<Update<u32>> = stream
            .iter()
            .map(|&(id, h, d)| {
                counts[0].fetch_add(1, Ordering::Relaxed);
                Update::new(0, id, pack(d, h))
            })
            .collect();
        grouper.group_counted(&[batch], 1);
        let (grouped, ends) = grouper.grouped_with_ends(1);
        res.apply(grouped, ends);
        let len = res.lens[0] as usize;
        let mut out: Vec<(u16, u32, u16)> = (0..len)
            .map(|j| (res.dists[j], res.ids[j], res.hashes[j]))
            .collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn test_reservoir_is_order_independent() {
        let mut stream: Vec<(u32, u16, u16)> = (0..500u32)
            .map(|i| (i, (i * 37 % 61) as u16, ((i * 7919) % 997) as u16))
            .collect();
        let want = run(&stream, 16);
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..10 {
            stream.shuffle(&mut rng);
            assert_eq!(run(&stream, 16), want);
        }
    }

    #[test]
    fn test_reservoir_keeps_nearest_bucket_representatives() {
        let stream: Vec<(u32, u16, u16)> = (0..300u32)
            .map(|i| (i, (i % 40) as u16, ((i * 131) % 503) as u16))
            .collect();
        // reference: nearest per bucket, then the l_max nearest of those
        let mut best: std::collections::BTreeMap<u16, (u16, u32)> = Default::default();
        for &(id, h, d) in &stream {
            let e = best.entry(h).or_insert((d, id));
            if (d, id) < *e {
                *e = (d, id);
            }
        }
        let mut reps: Vec<(u16, u32, u16)> = best.iter().map(|(&h, &(d, id))| (d, id, h)).collect();
        reps.sort_unstable();
        reps.truncate(12);
        assert_eq!(run(&stream, 12), reps);
    }

    #[test]
    fn test_reservoir_repeat_is_noop() {
        let stream = vec![(5, 3, 10), (5, 3, 10), (6, 4, 11), (5, 3, 10)];
        assert_eq!(run(&stream, 8), vec![(10, 5, 3), (11, 6, 4)]);
    }

    #[test]
    fn test_dist_code_is_monotone() {
        let mut prev = 0u16;
        for i in 0..10_000 {
            let c = dist_code(i as f32 * 0.37);
            assert!(c >= prev);
            prev = c;
        }
        assert_eq!(dist_code(-1.0f32), 0);
    }

    #[test]
    fn test_residual_hash_matches_projection_sign() {
        let (n, dim, m) = (50, 16, 12);
        let data: Vec<f32> = (0..n * dim)
            .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let s = sketch(&data, n, dim, m, 9);
        let s2 = sketch(&data, n, dim, m, 9);
        assert_eq!(s, s2);
        let h_pc = residual_hash(&s[0..m], &s[m..2 * m]);
        let h_cp = residual_hash(&s[m..2 * m], &s[0..m]);
        // opposite residuals flip every bit that is not an exact tie
        assert_eq!(h_pc ^ h_cp, (1u16 << m) - 1);
    }
}
