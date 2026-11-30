//! Randomised ball carving (RBC): an overlapping partition of a point set into
//! leaves of at most `c_max` points, the partitioner behind PiPNN.
//!
//! Each subproblem samples random leaders and sends every point to its
//! `fanout(depth)` nearest leaders. Overlap comes from that per-level fanout
//! rather than from replicating the whole partition, so the top level, which
//! is the expensive one, runs once. Leader assignment is a GEMM against the
//! gathered leader block.
//!
//! The partition is a pure function of the seed: each subproblem seeds its RNG
//! from the global seed, its depth and its own contents, never from scheduling.

use faer::{Accum, Mat, MatRef, Par};
use rand::rngs::SmallRng;
use rand::seq::{index, SliceRandom};
use rand::SeedableRng;
use rayon::prelude::*;

use crate::prelude::*;
use crate::utils::gemm::gemm;
use crate::utils::k_means_utils::invert_assignments_csr;

////////////
// Consts //
////////////

/// Points per GEMM tile in the leader assignment. Bounds the dot block at
/// `ASSIGN_TILE * leader_cap` elements, about 1 MB for `f32` at the default
/// cap of 1000 leaders. Not tuned.
const ASSIGN_TILE: usize = 256;

/// Recursion depth past which a subproblem is cut into random chunks instead of
/// carved again. Carving shrinks a subproblem geometrically, so only
/// pathological data (heavy duplication) gets near it.
const MAX_DEPTH: usize = 32;

////////////
// Params //
////////////

/// Settings for one ball-carving partition.
#[derive(Clone, Debug)]
pub struct BallCarvingParams {
    /// Largest leaf; subproblems above it are carved again
    pub c_max: usize,
    /// Children below this are merged at random, up to `c_max`
    pub c_min: usize,
    /// Leaders sampled per subproblem, as a fraction of its size
    pub leader_frac: f64,
    /// Hard cap on the leaders per subproblem
    pub leader_cap: usize,
    /// Leaders each point joins, per recursion depth; depths past the end of
    /// the schedule use 1
    pub fanout: Vec<usize>,
}

/// Leaves of an overlapping partition in CSR form.
#[derive(Clone, Debug, Default)]
pub struct Leaves {
    /// Point ids of all leaves, concatenated
    pub ids: Vec<u32>,
    /// Leaf `i` is `ids[offsets[i]..offsets[i + 1]]`; `n_leaves + 1` entries
    pub offsets: Vec<usize>,
}

impl Leaves {
    /// Number of leaves.
    ///
    /// ### Returns
    ///
    /// The leaf count
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether the partition holds no leaves.
    ///
    /// ### Returns
    ///
    /// `true` when empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Point ids of one leaf.
    ///
    /// ### Params
    ///
    /// * `i` - Leaf index
    ///
    /// ### Returns
    ///
    /// The leaf's ids
    pub fn leaf(&self, i: usize) -> &[u32] {
        &self.ids[self.offsets[i]..self.offsets[i + 1]]
    }
}

/// Shared read-only state of one partition run.
struct Ctx<'a, T> {
    /// Row-major vectors, `n * dim`
    data: &'a [T],
    /// Squared norm per vector
    norms_sq: &'a [T],
    /// Dimensionality
    dim: usize,
    /// Partition settings
    params: &'a BallCarvingParams,
    /// Global seed
    seed: u64,
}

//////////////
// Carving  //
//////////////

/// Partition `n` points into overlapping leaves by randomised ball carving.
///
/// ### Params
///
/// * `data` - Row-major vectors, `n * dim`
/// * `norms_sq` - Squared norm per vector
/// * `dim` - Dimensionality
/// * `params` - Partition settings
/// * `seed` - Random seed
///
/// ### Returns
///
/// The leaves, in a deterministic order for a given seed
///
/// ### References
///
/// Rubel et al., arXiv:2602.21247, 2026 (PiPNN, Algorithm 5)
pub fn ball_carve<T: AnnSearchFloat>(
    data: &[T],
    norms_sq: &[T],
    dim: usize,
    params: &BallCarvingParams,
    seed: u64,
) -> Leaves {
    let n = norms_sq.len();
    let ctx = Ctx {
        data,
        norms_sq,
        dim,
        params,
        seed,
    };
    let leaves = carve(&ctx, (0..n as u32).collect(), 0);

    let mut offsets = Vec::with_capacity(leaves.len() + 1);
    offsets.push(0);
    let mut total = 0;
    for l in &leaves {
        total += l.len();
        offsets.push(total);
    }
    let mut ids = Vec::with_capacity(total);
    for l in leaves {
        ids.extend_from_slice(&l);
    }
    Leaves { ids, offsets }
}

/// Carve one subproblem, recursing on children above `c_max`.
///
/// ### Params
///
/// * `ctx` - Shared state
/// * `points` - Point ids of the subproblem
/// * `depth` - Recursion depth, 0 at the root
///
/// ### Returns
///
/// The subproblem's leaves
fn carve<T: AnnSearchFloat>(ctx: &Ctx<T>, points: Vec<u32>, depth: usize) -> Vec<Vec<u32>> {
    let p = ctx.params;
    let m = points.len();
    if m <= p.c_max {
        return vec![points];
    }

    let mut rng = SmallRng::seed_from_u64(subproblem_seed(ctx.seed, depth, &points));
    if depth >= MAX_DEPTH {
        return random_chunks(points, p.c_max, &mut rng);
    }

    let n_leaders = ((p.leader_frac * m as f64).ceil() as usize)
        .clamp(2, p.leader_cap.max(2))
        .min(m);
    let leaders: Vec<u32> = index::sample(&mut rng, m, n_leaders)
        .into_iter()
        .map(|i| points[i])
        .collect();
    let f = p
        .fanout
        .get(depth)
        .copied()
        .unwrap_or(1)
        .clamp(1, n_leaders);

    let assign = assign_top_f(ctx, &points, &leaders, f);
    let (members, offsets) = invert_assignments_csr(&assign, m, f, n_leaders);

    let mut children = Vec::with_capacity(n_leaders);
    let mut small = Vec::new();
    for c in 0..n_leaders {
        let seg = &members[offsets[c] as usize..offsets[c + 1] as usize];
        if seg.is_empty() {
            continue;
        }
        let child: Vec<u32> = seg.iter().map(|&pos| points[pos as usize]).collect();
        if child.len() < p.c_min {
            small.push(child);
        } else {
            children.push(child);
        }
    }
    children.extend(merge_small(small, p.c_max, &mut rng));

    children
        .into_par_iter()
        .map(|child| {
            if child.len() <= p.c_max {
                vec![child]
            } else if child.len() == m {
                // every point picked the same leaders: carving cannot shrink it
                let mut rng = SmallRng::seed_from_u64(subproblem_seed(ctx.seed, depth + 1, &child));
                random_chunks(child, p.c_max, &mut rng)
            } else {
                carve(ctx, child, depth + 1)
            }
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

/// Assign every point of a subproblem to its `f` nearest leaders.
///
/// Scores are `||l||^2 - 2 x.l`, the squared distance less the per-point
/// constant `||x||^2`, from a GEMM of each gathered point tile against the
/// leader block. The dot block is leader-major so each point's scores are one
/// contiguous column.
///
/// ### Params
///
/// * `ctx` - Shared state
/// * `points` - Point ids of the subproblem
/// * `leaders` - Point ids of its leaders
/// * `f` - Leaders per point, at most `leaders.len()`
///
/// ### Returns
///
/// `points.len() * f` leader indices (into `leaders`), nearest first per point
fn assign_top_f<T: AnnSearchFloat>(
    ctx: &Ctx<T>,
    points: &[u32],
    leaders: &[u32],
    f: usize,
) -> Vec<u32> {
    let dim = ctx.dim;
    let nl = leaders.len();
    let lead_block = gather_rows(ctx.data, dim, leaders);
    let lead_norms: Vec<T> = leaders.iter().map(|&l| ctx.norms_sq[l as usize]).collect();
    let lead_mat = MatRef::from_row_major_slice(&lead_block, nl, dim);
    let two = T::one() + T::one();

    let mut out = vec![0u32; points.len() * f];
    out.par_chunks_mut(ASSIGN_TILE * f)
        .zip(points.par_chunks(ASSIGN_TILE))
        .for_each_init(
            || (Vec::<T>::new(), Mat::<T>::new(), vec![(T::zero(), 0u32); f]),
            |(tile, dots, best), (out_chunk, pts)| {
                let rows = pts.len();
                tile.clear();
                for &p in pts {
                    tile.extend_from_slice(&ctx.data[p as usize * dim..(p as usize + 1) * dim]);
                }
                if dots.nrows() != nl || dots.ncols() != rows {
                    *dots = Mat::<T>::zeros(nl, rows);
                }
                let tile_mat = MatRef::from_row_major_slice(tile, rows, dim);
                gemm(
                    dots.as_mut(),
                    Accum::Replace,
                    lead_mat,
                    tile_mat.transpose(),
                    T::one(),
                    Par::Seq,
                );

                for j in 0..rows {
                    let col = dots.col_as_slice(j);
                    best.fill((T::infinity(), u32::MAX));
                    for (c, (&d, &ln)) in col.iter().zip(&lead_norms).enumerate() {
                        let score = ln - two * d;
                        // strict less-than while scanning in order: ties keep
                        // the lower leader index
                        if score < best[f - 1].0 {
                            let mut pos = f - 1;
                            while pos > 0 && score < best[pos - 1].0 {
                                best[pos] = best[pos - 1];
                                pos -= 1;
                            }
                            best[pos] = (score, c as u32);
                        }
                    }
                    for (slot, &(_, c)) in out_chunk[j * f..(j + 1) * f].iter_mut().zip(best.iter())
                    {
                        *slot = c;
                    }
                }
            },
        );
    out
}

/// Copy the given rows into one contiguous row-major block.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
/// * `ids` - Rows to copy, in order
///
/// ### Returns
///
/// `ids.len() * dim` elements
fn gather_rows<T: Copy>(data: &[T], dim: usize, ids: &[u32]) -> Vec<T> {
    let mut out = Vec::with_capacity(ids.len() * dim);
    for &i in ids {
        out.extend_from_slice(&data[i as usize * dim..(i as usize + 1) * dim]);
    }
    out
}

/// Merge children below `c_min` at random into groups of at most `c_max`.
///
/// A point that joined several small children appears once in the merged
/// group, so groups are deduplicated.
///
/// ### Params
///
/// * `small` - The undersized children
/// * `c_max` - Largest group
/// * `rng` - The subproblem's RNG
///
/// ### Returns
///
/// The merged groups
fn merge_small(mut small: Vec<Vec<u32>>, c_max: usize, rng: &mut SmallRng) -> Vec<Vec<u32>> {
    small.shuffle(rng);
    let mut out = Vec::new();
    let mut cur: Vec<u32> = Vec::new();
    for child in small {
        if !cur.is_empty() && cur.len() + child.len() > c_max {
            finish_group(&mut cur, &mut out);
        }
        cur.extend_from_slice(&child);
    }
    if !cur.is_empty() {
        finish_group(&mut cur, &mut out);
    }
    out
}

/// Deduplicate a merged group and move it to the output.
///
/// ### Params
///
/// * `cur` - Group being built, left empty
/// * `out` - Finished groups
fn finish_group(cur: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
    cur.sort_unstable();
    cur.dedup();
    out.push(std::mem::take(cur));
}

/// Cut a set into random chunks of at most `c_max`.
///
/// ### Params
///
/// * `points` - The set
/// * `c_max` - Chunk size
/// * `rng` - RNG for the shuffle
///
/// ### Returns
///
/// The chunks
fn random_chunks(mut points: Vec<u32>, c_max: usize, rng: &mut SmallRng) -> Vec<Vec<u32>> {
    points.shuffle(rng);
    points.chunks(c_max.max(1)).map(|c| c.to_vec()).collect()
}

/// Seed for one subproblem, from the global seed, depth and contents.
///
/// Contents rather than position in the recursion, so the seed does not depend
/// on the order rayon runs siblings in.
///
/// ### Params
///
/// * `seed` - Global seed
/// * `depth` - Recursion depth
/// * `points` - The subproblem's point ids
///
/// ### Returns
///
/// The subproblem's seed
fn subproblem_seed(seed: u64, depth: usize, points: &[u32]) -> u64 {
    const MIX: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = seed ^ (depth as u64).wrapping_mul(MIX) ^ (points.len() as u64).rotate_left(17);
    for &p in points.iter().take(8) {
        h = (h ^ p as u64).wrapping_mul(MIX);
        h ^= h >> 29;
    }
    h
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
        let data: Vec<f32> = (0..n * dim)
            .map(|i| ((i * 7919) % 1013) as f32 / 1013.0)
            .collect();
        let norms = data
            .chunks(dim)
            .map(|r| r.iter().map(|x| x * x).sum())
            .collect();
        (data, norms)
    }

    fn params() -> BallCarvingParams {
        BallCarvingParams {
            c_max: 128,
            c_min: 16,
            leader_frac: 0.02,
            leader_cap: 1000,
            fanout: vec![3, 2],
        }
    }

    #[test]
    fn test_ball_carve_covers_every_point_within_c_max() {
        let (data, norms) = grid(5000, 8);
        let leaves = ball_carve(&data, &norms, 8, &params(), 1);
        let mut seen = vec![0usize; 5000];
        for i in 0..leaves.len() {
            let leaf = leaves.leaf(i);
            assert!(leaf.len() <= 128);
            for &p in leaf {
                seen[p as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c >= 1));
        // fanout 3 then 2 overlaps most points
        let mean = seen.iter().sum::<usize>() as f64 / 5000.0;
        assert!(mean > 1.5, "mean replication {mean}");
    }

    #[test]
    fn test_ball_carve_same_seed_same_leaves() {
        let (data, norms) = grid(3000, 8);
        let a = ball_carve(&data, &norms, 8, &params(), 7);
        let b = ball_carve(&data, &norms, 8, &params(), 7);
        assert_eq!(a.ids, b.ids);
        assert_eq!(a.offsets, b.offsets);
    }

    #[test]
    fn test_ball_carve_small_input_is_one_leaf() {
        let (data, norms) = grid(100, 4);
        let leaves = ball_carve(&data, &norms, 4, &params(), 0);
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves.leaf(0).len(), 100);
    }

    #[test]
    fn test_ball_carve_duplicates_terminate() {
        let data = vec![1.0f32; 2000 * 4];
        let norms = vec![4.0f32; 2000];
        let leaves = ball_carve(&data, &norms, 4, &params(), 0);
        assert!((0..leaves.len()).all(|i| leaves.leaf(i).len() <= 128));
    }

    #[test]
    fn test_assign_top_f_matches_brute_force() {
        let (data, norms) = grid(600, 8);
        let p = params();
        let ctx = Ctx {
            data: &data,
            norms_sq: &norms,
            dim: 8,
            params: &p,
            seed: 0,
        };
        let points: Vec<u32> = (0..600).collect();
        let leaders: Vec<u32> = (0..600).step_by(37).collect();
        let got = assign_top_f(&ctx, &points, &leaders, 3);
        for &x in &points {
            let row = &data[x as usize * 8..x as usize * 8 + 8];
            let mut d: Vec<(f32, u32)> = leaders
                .iter()
                .enumerate()
                .map(|(c, &l)| {
                    (
                        f32::euclidean_simd(row, &data[l as usize * 8..l as usize * 8 + 8]),
                        c as u32,
                    )
                })
                .collect();
            d.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let want_d: Vec<f32> = d[..3].iter().map(|x| x.0).collect();
            let got_d: Vec<f32> = got[x as usize * 3..x as usize * 3 + 3]
                .iter()
                .map(|&c| {
                    f32::euclidean_simd(
                        row,
                        &data[leaders[c as usize] as usize * 8
                            ..leaders[c as usize] as usize * 8 + 8],
                    )
                })
                .collect();
            for (a, b) in want_d.iter().zip(&got_d) {
                assert!((a - b).abs() < 1e-3, "{want_d:?} vs {got_d:?}");
            }
        }
    }
}
