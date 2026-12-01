//! PiPNN (Pick-in-Partitions Nearest Neighbours): a graph index built without
//! beam searches.
//!
//! The build partitions the data into small overlapping leaves by randomised
//! ball carving, takes every point's `leaf_k` nearest within each leaf from one
//! GEMM per leaf, streams those edges in both directions into per-node
//! HashPrune reservoirs, and finishes with a RobustPrune over each reservoir.
//! Queries are an ordinary greedy beam search from the medoid.
//!
//! HashPrune is order-independent, so edges are applied in batches grouped by
//! target with no locks, and the whole build is deterministic for a seed,
//! independent of the thread count.
//!
//! Cosine runs as squared Euclidean on unit vectors: the stored vectors are
//! normalised and reported distances are `d^2 / 2 = 1 - cos`. Manhattan is not
//! supported, since both the partition and the leaves are GEMM.

use faer::{Accum, Mat, MatRef, Par};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use thousands::*;

use crate::cpu::nndescent::leaf_order;
use crate::cpu::vamana::compute_medoid;
use crate::prelude::*;
use crate::utils::ball_carving::{ball_carve, BallCarvingParams};
use crate::utils::gemm::gemm;
use crate::utils::graph_utils::SearchState;
use crate::utils::hash_prune::{
    dist_code, pack, residual_hash, sketch, Reservoirs, MAX_HASH_BITS, MAX_L_MAX,
};
use crate::utils::nndescent_utils::{Update, UpdateGrouper};
use crate::utils::verbosity::{BuildLog, QueryProgress};
use crate::utils::*;

////////////
// Consts //
////////////

/// Leaf memberships handled per edge batch. Each membership emits up to
/// `2 * leaf_k` 12-byte edges, so this bounds the batch buffer at about
/// 150 MB at the default `leaf_k = 3`. Not tuned.
const LEAF_BATCH_POINTS: usize = 1 << 21;

/// Beam width when the caller passes none. Same as Vamana's, not tuned here.
const DEFAULT_EF_SEARCH: usize = 75;

/// Reachability sweeps of the connectivity repair. A sweep after the first
/// only re-checks edges an earlier one displaced.
const MAX_REPAIR_SWEEPS: usize = 4;

/// Largest sample count the index can address. The beam's
/// [`NeighbourQueue`] keeps its expanded flag in bit 31 of the id.
const MAX_SAMPLES: usize = (1 << 31) - 1;

/// Seed offset between replicas, so each carves an independent partition.
const REPLICA_SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

////////////
// Params //
////////////

/// PiPNN build parameters.
///
/// Defaults follow the paper where it gives a value. `leaf_k = 3` sits in the
/// paper's 2-4 range: at 2 the graph is too sparse to navigate well. The
/// partition defaults (`fanout`, `leader_frac`, `c_min`) come from a short
/// sweep and are not tuned.
#[derive(Clone, Debug)]
pub struct PipnnParams {
    /// Maximum out-degree of the final graph
    pub r: usize,
    /// RobustPrune slack, applied to squared distances as in Vamana
    pub alpha: f32,
    /// Run RobustPrune over each reservoir; otherwise keep its `r` nearest
    pub final_prune: bool,
    /// HashPrune reservoir slots per node, at most 255
    pub l_max: usize,
    /// Hyperplanes in the HashPrune residual hash, at most 16
    pub hash_bits: usize,
    /// Nearest in-leaf neighbours each point sends, both ways
    pub leaf_k: usize,
    /// Largest leaf
    pub c_max: usize,
    /// Partition children below this are merged at random
    pub c_min: usize,
    /// Leaders per subproblem as a fraction of its size
    pub leader_frac: f64,
    /// Hard cap on leaders per subproblem
    pub leader_cap: usize,
    /// Leaders each point joins, per recursion depth
    pub fanout: Vec<usize>,
    /// Independent partitions streamed into the same reservoirs
    pub replicas: usize,
    /// Random candidates added to each node's final prune pool, so the
    /// graph keeps long-range edges between well-separated clusters
    pub random_links: usize,
}

impl Default for PipnnParams {
    fn default() -> Self {
        Self {
            r: 32,
            alpha: 1.2,
            final_prune: true,
            l_max: 64,
            hash_bits: 12,
            leaf_k: 3,
            c_max: 512,
            c_min: 128,
            leader_frac: 0.01,
            leader_cap: 1000,
            fanout: vec![8, 2],
            replicas: 1,
            random_links: 4,
        }
    }
}

impl PipnnParams {
    /// Create new parameters.
    ///
    /// ### Params
    ///
    /// * `r` - Maximum out-degree
    /// * `alpha` - RobustPrune slack
    /// * `final_prune` - Run the final RobustPrune
    /// * `l_max` - Reservoir slots per node
    /// * `hash_bits` - Hyperplanes in the residual hash
    /// * `leaf_k` - Nearest in-leaf neighbours per point
    /// * `c_max` - Largest leaf
    /// * `c_min` - Merge threshold for small partition children
    /// * `leader_frac` - Leaders as a fraction of a subproblem
    /// * `leader_cap` - Cap on leaders per subproblem
    /// * `fanout` - Leaders each point joins, per depth
    /// * `replicas` - Independent partitions
    /// * `random_links` - Random candidates per node in the final prune
    ///
    /// ### Returns
    ///
    /// The parameters
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        r: usize,
        alpha: f32,
        final_prune: bool,
        l_max: usize,
        hash_bits: usize,
        leaf_k: usize,
        c_max: usize,
        c_min: usize,
        leader_frac: f64,
        leader_cap: usize,
        fanout: Vec<usize>,
        replicas: usize,
        random_links: usize,
    ) -> Self {
        Self {
            r,
            alpha,
            final_prune,
            l_max,
            hash_bits,
            leaf_k,
            c_max,
            c_min,
            leader_frac,
            leader_cap,
            fanout,
            replicas,
            random_links,
        }
    }

    /// Check every parameter is in range.
    ///
    /// ### Returns
    ///
    /// `Ok(())` or the first offending parameter
    pub fn validate(&self) -> Result<(), AnnSearchErrors> {
        let bad = |name, value: f64, reason| {
            Err(AnnSearchErrors::InvalidPipnnParam {
                name,
                value,
                reason,
            })
        };
        if self.r == 0 {
            return bad("r", 0.0, "must be at least 1");
        }
        if self.l_max == 0 || self.l_max > MAX_L_MAX {
            return bad("l_max", self.l_max as f64, "must be in 1..=255");
        }
        if self.hash_bits == 0 || self.hash_bits > MAX_HASH_BITS {
            return bad("hash_bits", self.hash_bits as f64, "must be in 1..=16");
        }
        if self.leaf_k == 0 {
            return bad("leaf_k", 0.0, "must be at least 1");
        }
        if self.c_max < 2 {
            return bad("c_max", self.c_max as f64, "must be at least 2");
        }
        if self.c_min > self.c_max {
            return bad("c_min", self.c_min as f64, "must not exceed c_max");
        }
        if !(self.leader_frac > 0.0 && self.leader_frac <= 1.0) {
            return bad("leader_frac", self.leader_frac, "must be in (0, 1]");
        }
        if self.leader_cap < 2 {
            return bad("leader_cap", self.leader_cap as f64, "must be at least 2");
        }
        if self.fanout.contains(&0) {
            return bad("fanout", 0.0, "every level must be at least 1");
        }
        if self.replicas == 0 {
            return bad("replicas", 0.0, "must be at least 1");
        }
        if !(self.alpha.is_finite() && self.alpha >= 1.0) {
            return bad("alpha", self.alpha as f64, "must be finite and at least 1");
        }
        Ok(())
    }

    /// The partition settings.
    ///
    /// ### Returns
    ///
    /// Ball-carving parameters
    fn carving(&self) -> BallCarvingParams {
        BallCarvingParams {
            c_max: self.c_max,
            c_min: self.c_min,
            leader_frac: self.leader_frac,
            leader_cap: self.leader_cap,
            fanout: self.fanout.clone(),
        }
    }
}

/// How [`PipnnIndex::knn_graph`] turns the build into a kNN graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PipnnKnnRefine {
    /// Beam-search every point through the pruned graph at this width
    Beam(usize),
    /// Exact re-rank of each point's reservoir plus the reservoirs of its
    /// `hops` nearest reservoir candidates; skips the final prune entirely
    Reservoir(usize),
}

////////////////
// Main index //
////////////////

/// PiPNN graph index.
#[cfg_attr(feature = "serialise", derive(serde::Serialize, serde::Deserialize))]
pub struct PipnnIndex<T> {
    /// Row-major vectors, `n * dim`; unit length under Cosine
    pub vectors_flat: Vec<T>,
    /// Dimensionality
    pub dim: usize,
    /// Number of vectors
    pub n: usize,
    /// Distance metric (Euclidean or Cosine)
    pub metric: Dist,
    /// Norms for the shared Cosine helpers: all ones under Cosine, empty
    /// otherwise
    norms: Vec<T>,
    /// Flat graph, `n * r`, neighbours packed first, `u32::MAX` padding
    pub graph: Vec<u32>,
    /// Maximum degree
    pub r: usize,
    /// Search entry point (medoid)
    pub entry: u32,
    /// Original indices
    original_ids: Vec<u32>,
}

/// Per-stage wall time of one build, printed at `Detailed`.
#[derive(Default)]
struct StageTimes {
    /// Sketch GEMM
    sketch: Duration,
    /// Ball carving, all replicas
    carve: Duration,
    /// Leaf GEMM, top-k and edge emission
    leaves: Duration,
    /// Grouping edges by target
    group: Duration,
    /// HashPrune insertion
    apply: Duration,
}

impl<T> VectorDistance<T> for PipnnIndex<T>
where
    T: AnnSearchFloat,
{
    fn vectors_flat(&self) -> &[T] {
        &self.vectors_flat
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn norms(&self) -> &[T] {
        &self.norms
    }
}

impl<T> DimensionValidation for PipnnIndex<T> {
    fn dim(&self) -> usize {
        self.dim
    }
}

/// Normalise every row in place.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
fn normalise_rows<T: AnnSearchFloat>(data: &mut [T], dim: usize) {
    data.par_chunks_mut(dim).for_each(|row| {
        let norm = T::calculate_l2_norm(row);
        if norm > T::zero() {
            row.iter_mut().for_each(|x| *x = *x / norm);
        }
    });
}

/// Squared norm of every row.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
///
/// ### Returns
///
/// One squared norm per row
fn squared_norms<T: AnnSearchFloat>(data: &[T], dim: usize) -> Vec<T> {
    data.par_chunks(dim).map(|r| T::dot_simd(r, r)).collect()
}

/// Resolve the metric into the vectors PiPNN stores.
///
/// ### Params
///
/// * `data` - Row-major vectors, normalised in place under Cosine
/// * `dim` - Dimensionality
/// * `metric` - Requested metric
///
/// ### Returns
///
/// `Ok(())`, or an error for Manhattan
fn prepare<T: AnnSearchFloat>(
    data: &mut [T],
    dim: usize,
    metric: Dist,
) -> Result<(), AnnSearchErrors> {
    match metric {
        Dist::SquaredEuclidean => Ok(()),
        Dist::Cosine => {
            normalise_rows(data, dim);
            Ok(())
        }
        Dist::Manhattan => Err(AnnSearchErrors::DistanceNotSupported(metric)),
    }
}

/// Reject sample counts the index cannot hold.
///
/// ### Params
///
/// * `n` - Number of samples
///
/// ### Returns
///
/// `Ok(())`, or an error for an empty input or more than [`MAX_SAMPLES`]
fn check_samples(n: usize) -> Result<(), AnnSearchErrors> {
    if n == 0 {
        return Err(AnnSearchErrors::EmptyInput);
    }
    if n > MAX_SAMPLES {
        return Err(AnnSearchErrors::TooManySamples {
            n,
            max: MAX_SAMPLES,
        });
    }
    Ok(())
}

/// Permute rows into RP-tree leaf order, so the graph walks gather from
/// nearby memory.
///
/// ### Params
///
/// * `data` - Row-major vectors, permuted in place
/// * `dim` - Dimensionality
/// * `seed` - Build seed
/// * `verbosity` - Prints a timed stage line at `Detailed`
///
/// ### Returns
///
/// New-to-old id mapping
fn to_leaf_order<T: AnnSearchFloat>(
    data: &mut [T],
    dim: usize,
    seed: usize,
    verbosity: Verbosity,
) -> Vec<u32> {
    let start = Instant::now();
    let new_to_old = leaf_order(data, dim, Dist::SquaredEuclidean, seed);
    permute_rows_in_place(data, dim, &new_to_old);
    if verbosity.detailed_verbosity() {
        println!(" Leaf-order row permutation in {:.2?}", start.elapsed());
    }
    new_to_old
}

/// Convert an internal squared Euclidean distance to the reported one.
///
/// ### Params
///
/// * `d` - Squared Euclidean distance between stored vectors
/// * `metric` - Index metric
///
/// ### Returns
///
/// `d` for Euclidean, `d / 2 = 1 - cos` for Cosine
#[inline(always)]
fn report<T: AnnSearchFloat>(d: T, metric: Dist) -> T {
    match metric {
        Dist::Cosine => d / (T::one() + T::one()),
        _ => d,
    }
}

///////////////////
// Build stages  //
///////////////////

/// Stages 1-3: partition, leaf kNN and HashPrune, over all replicas.
///
/// ### Params
///
/// * `data` - Row-major vectors as stored
/// * `n` - Number of vectors
/// * `dim` - Dimensionality
/// * `params` - Build parameters
/// * `seed` - Random seed
/// * `times` - Stage timer accumulator
///
/// ### Returns
///
/// The filled reservoirs
fn build_reservoirs<T: AnnSearchFloat>(
    data: &[T],
    n: usize,
    dim: usize,
    params: &PipnnParams,
    seed: u64,
    times: &mut StageTimes,
) -> Reservoirs {
    let start = Instant::now();
    let m = params.hash_bits;
    let sk = sketch(data, n, dim, m, seed);
    let norms_sq = squared_norms(data, dim);
    times.sketch += start.elapsed();

    let mut res = Reservoirs::new(n, params.l_max);
    let mut grouper = UpdateGrouper::<u32>::new();
    let carving = params.carving();

    for rep in 0..params.replicas {
        let start = Instant::now();
        let rep_seed = seed.wrapping_add((rep as u64).wrapping_mul(REPLICA_SEED_STRIDE));
        let leaves = ball_carve(data, &norms_sq, dim, &carving, rep_seed);
        times.carve += start.elapsed();

        // batches of whole leaves, bounded by total membership
        let mut lo = 0;
        while lo < leaves.len() {
            let mut hi = lo;
            while hi < leaves.len()
                && leaves.offsets[hi + 1] - leaves.offsets[lo] <= LEAF_BATCH_POINTS
            {
                hi += 1;
            }
            hi = hi.max(lo + 1);

            let start = Instant::now();
            grouper.reset_counts(n);
            let counts = grouper.counts(n);
            let batches: Vec<Vec<Update<u32>>> = (lo..hi)
                .into_par_iter()
                .map_init(LeafScratch::<T>::new, |scratch, li| {
                    leaf_edges(
                        data,
                        &norms_sq,
                        &sk,
                        dim,
                        m,
                        leaves.leaf(li),
                        params.leaf_k,
                        scratch,
                        counts,
                    )
                })
                .collect();
            times.leaves += start.elapsed();

            let start = Instant::now();
            grouper.group_counted(&batches, n);
            drop(batches);
            times.group += start.elapsed();

            let start = Instant::now();
            let (grouped, ends) = grouper.grouped_with_ends(n);
            res.apply(grouped, ends);
            times.apply += start.elapsed();

            lo = hi;
        }
    }
    res
}

/// Reusable per-thread buffers of the leaf stage.
struct LeafScratch<T> {
    /// Gathered leaf rows, row-major
    tile: Vec<T>,
    /// Squared norms of the leaf rows
    norms: Vec<T>,
    /// All-pairs dot products, `s x s`
    dots: Mat<T>,
    /// Running top-k of one row as `(dist, leaf position)`
    best: Vec<(T, u32)>,
}

impl<T: AnnSearchFloat> LeafScratch<T> {
    /// Empty buffers.
    ///
    /// ### Returns
    ///
    /// Scratch sized on first use
    fn new() -> Self {
        Self {
            tile: Vec::new(),
            norms: Vec::new(),
            dots: Mat::new(),
            best: Vec::new(),
        }
    }
}

/// One leaf: all-pairs GEMM, each point's `k` nearest, edges both ways.
///
/// Squared distances come from `||a||^2 + ||b||^2 - 2 a.b` on the dot block and
/// are never stored. The top-k is an insertion scan, since `k` is a handful.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `norms_sq` - Squared norm per vector
/// * `sk` - HashPrune sketch, `n * m`
/// * `dim` - Dimensionality
/// * `m` - Sketch width
/// * `leaf` - Point ids of the leaf
/// * `k` - Nearest in-leaf neighbours per point
/// * `scratch` - Per-thread buffers
/// * `counts` - Per-target edge counters of the grouper
///
/// ### Returns
///
/// The leaf's edges, payload packed by [`pack`]
#[allow(clippy::too_many_arguments)]
fn leaf_edges<T: AnnSearchFloat>(
    data: &[T],
    norms_sq: &[T],
    sk: &[T],
    dim: usize,
    m: usize,
    leaf: &[u32],
    k: usize,
    scratch: &mut LeafScratch<T>,
    counts: &[std::sync::atomic::AtomicU32],
) -> Vec<Update<u32>> {
    let s = leaf.len();
    if s < 2 {
        return Vec::new();
    }
    let k = k.min(s - 1);
    let two = T::one() + T::one();

    scratch.tile.clear();
    for &p in leaf {
        scratch
            .tile
            .extend_from_slice(&data[p as usize * dim..(p as usize + 1) * dim]);
    }
    scratch.norms.clear();
    scratch
        .norms
        .extend(leaf.iter().map(|&p| norms_sq[p as usize]));
    if scratch.dots.nrows() != s || scratch.dots.ncols() != s {
        scratch.dots = Mat::<T>::zeros(s, s);
    }
    let x = MatRef::from_row_major_slice(&scratch.tile, s, dim);
    gemm(
        scratch.dots.as_mut(),
        Accum::Replace,
        x,
        x.transpose(),
        T::one(),
        Par::Seq,
    );

    let mut edges = Vec::with_capacity(2 * k * s);
    for a in 0..s {
        // the dot block is symmetric, so column a is row a
        let col = scratch.dots.col_as_slice(a);
        let na = scratch.norms[a];
        scratch.best.clear();
        scratch.best.resize(k, (T::infinity(), u32::MAX));
        for (b, (&d, &nb)) in col.iter().zip(&scratch.norms).enumerate() {
            if b == a {
                continue;
            }
            let dist = na + nb - two * d;
            if dist < scratch.best[k - 1].0 {
                let mut pos = k - 1;
                while pos > 0 && dist < scratch.best[pos - 1].0 {
                    scratch.best[pos] = scratch.best[pos - 1];
                    pos -= 1;
                }
                scratch.best[pos] = (dist, b as u32);
            }
        }

        let pa = leaf[a];
        let sa = &sk[pa as usize * m..(pa as usize + 1) * m];
        for &(dist, b) in scratch.best.iter() {
            if b == u32::MAX {
                continue;
            }
            let pb = leaf[b as usize];
            let sb = &sk[pb as usize * m..(pb as usize + 1) * m];
            let code = dist_code(dist);
            edges.push(Update::new(pa, pb, pack(code, residual_hash(sa, sb))));
            edges.push(Update::new(pb, pa, pack(code, residual_hash(sb, sa))));
            counts[pa as usize].fetch_add(1, Ordering::Relaxed);
            counts[pb as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
    edges
}

/// Greedy beam search over a flat graph, leaving the beam in `state.beam`.
///
/// The beam doubles as the frontier, as in DiskANN: the walk ends once every
/// retained candidate has been expanded.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
/// * `graph` - Flat graph, `n * r`, `u32::MAX` padded
/// * `r` - Row stride of `graph`
/// * `query` - Query in the stored space
/// * `ef` - Beam width
/// * `entry` - Start node
/// * `state` - Search state; `state.beam` holds the result, nearest first
#[allow(clippy::too_many_arguments)]
fn beam_walk<T: AnnSearchFloat>(
    data: &[T],
    dim: usize,
    graph: &[u32],
    r: usize,
    query: &[T],
    ef: usize,
    entry: usize,
    state: &mut SearchState<T>,
) {
    state.reset(data.len() / dim);
    state.beam.reset(ef);
    state.mark_visited(entry);
    state.beam.insert(
        T::euclidean_simd(query, &data[entry * dim..(entry + 1) * dim]),
        entry as u32,
    );

    while let Some((_, cur)) = state.beam.next_unexpanded() {
        let row = &graph[cur as usize * r..(cur as usize + 1) * r];
        let mut buf = [0usize; 4];
        let mut nbuf = 0;
        for &nb in row {
            if nb == u32::MAX {
                break;
            }
            let nb = nb as usize;
            if state.is_visited(nb) {
                continue;
            }
            state.mark_visited(nb);
            buf[nbuf] = nb;
            nbuf += 1;
            if nbuf == 4 {
                let rows = buf.map(|id| &data[id * dim..(id + 1) * dim]);
                let d = T::euclidean_simd_batch_4(query, rows);
                for j in 0..4 {
                    state.beam.insert(d[j], buf[j] as u32);
                }
                nbuf = 0;
            }
        }
        for &id in &buf[..nbuf] {
            state.beam.insert(
                T::euclidean_simd(query, &data[id * dim..(id + 1) * dim]),
                id as u32,
            );
        }
    }
}

/// Make every node reachable from the entry.
///
/// The partition never puts two well-separated clusters in one leaf, so the
/// graph can split into components the medoid cannot reach. As in NSG, each
/// unreached component gets one incoming edge: a search from the entry towards
/// its first node finds the nearest reached nodes, and the nearest one with a
/// free slot links to it. If every beam node is full, the nearest one with an
/// edge to a node of in-degree two or more gives that edge up, so the
/// displaced target keeps a way in; only if none has one does the nearest give
/// up its last edge. Displacement can still strand a node whose other in-edges
/// come from unreached nodes, so a further sweep re-checks reachability, and
/// if the last allowed sweep still changed edges a final pass counts what is
/// left unreachable and warns.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
/// * `graph` - Flat graph, patched in place
/// * `r` - Row stride
/// * `entry` - Entry node
/// * `ef` - Beam width of the repair searches
///
/// ### Returns
///
/// Number of edges added
fn connect_from_entry<T: AnnSearchFloat + ThreadLocalSearchState>(
    data: &[T],
    dim: usize,
    graph: &mut [u32],
    r: usize,
    entry: usize,
    ef: usize,
) -> usize {
    let n = data.len() / dim;
    let mut patched = 0;
    let mut settled = false;
    for _ in 0..MAX_REPAIR_SWEEPS {
        let mut reached = vec![false; n];
        let mut stack = vec![entry as u32];
        reached[entry] = true;
        let mut indeg = vec![0u32; n];
        for &x in graph.iter() {
            if x != u32::MAX {
                indeg[x as usize] += 1;
            }
        }
        let mut cursor = 0;
        let mut added = 0;
        loop {
            while let Some(v) = stack.pop() {
                for &nb in &graph[v as usize * r..(v as usize + 1) * r] {
                    if nb == u32::MAX {
                        break;
                    }
                    if !reached[nb as usize] {
                        reached[nb as usize] = true;
                        stack.push(nb);
                    }
                }
            }
            while cursor < n && reached[cursor] {
                cursor += 1;
            }
            if cursor == n {
                break;
            }
            let u = cursor;
            let q = &data[u * dim..(u + 1) * dim];
            let (host, slot) = T::with_search_state(|state| {
                beam_walk(data, dim, graph, r, q, ef, entry, state);
                let beam = || state.beam.iter().map(|(_, id)| id as usize);
                if let Some(t) = beam().find(|&t| graph[t * r + r - 1] == u32::MAX) {
                    let row = &graph[t * r..(t + 1) * r];
                    return (t, row.iter().position(|&x| x == u32::MAX).unwrap_or(r - 1));
                }
                for t in beam() {
                    let row = &graph[t * r..(t + 1) * r];
                    if let Some(s) = (0..r).rev().find(|&s| indeg[row[s] as usize] >= 2) {
                        return (t, s);
                    }
                }
                (beam().next().unwrap_or(entry), r - 1)
            });
            let old = graph[host * r + slot];
            if old != u32::MAX {
                indeg[old as usize] -= 1;
            }
            graph[host * r + slot] = u as u32;
            indeg[u] += 1;
            reached[u] = true;
            stack.push(u as u32);
            added += 1;
        }
        patched += added;
        if added == 0 {
            settled = true;
            break;
        }
    }
    if !settled {
        let unreached = n - reachable_count(graph, r, n, entry);
        if unreached > 0 {
            println!(
                "[WARNING] PiPNN connectivity repair left {} nodes unreachable from the entry after {MAX_REPAIR_SWEEPS} sweeps.",
                unreached.separate_with_underscores()
            );
        }
    }
    patched
}

/// Number of nodes reachable from the entry.
///
/// ### Params
///
/// * `graph` - Flat graph, `n * r`, `u32::MAX` padded
/// * `r` - Row stride
/// * `n` - Number of nodes
/// * `entry` - Start node
///
/// ### Returns
///
/// Count of reached nodes, the entry included
fn reachable_count(graph: &[u32], r: usize, n: usize, entry: usize) -> usize {
    let mut reached = vec![false; n];
    let mut stack = vec![entry as u32];
    reached[entry] = true;
    let mut count = 1;
    while let Some(v) = stack.pop() {
        for &nb in &graph[v as usize * r..(v as usize + 1) * r] {
            if nb == u32::MAX {
                break;
            }
            if !reached[nb as usize] {
                reached[nb as usize] = true;
                count += 1;
                stack.push(nb);
            }
        }
    }
    count
}

/// Exact distances from one node to its reservoir candidates, sorted.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
/// * `p` - The node
/// * `cands` - Candidate ids
/// * `out` - Filled with `(squared distance, id)`, ascending by `(dist, id)`
fn exact_sorted<T: AnnSearchFloat>(
    data: &[T],
    dim: usize,
    p: usize,
    cands: &[u32],
    out: &mut Vec<(T, u32)>,
) {
    out.clear();
    let row = &data[p * dim..(p + 1) * dim];
    let (chunks, rem) = cands.as_chunks::<4>();
    for c in chunks {
        let rows = c.map(|id| &data[id as usize * dim..(id as usize + 1) * dim]);
        let d = T::euclidean_simd_batch_4(row, rows);
        for j in 0..4 {
            out.push((d[j], c[j]));
        }
    }
    for &id in rem {
        out.push((
            T::euclidean_simd(row, &data[id as usize * dim..(id as usize + 1) * dim]),
            id,
        ));
    }
    out.sort_unstable_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
}

/// Stage 4: RobustPrune each reservoir into the final flat graph.
///
/// Distances are recomputed exactly from the vectors; the reservoir's 16-bit
/// codes only ordered the eviction. Each pool also gets `random_links` random
/// nodes. Every reservoir candidate is leaf-local, so without them nothing
/// links well-separated clusters; a random far node survives the prune exactly
/// when no near neighbour lies in its direction, which is the long-range edge
/// Vamana gets from its random initial graph.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
/// * `res` - Filled reservoirs
/// * `params` - Build parameters (`r`, `alpha`, `final_prune`,
///   `random_links`)
/// * `seed` - Seed for the random links
///
/// ### Returns
///
/// Flat `n * r` graph, `u32::MAX` padded
fn final_graph<T: AnnSearchFloat>(
    data: &[T],
    dim: usize,
    res: &Reservoirs,
    params: &PipnnParams,
    seed: u64,
) -> Vec<u32> {
    let n = res.lens.len();
    let r = params.r;
    let alpha_t = T::from_f32(params.alpha).unwrap();
    let mut graph = vec![u32::MAX; n * r];
    graph
        .par_chunks_mut(r)
        .enumerate()
        .with_min_len(64)
        .for_each_init(
            || {
                (
                    Vec::<u32>::new(),
                    Vec::<(T, u32)>::new(),
                    Vec::<u32>::with_capacity(r),
                )
            },
            |(pool, cands, selected), (p, row)| {
                pool.clear();
                pool.extend_from_slice(res.candidates(p));
                let mut rng =
                    SmallRng::seed_from_u64(seed ^ (p as u64).wrapping_mul(REPLICA_SEED_STRIDE));
                pool.extend((0..params.random_links).map(|_| rng.random_range(0..n as u32)));
                pool.sort_unstable();
                pool.dedup();
                exact_sorted(data, dim, p, pool, cands);
                selected.clear();
                for &(d_pc, c) in cands.iter() {
                    if selected.len() >= r {
                        break;
                    }
                    if c as usize == p {
                        continue;
                    }
                    if params.final_prune && occluded(data, dim, c, d_pc, selected, alpha_t) {
                        continue;
                    }
                    selected.push(c);
                }
                row[..selected.len()].copy_from_slice(selected);
            },
        );
    graph
}

/// RobustPrune occlusion test of one candidate against the selected set.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
/// * `c` - Candidate
/// * `d_pc` - Squared distance from the node to `c`
/// * `selected` - Neighbours chosen so far
/// * `alpha` - Slack
///
/// ### Returns
///
/// `true` if some selected `s` has `alpha * d(c, s) <= d(p, c)`
#[inline]
fn occluded<T: AnnSearchFloat>(
    data: &[T],
    dim: usize,
    c: u32,
    d_pc: T,
    selected: &[u32],
    alpha: T,
) -> bool {
    let row = &data[c as usize * dim..(c as usize + 1) * dim];
    let (chunks, rem) = selected.as_chunks::<4>();
    for s in chunks {
        let rows = s.map(|id| &data[id as usize * dim..(id as usize + 1) * dim]);
        if T::euclidean_simd_batch_4(row, rows)
            .iter()
            .any(|&d| alpha * d <= d_pc)
        {
            return true;
        }
    }
    rem.iter().any(|&s| {
        alpha * T::euclidean_simd(row, &data[s as usize * dim..(s as usize + 1) * dim]) <= d_pc
    })
}

/////////////////////////
// Main implementation //
/////////////////////////

impl<T> PipnnIndex<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    /// Build the index.
    ///
    /// ### Params
    ///
    /// * `data` - Vectors, `n x dim`
    /// * `metric` - Euclidean or Cosine
    /// * `params` - Build parameters
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start and end at `Normal`, stage times at
    ///   `Detailed`
    ///
    /// ### Returns
    ///
    /// The built index, or an error for Manhattan, a bad parameter, an empty
    /// input or 2^31 or more samples
    ///
    /// ### References
    ///
    /// Rubel et al., arXiv:2602.21247, 2026 (PiPNN)
    pub fn build(
        data: impl AnnMatrix<T>,
        metric: Dist,
        params: &PipnnParams,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        params.validate()?;
        let log = BuildLog::new("PiPNN index", verbosity);
        let (mut vectors_flat, n, dim) = data.into_row_major();
        check_samples(n)?;
        prepare(&mut vectors_flat, dim, metric)?;
        let original_ids = to_leaf_order(&mut vectors_flat, dim, seed, verbosity);

        let mut times = StageTimes::default();
        let res = build_reservoirs(&vectors_flat, n, dim, params, seed as u64, &mut times);

        let start = Instant::now();
        let graph = final_graph(&vectors_flat, dim, &res, params, seed as u64);
        let prune_time = start.elapsed();
        drop(res);

        let start = Instant::now();
        let entry = compute_medoid(&vectors_flat, n, dim, Dist::SquaredEuclidean);
        let mut graph = graph;
        let patched = connect_from_entry(
            &vectors_flat,
            dim,
            &mut graph,
            params.r,
            entry as usize,
            DEFAULT_EF_SEARCH,
        );
        if verbosity.detailed_verbosity() {
            print_stages(&times, Some(prune_time), &graph, n, params.r);
            println!(
                " Connectivity repair in {:.2?} ({patched} edges added)",
                start.elapsed()
            );
        }

        let norms = if metric == Dist::Cosine {
            vec![T::one(); n]
        } else {
            Vec::new()
        };
        let index = Self {
            vectors_flat,
            dim,
            n,
            metric,
            norms,
            graph,
            r: params.r,
            entry,
            original_ids,
        };
        log.finish();
        Ok(index)
    }

    /// Greedy beam search from one entry point.
    ///
    /// ### Params
    ///
    /// * `query` - Query in the stored space (unit length under Cosine)
    /// * `k` - Neighbours to return
    /// * `ef` - Beam width, at least `k`
    /// * `entry` - Start node
    /// * `state` - Per-thread search state
    ///
    /// ### Returns
    ///
    /// `(ids, squared distances)`, nearest first
    fn search(
        &self,
        query: &[T],
        k: usize,
        ef: usize,
        entry: usize,
        state: &mut SearchState<T>,
    ) -> (Vec<usize>, Vec<T>) {
        beam_walk(
            &self.vectors_flat,
            self.dim,
            &self.graph,
            self.r,
            query,
            ef,
            entry,
            state,
        );
        state
            .beam
            .iter()
            .take(k)
            .map(|(d, id)| (id as usize, d))
            .unzip()
    }

    /// Query the index.
    ///
    /// ### Params
    ///
    /// * `query` - Query vector
    /// * `k` - Neighbours to return
    /// * `ef_search` - Beam width; `None` uses 75
    ///
    /// ### Returns
    ///
    /// `(indices, distances)`, nearest first
    pub fn query(
        &self,
        query: &[T],
        k: usize,
        ef_search: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        self.check_dim(query.len())?;
        let ef = ef_search.unwrap_or(DEFAULT_EF_SEARCH).max(k);
        let normalised;
        let q = if self.metric == Dist::Cosine {
            let mut v = query.to_vec();
            normalise_rows(&mut v, self.dim);
            normalised = v;
            &normalised[..]
        } else {
            query
        };
        let (mut ids, mut dists) =
            T::with_search_state(|state| self.search(q, k, ef, self.entry as usize, state));
        ids.iter_mut()
            .for_each(|id| *id = self.original_ids[*id] as usize);
        dists.iter_mut().for_each(|d| *d = report(*d, self.metric));
        Ok((ids, dists))
    }

    /// kNN of every stored vector, each search starting at the point itself.
    ///
    /// ### Params
    ///
    /// * `k` - Neighbours per point, the point itself included
    /// * `ef_search` - Beam width; `None` uses 75
    /// * `return_dist` - Keep the distances
    /// * `verbosity` - Prints start, progress and end at `Normal`
    ///
    /// ### Returns
    ///
    /// One row per stored vector
    pub fn generate_knn(
        &self,
        k: usize,
        ef_search: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<T> {
        let ef = ef_search.unwrap_or(DEFAULT_EF_SEARCH).max(k);
        let progress = QueryProgress::new("PiPNN index", self.n, true, verbosity);
        let internal: Vec<(Vec<usize>, Vec<T>)> = (0..self.n)
            .into_par_iter()
            .map(|i| {
                let q = &self.vectors_flat[i * self.dim..(i + 1) * self.dim];
                let (mut ids, mut dists) =
                    T::with_search_state(|state| self.search(q, k, ef, i, state));
                ids.iter_mut()
                    .for_each(|id| *id = self.original_ids[*id] as usize);
                dists.iter_mut().for_each(|d| *d = report(*d, self.metric));
                progress.tick();
                (ids, dists)
            })
            .collect();
        progress.finish();
        // rows come out in stored order; scatter them back to the input order
        let mut results = vec![(Vec::new(), Vec::new()); self.n];
        for (i, row) in internal.into_iter().enumerate() {
            results[self.original_ids[i] as usize] = row;
        }
        Ok(pack_knn_results(results, return_dist))
    }

    /// Build a kNN graph directly, without keeping an index.
    ///
    /// ### Params
    ///
    /// * `data` - Vectors, `n x dim`
    /// * `metric` - Euclidean or Cosine
    /// * `k` - Neighbours per point, the point itself not counted
    /// * `params` - Build parameters
    /// * `refine` - How the build becomes a kNN graph
    /// * `include_self` - Prepend each point to its own row at distance 0
    /// * `return_dist` - Keep the distances
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start and end at `Normal`, stages at `Detailed`
    ///
    /// ### Returns
    ///
    /// The flat kNN graph, or an error for Manhattan, a bad parameter, an
    /// empty input or 2^31 or more samples
    #[allow(clippy::too_many_arguments)]
    pub fn knn_graph(
        data: impl AnnMatrix<T>,
        metric: Dist,
        k: usize,
        params: &PipnnParams,
        refine: PipnnKnnRefine,
        include_self: bool,
        return_dist: bool,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<KnnGraph<T>, AnnSearchErrors> {
        params.validate()?;
        let (mut vectors_flat, n, dim) = data.into_row_major();
        check_samples(n)?;
        prepare(&mut vectors_flat, dim, metric)?;

        // Both arms work on rows in leaf order; `new_to_old` maps the output
        // back below.
        let (rows, new_to_old): (Vec<(Vec<u32>, Vec<T>)>, Vec<u32>) = match refine {
            PipnnKnnRefine::Beam(ef) => {
                let log = BuildLog::new("PiPNN kNN (beam)", verbosity);
                let start = Instant::now();
                let index = Self::build(
                    (vectors_flat, n, dim),
                    Dist::SquaredEuclidean,
                    params,
                    seed,
                    Verbosity::Quiet,
                )?;
                if verbosity.detailed_verbosity() {
                    println!(" Built PiPNN graph in {:.2?}", start.elapsed());
                }
                let start = Instant::now();
                let ef = ef.max(k + 1);
                let rows = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let q = &index.vectors_flat[i * dim..(i + 1) * dim];
                        let (ids, dists) =
                            T::with_search_state(|state| index.search(q, k + 1, ef, i, state));
                        ids.into_iter()
                            .zip(dists)
                            .filter(|&(id, _)| id != i)
                            .take(k)
                            .map(|(id, d)| (id as u32, d))
                            .unzip()
                    })
                    .collect();
                if verbosity.detailed_verbosity() {
                    println!(" Beam self-query (ef {ef}) in {:.2?}", start.elapsed());
                }
                log.finish();
                (rows, index.original_ids)
            }
            PipnnKnnRefine::Reservoir(hops) => {
                let log = BuildLog::new("PiPNN kNN (reservoir)", verbosity);
                let new_to_old = to_leaf_order(&mut vectors_flat, dim, seed, verbosity);
                let mut times = StageTimes::default();
                let res = build_reservoirs(&vectors_flat, n, dim, params, seed as u64, &mut times);
                let start = Instant::now();
                let rows = reservoir_knn(&vectors_flat, dim, &res, k, hops);
                if verbosity.detailed_verbosity() {
                    print_stages(&times, None, &[], n, 0);
                    println!(" Reservoir kNN ({hops} hops) in {:.2?}", start.elapsed());
                }
                log.finish();
                (rows, new_to_old)
            }
        };

        let width = k + include_self as usize;
        let mut indices = vec![KNN_GRAPH_EMPTY; n * width];
        let mut distances = return_dist.then(|| vec![T::max_value(); n * width]);
        for (new, (ids, dists)) in rows.into_iter().enumerate() {
            let i = new_to_old[new] as usize;
            let off = i * width + include_self as usize;
            if include_self {
                indices[i * width] = i as u32;
                if let Some(dd) = distances.as_mut() {
                    dd[i * width] = T::zero();
                }
            }
            for (slot, &id) in indices[off..off + ids.len()].iter_mut().zip(&ids) {
                *slot = new_to_old[id as usize];
            }
            if let Some(dd) = distances.as_mut() {
                for (j, d) in dists.into_iter().enumerate() {
                    dd[off + j] = report(d, metric);
                }
            }
        }
        Ok(KnnGraph {
            indices,
            distances,
            n,
            k: width,
        })
    }

    /// Size of the index in bytes.
    ///
    /// ### Returns
    ///
    /// Heap plus inline size
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.vectors_flat.capacity() * std::mem::size_of::<T>()
            + self.norms.capacity() * std::mem::size_of::<T>()
            + self.graph.capacity() * std::mem::size_of::<u32>()
            + self.original_ids.capacity() * std::mem::size_of::<u32>()
    }
}

/// kNN rows from the reservoirs alone: each point's own candidates plus those
/// of its `hops` nearest candidates, exactly re-ranked.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Dimensionality
/// * `res` - Filled reservoirs
/// * `k` - Neighbours per point, self excluded
/// * `hops` - Nearest candidates whose reservoirs are added
///
/// ### Returns
///
/// Per point `(ids, squared distances)`, nearest first
fn reservoir_knn<T: AnnSearchFloat>(
    data: &[T],
    dim: usize,
    res: &Reservoirs,
    k: usize,
    hops: usize,
) -> Vec<(Vec<u32>, Vec<T>)> {
    let n = res.lens.len();
    let l = res.l_max;
    (0..n)
        .into_par_iter()
        .map_init(
            || {
                (
                    Vec::<u32>::new(),
                    Vec::<(T, u32)>::new(),
                    Vec::<(u16, u32)>::new(),
                )
            },
            |(pool, scored, near), p| {
                pool.clear();
                pool.extend_from_slice(res.candidates(p));
                // nearest candidates by their reservoir code
                near.clear();
                let len = res.lens[p] as usize;
                near.extend((0..len).map(|j| (res.dists[p * l + j], res.ids[p * l + j])));
                near.sort_unstable();
                for &(_, c) in near.iter().take(hops) {
                    pool.extend_from_slice(res.candidates(c as usize));
                }
                pool.sort_unstable();
                pool.dedup();
                pool.retain(|&c| c as usize != p);
                exact_sorted(data, dim, p, pool, scored);
                scored.iter().take(k).map(|&(d, id)| (id, d)).unzip()
            },
        )
        .collect()
}

/// Print the stage split and graph degree summary.
///
/// ### Params
///
/// * `times` - Stage timers
/// * `prune` - Final prune time, if one ran
/// * `graph` - Final graph, empty when none was built
/// * `n` - Number of nodes
/// * `r` - Maximum degree
fn print_stages(times: &StageTimes, prune: Option<Duration>, graph: &[u32], n: usize, r: usize) {
    println!(" Sketch in {:.2?}", times.sketch);
    println!(" Ball carving in {:.2?}", times.carve);
    println!(" Leaf GEMM + top-k in {:.2?}", times.leaves);
    println!(" Edge grouping in {:.2?}", times.group);
    println!(" HashPrune apply in {:.2?}", times.apply);
    if let Some(p) = prune {
        let edges = graph.iter().filter(|&&x| x != u32::MAX).count();
        println!(
            " Final prune in {:.2?} (mean degree {:.1} of {r}, {} edges)",
            p,
            edges as f64 / n.max(1) as f64,
            edges.separate_with_underscores()
        );
    }
}

///////////////////
// KnnValidation //
///////////////////

impl<T> KnnValidation<T> for PipnnIndex<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    fn query_for_validation(
        &self,
        query_vec: &[T],
        k: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        self.query(query_vec, k, None)
    }

    fn n(&self) -> usize {
        self.n
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Dist {
        self.metric
    }

    fn original_ids(&self) -> &[u32] {
        &self.original_ids
    }
}

///////////
// Tests //
///////////

/////////////
// IndexIo //
/////////////

#[cfg(feature = "serialise")]
impl<T> IndexIo for PipnnIndex<T>
where
    T: AnnSearchFloat,
{
    type Elem = T;

    const KIND: &'static str = "pipnn";
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        // a few blobs so the partition has structure
        let centres: Vec<f32> = (0..8 * dim).map(|_| rng.random_range(-5.0..5.0)).collect();
        (0..n)
            .flat_map(|i| {
                let c = i % 8;
                let base: Vec<f32> = (0..dim)
                    .map(|d| centres[c * dim + d] + rng.random_range(-1.0..1.0))
                    .collect();
                base
            })
            .collect()
    }

    fn small_params() -> PipnnParams {
        PipnnParams {
            c_max: 256,
            c_min: 32,
            leader_frac: 0.02,
            ..PipnnParams::default()
        }
    }

    fn exact(d: &[f32], dim: usize, q: &[f32], k: usize) -> Vec<usize> {
        let mut v: Vec<(f32, usize)> = d
            .chunks(dim)
            .enumerate()
            .map(|(i, r)| (f32::euclidean_simd(q, r), i))
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v.into_iter().take(k).map(|x| x.1).collect()
    }

    #[test]
    fn test_pipnn_query_finds_self() {
        let (n, dim) = (3000, 16);
        let d = data(n, dim, 1);
        let idx = PipnnIndex::build(
            (d.clone(), n, dim),
            Dist::SquaredEuclidean,
            &small_params(),
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let mut hits = 0;
        for i in (0..n).step_by(30) {
            let (ids, dists) = idx.query(&d[i * dim..(i + 1) * dim], 1, Some(64)).unwrap();
            if ids[0] == i {
                hits += 1;
                assert!(dists[0] <= 1e-4);
            }
        }
        assert!(hits >= 98, "found self {hits}/100");
    }

    #[test]
    fn test_pipnn_recall_against_exact() {
        let (n, dim, k) = (4000, 16, 10);
        let d = data(n, dim, 2);
        let q = data(200, dim, 3);
        let idx = PipnnIndex::build(
            (d.clone(), n, dim),
            Dist::SquaredEuclidean,
            &small_params(),
            7,
            Verbosity::Quiet,
        )
        .unwrap();
        let mut hit = 0;
        for qi in q.chunks(dim) {
            let truth = exact(&d, dim, qi, k);
            let (ids, _) = idx.query(qi, k, Some(100)).unwrap();
            hit += ids.iter().filter(|x| truth.contains(x)).count();
        }
        let recall = hit as f64 / (200 * k) as f64;
        assert!(recall > 0.95, "recall {recall}");
    }

    #[test]
    fn test_pipnn_self_knn_rows_follow_input_order() {
        let (n, dim, k) = (4000, 16, 10);
        let d = data(n, dim, 2);
        let idx = PipnnIndex::build(
            (d.clone(), n, dim),
            Dist::SquaredEuclidean,
            &small_params(),
            7,
            Verbosity::Quiet,
        )
        .unwrap();
        // the build permutes rows, so this only holds if the output is mapped back
        assert!(idx
            .original_ids
            .iter()
            .enumerate()
            .any(|(i, &o)| i != o as usize));
        let (rows, _) = idx
            .generate_knn(k, Some(100), false, Verbosity::Quiet)
            .unwrap();
        let mut hit = 0;
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[0], i);
            let truth = exact(&d, dim, &d[i * dim..(i + 1) * dim], k);
            hit += row.iter().filter(|x| truth.contains(x)).count();
        }
        let recall = hit as f64 / (n * k) as f64;
        assert!(recall > 0.95, "recall {recall}");
    }

    #[test]
    fn test_pipnn_build_is_deterministic_across_thread_counts() {
        let (n, dim) = (3000, 8);
        let d = data(n, dim, 4);
        let build = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    PipnnIndex::build(
                        (d.clone(), n, dim),
                        Dist::SquaredEuclidean,
                        &small_params(),
                        3,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                })
        };
        let a = build(1);
        let b = build(4);
        assert_eq!(a.graph, b.graph);
        assert_eq!(a.entry, b.entry);
    }

    #[test]
    fn test_pipnn_single_leaf_input() {
        let (n, dim) = (50, 4);
        let d = data(n, dim, 5);
        let idx = PipnnIndex::build(
            (d.clone(), n, dim),
            Dist::SquaredEuclidean,
            &PipnnParams::default(),
            0,
            Verbosity::Quiet,
        )
        .unwrap();
        let (ids, _) = idx.query(&d[..dim], 5, None).unwrap();
        assert_eq!(ids, exact(&d, dim, &d[..dim], 5));
    }

    #[test]
    fn test_pipnn_cosine_distances() {
        let (n, dim) = (2000, 8);
        let d = data(n, dim, 6);
        let idx = PipnnIndex::build(
            (d.clone(), n, dim),
            Dist::Cosine,
            &small_params(),
            1,
            Verbosity::Quiet,
        )
        .unwrap();
        let q = &d[10 * dim..11 * dim];
        let (ids, dists) = idx.query(q, 3, Some(64)).unwrap();
        assert_eq!(ids[0], 10);
        assert!(dists[0].abs() < 1e-5);
        let other = &d[ids[1] * dim..(ids[1] + 1) * dim];
        let cos =
            f32::dot_simd(q, other) / (f32::calculate_l2_norm(q) * f32::calculate_l2_norm(other));
        assert!((dists[1] - (1.0 - cos)).abs() < 1e-4);
    }

    #[test]
    fn test_pipnn_manhattan_is_rejected() {
        let d = data(100, 4, 0);
        let r = PipnnIndex::build(
            (d, 100, 4),
            Dist::Manhattan,
            &PipnnParams::default(),
            0,
            Verbosity::Quiet,
        );
        assert!(matches!(r, Err(AnnSearchErrors::DistanceNotSupported(_))));
    }

    #[test]
    fn test_pipnn_bad_params_are_rejected() {
        let d = data(100, 4, 0);
        let p = PipnnParams {
            l_max: 300,
            ..PipnnParams::default()
        };
        let r = PipnnIndex::build((d, 100, 4), Dist::SquaredEuclidean, &p, 0, Verbosity::Quiet);
        assert!(matches!(
            r,
            Err(AnnSearchErrors::InvalidPipnnParam { name: "l_max", .. })
        ));
    }

    #[test]
    fn test_pipnn_knn_graph_both_refines() {
        let (n, dim, k) = (3000, 8, 10);
        let d = data(n, dim, 8);
        // the reservoir path has no graph walk, so it needs denser leaves
        let dense = PipnnParams {
            leaf_k: 8,
            ..small_params()
        };
        for (refine, params) in [
            (PipnnKnnRefine::Beam(64), small_params()),
            (PipnnKnnRefine::Reservoir(8), dense),
        ] {
            let g = PipnnIndex::knn_graph(
                (d.clone(), n, dim),
                Dist::SquaredEuclidean,
                k,
                &params,
                refine,
                false,
                true,
                0,
                Verbosity::Quiet,
            )
            .unwrap();
            assert_eq!(g.k, k);
            let mut hit = 0;
            for i in (0..n).step_by(15) {
                let truth: Vec<usize> = exact(&d, dim, &d[i * dim..(i + 1) * dim], k + 1)
                    .into_iter()
                    .filter(|&x| x != i)
                    .take(k)
                    .collect();
                let row = &g.indices[i * k..(i + 1) * k];
                assert!(!row.contains(&(i as u32)));
                hit += row
                    .iter()
                    .filter(|&&x| truth.contains(&(x as usize)))
                    .count();
            }
            let recall = hit as f64 / (200 * k) as f64;
            assert!(recall > 0.9, "{refine:?} recall {recall}");
        }
    }

    #[test]
    fn test_pipnn_knn_graph_include_self_layout() {
        let (n, dim, k) = (2000, 8, 5);
        let d = data(n, dim, 9);
        for refine in [PipnnKnnRefine::Beam(32), PipnnKnnRefine::Reservoir(4)] {
            let g = PipnnIndex::knn_graph(
                (d.clone(), n, dim),
                Dist::SquaredEuclidean,
                k,
                &small_params(),
                refine,
                true,
                true,
                0,
                Verbosity::Quiet,
            )
            .unwrap();
            assert_eq!(g.k, k + 1);
            let dist = g.distances.as_ref().unwrap();
            for i in 0..n {
                assert_eq!(g.indices[i * (k + 1)], i as u32, "{refine:?}");
                assert_eq!(dist[i * (k + 1)], 0.0);
                assert!(!g.indices[i * (k + 1) + 1..(i + 1) * (k + 1)].contains(&(i as u32)));
            }
        }
    }

    #[test]
    fn test_pipnn_empty_input_is_rejected() {
        let empty: Vec<f32> = Vec::new();
        let err = PipnnIndex::build(
            (empty.clone(), 0, 8),
            Dist::SquaredEuclidean,
            &small_params(),
            0,
            Verbosity::Quiet,
        );
        assert!(matches!(err, Err(AnnSearchErrors::EmptyInput)));
        let err = PipnnIndex::knn_graph(
            (empty, 0, 8),
            Dist::SquaredEuclidean,
            5,
            &small_params(),
            PipnnKnnRefine::Beam(32),
            false,
            false,
            0,
            Verbosity::Quiet,
        );
        assert!(matches!(err, Err(AnnSearchErrors::EmptyInput)));
    }

    #[test]
    fn test_pipnn_small_degree_graph_is_connected() {
        let (n, dim) = (3000, 8);
        let d = data(n, dim, 10);
        let params = PipnnParams {
            r: 4,
            ..small_params()
        };
        let idx = PipnnIndex::build(
            (d, n, dim),
            Dist::SquaredEuclidean,
            &params,
            3,
            Verbosity::Quiet,
        )
        .unwrap();
        assert_eq!(reachable_count(&idx.graph, idx.r, n, idx.entry as usize), n);
    }
}
