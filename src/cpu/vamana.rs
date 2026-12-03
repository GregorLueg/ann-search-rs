//! Implementation of Vamana, a graph-based approximate nearest neighbour
//! search that powers DiskANN. This version is the in-memory version of that
//! algorithm for fast querying.

use faer::RowRef;
use rand::{rng, rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use rayon::prelude::*;
use std::cell::{RefCell, UnsafeCell};
use std::cmp::{Ordering, Reverse};
use std::time::Instant;

use crate::cpu::nndescent::permute_to_leaf_order;
use crate::prelude::*;
use crate::utils::dist::{cosine_distance_static, euclidean_distance_static};
use crate::utils::graph_utils::SearchState;
use crate::utils::verbosity::{BuildLog, QueryProgress};
use crate::utils::*;

///////////////////
// Thread locals //
///////////////////

thread_local! {
    static VAMANA_BUILD_STATE_F32: RefCell<SearchState<f32>> = RefCell::new(SearchState::new(1000));
    static VAMANA_BUILD_STATE_F64: RefCell<SearchState<f64>> = RefCell::new(SearchState::new(1000));
    static VAMANA_SEARCH_STATE_F32: RefCell<SearchState<f32>> = RefCell::new(SearchState::new(1000));
    static VAMANA_SEARCH_STATE_F64: RefCell<SearchState<f64>> = RefCell::new(SearchState::new(1000));
    static PRUNE_ORDER: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Low half of a prune sort key: the candidate's position in the pool.
const POS_MASK: u64 = 0xFFFF_FFFF;

/// Sort a prune pool by distance through packed integer keys.
///
/// Each key is the distance's `f32` bit pattern, mapped so unsigned order
/// matches float order, above the candidate's pool position. Sorting `u64`s
/// is much cheaper than sorting the `(distance, id)` tuples, and the pool is
/// the visited set of a whole walk, so it is long. Ties, including those
/// `f64` distances acquire by rounding to `f32`, resolve by pool position.
///
/// ### Params
///
/// * `candidates` - Candidate pool, at most `u32::MAX` entries
/// * `order` - Overwritten with the sorted keys, one per candidate
fn sort_order<T: AnnSearchFloat>(candidates: &[(OrderedFloat<T>, usize)], order: &mut Vec<u64>) {
    order.clear();
    order.extend(candidates.iter().enumerate().map(|(pos, &(d, _))| {
        let bits = d.0.to_f32().unwrap_or(f32::INFINITY).to_bits();
        let ordered = if bits >> 31 == 1 {
            !bits
        } else {
            bits | (1 << 31)
        };
        ((ordered as u64) << 32) | pos as u64
    }));
    order.sort_unstable();
}

/// Default beam width for the first build pass.
///
/// Pass 1 prunes at alpha 1, with no slack, so a wide well-converged candidate
/// pool hands it an aggressively occluded edge list and costs the random
/// graph's long-range highways that pass 2 still needs. A narrow beam there is
/// both cheaper and better, independent of `l_build`.
const DEFAULT_L_BUILD_PASS1: usize = 16;

/// Resolve the first pass's beam width.
///
/// ### Params
///
/// * `l_build_pass1` - Caller's choice, `None` to use the default
/// * `l_build` - Beam width of the second pass, the ceiling for the first
///
/// ### Returns
///
/// Beam width to run pass 1 at
#[inline]
fn resolve_l_build_pass1(l_build_pass1: Option<usize>, l_build: usize) -> usize {
    l_build_pass1.unwrap_or(DEFAULT_L_BUILD_PASS1).min(l_build)
}

/////////////
// Helpers //
/////////////

/// Construction-time graph wrapper
struct VamanaConstructionGraph {
    /// One contiguous slot array, R slots per node in node order, so reading
    /// a node's edges is one dependent load rather than two. u32::MAX is the
    /// sentinel.
    nodes: UnsafeCell<Vec<u32>>,
    /// Number of nodes
    n: usize,
    /// Striped spin-locks for concurrent edge updates during construction.
    /// Stripe count is independent of graph size, so memory overhead stays
    /// constant as the dataset grows.
    locks: StripedLocks,
    /// Degree of that node
    r: usize,
}

unsafe impl Sync for VamanaConstructionGraph {}

impl VamanaConstructionGraph {
    /// Create a new construction graph initialised with sentinels
    ///
    /// Pre-allocates a fixed-size vector for each node filled with `u32::MAX`
    /// to denote empty slots. The striped lock array is sized to the expected
    /// concurrency rather than the node count, keeping lock memory constant
    /// regardless of dataset size.
    ///
    /// ### Params
    ///
    /// * `n` - Number of nodes in the dataset
    /// * `r` - Maximum degree (number of edges) per node
    /// * `threads` - Expected number of concurrent writers, used to size the
    ///   striped lock array
    ///
    /// ### Returns
    ///
    /// Constructed self
    pub fn new(n: usize, r: usize, threads: usize) -> Self {
        Self {
            nodes: UnsafeCell::new(vec![u32::MAX; n * r]),
            n,
            locks: StripedLocks::new(threads, r),
            r,
        }
    }

    /// Mutable view of a node's slot range.
    ///
    /// ### Params
    ///
    /// * `node_id` - The node
    ///
    /// ### Returns
    ///
    /// The node's R slots
    ///
    /// ### Safety
    ///
    /// Caller must hold the node's stripe lock or otherwise have exclusive
    /// access to it. Slot ranges of different nodes are disjoint.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn slots_mut(&self, node_id: usize) -> &mut [u32] {
        let base = (*self.nodes.get()).as_mut_ptr();
        std::slice::from_raw_parts_mut(base.add(node_id * self.r), self.r)
    }

    /// Initialise the graph with random out-edges.
    ///
    /// Starts from random long-range connections rather than localised
    /// clusters, so pass 1 can jump across the dataset while preserving the
    /// best "highways".
    ///
    /// Lock-free by construction: the parallel iterator guarantees that each
    /// node's slot is touched by exactly one thread during initialisation.
    ///
    /// ### Params
    ///
    /// * `seed` - Base random seed for reproducible builds
    pub fn initialise_random(&self, seed: u64) {
        let n = self.n;
        if n <= 1 {
            return;
        }

        // A node has at most n - 1 distinct non-self neighbours
        let actual_r = self.r.min(n - 1);

        (0..n).into_par_iter().for_each(|i| {
            let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(i as u64));

            // SAFETY: the parallel iterator guarantees disjoint access; thread
            // `i` exclusively borrows `nodes[i]`.
            let neighbors = unsafe { self.slots_mut(i) };

            let mut count = 0;
            while count < actual_r {
                let rand_node = rng.random_range(0..n) as u32;

                // ensure no self-loops and no duplicate random edges
                if rand_node as usize != i && !neighbors[0..count].contains(&rand_node) {
                    neighbors[count] = rand_node;
                    count += 1;
                }
            }
        });
    }

    /// Get a read-only slice of neighbours for a node (no allocation).
    ///
    /// Unlocked read for speed; benign races are accepted during the build
    /// phase. Since slot writes are always in-place overwrites of `u32`
    /// values (atomic on all supported architectures), a concurrent reader
    /// either sees a valid neighbour id or a sentinel, never a torn value.
    ///
    /// ### Params
    ///
    /// * `node_id` - The node
    ///
    /// ### Safety
    ///
    /// Caller must ensure no concurrent mutable access to this node's edges,
    /// or accept benign races.
    #[inline]
    pub unsafe fn get_neighbours_slice(&self, node_id: usize) -> &[u32] {
        let base = (*self.nodes.get()).as_ptr();
        std::slice::from_raw_parts(base.add(node_id * self.r), self.r)
    }

    /// Count the number of actual (non-sentinel) neighbours for a node.
    ///
    /// Assumes the caller holds the stripe lock for this node or has
    /// exclusive access. Sentinels are packed at the end of the slot range,
    /// so the first sentinel marks the degree.
    ///
    /// ### Params
    ///
    /// * `node_id` - The node
    ///
    /// ### Returns
    ///
    /// Number of valid (non-u32::MAX) entries
    #[inline]
    pub unsafe fn degree(&self, node_id: usize) -> usize {
        let edges = self.get_neighbours_slice(node_id);
        edges.iter().position(|&e| e == u32::MAX).unwrap_or(self.r)
    }

    /// Set neighbours safely by acquiring the node's stripe lock first.
    ///
    /// Lock is held for the duration of the in-place overwrite and released
    /// automatically when the guard is dropped.
    ///
    /// ### Params
    ///
    /// * `node_id` - Id of the node
    /// * `neighbours` - New neighbour list (will be padded with sentinels)
    pub fn set_neighbours(&self, node_id: usize, neighbours: &[u32]) {
        let _guard = self.locks.lock_guard(node_id);
        self.set_neighbours_unsafe(node_id, neighbours);
    }

    /// Convert the construction graph into a single flat `Vec<u32>` for
    /// queries.
    ///
    /// Consumes the construction graph and hands its slot array over as is.
    ///
    /// ### Returns
    ///
    /// Flattened neighbour array of size `n * r`
    pub fn into_flat(self) -> Vec<u32> {
        self.nodes.into_inner()
    }

    /// Set neighbours assuming the stripe lock is already held.
    ///
    /// Overwrites the slot range in place and pads the remainder with
    /// `u32::MAX`. Writes are always full-range overwrites, so concurrent
    /// readers never observe an empty list.
    ///
    /// ### Params
    ///
    /// * `node_id` - Id of the node
    /// * `neighbours` - New neighbour list (will be padded with sentinels)
    #[inline]
    pub fn set_neighbours_unsafe(&self, node_id: usize, neighbours: &[u32]) {
        unsafe {
            let edges = self.slots_mut(node_id);
            for i in 0..self.r {
                edges[i] = if i < neighbours.len() {
                    neighbours[i]
                } else {
                    u32::MAX
                };
            }
        }
    }

    /// Append a single neighbour assuming the stripe lock is already held.
    ///
    /// Scans for the first sentinel slot and writes the new neighbour there.
    /// No-op if the slot range is already full.
    ///
    /// ### Params
    ///
    /// * `node_id` - Id of the node
    /// * `neighbour` - Id of the neighbour to add
    #[inline]
    pub fn add_neighbour_unsafe(&self, node_id: usize, neighbour: u32) {
        unsafe {
            let edges = self.slots_mut(node_id);
            for i in 0..self.r {
                if edges[i] == u32::MAX {
                    edges[i] = neighbour;
                    break;
                }
            }
        }
    }
}

/// Compute the medoid of the data
///
/// ### Params
///
/// * `vectors_flat` - The flattened data for which to calculate the medoid
/// * `n` - Number of samples in the vector
/// * `dim` - Dimensionality of the original data
/// * `metric` - The distance metric to use
///
/// ### Returns
///
/// The position of the medoid
pub fn compute_medoid<T: AnnSearchFloat>(
    vectors_flat: &[T],
    n: usize,
    dim: usize,
    metric: Dist,
) -> u32 {
    if n == 0 {
        return 0;
    }

    let mut centroid = vec![T::zero(); dim];
    for i in 0..n {
        let offset = i * dim;
        for d in 0..dim {
            centroid[d] += vectors_flat[offset + d];
        }
    }

    let n_float = T::from_usize(n).unwrap();
    for d in 0..dim {
        centroid[d] /= n_float;
    }

    // if using Cosine distance, normalise the centroid
    if metric == Dist::Cosine {
        let norm = T::calculate_l2_norm(&centroid);
        if norm > T::zero() {
            for d in 0..dim {
                centroid[d] /= norm;
            }
        }
    }

    let medoid_idx = (0..n)
        .into_par_iter()
        .min_by(|&a, &b| {
            let offset_a = a * dim;
            let offset_b = b * dim;
            let vec_a = &vectors_flat[offset_a..offset_a + dim];
            let vec_b = &vectors_flat[offset_b..offset_b + dim];

            let dist_a = if metric == Dist::Cosine {
                cosine_distance_static(vec_a, &centroid)
            } else {
                euclidean_distance_static(vec_a, &centroid)
            };

            let dist_b = if metric == Dist::Cosine {
                cosine_distance_static(vec_b, &centroid)
            } else {
                euclidean_distance_static(vec_b, &centroid)
            };

            dist_a.partial_cmp(&dist_b).unwrap_or(Ordering::Equal)
        })
        .unwrap_or(0);

    medoid_idx as u32
}

/// Provides access to thread-local SearchState buffers for Vamana for building
/// and querying the graph
pub trait VamanaState<T> {
    /// Access the thread-local search state for index construction.
    fn with_build_state<F, R>(f: F) -> R
    where
        F: FnOnce(&std::cell::RefCell<SearchState<T>>) -> R;

    /// Access the thread-local search state for query traversal.
    fn with_search_state<F, R>(f: F) -> R
    where
        F: FnOnce(&std::cell::RefCell<SearchState<T>>) -> R;
}

/// Implementation for f32
impl VamanaState<f32> for VamanaIndex<f32> {
    fn with_build_state<F, R>(f: F) -> R
    where
        F: FnOnce(&std::cell::RefCell<SearchState<f32>>) -> R,
    {
        VAMANA_BUILD_STATE_F32.with(f)
    }

    fn with_search_state<F, R>(f: F) -> R
    where
        F: FnOnce(&std::cell::RefCell<SearchState<f32>>) -> R,
    {
        VAMANA_SEARCH_STATE_F32.with(f)
    }
}

/// Implementation for f64
impl VamanaState<f64> for VamanaIndex<f64> {
    fn with_build_state<F, R>(f: F) -> R
    where
        F: FnOnce(&std::cell::RefCell<SearchState<f64>>) -> R,
    {
        VAMANA_BUILD_STATE_F64.with(f)
    }

    fn with_search_state<F, R>(f: F) -> R
    where
        F: FnOnce(&std::cell::RefCell<SearchState<f64>>) -> R,
    {
        VAMANA_SEARCH_STATE_F64.with(f)
    }
}

////////////////
// Main index //
////////////////

/// Vamana graph index for approximate nearest neighbour search.
#[cfg_attr(feature = "serialise", derive(serde::Serialize, serde::Deserialize))]
pub struct VamanaIndex<T> {
    /// Flattened vector data for cache locality
    pub vectors_flat: Vec<T>,
    /// Dimensionality of vectors
    pub dim: usize,
    /// Number of vectors
    pub n: usize,
    /// Pre-computed norms for Cosine distance (empty for Euclidean)
    pub norms: Vec<T>,
    /// Distance metric (Euclidean or Cosine)
    pub metric: Dist,
    /// Flat graph of size `n * R`. Each node has up to R neighbours.
    pub graph: Vec<u32>,
    /// Global entry point (medoid of the dataset)
    pub medoid: u32,
    /// Maximum degree
    pub r: usize,
    /// Search beam width during construction
    pub l_build: usize,
    /// Orignal indices
    original_ids: Vec<u32>,
}

////////////////////
// VectorDistance //
////////////////////

/// VectorDistance implementation
impl<T> VectorDistance<T> for VamanaIndex<T>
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

/////////////////////////
// DimensionValidation //
/////////////////////////

impl<T> DimensionValidation for VamanaIndex<T> {
    fn dim(&self) -> usize {
        self.dim
    }
}

/////////////////////////
// Main implementation //
/////////////////////////

impl<T> VamanaIndex<T>
where
    T: AnnSearchFloat,
    Self: VamanaState<T>,
{
    ////////////////////
    // Index building //
    ////////////////////

    /// Build the VAMANA index
    ///
    /// ### Params
    ///
    /// * `data` - The initial data for which to generate the vector of shape
    ///   n x features
    /// * `metric` - The distance metric to use for this index
    /// * `r` - Maximum out-degree
    /// * `l_build` - Beam width for the second pass
    /// * `l_build_pass1` - Beam width for the first pass, capped at `l_build`.
    ///   `None` uses [`DEFAULT_L_BUILD_PASS1`], which is what you want: a wide
    ///   first pass is both slower and worse. Pass `Some(l_build)` for the old
    ///   symmetric behaviour.
    /// * `alpha_pass1` - Pruning alpha for pass 1
    /// * `alpha_pass2` - Pruning alpha for pass 2
    /// * `seed` - Random seed
    /// * `verbosity` - Prints start and end at `Normal`
    ///
    /// ### Returns
    ///
    /// Initialised and built self
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        data: impl AnnMatrix<T>,
        metric: Dist,
        r: usize,
        l_build: usize,
        l_build_pass1: Option<usize>,
        alpha_pass1: f32,
        alpha_pass2: f32,
        seed: usize,
        verbosity: Verbosity,
    ) -> Self {
        let log = BuildLog::new("Vamana index", verbosity);
        let (mut vectors_flat, n, dim) = data.into_row_major();

        // The walks gather rows at random; building on rows in RP-tree leaf
        // order puts graph neighbours near each other in memory. Undone on
        // return, so the index is indistinguishable from an unpermuted build.
        let new_to_old = permute_to_leaf_order(&mut vectors_flat, dim, metric, seed, verbosity);

        let medoid = compute_medoid(&vectors_flat, n, dim, metric);

        let threads = rayon::current_num_threads();
        let build_graph = VamanaConstructionGraph::new(n, r, threads);
        build_graph.initialise_random(seed as u64);

        // pre-calculate norms for Cosine
        let norms = if metric == Dist::Cosine {
            (0..n)
                .map(|i| {
                    let start = i * dim;
                    let end = start + dim;
                    T::calculate_l2_norm(&vectors_flat[start..end])
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut index = Self {
            vectors_flat,
            dim,
            n,
            metric,
            norms,
            graph: Vec::new(),
            medoid,
            r,
            l_build,
            original_ids: (0..n as u32).collect(),
        };

        let passes = [
            (alpha_pass1, resolve_l_build_pass1(l_build_pass1, l_build)),
            (alpha_pass2, l_build),
        ];

        for (pass, (alpha, l_build)) in passes.into_iter().enumerate() {
            let start = Instant::now();
            // random permutation of nodes for unbiased parallel updates
            let mut permutation: Vec<u32> = (0..n as u32).collect();
            permutation.shuffle(&mut rng());

            permutation.par_iter().for_each(|&p| {
                let p = p as usize;
                // thread-local search state
                Self::with_build_state(|state_cell| {
                    let mut state = state_cell.borrow_mut();

                    // 1.) beam search from medoid to target `p` -> leaves every
                    // visited node in `scratch_working`. Pass 2 also seeds the
                    // beam with p's pass-1 edges, which already sit near p.
                    let seeded = pass > 0;
                    index.beam_search_build(
                        p,
                        medoid as usize,
                        l_build,
                        seeded,
                        &build_graph,
                        &mut state,
                    );

                    // 2.) add p's current neighbours to the candidate pool,
                    // unless the walk was seeded with them
                    let scratch = &mut state.scratch_working;

                    if !seeded {
                        // SAFETY: benign race -- we only read p's own edges
                        // and the parallel iterator guarantees no other thread
                        // writes to p at this point.
                        let current_out_edges = unsafe { build_graph.get_neighbours_slice(p) };
                        for &nbr in current_out_edges {
                            if nbr == u32::MAX {
                                break;
                            }
                            let dist = index.distance(p, nbr as usize);
                            scratch.push((OrderedFloat(dist), nbr as usize));
                        }
                    }

                    // 3.) robust prune to select the best R out-edges
                    let pruned_edges = index.robust_prune(p, scratch, alpha, r);

                    // 4.) update p's out-edges
                    build_graph.set_neighbours(p, &pruned_edges);

                    // 5.) reverse edges: add p to q's neighbours
                    for &q in &pruned_edges {
                        let q = q as usize;
                        let _guard = build_graph.locks.lock_guard(q); // RAII Lock!

                        let q_edges = unsafe { build_graph.get_neighbours_slice(q) };
                        let q_degree = unsafe { build_graph.degree(q) };

                        let already_connected = q_edges[..q_degree].contains(&(p as u32));

                        if !already_connected {
                            if q_degree < r {
                                build_graph.add_neighbour_unsafe(q, p as u32);
                            } else {
                                let dist_q_p = index.distance(q, p);

                                // Quick check: is p even competitive?
                                let worst_dist = q_edges[..q_degree]
                                    .iter()
                                    .map(|&nbr| index.distance(q, nbr as usize))
                                    .fold(T::neg_infinity(), |a, b| if b > a { b } else { a });

                                if dist_q_p < worst_dist {
                                    let q_scratch = &mut state.scratch_discarded;
                                    q_scratch.clear();
                                    for &nbr in &q_edges[..q_degree] {
                                        let n_idx = nbr as usize;
                                        q_scratch
                                            .push((OrderedFloat(index.distance(q, n_idx)), n_idx));
                                    }
                                    q_scratch.push((OrderedFloat(dist_q_p), p));
                                    let new_q_edges = index.robust_prune(q, q_scratch, alpha, r);
                                    build_graph.set_neighbours_unsafe(q, &new_q_edges);
                                }
                            }
                        }
                    }
                });
            });

            if verbosity.detailed_verbosity() {
                println!(
                    " Pass {} (alpha {alpha}, L {l_build}) in {:.2?}",
                    pass + 1,
                    start.elapsed()
                );
            }
        }

        index.restore_order(build_graph.into_flat(), &new_to_old);
        log.finish();

        index
    }

    /// Undo the build's leaf-order row permutation.
    ///
    /// Moves the rows and norms back to input order and relabels the graph,
    /// so ids handed out by queries are input row indices.
    ///
    /// ### Params
    ///
    /// * `graph` - Flat construction graph in permuted ids, `n * r` slots
    /// * `new_to_old` - Input row of each permuted row
    fn restore_order(&mut self, graph: Vec<u32>, new_to_old: &[u32]) {
        let (n, r) = (self.n, self.r);
        let mut old_to_new = vec![0u32; n];
        for (new, &old) in new_to_old.iter().enumerate() {
            old_to_new[old as usize] = new as u32;
        }
        permute_rows_in_place(&mut self.vectors_flat, self.dim, &old_to_new);
        if !self.norms.is_empty() {
            permute_rows_in_place(&mut self.norms, 1, &old_to_new);
        }

        let mut out = vec![u32::MAX; n * r];
        out.par_chunks_mut(r.max(1))
            .enumerate()
            .for_each(|(old, row)| {
                let new = old_to_new[old] as usize;
                for (slot, &e) in row.iter_mut().zip(&graph[new * r..(new + 1) * r]) {
                    if e == u32::MAX {
                        break;
                    }
                    *slot = new_to_old[e as usize];
                }
            });
        self.graph = out;
        self.medoid = new_to_old[self.medoid as usize];
    }

    /// Calculate distance between two indexed points.
    ///
    /// ### Params
    ///
    /// * `i` - Index of first vector
    /// * `j` - Index of second vector
    ///
    /// ### Returns
    ///
    /// Distance under the index metric
    #[inline]
    fn distance(&self, i: usize, j: usize) -> T {
        match self.metric {
            Dist::SquaredEuclidean => self.euclidean_distance(i, j),
            Dist::Cosine => self.cosine_distance(i, j),
            Dist::Manhattan => self.manhattan_distance(i, j),
        }
    }

    /// Beam search used specifically during the index construction phase.
    ///
    /// Walks the graph from `entry_node` on a bounded sorted beam of width
    /// `l_build` that doubles as the frontier, and leaves **every visited node**
    /// in `state.scratch_working` for the caller to prune over.
    ///
    /// The pool is the visited set rather than the beam, as in DiskANN. The
    /// beam holds the `l_build` nearest, which are exactly the candidates the
    /// prune occludes; the long-range nodes the descent passed through fill the
    /// degree, and a wider beam would evict them.
    ///
    /// Seeding the beam with the target's own out-edges, once they are no
    /// longer random, fills it with near candidates from the start, so far
    /// nodes on the way down from the medoid are rejected rather than accepted
    /// and later evicted. The medoid stays the first entry, so the descent
    /// still contributes to the pool.
    ///
    /// ### Params
    ///
    /// * `target_node` - The target node
    /// * `entry_node` - The medoid of the data
    /// * `l_build` - Beam width during candidate building
    /// * `seed_own_edges` - Also start from the target's current out-edges,
    ///   which then land in the pool as well
    /// * `build_graph` - Reference to the construction graph
    /// * `state` - Mutable SearchState for that thread
    fn beam_search_build(
        &self,
        target_node: usize,
        entry_node: usize,
        l_build: usize,
        seed_own_edges: bool,
        build_graph: &VamanaConstructionGraph,
        state: &mut SearchState<T>,
    ) {
        // Every node the last walk marked is still in the pool, so unmarking
        // those is a full clear at a fraction of a sweep over the bitset.
        if state.visited.len() < self.n {
            state.reset(self.n);
        } else {
            for &(_, id) in &state.scratch_working {
                state.visited.set(id, false);
            }
            state.scratch_working.clear();
        }
        state.beam.reset(l_build);

        state.mark_visited(entry_node);
        let entry_dist = self.distance(target_node, entry_node);
        state.beam.insert(entry_dist, entry_node as u32);
        state
            .scratch_working
            .push((OrderedFloat(entry_dist), entry_node));

        if seed_own_edges {
            // SAFETY: benign race, as for every unlocked neighbour read here
            let own = unsafe { build_graph.get_neighbours_slice(target_node) };
            for &nbr in own {
                if nbr == u32::MAX {
                    break;
                }
                let n_idx = nbr as usize;
                if state.is_visited(n_idx) {
                    continue;
                }
                state.mark_visited(n_idx);
                let dist = self.distance(target_node, n_idx);
                state.beam.insert(dist, nbr);
                state.scratch_working.push((OrderedFloat(dist), n_idx));
            }
        }

        while let Some((_, current_id)) = state.beam.next_unexpanded() {
            let neighbours = unsafe { build_graph.get_neighbours_slice(current_id as usize) };

            let mut buf = [0usize; 4];
            let mut buffered = 0;

            for &neighbour in neighbours {
                if neighbour == u32::MAX {
                    break;
                }
                let n_idx = neighbour as usize;

                if state.is_visited(n_idx) {
                    continue;
                }
                state.mark_visited(n_idx);

                buf[buffered] = n_idx;
                buffered += 1;

                if buffered == 4 {
                    let dists = self.node_distances_4_gathered(target_node, buf, self.metric);
                    for k in 0..4 {
                        state.beam.insert(dists[k], buf[k] as u32);
                        state.scratch_working.push((OrderedFloat(dists[k]), buf[k]));
                    }
                    buffered = 0;
                }
            }

            for k in 0..buffered {
                let dist = self.distance(target_node, buf[k]);
                state.beam.insert(dist, buf[k] as u32);
                state.scratch_working.push((OrderedFloat(dist), buf[k]));
            }
        }
    }

    /// Selects up to `max_degree` neighbours from a candidate pool using the
    /// alpha-heuristic.
    ///
    /// ### Params
    ///
    /// * `base_node` - The node for which to prune the candidates
    /// * `candidates` - Candidate pool, unsorted
    /// * `alpha` - Alpha parameter
    /// * `max_degree` - Maximum degree
    ///
    /// ### Returns
    ///
    /// Selected neighbour ids, nearest first
    fn robust_prune(
        &self,
        base_node: usize,
        candidates: &[(OrderedFloat<T>, usize)],
        alpha: f32,
        max_degree: usize,
    ) -> Vec<u32> {
        let mut order = PRUNE_ORDER.take();
        sort_order(candidates, &mut order);

        let mut selected: Vec<u32> = Vec::with_capacity(max_degree);
        let alpha_t = T::from_f32(alpha).unwrap();
        let dim = self.dim;
        let has_norms = !self.norms.is_empty();
        let mut previous = usize::MAX;

        for &key in &order {
            let (cand_dist, cand_id) = candidates[(key & POS_MASK) as usize];
            if cand_id == base_node {
                continue;
            }
            if selected.len() >= max_degree {
                break;
            }
            // Cheap adjacent-duplicate skip rather than a scan of the selected
            // set. It does not have to be exhaustive: a repeat that slips past
            // it sits at distance zero from its already-selected copy, which
            // the occlusion test below rejects on its own.
            if cand_id == previous {
                continue;
            }
            previous = cand_id;

            // Four gathered rows at a time: the occlusion test is the build's
            // dominant cost and the rows are random reads out of a store far
            // larger than L2, so the loads overlap instead of serialising. The
            // first chunk holding an occluder still short-circuits the rest.
            let occluded = selected.as_chunks::<4>().0.iter().any(|chunk| {
                let ids = [
                    chunk[0] as usize,
                    chunk[1] as usize,
                    chunk[2] as usize,
                    chunk[3] as usize,
                ];
                self.node_distances_4_gathered(cand_id, ids, self.metric)
                    .iter()
                    .any(|&d| alpha_t * d <= cand_dist.0)
            });

            let tail = selected.len() - selected.len() % 4;
            let is_good = !occluded
                && !selected[tail..].iter().any(|&sel_id| {
                    let sel = sel_id as usize;
                    let vec_cand = &self.vectors_flat[cand_id * dim..cand_id * dim + dim];
                    let vec_sel = &self.vectors_flat[sel * dim..sel * dim + dim];
                    let dist_to_selected = match self.metric {
                        Dist::SquaredEuclidean => T::euclidean_simd(vec_cand, vec_sel),
                        Dist::Manhattan => T::manhattan_simd(vec_cand, vec_sel),
                        Dist::Cosine => {
                            let norm_cand = if has_norms {
                                self.norms[cand_id]
                            } else {
                                T::one()
                            };
                            T::one()
                                - (T::dot_simd(vec_cand, vec_sel) / (norm_cand * self.norms[sel]))
                        }
                    };
                    alpha_t * dist_to_selected <= cand_dist.0
                });

            if is_good {
                selected.push(cand_id as u32);
            }
        }

        PRUNE_ORDER.set(order);
        selected
    }

    /// Helper to fetch distances for a given set of neighbour IDs.
    ///
    /// ### Params
    ///
    /// * `query_node` - The idx of the query node
    /// * `neighbours` - Positions of the neighbours for which to return the
    ///   distances.
    ///
    /// ### Returns
    ///
    /// Returns a Vec of `(dist, n_idx)` (with dist being an OrderedFloat)
    pub fn fetch_distances(
        &self,
        query_node: usize,
        neighbours: &[u32],
    ) -> Vec<(OrderedFloat<T>, usize)> {
        neighbours
            .iter()
            .filter(|&&n| n != u32::MAX)
            .map(|&n| {
                let n_idx = n as usize;
                (OrderedFloat(self.distance(query_node, n_idx)), n_idx)
            })
            .collect()
    }

    ///////////
    // Query //
    ///////////

    /// Helper to get a node's neighbours from the flattened 1D graph.
    ///
    /// ### Params
    ///
    /// * `node_id` - Node for which to get the neighbours
    ///
    /// ### Returns
    ///
    /// Slice of node's neighbours
    #[inline(always)]
    fn get_neighbours_flat(&self, node_id: usize) -> &[u32] {
        let start = node_id * self.r;
        &self.graph[start..start + self.r]
    }

    /// Compute distance between query and database vector
    ///
    /// ### Params
    ///
    /// * `query` - Query vector
    /// * `idx` - Database vector index
    /// * `query_norm` - Pre-computed query norm (for Cosine)
    ///
    /// ### Returns
    ///
    /// Distance according to the index's metric
    #[inline(always)]
    fn compute_query_distance(&self, query: &[T], idx: usize, query_norm: T) -> T {
        match self.metric {
            Dist::SquaredEuclidean => self.euclidean_distance_to_query(idx, query),
            Dist::Cosine => self.cosine_distance_to_query(idx, query, query_norm),
            Dist::Manhattan => self.manhattan_distance_to_query(idx, query),
        }
    }

    /// Query the index for k nearest neighbours.
    ///
    /// Performs a greedy beam search starting from the global medoid.
    ///
    /// ### Params
    ///
    /// * `query` - Query vector (must match index dimensionality)
    /// * `k` - Number of neighbours to return
    /// * `ef_search` - Optional Beam width (higher = better recall, slower).
    ///   If not provided, it will default to `75`.
    ///
    /// ### Returns
    ///
    /// Tuple of `(indices, distances)` sorted by distance (nearest first)
    #[inline]
    pub fn query(
        &self,
        query: &[T],
        k: usize,
        ef_search: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        self.check_dim(query.len())?;

        let ef_search = ef_search.unwrap_or(75);

        let ef = ef_search.max(k);

        Self::with_search_state(|state_cell| {
            let mut state = state_cell.borrow_mut();
            state.reset(self.n);

            // The query is an unseen vector, so its norm is computed here
            let query_norm = if self.metric == Dist::Cosine {
                T::calculate_l2_norm(query)
            } else {
                T::one()
            };

            let entry_node = self.medoid as usize;
            let entry_dist =
                OrderedFloat(self.compute_query_distance(query, entry_node, query_norm));

            state.mark_visited(entry_node);
            state.candidates.push(Reverse((entry_dist, entry_node)));
            state.working_sorted.insert((entry_dist, entry_node), ef);

            let mut furthest_dist = entry_dist;
            let mut pending: Vec<usize> = Vec::with_capacity(self.r);
            let mut dists: Vec<T> = Vec::with_capacity(self.r);

            while let Some(Reverse((current_dist, current_id))) = state.candidates.pop() {
                // If the closest candidate to explore is further than our worst accepted
                // result, we can terminate early.
                if current_dist > furthest_dist && state.working_sorted.len() >= ef {
                    break;
                }

                // Every unvisited neighbour is scored, so gathering them first
                // and scoring four at a time changes no result; it puts all
                // their row loads in flight at once.
                if let Some(Reverse((_, next))) = state.candidates.peek() {
                    prefetch_read(self.get_neighbours_flat(*next).as_ptr());
                }
                pending.clear();
                for &neighbour in self.get_neighbours_flat(current_id) {
                    // Sentinels are packed at the end, so break at the first.
                    if neighbour == u32::MAX {
                        break;
                    }
                    let n_idx = neighbour as usize;
                    if state.is_visited(n_idx) {
                        continue;
                    }
                    state.mark_visited(n_idx);
                    self.prefetch_row(n_idx);
                    pending.push(n_idx);
                }

                self.query_distances_gathered(query, &pending, query_norm, self.metric, &mut dists);

                for (&n_idx, &d) in pending.iter().zip(&dists) {
                    let dist = OrderedFloat(d);

                    if dist < furthest_dist || state.working_sorted.len() < ef {
                        state.candidates.push(Reverse((dist, n_idx)));

                        if state.working_sorted.insert((dist, n_idx), ef)
                            && state.working_sorted.len() >= ef
                        {
                            furthest_dist = state
                                .working_sorted
                                .top()
                                .map(|(d, _)| *d)
                                .unwrap_or(OrderedFloat(T::infinity()));
                        }
                    }
                }
            }

            let mut results = state.working_sorted.data().to_vec();
            results.truncate(k);

            let (indices, distances): (Vec<usize>, Vec<T>) = results
                .into_iter()
                .map(|(OrderedFloat(d), id)| (id, d))
                .unzip();

            Ok((indices, distances))
        })
    }

    /// Query using a matrix row reference
    ///
    /// Optimised path for contiguous memory (stride == 1), otherwise copies
    /// to a temporary vector.
    #[inline]
    pub fn query_row(
        &self,
        query_row: RowRef<T>,
        k: usize,
        ef_search: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        if query_row.col_stride() == 1 {
            let slice =
                unsafe { std::slice::from_raw_parts(query_row.as_ptr(), query_row.ncols()) };
            return self.query(slice, k, ef_search);
        }

        let query_vec: Vec<T> = query_row.iter().cloned().collect();
        self.query(&query_vec, k, ef_search)
    }

    /// Generate kNN graph from vectors stored in the index
    ///
    /// ### Params
    ///
    /// * `k` - Number of neighbours to return
    /// * `ef_search` - Optional Beam width (higher = better recall, slower).
    ///   If not provided, it will default to `100`.
    /// * `return_dist` - Shall the distances be returned
    /// * `verbosity` - Prints start, progress and end at `Normal`
    ///
    /// ### Returns
    ///
    /// Tuple of `(knn_indices, optional distances)` where each row corresponds
    /// to a vector in the index
    pub fn generate_knn(
        &self,
        k: usize,
        ef_search: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<T> {
        let progress = QueryProgress::new("Vamana index", self.n, true, verbosity);

        let results: Vec<(Vec<usize>, Vec<T>)> = (0..self.n)
            .into_par_iter()
            .map(|i| {
                let start = i * self.dim;
                let end = start + self.dim;
                let vec = &self.vectors_flat[start..end];

                progress.tick();

                self.query(vec, k, ef_search)
            })
            .collect::<Result<Vec<_>, AnnSearchErrors>>()?;
        progress.finish();

        Ok(pack_knn_results(results, return_dist))
    }

    /// Returns the size of the index in bytes
    ///
    /// ### Returns
    ///
    /// Index size `in n bytes`
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.vectors_flat.capacity() * std::mem::size_of::<T>()
            + self.norms.capacity() * std::mem::size_of::<T>()
            + self.graph.capacity() * std::mem::size_of::<u32>()
    }
}

///////////////////
// KnnValidation //
///////////////////

impl<T> KnnValidation<T> for VamanaIndex<T>
where
    T: AnnSearchFloat,
    Self: VamanaState<T>,
{
    fn query_for_validation(
        &self,
        query_vec: &[T],
        k: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        // Default budget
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
impl<T> IndexIo for VamanaIndex<T>
where
    T: AnnSearchFloat,
{
    type Elem = T;

    const KIND: &'static str = "vamana";
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use faer::Mat;
    use std::sync::Arc;
    use std::thread;

    fn simple_matrix() -> Mat<f32> {
        let data = [
            1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0,
        ];
        Mat::from_fn(5, 3, |i, j| data[i * 3 + j])
    }

    fn build_default(mat: &Mat<f32>, metric: &str) -> VamanaIndex<f32> {
        VamanaIndex::<f32>::build(
            mat.as_ref(),
            parse_ann_dist(metric).unwrap_or(Dist::SquaredEuclidean),
            16,
            100,
            None,
            1.0,
            1.2,
            42,
            Verbosity::Quiet,
        )
    }

    #[test]
    fn test_build_euclidean() {
        let mat = simple_matrix();
        let _ = build_default(&mat, "euclidean");
    }

    #[test]
    fn test_build_cosine() {
        let mat = simple_matrix();
        let _ = build_default(&mat, "cosine");
    }

    #[test]
    fn test_query_finds_self_euclidean() {
        let mat = simple_matrix();
        let index = build_default(&mat, "euclidean");

        let query = vec![1.0_f32, 0.0, 0.0];
        let (indices, distances) = index.query(&query, 1, None).unwrap();

        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0], 0);
        assert_relative_eq!(distances[0], 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_query_finds_self_cosine() {
        let mat = simple_matrix();
        let index = build_default(&mat, "cosine");

        let query = vec![1.0_f32, 0.0, 0.0];
        let (indices, distances) = index.query(&query, 1, None).unwrap();

        assert_eq!(indices[0], 0);
        assert_relative_eq!(distances[0], 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_query_distances_sorted() {
        let mat = simple_matrix();
        let index = build_default(&mat, "euclidean");

        let query = vec![0.5_f32, 0.5, 0.0];
        let (_, distances) = index.query(&query, 4, None).unwrap();

        for i in 1..distances.len() {
            assert!(
                distances[i] >= distances[i - 1],
                "Distances not sorted at position {}",
                i
            );
        }
    }

    #[test]
    fn test_query_k_results() {
        let mat = simple_matrix();
        let index = build_default(&mat, "euclidean");

        let query = vec![0.0_f32, 0.0, 0.0];
        for k in 1..=5 {
            let (indices, distances) = index.query(&query, k, None).unwrap();
            assert_eq!(indices.len(), k);
            assert_eq!(distances.len(), k);
        }
    }

    #[test]
    fn test_ef_search_affects_results() {
        let n = 500;
        let dim = 8;
        let data: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.01).collect();
        let mat = Mat::from_fn(n, dim, |i, j| data[i * dim + j]);

        let index = VamanaIndex::<f32>::build(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            32,
            150,
            None,
            1.0,
            1.2,
            42,
            Verbosity::Quiet,
        );

        let query: Vec<f32> = (0..dim).map(|_| 0.5).collect();

        // Higher ef_search should return same or better results
        let (_, _) = index.query(&query, 10, Some(50)).unwrap();
        let (_, _) = index.query(&query, 10, Some(200)).unwrap();
        // Both must return exactly k results
        let (idx_low, _) = index.query(&query, 10, Some(50)).unwrap();
        let (idx_high, _) = index.query(&query, 10, Some(200)).unwrap();
        assert_eq!(idx_low.len(), 10);
        assert_eq!(idx_high.len(), 10);
    }

    #[test]
    fn test_recall_linear_data() {
        let n = 30;
        let dim = 3;
        let mut data = vec![0.0_f32; n * dim];
        for i in 0..n {
            data[i * dim] = i as f32 * 0.1;
        }
        let mat = Mat::from_fn(n, dim, |i, j| data[i * dim + j]);

        let index = VamanaIndex::<f32>::build(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            16,
            200,
            None,
            1.0,
            1.2,
            42,
            Verbosity::Quiet,
        );

        let query = vec![0.0_f32, 0.0, 0.0];
        let (indices, _) = index.query(&query, 5, Some(150)).unwrap();

        assert_eq!(indices[0], 0, "Nearest point should be index 0");

        let expected: Vec<usize> = (0..5).collect();
        let found = indices.iter().filter(|&&i| expected.contains(&i)).count();
        assert!(found >= 4, "Expected at least 4 of top-5, got {}", found);
    }

    #[test]
    fn test_prune_pool_reaches_past_the_beam() {
        // The prune must see the visited set, not the beam: the long edges come
        // from nodes the walk touched beyond the `l_build` nearest.
        let (n, dim, r, l_build) = (500usize, 8usize, 32usize, 16usize);

        let mut state_rng = SEED_MIX;
        let mat = Mat::from_fn(n, dim, |_, _| {
            state_rng ^= state_rng << 13;
            state_rng ^= state_rng >> 7;
            state_rng ^= state_rng << 17;
            (state_rng >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        });

        let index = build_default(&mat, "euclidean");
        let graph = VamanaConstructionGraph::new(n, r, 4);
        graph.initialise_random(7);

        VamanaIndex::<f32>::with_build_state(|cell| {
            let mut state = cell.borrow_mut();
            index.beam_search_build(3, index.medoid as usize, l_build, false, &graph, &mut state);

            assert!(
                state.scratch_working.len() > l_build,
                "pool held {} candidates, no more than the beam width {l_build}",
                state.scratch_working.len()
            );
            assert!(state.scratch_working.iter().all(|&(_, id)| id < n));
        });
    }

    #[test]
    fn test_medoid_is_valid() {
        let mat = simple_matrix();
        let index = build_default(&mat, "euclidean");
        assert!((index.medoid as usize) < index.n);
    }

    #[test]
    fn test_graph_has_no_self_loops() {
        let mat = simple_matrix();
        let index = build_default(&mat, "euclidean");

        for node in 0..index.n {
            let start = node * index.r;
            let neighbours = &index.graph[start..start + index.r];
            for &nbr in neighbours {
                if nbr == u32::MAX {
                    break;
                }
                assert_ne!(nbr as usize, node, "Self-loop at node {}", node);
            }
        }
    }

    #[test]
    fn test_graph_neighbour_bounds() {
        let mat = simple_matrix();
        let index = build_default(&mat, "euclidean");

        for node in 0..index.n {
            let start = node * index.r;
            let neighbours = &index.graph[start..start + index.r];
            for &nbr in neighbours {
                if nbr == u32::MAX {
                    break;
                }
                assert!(
                    (nbr as usize) < index.n,
                    "Out-of-bounds neighbour {} at node {}",
                    nbr,
                    node
                );
            }
        }
    }

    #[test]
    fn test_thread_safety() {
        let mat = simple_matrix();
        let index = Arc::new(build_default(&mat, "euclidean"));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let idx = Arc::clone(&index);
                thread::spawn(move || {
                    let query = vec![0.5_f32, 0.5, 0.0];
                    let (indices, _) = idx.query(&query, 3, None).unwrap();
                    assert_eq!(indices.len(), 3);
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_reproducibility() {
        let mat = simple_matrix();
        let idx1 = build_default(&mat, "euclidean");
        let idx2 = build_default(&mat, "euclidean");

        let query = vec![0.5_f32, 0.5, 0.0];
        let (i1, _) = idx1.query(&query, 3, None).unwrap();
        let (i2, _) = idx2.query(&query, 3, None).unwrap();
        assert_eq!(i1, i2);
    }

    #[test]
    fn test_generate_knn_shape() {
        let n = 50;
        let dim = 4;
        let data: Vec<f32> = (0..n * dim).map(|i| i as f32).collect();
        let mat = Mat::from_fn(n, dim, |i, j| data[i * dim + j]);
        let index = VamanaIndex::<f32>::build(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            16,
            100,
            None,
            1.0,
            1.2,
            42,
            Verbosity::Quiet,
        );

        let k = 5;
        let (indices, distances) = index.generate_knn(k, None, true, Verbosity::Quiet).unwrap();
        assert_eq!(indices.len(), n);
        assert!(distances.is_some());
        let dists = distances.unwrap();
        assert_eq!(dists.len(), n);
        for row in &indices {
            assert_eq!(row.len(), k);
        }
    }

    #[test]
    fn test_memory_usage_nonzero() {
        let mat = simple_matrix();
        let index = build_default(&mat, "euclidean");
        assert!(index.memory_usage_bytes() > 0);
    }

    #[test]
    fn test_varying_r_values() {
        let n = 200;
        let dim = 8;
        let data: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.01).collect();
        let mat = Mat::from_fn(n, dim, |i, j| data[i * dim + j]);

        for r in [16, 32, 48, 64] {
            let index = VamanaIndex::<f32>::build(
                mat.as_ref(),
                Dist::SquaredEuclidean,
                r,
                150,
                None,
                1.0,
                1.2,
                42,
                Verbosity::Quiet,
            );
            let query: Vec<f32> = (0..dim).map(|_| 0.5).collect();
            let (indices, _) = index.query(&query, 10, None).unwrap();
            assert_eq!(indices.len(), 10, "Failed with r={}", r);
        }
    }

    #[test]
    fn test_alpha_greater_than_one() {
        // alpha > 1 in pass 2 is the whole point of Vamana vs plain greedy
        let n = 200;
        let dim = 8;
        let data: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.01).collect();
        let mat = Mat::from_fn(n, dim, |i, j| data[i * dim + j]);

        let index = VamanaIndex::<f32>::build(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            32,
            150,
            None,
            1.0,
            1.4,
            42,
            Verbosity::Quiet,
        );

        let query: Vec<f32> = (0..dim).map(|_| 0.5).collect();
        let (indices, _) = index.query(&query, 10, None).unwrap();
        assert_eq!(indices.len(), 10);
    }

    #[test]
    fn test_compute_medoid_single_point() {
        let data = vec![1.0_f32, 2.0, 3.0];
        let medoid = compute_medoid(&data, 1, 3, Dist::SquaredEuclidean);
        assert_eq!(medoid, 0);
    }

    #[test]
    fn test_compute_medoid_cosine() {
        let data = vec![1.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let medoid = compute_medoid(&data, 3, 2, Dist::Cosine);
        // The medoid should be a valid index
        assert!((medoid as usize) < 3);
    }
}
