//! GPU-accelerated CAGRA beam search for query-time nearest neighbour retrieval.
//!
//! One workgroup per query. The query vector is loaded into scalar shared memory,
//! then beam search expands candidates from the CAGRA navigational graph using
//! a linear-probing hash table for visited-node tracking.

#![allow(missing_docs)]

use cubecl::frontend::{Float, Shared};
use cubecl::prelude::*;
use cubecl_utils_rs::prelude::*;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use std::sync::Mutex;

use cubecl::MemoryScope;

use crate::gpu::*;
use crate::utils::rp_forest::{flatten_router, ForestRouter};
use crate::prelude::*;

///////////
// Const //
///////////

/// Beam width (number of active candidates maintained during search)
const BEAM_WIDTH: usize = 16;
/// Maximum beam search iterations before forced termination
const MAX_BEAM_ITERS: usize = 48;
/// Hash table size for visited-node tracking (must be power of 2)
const HASH_SIZE: usize = 2048;
/// Expansion per given iteration. 1 -> one additional neighbour is explored,
/// 2 -> two, etc. pp. Usually something between 1 to 4.
const EXPAND_PER_ITER: usize = 3;

/// Number of random entry points per query
pub const N_ENTRY_POINTS: usize = 8;

////////////
// Params //
////////////

/// Parameters for the CAGRA style GPU beam search
pub struct CagraGpuSearchParams {
    /// Optional width of the beam. If not provided, will default to
    /// `BEAM_WIDTH`
    pub beam_width: Option<usize>,
    /// Optional maximum iterations for the beam search. Good rule of thumb is
    /// 3x beam_width. Will default to `MAX_BEAM_ITERS` if not provided.
    pub max_beam_iters: Option<usize>,
    /// Optional number of entry points. If not provided, will default to
    /// `N_ENTRY_POINTS`.
    pub n_entry_points: Option<usize>,
    /// Number of neighbours to explore per iteration
    pub expand_per_iter: Option<usize>,
    /// Walk the graph on an fp16 copy of the vectors and rescore the head of
    /// the beam in f32. `Some(true)` or `Some(false)` forces it; `None` makes
    /// the copy only while it keeps the device under `HALF_BUDGET_FRACTION`
    /// of its memory budget. Needs `shader-f16` either way.
    pub half_vectors: Option<bool>,
}

impl CagraGpuSearchParams {
    /// Generates a new instance of the search
    ///
    /// ### Params
    ///
    /// * `beam_width` - Beam width for the kNN search
    /// * `max_beam_iters` - Maximum numbers of iterations to do. Rule of thumb
    ///   to be 2 to 3x beam width
    /// * `n_entry_points` - Number of entry points to use in the CAGRA graph.
    /// * `expand_per_iter` - Number of additional neighbours to explore per
    ///   iteration. Usually something between 1 to 4.
    /// * `half_vectors` - Search on an fp16 copy of the vectors. `None` decides
    ///   from the device memory budget.
    ///
    /// ### Returns
    ///
    /// Initialised self
    pub fn new(
        beam_width: Option<usize>,
        max_beam_iters: Option<usize>,
        n_entry_points: Option<usize>,
        expand_per_iter: Option<usize>,
        half_vectors: Option<bool>,
    ) -> Self {
        Self {
            beam_width,
            max_beam_iters,
            n_entry_points,
            expand_per_iter,
            half_vectors,
        }
    }

    /// Pull out the needed values for the beam search
    ///
    /// ### Returns
    ///
    /// Tuple of `(width, iters, n_entry, expand)`
    pub fn get_vals(&self) -> (usize, usize, usize, usize) {
        let width = self.beam_width.unwrap_or(BEAM_WIDTH);
        let iters = self.max_beam_iters.unwrap_or(MAX_BEAM_ITERS);
        let n_entry = self.n_entry_points.unwrap_or(N_ENTRY_POINTS);
        let expand = self.expand_per_iter.unwrap_or(EXPAND_PER_ITER);

        (width, iters, n_entry, expand)
    }

    /// Get the number of entry points
    ///
    /// ### Returns
    ///
    /// n_entry
    pub fn get_n_entry(&self) -> usize {
        self.n_entry_points.unwrap_or(N_ENTRY_POINTS)
    }

    /// Create params with the beam scaled to the requested `k`.
    ///
    /// ### Params
    ///
    /// * `k_out` - Number of neighbours to return per query
    ///
    /// ### Returns
    ///
    /// Params with beam width and iterations scaled appropriately
    pub fn from_k(k_out: usize) -> Self {
        let beam_width = k_out.max(BEAM_WIDTH) * 2;
        let max_beam_iters = beam_width * 3;
        Self {
            beam_width: Some(beam_width),
            max_beam_iters: Some(max_beam_iters),
            n_entry_points: None,
            expand_per_iter: None,
            half_vectors: None,
        }
    }
}

/// Default implementation for CagraGpuSearchParams
impl Default for CagraGpuSearchParams {
    fn default() -> Self {
        Self::new(None, None, None, None, None)
    }
}

/////////////////
// Beam search //
/////////////////

/// CAGRA beam search kernel. One workgroup per query.
///
/// Thread 0 manages the sorted candidate queue and the linear-probing hash
/// table for visited-node deduplication. All threads cooperate on loading
/// the query vector into scalar shared memory and computing distances to
/// the candidate's graph neighbours.
///
/// ### Params
///
/// * `vectors` - Database vectors `[n_nodes, dim/N]` as `Vector<F, N>`
/// * `graph` - CAGRA navigational graph `[n_nodes, k_graph]` of neighbour IDs
/// * `queries` - Query vectors `[n_queries, dim/N]` as `Vector<F, N>`
/// * `entry_points` - Initial seed nodes `[n_queries, n_entry]`
/// * `out_indices` - Output neighbour indices `[n_queries, k_out]`
/// * `out_dists` - Output neighbour distances `[n_queries, k_out]`
/// * `out_iters` - Number of beam iterations actually used per query
///   `[n_queries]`
/// * `n_nodes` - Total number of nodes in the graph
/// * `k_out` - Number of neighbours to return per query
/// * `k_graph` - Degree of the navigational graph (comptime)
/// * `use_cosine` - Whether to compute cosine distance, `1 - dot` on
///   unit-normalised vectors and queries (comptime)
/// * `dim_lines` - Number of `Vector<F, N>` elements per vector row (comptime)
/// * `beam_width` - Number of active candidates maintained during search
///   (comptime)
/// * `hash_size` - Hash table capacity for visited tracking (comptime, must be
///   power of 2)
/// * `max_iters` - Maximum beam iterations before forced termination (comptime)
/// * `n_entry` - Number of entry points per query (comptime)
///
/// ### Grid mapping
///
/// * One Cube per query: `q_idx = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X`
#[cube(launch_unchecked)]
pub fn cagra_beam_search<F: Float, N: Size>(
    vectors: &Tensor<Vector<F, N>>,
    graph: &Tensor<u32>,
    queries: &Tensor<Vector<F, N>>,
    entry_points: &Tensor<u32>,
    out_indices: &mut Tensor<u32>,
    out_dists: &mut Tensor<F>,
    out_iters: &mut Tensor<u32>,
    n_nodes: u32,
    k_out: u32,
    #[comptime] k_graph: usize,
    #[comptime] use_cosine: bool,
    #[comptime] dim_lines: usize,
    #[comptime] beam_width: usize,
    #[comptime] hash_size: usize,
    #[comptime] max_iters: usize,
    #[comptime] n_entry: usize,
    #[comptime] expand_per_iter: usize,
) {
    let q_idx = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let n_queries = out_indices.shape(0usize) as u32;
    if q_idx >= n_queries {
        terminate!();
    }

    let lanes = LINE_SIZE;
    let tx = UNIT_POS_X;
    let dim_scalars = dim_lines * lanes;
    // cubecl 0.11: a comptime cast inside a short-circuit `while` condition fails
    // IR verification ("not dominated by definition"), so it is hoisted here.
    let hash_cap = hash_size as u32;
    let hash_mask = hash_cap - 1u32;
    let sentinel = 0x7FFFFFFFu32;
    let f_max = F::new(999999999.0_f32);
    let bw = beam_width as u32;
    let bw_last = beam_width - 1usize;
    let total_slots = k_graph * expand_per_iter;
    let expand_u32 = expand_per_iter as u32;

    // shared memory set up
    let mut sq_vec = Shared::<[F]>::new_slice(dim_scalars);
    let mut s_cand_dist = Shared::<[F]>::new_slice(beam_width);
    let mut s_cand_idx = Shared::<[u32]>::new_slice(beam_width);
    let mut s_cand_expanded = Shared::<[u32]>::new_slice(beam_width);
    let mut s_hash = Shared::<[u32]>::new_slice(hash_size);
    let mut s_nbr_idx = Shared::<[u32]>::new_slice(total_slots);
    let mut s_nbr_dist = Shared::<[F]>::new_slice(total_slots);
    let mut s_active_flag = Shared::<[u32]>::new_slice(1usize);
    let mut s_num_cands = Shared::<[u32]>::new_slice(1usize);
    let mut s_hash_count = Shared::<[u32]>::new_slice(1usize);

    let q_line_offset = q_idx as usize * dim_lines;
    let mut il = tx as usize;
    while il < dim_scalars {
        let line_idx = il / lanes;
        let lane = il % lanes;
        let line_val = queries[q_line_offset + line_idx];
        sq_vec[il] = line_val.extract_dynamic(lane);
        il += WORKGROUP_SIZE_X as usize;
    }

    let mut ih = tx as usize;
    while ih < hash_size {
        s_hash[ih] = sentinel;
        ih += WORKGROUP_SIZE_X as usize;
    }
    let mut ic = tx as usize;
    while ic < beam_width {
        s_cand_dist[ic] = f_max;
        s_cand_idx[ic] = sentinel;
        s_cand_expanded[ic] = 0u32;
        ic += WORKGROUP_SIZE_X as usize;
    }

    sync_cube();

    if tx == 0u32 {
        let entry_base = q_idx as usize * n_entry;
        let mut num_cands = 0u32;

        let mut e = 0usize;
        while e < n_entry {
            let node_id = entry_points[entry_base + e];
            if node_id < n_nodes {
                let mut hs = node_id & hash_mask;
                let mut ha = 0u32;
                let mut hd = false;
                let mut is_new = false;
                while !hd && ha < hash_cap {
                    let ex = s_hash[hs as usize];
                    if ex == sentinel {
                        s_hash[hs as usize] = node_id;
                        is_new = true;
                        hd = true;
                    } else if ex == node_id {
                        hd = true;
                    } else {
                        hs = (hs + 1u32) & hash_mask;
                        ha += 1u32;
                    }
                }

                if is_new {
                    let mut sum = F::new(0.0_f32);
                    for li in 0..dim_lines {
                        let lv = vectors[node_id as usize * dim_lines + li];
                        let s_off = li * lanes;
                        if use_cosine {
                            #[unroll]
                            for lane in 0..lanes {
                                sum += sq_vec[s_off + lane] * lv.extract(lane);
                            }
                        } else {
                            #[unroll]
                            for lane in 0..lanes {
                                let d = sq_vec[s_off + lane] - lv.extract(lane);
                                sum += d * d;
                            }
                        }
                    }
                    let dist = if use_cosine {
                        F::new(1.0_f32) - sum
                    } else {
                        sum
                    };

                    let mut insert_pos = num_cands;
                    let mut ip = 0u32;
                    while ip < num_cands {
                        if dist < s_cand_dist[ip as usize] && insert_pos == num_cands {
                            insert_pos = ip;
                        }
                        ip += 1u32;
                    }
                    if insert_pos < num_cands {
                        let mut sh = num_cands;
                        while sh > insert_pos {
                            s_cand_dist[sh as usize] = s_cand_dist[(sh - 1u32) as usize];
                            s_cand_idx[sh as usize] = s_cand_idx[(sh - 1u32) as usize];
                            s_cand_expanded[sh as usize] = 0u32;
                            sh -= 1u32;
                        }
                    }
                    s_cand_dist[insert_pos as usize] = dist;
                    s_cand_idx[insert_pos as usize] = node_id;
                    s_cand_expanded[insert_pos as usize] = 0u32;
                    num_cands += 1u32;
                }
            }
            e += 1usize;
        }
        s_num_cands[0usize] = num_cands;
        // Every entry that went in was new, so the beam and the table agree.
        s_hash_count[0usize] = num_cands;
    }

    sync_cube();

    // Forget the table before this iteration's inserts could push it past
    // three quarters full. Linear probing degrades sharply above that, and a
    // full table drops every new neighbour, which caps the search at
    // `hash_size` visited nodes whatever the beam width. Re-inserting the beam
    // keeps its members deduplicated; any other node seen again is worse than
    // the beam's worst (the worst only ever improves), so the merge skips it.
    let reset_at = (hash_size * 3 / 4) as u32;
    let total_slots_u32 = total_slots as u32;

    let max_iter_u32 = max_iters as u32;
    let mut iter = 0u32;
    let mut last_iter = 0u32;
    while iter < max_iter_u32 {
        if tx == 0u32 {
            last_iter = iter;
            s_active_flag[0usize] = sentinel;
            let nc = s_num_cands[0usize];
            let mut active_count = 0u32;
            let mut hash_count = s_hash_count[0usize];

            if hash_count + total_slots_u32 > reset_at {
                let mut hr = 0usize;
                while hr < hash_size {
                    s_hash[hr] = sentinel;
                    hr += 1usize;
                }
                hash_count = 0u32;
                let mut bi = 0u32;
                while bi < nc {
                    let node = s_cand_idx[bi as usize];
                    let mut hs = node & hash_mask;
                    let mut ha = 0u32;
                    let mut placed = false;
                    // Bounded like every other probe: a planner-shrunk table
                    // can be smaller than the beam on a small device.
                    while !placed && ha < hash_cap {
                        if s_hash[hs as usize] == sentinel {
                            s_hash[hs as usize] = node;
                            placed = true;
                        } else {
                            hs = (hs + 1u32) & hash_mask;
                            ha += 1u32;
                        }
                    }
                    hash_count += 1u32;
                    bi += 1u32;
                }
            }

            // Claim up to P unexpanded candidates in beam order (ascending dist).
            let mut fc = 0u32;
            while fc < nc && active_count < expand_u32 {
                if s_cand_expanded[fc as usize] == 0u32 {
                    let active = s_cand_idx[fc as usize];
                    s_cand_expanded[fc as usize] = 1u32;

                    let gb = active as usize * k_graph;
                    let slot_base = active_count as usize * k_graph;
                    let mut j = 0usize;
                    while j < k_graph {
                        let nbr = graph[gb + j];
                        if nbr < n_nodes && nbr != sentinel {
                            let mut hs = nbr & hash_mask;
                            let mut ha = 0u32;
                            let mut hd = false;
                            let mut is_new = false;
                            while !hd && ha < hash_cap {
                                let ex = s_hash[hs as usize];
                                if ex == sentinel {
                                    s_hash[hs as usize] = nbr;
                                    is_new = true;
                                    hd = true;
                                } else if ex == nbr {
                                    hd = true;
                                } else {
                                    hs = (hs + 1u32) & hash_mask;
                                    ha += 1u32;
                                }
                            }
                            if is_new {
                                s_nbr_idx[slot_base + j] = nbr;
                                hash_count += 1u32;
                            } else {
                                s_nbr_idx[slot_base + j] = sentinel;
                            }
                        } else {
                            s_nbr_idx[slot_base + j] = sentinel;
                        }
                        j += 1usize;
                    }
                    active_count += 1u32;
                }
                fc += 1u32;
            }

            s_hash_count[0usize] = hash_count;
            let claimed = active_count;

            // Pad remaining expansion slots with sentinels.
            while active_count < expand_u32 {
                let slot_base = active_count as usize * k_graph;
                let mut j = 0usize;
                while j < k_graph {
                    s_nbr_idx[slot_base + j] = sentinel;
                    j += 1usize;
                }
                active_count += 1u32;
            }

            // Stop once every beam entry has been expanded. A claimed node
            // whose neighbours were all seen already is not a reason to stop:
            // unexpanded entries further down the beam may still lead
            // somewhere.
            if claimed > 0u32 {
                s_active_flag[0usize] = 0u32;
            } else {
                s_active_flag[0usize] = sentinel;
            }
        }

        sync_cube();

        let flag = s_active_flag[0usize];
        if flag == sentinel {
            iter = max_iter_u32;
        }

        if flag != sentinel {
            let mut ms = tx as usize;
            while ms < total_slots {
                let nbr = s_nbr_idx[ms];
                if nbr != sentinel {
                    let mut sum = F::new(0.0_f32);
                    for li in 0..dim_lines {
                        let lv = vectors[nbr as usize * dim_lines + li];
                        let s_off = li * lanes;
                        if use_cosine {
                            #[unroll]
                            for lane in 0..lanes {
                                sum += sq_vec[s_off + lane] * lv.extract(lane);
                            }
                        } else {
                            #[unroll]
                            for lane in 0..lanes {
                                let d = sq_vec[s_off + lane] - lv.extract(lane);
                                sum += d * d;
                            }
                        }
                    }
                    let dist = if use_cosine {
                        F::new(1.0_f32) - sum
                    } else {
                        sum
                    };
                    s_nbr_dist[ms] = dist;
                } else {
                    s_nbr_dist[ms] = f_max;
                }
                ms += WORKGROUP_SIZE_X as usize;
            }
        }

        sync_cube();

        if tx == 0u32 && flag != sentinel {
            let mut nc = s_num_cands[0usize];

            let mut j = 0usize;
            while j < total_slots {
                if s_nbr_idx[j] != sentinel {
                    let dist = s_nbr_dist[j];
                    let nbr = s_nbr_idx[j];

                    let worst = s_cand_dist[bw_last];
                    let mut skip = false;
                    if nc >= bw && dist >= worst {
                        skip = true;
                    }

                    if !skip {
                        let mut slen = nc;
                        if slen > bw {
                            slen = bw;
                        }

                        let mut insert_pos = slen;
                        let mut ip = 0u32;
                        while ip < slen {
                            if dist < s_cand_dist[ip as usize] && insert_pos == slen {
                                insert_pos = ip;
                            }
                            ip += 1u32;
                        }

                        let mut do_insert = true;
                        if insert_pos >= bw {
                            do_insert = false;
                        }

                        if do_insert {
                            let mut shift_end = nc;
                            if nc >= bw {
                                shift_end = bw;
                                shift_end -= 1u32;
                            }
                            if shift_end > insert_pos {
                                let mut sh = shift_end;
                                while sh > insert_pos {
                                    s_cand_dist[sh as usize] = s_cand_dist[(sh - 1u32) as usize];
                                    s_cand_idx[sh as usize] = s_cand_idx[(sh - 1u32) as usize];
                                    s_cand_expanded[sh as usize] =
                                        s_cand_expanded[(sh - 1u32) as usize];
                                    sh -= 1u32;
                                }
                            }

                            s_cand_dist[insert_pos as usize] = dist;
                            s_cand_idx[insert_pos as usize] = nbr;
                            s_cand_expanded[insert_pos as usize] = 0u32;

                            if nc < bw {
                                nc += 1u32;
                            }
                        }
                    }
                }
                j += 1usize;
            }
            s_num_cands[0usize] = nc;
        }

        iter += 1u32;
    }

    if tx == 0u32 {
        out_iters[q_idx as usize] = last_iter;
    }

    sync_cube();

    let num_cands = s_num_cands[0usize];
    let out_base = q_idx * k_out;
    let mut wr = tx;
    while wr < k_out {
        if wr < num_cands {
            out_indices[(out_base + wr) as usize] = s_cand_idx[wr as usize];
            out_dists[(out_base + wr) as usize] = s_cand_dist[wr as usize];
        } else {
            out_indices[(out_base + wr) as usize] = sentinel;
            out_dists[(out_base + wr) as usize] = f_max;
        }
        wr += WORKGROUP_SIZE_X;
    }
}

/////////////////////////////
// Plane-wide beam search  //
/////////////////////////////

/// Whether [`cagra_search_batch_gpu`] runs the plane kernel, which is the
/// one that can route on the device.
///
/// ### Params
///
/// * `limits` - Device limits
///
/// ### Returns
///
/// `true` when a cube of `WORKGROUP_SIZE_X` is exactly one plane
pub fn plane_search_available(limits: &GpuLimits) -> bool {
    plane_uniform(WORKGROUP_SIZE_X, limits)
}

/// A forest router resident on the device, for the plane kernel's descent.
pub struct RouterGpu<T: CubeclFloat> {
    /// `[n_trees * depth, dim_padded]` projections
    proj: GpuTensor<T>,
    /// Partition medians per tree, level `l` partition `p` at `2^l - 1 + p`
    med: GpuTensor<T>,
    /// Leaf offsets per tree
    offsets: GpuTensor<u32>,
    /// Leaf members
    ids: GpuTensor<u32>,
    /// Trees
    n_trees: usize,
    /// Levels per tree
    depth: usize,
}

impl<T: CubeclFloat + AnnSearchFloat> RouterGpu<T> {
    /// Upload a router.
    ///
    /// ### Params
    ///
    /// * `router` - Router over the searched vectors (unit rows under Cosine)
    /// * `dim` - Unpadded dimensionality
    /// * `client` - Device client
    ///
    /// ### Returns
    ///
    /// The resident router, `None` when it has no levels to descend
    pub fn new(
        router: &ForestRouter<T>,
        dim: usize,
        client: &Client,
    ) -> Result<Option<Self>, AnnSearchErrors> {
        let dim_padded = dim.next_multiple_of(LINE_SIZE);
        let f = flatten_router(router, dim_padded);
        if f.n_trees == 0 || f.depth == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            proj: GpuTensor::from_slice(&f.proj, vec![f.n_trees * f.depth, dim_padded], client)?,
            med: GpuTensor::from_slice(&f.med, vec![f.med.len()], client)?,
            offsets: GpuTensor::from_slice(&f.offsets, vec![f.offsets.len()], client)?,
            ids: GpuTensor::from_slice(&f.ids, vec![f.ids.len()], client)?,
            n_trees: f.n_trees,
            depth: f.depth,
        }))
    }

    /// One-element stand-ins for an unrouted launch.
    fn placeholder(client: &Client) -> Result<Self, AnnSearchErrors> {
        Ok(Self {
            proj: GpuTensor::from_slice(&[T::zero(); LINE_SIZE], vec![1, LINE_SIZE], client)?,
            med: GpuTensor::from_slice(&[T::zero()], vec![1], client)?,
            offsets: GpuTensor::from_slice(&[0u32], vec![1], client)?,
            ids: GpuTensor::from_slice(&[0u32], vec![1], client)?,
            n_trees: 0,
            depth: 0,
        })
    }
}

/// Visited table size of the plane kernel on narrow and wide rows
const PLANE_HASH_SIZE: usize = 512;

/// Lanes per neighbour of mid-width rows (dim 68 to 256)
const PLANE_LPN_MID: usize = 4;

/// Visited table size of the plane kernel on mid-width rows, which want the
/// larger footprint anyway (see [`PLANE_MID_MIN_SMEM_BYTES`])
const PLANE_MID_HASH_SIZE: usize = 2048;

/// Shared bytes the plane kernel reserves per query on mid-width rows. The
/// search is gather-bound, and on those rows fewer resident queries per core
/// ran faster at the same number of distances; on narrow and wide rows more
/// queries won, so they get no reserve. Same rule as the MLX search.
const PLANE_MID_MIN_SMEM_BYTES: usize = 11 * 1024;

/// Floor on the beam slots the plane kernel rescores from f32 after an fp16
/// walk.
const PLANE_RERANK_MIN: usize = 32;

/// Shared memory of [`cagra_beam_search_plane`] without its occupancy
/// reserve: staged query, visited table, candidate list, parents and the
/// merge staging.
///
/// ### Params
///
/// * `dim_padded` - Padded dimensionality
/// * `total_slots` - Neighbour slots per iteration, `degree * expand`
/// * `expand` - Parents per iteration
/// * `hash_size` - Visited table entries
/// * `elem_bytes` - Bytes per float
///
/// ### Returns
///
/// Bytes
pub fn plane_smem_bytes(
    dim_padded: usize,
    total_slots: usize,
    expand: usize,
    hash_size: usize,
    elem_bytes: usize,
) -> usize {
    dim_padded * elem_bytes
        + hash_size * 4
        + total_slots.max(32) * 4
        + expand * 4
        + 32 * (elem_bytes + 4)
}

/// Lanes that cooperate on one neighbour's distance, by padded row width in
/// lines. Narrow rows keep one lane per neighbour; wider ones split the row
/// so one lane does not walk hundreds of serial loads. Same split as the MLX
/// search.
///
/// ### Params
///
/// * `dim_lines` - Padded row width in `LINE_SIZE` lines
///
/// ### Returns
///
/// 1, 4 or 8
pub fn plane_lanes_per_neighbour(dim_lines: usize) -> usize {
    match dim_lines {
        d if d <= 16 => 1,
        d if d <= 64 => 4,
        _ => 8,
    }
}

/// Visited-set insert into the shared linear-probing table. Safe for every
/// lane at once: slots are claimed by compare-exchange.
///
/// ### Returns
///
/// 1 if this call inserted `id`, 0 if it was already there or the table is
/// full
#[cube]
fn plane_hash_insert(vis: &Shared<[Atomic<u32>]>, id: u32, #[comptime] hash_size: usize) -> u32 {
    let sentinel = 0x7FFFFFFFu32;
    let mask = comptime!((hash_size - 1) as u32);
    let cap = comptime!(hash_size as u32);
    let mut hs = id & mask;
    let mut probes = 0u32;
    let mut inserted = 0u32;
    loop {
        let old = vis[hs as usize].compare_exchange_weak(sentinel, id);
        if old == sentinel {
            inserted = 1u32;
            break;
        }
        if old == id {
            break;
        }
        hs = (hs + 1u32) & mask;
        probes += 1u32;
        if probes >= cap {
            break;
        }
    }
    inserted
}

/// Insert one plane-uniform `(d, id)` into the register beam: slot
/// `b * 32 + lane` lives in lane `lane`, row `b`, ascending. The rank comes
/// from a plane sum, then every row shifts up by one slot from the rank on,
/// the carry into lane 0 coming from lane 31 of the row below.
#[cube]
#[allow(clippy::too_many_arguments)]
fn plane_beam_insert<F: Float>(
    bd: &mut Array<F>,
    bi: &mut Array<u32>,
    bx: &mut Array<u32>,
    d: F,
    id: u32,
    lane: u32,
    #[comptime] bpl: usize,
    #[comptime] bw: usize,
) {
    let sentinel = 0x7FFFFFFFu32;
    let f_max = F::new(3.0e38_f32);
    let worst = plane_shuffle(bd[bpl - 1], comptime!(((bw - 1) % 32) as u32));
    if d < worst {
        let mut cnt = 0u32;
        #[unroll]
        for b in 0..bpl {
            if bd[b] <= d {
                cnt += 1u32;
            }
        }
        let pos = plane_sum(cnt);
        #[unroll]
        for bb in 0..bpl {
            let b = comptime!(bpl - 1 - bb);
            let mut ud = plane_shuffle_up(bd[b], 1u32);
            let mut ui = plane_shuffle_up(bi[b], 1u32);
            let mut ux = plane_shuffle_up(bx[b], 1u32);
            if comptime!(b > 0) {
                let cd = plane_shuffle(bd[comptime!(b - 1)], 31u32);
                let ci = plane_shuffle(bi[comptime!(b - 1)], 31u32);
                let cx = plane_shuffle(bx[comptime!(b - 1)], 31u32);
                if lane == 0u32 {
                    ud = cd;
                    ui = ci;
                    ux = cx;
                }
            }
            let slot = comptime!((b * 32) as u32) + lane;
            if slot > pos {
                bd[b] = ud;
                bi[b] = ui;
                bx[b] = ux;
            }
            if slot == pos {
                bd[b] = d;
                bi[b] = id;
                bx[b] = 0u32;
            }
            if slot >= comptime!(bw as u32) {
                bd[b] = f_max;
                bi[b] = sentinel;
                bx[b] = 1u32;
            }
        }
    }
}

/// Merge every flagged lane's `(d, id)` into the beam in lane order, staged
/// through shared memory so the inserts read plane-uniform values.
#[cube]
#[allow(clippy::too_many_arguments)]
fn plane_merge_flagged<F: Float>(
    bd: &mut Array<F>,
    bi: &mut Array<u32>,
    bx: &mut Array<u32>,
    s_md: &mut Shared<[F]>,
    s_mi: &mut Shared<[u32]>,
    ok: u32,
    d: F,
    id: u32,
    lane: u32,
    #[comptime] bpl: usize,
    #[comptime] bw: usize,
) {
    let rank = plane_exclusive_sum(ok);
    let cnt = plane_sum(ok);
    if ok == 1u32 {
        s_md[rank as usize] = d;
        s_mi[rank as usize] = id;
    }
    sync_cube();
    let mut r = 0u32;
    while r < cnt {
        plane_beam_insert::<F>(bd, bi, bx, s_md[r as usize], s_mi[r as usize], lane, bpl, bw);
        r += 1u32;
    }
    sync_cube();
}

/// Distance from the staged query to `node`, `lpn` lanes per row: lane `sub`
/// takes lines `sub, sub + lpn, ...`, then a shuffle-xor tree sums within the
/// group. Every lane of the plane must call it.
#[cube]
#[allow(clippy::too_many_arguments)]
fn plane_coop_dist<F: Float, S: Float, N: Size>(
    vectors: &Tensor<Vector<S, N>>,
    sq: &Shared<[F]>,
    valid: u32,
    node: u32,
    sub: u32,
    #[comptime] dim_lines: usize,
    #[comptime] lpn: usize,
    #[comptime] lpn_log2: usize,
    #[comptime] use_cosine: bool,
) -> F {
    let lanes = LINE_SIZE;
    let mut acc = F::new(0.0_f32);
    if valid == 1u32 {
        let base = node as usize * dim_lines;
        let mut li = sub as usize;
        while li < dim_lines {
            let lv = vectors[base + li];
            let s_off = li * lanes;
            #[unroll]
            for l in 0..lanes {
                let x = F::cast_from(lv.extract(l));
                if use_cosine {
                    acc += sq[s_off + l] * x;
                } else {
                    let df = sq[s_off + l] - x;
                    acc += df * df;
                }
            }
            li += lpn;
        }
    }
    #[unroll]
    for s in 0..lpn_log2 {
        acc += plane_shuffle_xor(acc, comptime!((lpn >> (s + 1)) as u32));
    }
    if use_cosine {
        acc = F::new(1.0_f32) - acc;
    }
    acc
}

/// Whole-row distance of one node to the staged query, on one lane.
#[cube]
fn row_dist<F: Float, S: Float, N: Size>(
    vectors: &Tensor<Vector<S, N>>,
    sq: &Shared<[F]>,
    id: u32,
    #[comptime] dim_lines: usize,
    #[comptime] use_cosine: bool,
) -> F {
    let lanes = LINE_SIZE;
    let mut acc = F::new(0.0_f32);
    let base = id as usize * dim_lines;
    for li in 0..dim_lines {
        let lv = vectors[base + li];
        #[unroll]
        for l in 0..lanes {
            let x = F::cast_from(lv.extract(l));
            if use_cosine {
                acc += sq[li * lanes + l] * x;
            } else {
                let df = sq[li * lanes + l] - x;
                acc += df * df;
            }
        }
    }
    let mut d = acc;
    if use_cosine {
        d = F::new(1.0_f32) - acc;
    }
    d
}

/// CAGRA beam search with one plane (32 lanes) per query and no serial
/// section, the cubecl port of the MLX kernel in `mlx::cagra_mlx`. The beam
/// lives in registers, sorted, slot `b * 32 + lane` in lane `lane`; the
/// visited set is a shared linear-probing table written by compare-exchange.
/// Each iteration claims the `expand_per_iter` best unexpanded entries,
/// compacts their unvisited neighbours, scores them `lpn` lanes per row and
/// merges the improvers. Same stopping rule and table reset as
/// [`cagra_beam_search`].
///
/// With `r_trees > 0` the query also descends each router tree greedily to
/// one leaf (right when its projection is above the partition median) and
/// every leaf member goes into the beam like an entry.
///
/// The walk reads `vectors`, whose element type `S` may be fp16 while the
/// query stays `F`. With `rerank > 0` the first `rerank` beam slots are
/// rescored from the `F` copy `exact` at the end and ranked again, so the
/// returned distances and their order are exact.
///
/// Needs a cube that is exactly one plane: dispatch only when
/// `plane_uniform(WORKGROUP_SIZE_X, ..)` holds.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn cagra_beam_search_plane<F: Float, S: Float, N: Size>(
    vectors: &Tensor<Vector<S, N>>,
    exact: &Tensor<Vector<F, N>>,
    graph: &Tensor<u32>,
    queries: &Tensor<Vector<F, N>>,
    entry_points: &Tensor<u32>,
    rproj: &Tensor<Vector<F, N>>,
    rmed: &Tensor<F>,
    loff: &Tensor<u32>,
    lids: &Tensor<u32>,
    out_indices: &mut Tensor<u32>,
    out_dists: &mut Tensor<F>,
    n_nodes: u32,
    k_out: u32,
    max_iters: u32,
    #[comptime] k_graph: usize,
    #[comptime] use_cosine: bool,
    #[comptime] dim_lines: usize,
    #[comptime] beam_width: usize,
    #[comptime] hash_size: usize,
    #[comptime] n_entry: usize,
    #[comptime] expand_per_iter: usize,
    #[comptime] lpn: usize,
    #[comptime] lpn_log2: usize,
    #[comptime] occ_words: usize,
    #[comptime] r_trees: usize,
    #[comptime] r_depth: usize,
    #[comptime] rerank: usize,
) {
    let q_idx = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let n_queries = out_indices.shape(0usize) as u32;
    if q_idx >= n_queries {
        terminate!();
    }

    let lane = UNIT_POS_X;
    let lanes = LINE_SIZE;
    let sentinel = 0x7FFFFFFFu32;
    let f_max = F::new(3.0e38_f32);
    let dim_scalars = comptime!(dim_lines * LINE_SIZE);
    let bpl = comptime!(beam_width.div_ceil(32));
    let total = comptime!(k_graph * expand_per_iter);
    let spl = comptime!(total.div_ceil(32));
    let cand_slots = comptime!(total.max(32));
    let npp = comptime!((32 / lpn) as u32);
    let reset_at = comptime!((hash_size * 3 / 4) as u32);
    let sub = lane % comptime!(lpn as u32);
    let grp = lane / comptime!(lpn as u32);

    // All shared allocations at kernel scope.
    let mut sq = Shared::<[F]>::new_slice(dim_scalars);
    let vis = Shared::<[Atomic<u32>]>::new_slice(hash_size);
    let mut cand = Shared::<[u32]>::new_slice(cand_slots);
    let mut s_par = Shared::<[u32]>::new_slice(expand_per_iter);
    let mut s_md = Shared::<[F]>::new_slice(32usize);
    let mut s_mi = Shared::<[u32]>::new_slice(32usize);
    // Occupancy reserve: only lowers how many queries share a core.
    let mut occ = Shared::<[u32]>::new_slice(occ_words);

    let mut bd = Array::<F>::new(bpl);
    let mut bi = Array::<u32>::new(bpl);
    let mut bx = Array::<u32>::new(bpl);
    #[unroll]
    for b in 0..bpl {
        bd[b] = f_max;
        bi[b] = sentinel;
        bx[b] = 1u32;
    }

    let q_line_offset = q_idx as usize * dim_lines;
    let mut il = lane as usize;
    while il < dim_scalars {
        let line_val = queries[q_line_offset + il / lanes];
        sq[il] = line_val.extract_dynamic(il % lanes);
        il += 32usize;
    }
    let mut ih = lane as usize;
    while ih < hash_size {
        vis[ih].store(sentinel);
        ih += 32usize;
    }
    if comptime!(occ_words > 1) {
        occ[lane as usize % occ_words] = lane;
    }
    sync_cube();

    // Entries: one lane per entry, whole-row distance.
    let entry_base = q_idx as usize * n_entry;
    let mut hcount = 0u32;
    let mut e0 = 0usize;
    while e0 < n_entry {
        let e = e0 + lane as usize;
        let mut ok = 0u32;
        let mut id = 0x7FFFFFFFu32;
        let mut d = F::new(3.0e38_f32);
        if e < n_entry {
            id = entry_points[entry_base + e];
            if id < n_nodes {
                ok = plane_hash_insert(&vis, id, hash_size);
            }
        }
        if ok == 1u32 {
            d = row_dist::<F, S, N>(vectors, &sq, id, dim_lines, use_cosine);
        }
        hcount += plane_sum(ok);
        plane_merge_flagged::<F>(
            &mut bd, &mut bi, &mut bx, &mut s_md, &mut s_mi, ok, d, id, lane, bpl, beam_width,
        );
        e0 += 32usize;
    }

    // Router: descend each tree greedily to one leaf, then every member not
    // seen yet goes into the beam like an entry.
    if comptime!(r_trees > 0) {
        let npart = comptime!(1usize << r_depth);
        for t in 0..r_trees {
            let mut pid = 0usize;
            for lv in 0..r_depth {
                let pbase = (t * r_depth + lv) * dim_lines;
                let mut a = F::new(0.0_f32);
                let mut ip = lane as usize;
                while ip < dim_scalars {
                    let pl = rproj[pbase + ip / lanes];
                    a += sq[ip] * pl.extract_dynamic(ip % lanes);
                    ip += 32usize;
                }
                a = plane_sum(a);
                let med = rmed[t * (npart - 1) + (1usize << lv) - 1 + pid];
                let mut right = 0usize;
                if a > med {
                    right = 1usize;
                }
                pid = 2 * pid + right;
            }
            let lo = loff[t * (npart + 1) + pid];
            let hi = loff[t * (npart + 1) + pid + 1];
            // 32 members at a time: claim the unseen ones, compact them, then
            // score them `lpn` lanes per row like the expansion does.
            let mut c0 = lo;
            while c0 < hi {
                let c = c0 + lane;
                let mut nw = 0u32;
                let mut id = 0x7FFFFFFFu32;
                if c < hi {
                    id = lids[c as usize];
                    if id < n_nodes {
                        nw = plane_hash_insert(&vis, id, hash_size);
                    }
                }
                let rank = plane_exclusive_sum(nw);
                if nw == 1u32 {
                    cand[rank as usize] = id;
                }
                let nc = plane_sum(nw);
                hcount += nc;
                sync_cube();
                let mut sc0 = 0u32;
                while sc0 < nc {
                    let sc = sc0 + grp;
                    let mut valid = 0u32;
                    let mut sid = 0u32;
                    if sc < nc {
                        valid = 1u32;
                        sid = cand[sc as usize];
                    }
                    let d = plane_coop_dist::<F, S, N>(
                        vectors, &sq, valid, sid, sub, dim_lines, lpn, lpn_log2, use_cosine,
                    );
                    let mut ok = 0u32;
                    if valid == 1u32 && sub == 0u32 {
                        ok = 1u32;
                    }
                    plane_merge_flagged::<F>(
                        &mut bd, &mut bi, &mut bx, &mut s_md, &mut s_mi, ok, d, sid, lane, bpl,
                        beam_width,
                    );
                    sc0 += npp;
                }
                sync_cube();
                c0 += 32u32;
            }
        }
    }

    let mut it = 0u32;
    loop {
        if it >= max_iters {
            break;
        }
        if hcount + comptime!(total as u32) > reset_at {
            let mut ic = lane as usize;
            while ic < hash_size {
                vis[ic].store(sentinel);
                ic += 32usize;
            }
            sync_cube();
            let mut kept = 0u32;
            #[unroll]
            for b in 0..bpl {
                if bi[b] != sentinel {
                    plane_hash_insert(&vis, bi[b], hash_size);
                    kept += 1u32;
                }
            }
            hcount = plane_sum(kept);
        }

        // Claim up to `expand_per_iter` unexpanded entries in beam order.
        let mut claimed = 0u32;
        #[unroll]
        for b in 0..bpl {
            let mut unexp = 0u32;
            if bx[b] == 0u32 {
                unexp = 1u32;
            }
            let rank = claimed + plane_exclusive_sum(unexp);
            if unexp == 1u32 && rank < comptime!(expand_per_iter as u32) {
                s_par[rank as usize] = bi[b];
                bx[b] = 1u32;
            }
            claimed += plane_sum(unexp);
        }
        if claimed > comptime!(expand_per_iter as u32) {
            claimed = comptime!(expand_per_iter as u32);
        }
        if claimed == 0u32 {
            break;
        }
        sync_cube();

        // Compact the unvisited neighbours in slot order.
        let mut ncand = 0u32;
        #[unroll]
        for r in 0..spl {
            let s = comptime!((r * 32) as u32) + lane;
            let p = s / comptime!(k_graph as u32);
            let mut nw = 0u32;
            let mut nbr = 0x7FFFFFFFu32;
            if p < claimed {
                let slot = (s - p * comptime!(k_graph as u32)) as usize;
                nbr = graph[s_par[p as usize] as usize * k_graph + slot];
                if nbr < n_nodes {
                    nw = plane_hash_insert(&vis, nbr, hash_size);
                }
            }
            let rank = ncand + plane_exclusive_sum(nw);
            if nw == 1u32 {
                cand[rank as usize] = nbr;
            }
            ncand += plane_sum(nw);
        }
        hcount += ncand;
        sync_cube();

        // Score `npp` candidates per pass and merge the improvers.
        let mut sc0 = 0u32;
        while sc0 < ncand {
            let sc = sc0 + grp;
            let mut valid = 0u32;
            let mut sid = 0u32;
            if sc < ncand {
                valid = 1u32;
                sid = cand[sc as usize];
            }
            let d = plane_coop_dist::<F, S, N>(
                vectors, &sq, valid, sid, sub, dim_lines, lpn, lpn_log2, use_cosine,
            );
            let worst = plane_shuffle(bd[bpl - 1], comptime!(((beam_width - 1) % 32) as u32));
            let mut ok = 0u32;
            if valid == 1u32 && sub == 0u32 && d < worst {
                ok = 1u32;
            }
            plane_merge_flagged::<F>(
                &mut bd, &mut bi, &mut bx, &mut s_md, &mut s_mi, ok, d, sid, lane, bpl,
                beam_width,
            );
            sc0 += npp;
        }
        it += 1u32;
    }

    let out_base = q_idx as usize * k_out as usize;
    if comptime!(rerank > 0) {
        // Exact rescoring of the first `rerank` slots from `exact`, the rest
        // pushed to the back, then a rank by (distance, slot) so the write
        // needs no sort.
        #[unroll]
        for b in 0..bpl {
            let mut nd = f_max;
            let mut j = 0u32;
            while j < npp {
                let src = j * npp + grp;
                let id = plane_shuffle(bi[b], src);
                let mut ok = 0u32;
                if comptime!((b * 32) as u32) + src < comptime!(rerank as u32) && id != sentinel {
                    ok = 1u32;
                }
                let mut a = plane_coop_dist::<F, F, N>(
                    exact, &sq, ok, id, sub, dim_lines, lpn, lpn_log2, use_cosine,
                );
                if ok == 0u32 {
                    a = f_max;
                }
                let got = plane_shuffle(a, (lane % npp) * comptime!(lpn as u32));
                if lane / npp == j {
                    nd = got;
                }
                j += 1u32;
            }
            bd[b] = nd;
        }
        let mut rk = Array::<u32>::new(bpl);
        #[unroll]
        for b in 0..bpl {
            rk[b] = 0u32;
        }
        #[unroll]
        for b2 in 0..bpl {
            let mut l2 = 0u32;
            while l2 < 32u32 {
                let d2 = plane_shuffle(bd[b2], l2);
                let s2 = comptime!((b2 * 32) as u32) + l2;
                #[unroll]
                for b in 0..bpl {
                    let s1 = comptime!((b * 32) as u32) + lane;
                    let mut before = 0u32;
                    if d2 < bd[b] {
                        before = 1u32;
                    }
                    if d2 == bd[b] && s2 < s1 {
                        before = 1u32;
                    }
                    rk[b] += before;
                }
                l2 += 1u32;
            }
        }
        #[unroll]
        for b in 0..bpl {
            let slot = comptime!((b * 32) as u32) + lane;
            if slot < comptime!(beam_width as u32) && rk[b] < k_out {
                out_indices[out_base + rk[b] as usize] = bi[b];
                out_dists[out_base + rk[b] as usize] = bd[b];
            }
        }
    } else {
        #[unroll]
        for b in 0..bpl {
            let slot = comptime!((b * 32) as u32) + lane;
            if slot < k_out && slot < comptime!(beam_width as u32) {
                out_indices[out_base + slot as usize] = bi[b];
                out_dists[out_base + slot as usize] = bd[b];
            }
        }
    }
    let mut s = comptime!(beam_width as u32) + lane;
    while s < k_out {
        out_indices[out_base + s as usize] = sentinel;
        out_dists[out_base + s as usize] = f_max;
        s += 32u32;
    }
    if comptime!(occ_words > 1) {
        if lane == 0u32 && occ[0usize] == sentinel {
            out_dists[out_base] = f_max;
        }
    }
}

//////////////
// Dispatch //
//////////////

/// With `half_vectors: None`, the fp16 copy is made only if what the client
/// holds plus the copy stays under this share of the device memory budget.
pub const HALF_BUDGET_FRACTION: f64 = 0.8;

/// An index's fp16 copy of its device rows, made on the first search that
/// asks for it.
#[derive(Default)]
pub(crate) enum HalfRows {
    /// Not attempted yet
    #[default]
    Untried,
    /// The device lacks fp16 or a value would overflow it
    Unavailable,
    /// Resident
    Ready(GpuTensor<half::f16>),
}

/// The fp16 copy this search should walk on, making it if needed.
///
/// ### Params
///
/// * `state` - The index's copy, shared across searches
/// * `choice` - `half_vectors` from the search parameters
/// * `rows` - Builds the padded device rows, unit-normalised under cosine;
///   only called when the copy is made
/// * `n` - Rows
/// * `dim_padded` - Padded row length
/// * `client` - GPU compute client
///
/// ### Returns
///
/// The fp16 tensor, or `None` to walk on f32
pub(crate) fn resolve_half_rows<T: CubeclFloat>(
    state: &Mutex<HalfRows>,
    choice: Option<bool>,
    rows: impl FnOnce() -> Vec<T>,
    n: usize,
    dim_padded: usize,
    client: &Client,
) -> Result<Option<GpuTensor<half::f16>>, AnnSearchErrors> {
    if choice == Some(false) {
        return Ok(None);
    }
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    match &*state {
        HalfRows::Ready(h) => return Ok(Some(h.clone())),
        HalfRows::Unavailable => return Ok(None),
        HalfRows::Untried => {}
    }
    if choice.is_none() {
        let extra = (n * dim_padded * size_of::<half::f16>()) as f64;
        if let Some(budget) = client.properties().memory.max_memory() {
            let held = client.memory_report(MemoryScope::Device).usage().bytes_reserved;
            if held as f64 + extra > HALF_BUDGET_FRACTION * budget as f64 {
                return Ok(None);
            }
        }
    }
    let f16_ok = client
        .properties()
        .supports_type(cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16));
    let rows = if f16_ok { rows() } else { Vec::new() };
    let max = half::f16::MAX.to_f32();
    if !f16_ok || !rows.iter().all(|x| x.to_f32().is_some_and(|v| v.abs() <= max)) {
        if choice == Some(true) {
            println!(
                "[WARNING] half_vectors: no fp16 on this device or a value exceeds its range; searching on f32"
            );
        }
        *state = HalfRows::Unavailable;
        return Ok(None);
    }
    let h: Vec<half::f16> = rows
        .iter()
        .map(|x| half::f16::from_f32(x.to_f32().unwrap_or(0.0)))
        .collect();
    let t = GpuTensor::<half::f16>::from_slice(&h, vec![n, dim_padded], client)?;
    *state = HalfRows::Ready(t.clone());
    Ok(Some(t))
}

/// Batch CAGRA beam search on GPU.
///
/// Pads query vectors to the next multiple of LINE_SIZE, uploads them,
/// generates or uses provided entry points, launches one workgroup per
/// query, and downloads results.
///
/// ### Params
///
/// * `queries_flat` - Flattened query vectors [n_queries * dim]
/// * `n_queries` - Number of queries
/// * `dim` - Original (unpadded) query dimensionality
/// * `vectors_gpu` - GPU-resident database vectors [n, dim_padded/LINE_SIZE],
///   unit-normalised under cosine
/// * `vectors_half` - Optional fp16 copy of `vectors_gpu`. When given, the
///   plane kernel walks on it and rescores the head of the beam from
///   `vectors_gpu`; the serial fallback ignores it.
/// * `graph_gpu` - GPU-resident CAGRA navigational graph [n, k_graph]
/// * `n` - Number of vectors in the database
/// * `k_graph` - Degree of the navigational graph
/// * `k_out` - Number of neighbours to return per query
/// * `use_cosine` - Whether to use cosine distance; the queries are
///   unit-normalised here
/// * `seed` - Random seed used when `entry_points` is `None`
/// * `query_params` - Beam search parameters (beam width, max iterations,
///   number of entry points); defaults applied where fields are `None`
/// * `entry_points` - Optional pre-computed entry point IDs
///   `[n_queries * query_params.get_n_entry()]`.
///   If `None`, random entry points are sampled from `[0, n)`.
/// * `client` - GPU compute client
///
/// ### Returns
///
/// `(indices, distances)` per query, sorted by distance ascending.
/// Sentinel entries (unfilled slots) are filtered out.
#[allow(clippy::too_many_arguments)]
pub fn cagra_search_batch_gpu<T>(
    queries_flat: &[T],
    n_queries: usize,
    dim: usize,
    vectors_gpu: &GpuTensor<T>,
    vectors_half: Option<&GpuTensor<half::f16>>,
    graph_gpu: &GpuTensor<u32>,
    n: usize,
    k_graph: usize,
    k_out: usize,
    use_cosine: bool,
    seed: usize,
    query_params: &CagraGpuSearchParams,
    entry_points: Option<&[u32]>,
    routed: Option<(&RouterGpu<T>, u32)>,
    client: &Client,
) -> KnnResult<T>
where
    T: CubeclFloat + AnnSearchFloat,
{
    let limits = GpuLimits::from_client(client);
    let line = LINE_SIZE;
    let dim_padded = dim.next_multiple_of(line);
    let dim_vec = dim_padded / line;

    let (width, iters, n_entry, expand) = query_params.get_vals();
    let use_plane = plane_search_available(&limits);
    let routed = routed.filter(|_| use_plane);
    let n_entry = if routed.is_some() { 1 } else { n_entry };

    // Pad queries
    let mut queries_padded = if dim_padded != dim {
        let mut padded = vec![T::zero(); n_queries * dim_padded];
        for i in 0..n_queries {
            for j in 0..dim {
                padded[i * dim_padded + j] = queries_flat[i * dim + j];
            }
        }
        padded
    } else {
        queries_flat.to_vec()
    };
    if use_cosine {
        normalise_rows(&mut queries_padded, dim_padded);
    }

    let queries_gpu =
        GpuTensor::<T>::from_slice(&queries_padded, vec![n_queries, dim_padded], client)?;

    // Entry points: use provided or fall back to random
    let entry_flat = match (routed, entry_points) {
        (Some((_, medoid)), _) => vec![medoid; n_queries],
        (None, Some(pts)) => {
            assert_eq!(pts.len(), n_queries * n_entry);
            pts.to_vec()
        }
        (None, None) => {
            let mut rng = SmallRng::seed_from_u64(seed as u64);
            (0..n_queries * n_entry)
                .map(|_| rng.random_range(0..n as u32))
                .collect()
        }
    };
    let entry_gpu = GpuTensor::<u32>::from_slice(&entry_flat, vec![n_queries, n_entry], client)?;

    // Output tensors
    let out_idx_gpu = GpuTensor::<u32>::empty(vec![n_queries, k_out], client)?;
    let out_dist_gpu = GpuTensor::<T>::empty(vec![n_queries, k_out], client)?;
    let out_iters_gpu = GpuTensor::<u32>::empty(vec![n_queries], client)?;

    // 2D grid for large query counts
    let (cubes_x, cubes_y) = grid_2d(n_queries as u32, &limits)?;

    // The hash table is the only elastic term in the kernel's shared-memory
    // footprint; it shrinks on a device that cannot hold the preferred size.
    let lpn = plane_lanes_per_neighbour(dim_vec);
    let hash_pref = if !use_plane {
        HASH_SIZE
    } else {
        let base = if lpn == PLANE_LPN_MID {
            PLANE_MID_HASH_SIZE
        } else {
            PLANE_HASH_SIZE
        };
        base.max((2 * (width + expand * k_graph)).next_power_of_two())
    };
    let staging = plan_beam_search_staging(
        dim_padded,
        k_graph,
        width,
        expand,
        hash_pref,
        size_of::<T>(),
        &limits,
    )?;

    if use_plane {
        let occ_words = if lpn == PLANE_LPN_MID {
            let used = plane_smem_bytes(
                dim_padded,
                k_graph * expand,
                expand,
                staging.hash_size,
                size_of::<T>(),
            );
            (PLANE_MID_MIN_SMEM_BYTES.min(limits.max_shared_bytes)).saturating_sub(used) / 4
        } else {
            0
        };
        // Unrouted launches bind one-element placeholders.
        let placeholder;
        let (r, r_trees) = match routed {
            Some((r, _)) => (r, r.n_trees),
            None => {
                placeholder = RouterGpu::<T>::placeholder(client)?;
                (&placeholder, 0)
            }
        };
        unsafe {
            macro_rules! launch_plane {
                ($s:ty, $v:expr, $rr:expr) => {
            cagra_beam_search_plane::launch_unchecked::<T, $s>(
                client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_2d(WORKGROUP_SIZE_X, 1),
                line,
                $v,
                vectors_gpu.clone().into_tensor_arg(),
                graph_gpu.clone().into_tensor_arg(),
                queries_gpu.into_tensor_arg(),
                entry_gpu.into_tensor_arg(),
                r.proj.clone().into_tensor_arg(),
                r.med.clone().into_tensor_arg(),
                r.offsets.clone().into_tensor_arg(),
                r.ids.clone().into_tensor_arg(),
                out_idx_gpu.clone().into_tensor_arg(),
                out_dist_gpu.clone().into_tensor_arg(),
                n as u32,
                k_out as u32,
                iters as u32,
                k_graph,
                use_cosine,
                dim_vec,
                width,
                staging.hash_size,
                n_entry,
                expand,
                lpn,
                lpn.trailing_zeros() as usize,
                occ_words.max(1),
                r_trees,
                r.depth,
                $rr,
            )
                };
            }
            match vectors_half {
                Some(h) => launch_plane!(
                    half::f16,
                    h.clone().into_tensor_arg(),
                    width.min((2 * k_out).max(PLANE_RERANK_MIN))
                ),
                None => launch_plane!(T, vectors_gpu.clone().into_tensor_arg(), 0),
            }
        }
    } else {
        unsafe {
        cagra_beam_search::launch_unchecked::<T>(
            client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_2d(WORKGROUP_SIZE_X, 1),
            line,
            vectors_gpu.clone().into_tensor_arg(),
            graph_gpu.clone().into_tensor_arg(),
            queries_gpu.into_tensor_arg(),
            entry_gpu.into_tensor_arg(),
            out_idx_gpu.clone().into_tensor_arg(),
            out_dist_gpu.clone().into_tensor_arg(),
            out_iters_gpu.clone().into_tensor_arg(),
            n as u32,
            k_out as u32,
            k_graph,
            use_cosine,
            dim_vec,
            width,
            staging.hash_size,
            iters,
            n_entry,
            expand,
        );
        }
    }

    // Download
    let idx_flat = out_idx_gpu.read(client)?;
    let dist_flat = out_dist_gpu.read(client)?;
    let sentinel_usize = 0x7FFFFFFFusize;

    let indices: Vec<Vec<usize>> = (0..n_queries)
        .map(|i| {
            (0..k_out)
                .map(|j| (idx_flat[i * k_out + j] & 0x7FFFFFFFu32) as usize)
                .filter(|&pid| pid < n && pid != sentinel_usize)
                .collect()
        })
        .collect();

    // Cosine can round a self-distance to just under zero.
    let distances: Vec<Vec<T>> = (0..n_queries)
        .map(|i| {
            (0..k_out)
                .filter(|&j| {
                    let pid = (idx_flat[i * k_out + j] & 0x7FFFFFFFu32) as usize;
                    pid < n && pid != sentinel_usize
                })
                .map(|j| {
                    let d = dist_flat[i * k_out + j];
                    if d < T::zero() {
                        T::zero()
                    } else {
                        d
                    }
                })
                .collect()
        })
        .collect();

    Ok((indices, distances))
}

///////////
// Tests //
///////////

#[cfg(test)]
mod plan_tests {
    use super::*;

    /// The plane kernel never asks for more shared memory than the device
    /// has wherever the serial kernel's staging plan succeeds. The occupancy
    /// reserve comes on top and is capped at the device limit.
    #[test]
    fn test_plane_footprint_within_staging_plan() {
        for budget in [16_384usize, 32_768, 49_152, 65_536] {
            let limits = GpuLimits {
                max_shared_bytes: budget,
                max_cube_count: (65_535, 65_535, 65_535),
                max_units_per_cube: 1024,
                max_cube_dim: (1024, 1024, 1024),
                max_binding_bytes: 1 << 30,
                plane_size_min: 32,
                plane_size_max: 32,
            };
            for eb in [4usize, 8] {
                for dim in [32usize, 128, 512, 1024] {
                    for deg in [8usize, 32, 64] {
                        for bw in [16usize, 64, 256] {
                            for expand in [1usize, 3, 4] {
                                let Ok(st) =
                                    plan_beam_search_staging(dim, deg, bw, expand, 2048, eb, &limits)
                                else {
                                    continue;
                                };
                                let plane =
                                    plane_smem_bytes(dim, deg * expand, expand, st.hash_size, eb);
                                assert!(plane <= budget, "{budget} {eb} {dim} {deg} {bw} {expand}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[cfg(feature = "gpu-tests")]
mod tests {
    use super::*;
    use cubecl::wgpu::WgpuDevice;
    use rand::{rngs::SmallRng, Rng, SeedableRng};

    fn try_device() -> Option<WgpuDevice> {
        let device = WgpuDevice::default();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cubecl::Device::from(device.clone()).client();
        }));
        result.ok().map(|_| device)
    }

    #[test]
    fn test_beam_search_star_graph() {
        let Some(device) = try_device() else {
            eprintln!("Skipping: no wgpu backend");
            return;
        };

        let client = cubecl::Device::from(device.clone()).client();
        let n = 50usize;
        let dim = 32usize;
        let k_graph = 10usize;
        let k_out = 5usize;

        // Node 0 at origin, nodes 1..49 at increasing distance
        let mut data = vec![0.0f32; n * dim];
        for i in 1..n {
            for j in 0..dim {
                data[i * dim + j] = (i as f32) * 0.1 + (j as f32) * 0.001;
            }
        }

        let graph_flat = build_brute_force_graph(&data, n, dim, k_graph);

        let vectors_gpu = GpuTensor::<f32>::from_slice(&data, vec![n, dim], &client).unwrap();
        let graph_gpu =
            GpuTensor::<u32>::from_slice(&graph_flat, vec![n, k_graph], &client).unwrap();

        let query = vec![0.0f32; dim];

        let (indices, distances) = cagra_search_batch_gpu(
            &query,
            1,
            dim,
            &vectors_gpu,
            None,
            &graph_gpu,
            n,
            k_graph,
            k_out,
            false,
            42,
            &CagraGpuSearchParams::default(),
            None,
            None,
            &client,
        )
        .unwrap();

        println!("Star graph results: {:?}", indices[0]);
        println!("Star graph dists:   {:?}", distances[0]);

        let gt: std::collections::HashSet<usize> = (1..=k_out).collect();
        let found: std::collections::HashSet<usize> = indices[0].iter().copied().collect();
        let hits = gt.intersection(&found).count();
        println!("Star graph recall: {}/{}", hits, k_out);
        assert!(
            hits >= k_out - 1,
            "Star graph: expected at least {} of top-{} neighbours, got {}",
            k_out - 1,
            k_out,
            hits
        );
    }

    #[test]
    fn test_beam_search_recall_euclidean() {
        let Some(device) = try_device() else {
            eprintln!("Skipping: no wgpu backend");
            return;
        };

        let client = cubecl::Device::from(device.clone()).client();
        let n = 500usize;
        let dim = 32usize;
        let k_graph = 15usize;
        let k_out = 10usize;
        let n_queries = 20usize;

        // Uniform random data -- ensures brute-force kNN graph has good
        // connectivity (no isolated clusters that random entry points can't reach)
        let mut rng = SmallRng::seed_from_u64(123);
        let mut data = vec![0.0f32; n * dim];
        for i in 0..n {
            for j in 0..dim {
                data[i * dim + j] = rng.random_range(-10.0..10.0f32);
            }
        }

        let graph_flat = build_brute_force_graph(&data, n, dim, k_graph);

        // Queries: perturbed copies of data points
        let mut queries = vec![0.0f32; n_queries * dim];
        for qi in 0..n_queries {
            let src = (qi * 25) % n;
            for j in 0..dim {
                queries[qi * dim + j] = data[src * dim + j] + rng.random_range(-0.5..0.5f32);
            }
        }

        let vectors_gpu = GpuTensor::<f32>::from_slice(&data, vec![n, dim], &client).unwrap();
        let graph_gpu =
            GpuTensor::<u32>::from_slice(&graph_flat, vec![n, k_graph], &client).unwrap();

        let (gpu_indices, _) = cagra_search_batch_gpu(
            &queries,
            n_queries,
            dim,
            &vectors_gpu,
            None,
            &graph_gpu,
            n,
            k_graph,
            k_out,
            false,
            42,
            &CagraGpuSearchParams::default(),
            None,
            None,
            &client,
        )
        .unwrap();

        let gt = brute_force_knn(&queries, &data, n_queries, n, dim, k_out);

        let mut total_hits = 0;
        let total_possible = n_queries * k_out;
        for qi in 0..n_queries {
            let gt_set: std::collections::HashSet<usize> = gt[qi].iter().copied().collect();
            let found_set: std::collections::HashSet<usize> =
                gpu_indices[qi].iter().copied().collect();
            total_hits += gt_set.intersection(&found_set).count();
        }

        let recall = total_hits as f64 / total_possible as f64;
        println!(
            "Beam search recall@{}: {:.4} ({}/{})",
            k_out, recall, total_hits, total_possible
        );
        assert!(
            recall > 0.85,
            "Recall too low: {recall:.4} (expected > 0.85 with brute-force graph)"
        );
    }

    /// A beam that visits far more nodes than the visited table holds. Before
    /// the table was reset, every insert past `hash_size` was dropped and the
    /// search stopped early, so recall collapsed once the table filled.
    #[test]
    fn test_beam_search_outgrows_the_hash_table() {
        let Some(device) = try_device() else {
            eprintln!("Skipping: no wgpu backend");
            return;
        };

        let client = cubecl::Device::from(device.clone()).client();
        let n = 2000usize;
        let dim = 32usize;
        let k_graph = 15usize;
        let k_out = 10usize;
        let n_queries = 20usize;
        let (beam_width, max_iters, n_entry, expand) = (64usize, 192usize, 8usize, 3usize);
        let hash_size = 128usize;

        let mut rng = SmallRng::seed_from_u64(7);
        let data: Vec<f32> = (0..n * dim)
            .map(|_| rng.random_range(-10.0..10.0f32))
            .collect();
        let graph_flat = build_brute_force_graph(&data, n, dim, k_graph);
        let queries: Vec<f32> = (0..n_queries * dim)
            .map(|_| rng.random_range(-10.0..10.0f32))
            .collect();
        let entries: Vec<u32> = (0..n_queries * n_entry)
            .map(|_| rng.random_range(0..n as u32))
            .collect();

        let vectors_gpu = GpuTensor::<f32>::from_slice(&data, vec![n, dim], &client).unwrap();
        let graph_gpu =
            GpuTensor::<u32>::from_slice(&graph_flat, vec![n, k_graph], &client).unwrap();
        let queries_gpu =
            GpuTensor::<f32>::from_slice(&queries, vec![n_queries, dim], &client).unwrap();
        let entry_gpu =
            GpuTensor::<u32>::from_slice(&entries, vec![n_queries, n_entry], &client).unwrap();
        let out_idx = GpuTensor::<u32>::empty(vec![n_queries, k_out], &client).unwrap();
        let out_dist = GpuTensor::<f32>::empty(vec![n_queries, k_out], &client).unwrap();
        let out_iters = GpuTensor::<u32>::empty(vec![n_queries], &client).unwrap();

        unsafe {
            cagra_beam_search::launch_unchecked::<f32>(
                &client,
                CubeCount::Static(n_queries as u32, 1, 1),
                CubeDim::new_2d(WORKGROUP_SIZE_X, 1),
                LINE_SIZE,
                vectors_gpu.into_tensor_arg(),
                graph_gpu.into_tensor_arg(),
                queries_gpu.into_tensor_arg(),
                entry_gpu.into_tensor_arg(),
                out_idx.clone().into_tensor_arg(),
                out_dist.into_tensor_arg(),
                out_iters.into_tensor_arg(),
                n as u32,
                k_out as u32,
                k_graph,
                false,
                dim / LINE_SIZE,
                beam_width,
                hash_size,
                max_iters,
                n_entry,
                expand,
            );
        }

        let idx = out_idx.read(&client).unwrap();
        let gt = brute_force_knn(&queries, &data, n_queries, n, dim, k_out);
        let hits: usize = (0..n_queries)
            .map(|qi| {
                let found = &idx[qi * k_out..(qi + 1) * k_out];
                gt[qi]
                    .iter()
                    .filter(|&&g| found.contains(&(g as u32)))
                    .count()
            })
            .sum();
        let recall = hits as f64 / (n_queries * k_out) as f64;
        println!("Recall with a {hash_size}-slot table and beam {beam_width}: {recall:.4}");
        assert!(recall > 0.85, "Recall too low: {recall:.4}");
    }

    fn build_brute_force_graph(data: &[f32], n: usize, dim: usize, k: usize) -> Vec<u32> {
        let sentinel = 0x7FFFFFFFu32;
        let mut graph = vec![sentinel; n * k];
        for i in 0..n {
            let mut dists: Vec<(f32, usize)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let d: f32 = (0..dim)
                        .map(|d| {
                            let diff = data[i * dim + d] - data[j * dim + d];
                            diff * diff
                        })
                        .sum();
                    (d, j)
                })
                .collect();
            dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            for slot in 0..k.min(dists.len()) {
                graph[i * k + slot] = dists[slot].1 as u32;
            }
        }
        graph
    }

    fn brute_force_knn(
        queries: &[f32],
        data: &[f32],
        n_queries: usize,
        n: usize,
        dim: usize,
        k: usize,
    ) -> Vec<Vec<usize>> {
        (0..n_queries)
            .map(|qi| {
                let mut dists: Vec<(f32, usize)> = (0..n)
                    .map(|j| {
                        let d: f32 = (0..dim)
                            .map(|d| {
                                let diff = queries[qi * dim + d] - data[j * dim + d];
                                diff * diff
                            })
                            .sum();
                        (d, j)
                    })
                    .collect();
                dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                dists.iter().take(k).map(|&(_, j)| j).collect()
            })
            .collect()
    }
}
