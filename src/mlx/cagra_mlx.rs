//! CAGRA beam search on MLX, for query-time retrieval over a ready
//! navigational graph.
//!
//! Port of [`crate::gpu::cagra_gpu_search`] as one custom Metal kernel
//! ([`BEAM_SOURCE`]). There is no dense algebra to hand to MLX here: the whole
//! search is gathers and selection, so MLX only holds the buffers and
//! dispatches. One SIMD group per query. The beam lives in registers, sorted,
//! slot `b * 32 + lane` in lane `lane`; an insert is a `simd_sum` rank plus a
//! `simd_shuffle_up` shift, so there is no serial thread-0 section and no
//! barrier in the merge. The visited set is a linear-probing hash table in
//! threadgroup memory, written with atomic compare-exchange since every lane
//! inserts at once. Each iteration's unvisited neighbours are compacted, then
//! scored [`lanes_per_neighbour`] lanes to a row: one lane per neighbour on
//! narrow rows, the row split across lanes on wide ones, where a single lane
//! walking a 784-dim row serially left the kernel latency bound.
//!
//! The graph is an input, not built here. Entry points are an input too,
//! either as fixed ids or, with a forest router attached, picked on the device:
//! the query descends each tree to a leaf and the closest leaf members win. Without either the
//! search falls back to the medoid plus random nodes.

use rand::{rngs::SmallRng, Rng, SeedableRng};
use std::cell::RefCell;

use crate::mlx::ffi::*;
use crate::prelude::*;
use crate::utils::rp_forest::{flatten_router, FlatRouter, ForestRouter};
use crate::utils::DimensionValidation;

////////////
// Consts //
////////////

/// Beam width (number of active candidates maintained during search)
const BEAM_WIDTH: usize = 16;

/// Maximum beam search iterations before forced termination
const MAX_BEAM_ITERS: usize = 48;

/// Preferred hash table size for visited-node tracking (power of 2). Half
/// the wgpu kernel's 2048: the table is most of the threadgroup memory, and
/// the smaller footprint fits more SIMD groups per core. A node dropped by a
/// reset was already worse than the beam's worst, so results do not change;
/// the cost is re-scoring it, which is why 512 already loses at high dim.
const HASH_SIZE: usize = 1024;

/// Smallest hash table the plan will shrink to before giving up
const MIN_HASH_SIZE: usize = 128;

/// Visited table size on mid-width rows ([`LPN_MID`]), which want the larger
/// footprint anyway (see [`MID_MIN_TG_BYTES`]); fewer resets come with it.
const MID_HASH_SIZE: usize = 2048;

/// Threadgroup bytes reserved per query on mid-width rows. The search is
/// gather-bound, and on those rows fewer resident SIMD groups per core ran
/// faster at the same number of distances; on narrow and wide rows more
/// groups won, so they get no reserve.
const MID_MIN_TG_BYTES: usize = 11 * 1024;

/// Beam entries expanded per iteration
const EXPAND_PER_ITER: usize = 3;

/// Floor on the beam slots rescored from f32 after an fp16 walk
const RERANK_MIN: usize = 32;

/// Largest finite fp16 value; data past it keeps the f32 walk
const F16_MAX: f32 = 65504.0;

/// With `half_vectors: None`, the fp16 copy is made only if the device's
/// active memory plus the copy stays under this share of its recommended
/// working set.
pub const HALF_BUDGET_FRACTION: f64 = 0.8;

/// Number of entry points per query
pub const N_ENTRY_POINTS_MLX: usize = 8;

/// Threadgroup memory Metal guarantees per threadgroup on Apple GPUs
pub const MLX_MAX_THREADGROUP_BYTES: usize = 32_768;

/// Queries per dispatch. Bounds a single command's run time; chunks are
/// queued asynchronously, so the host does not wait between them.
const MLX_QUERY_CHUNK: usize = 65_536;

/// Widest padded row (in `float4`s) still scored one lane per neighbour.
/// One lane wins at dim 32 and 64 and loses from dim 128.
const LPN_SERIAL_MAX_DIM4: usize = 16;

/// Widest padded row (in `float4`s) scored by `LPN_MID` lanes.
const LPN_MID_MAX_DIM4: usize = 64;

/// Lanes per neighbour for mid-width rows (best at dim 128).
const LPN_MID: usize = 4;

/// Lanes per neighbour for wide rows (best at dim 512 and 784; 16 and 32
/// were level or slightly worse).
const LPN_WIDE: usize = 8;

/// MLX hands a kernel input with fewer elements than this to the kernel in
/// the `constant` address space, which the kernel's `device` pointer casts
/// reject at compile time. Inputs the kernel casts are padded to this.
const MLX_DEVICE_MIN_ELEMS: usize = 8;

/// Metal body of the beam search. Template args: `DIM4` (padded dim / 4),
/// `DEG` (graph degree), `BW` (beam width), `HASH` (table size, power of 2),
/// `EXPAND` (parents per iteration), `N_ENTRY`, `MAX_ITERS`, `COSINE`,
/// `K_OUT`, `N` (graph size), `LPN` (lanes per scored neighbour, a power of 2
/// up to 32, see [`lanes_per_neighbour`]), `R_TREES` and `R_DEPTH` (router
/// shape, `R_TREES = 0` when not routed), `KEEP` (routed candidates kept),
/// `ENTRIES_ONLY` (stop after routing and write the kept entries out),
/// `RERANK` and `RR` (rescore the first `RR` beam slots from `vexact`). `VT4`
/// is the `vectors` element type, `half4` or `float4`, prepended as a define.
///
/// The walk reads `vectors`, which may be fp16; the query stays f32. With
/// `RERANK` the first `RR` beam slots are rescored from the f32 `vexact` at
/// the end and ranked again, so returned distances and their order are
/// exact.
///
/// Semantics follow the wgpu kernel: entries seed the beam, each iteration
/// claims the `EXPAND` best unexpanded beam entries, scores their unvisited
/// neighbours and merges each one whose distance beats the beam's worst, in
/// slot order. The table is cleared and refilled from the beam before an
/// iteration could push it past three quarters full; anything else seen again
/// is worse than the beam's worst and fails the merge check. Stops when every
/// beam entry has been expanded.
///
/// With `R_TREES > 0` the query first descends each router tree greedily
/// (whole-group dot with the level's projection, right when above the
/// partition median) to one leaf, scores the leaf's members except
/// `entries[0]` (deduplicated across trees through the visited table), and
/// keeps the `KEEP` closest. The table is then cleared so that only the kept
/// candidates count as visited, and `entries` go in as usual.
const BEAM_SOURCE: &str = r#"
    constexpr uint SENT = 0x7FFFFFFFu;
    constexpr int BPL = (BW + 31) / 32;
    constexpr int TOTAL = EXPAND * DEG;
    constexpr int SPL = (TOTAL + 31) / 32;
    constexpr uint HMASK = HASH - 1;
    constexpr uint RESET_AT = HASH * 3 / 4;
    constexpr uint NPP = 32u / LPN;

    uint lane = thread_position_in_grid.x;
    uint qi = thread_position_in_grid.y;
    uint sub = lane % LPN;
    uint grp = lane / LPN;

    threadgroup float4 sq[DIM4];
    threadgroup atomic_uint vis[HASH];
    constexpr int CAND = TOTAL > 32 ? TOTAL : 32;
    threadgroup uint cand[CAND];
    // Occupancy reserve, never read for its contents: it only lowers how many
    // SIMD groups share a core. Touched so the compiler keeps the allocation.
    threadgroup uint occ[OCC];
    if (OCC > 1) occ[lane % OCC] = lane;

    const device float4* q4 = (const device float4*)queries + (ulong)(qbase[0] + qi) * DIM4;
    const device VT4* v4 = (const device VT4*)vectors;
    for (uint i = lane; i < DIM4; i += 32) sq[i] = q4[i];
    for (uint i = lane; i < HASH; i += 32) atomic_store_explicit(&vis[i], SENT, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qnorm = 1.0f;
    if (COSINE) {
        float s = 0.0f;
        for (uint i = lane; i < DIM4; i += 32) s += dot(sq[i], sq[i]);
        qnorm = sqrt(simd_sum(s));
    }

    // Visited-set insert. NEW is true only for the lane that claimed the slot.
    #define HASH_INSERT(ID, NEW) { \
        uint hs_ = (ID) & HMASK; \
        NEW = false; \
        for (uint ha_ = 0; ha_ < HASH; ) { \
            uint ex_ = SENT; \
            if (atomic_compare_exchange_weak_explicit(&vis[hs_], &ex_, (ID), \
                    memory_order_relaxed, memory_order_relaxed)) { NEW = true; break; } \
            if (ex_ == (ID)) break; \
            if (ex_ != SENT) { hs_ = (hs_ + 1) & HMASK; ha_++; } \
        } \
    }

    // One lane, whole row.
    #define DIST(NODE, OUT) { \
        const device VT4* x4_ = v4 + (ulong)(NODE) * DIM4; \
        float s_ = 0.0f; \
        if (COSINE) { \
            for (int i_ = 0; i_ < DIM4; i_++) s_ += dot(sq[i_], float4(x4_[i_])); \
            OUT = 1.0f - s_ / (qnorm * norms[NODE]); \
        } else { \
            for (int i_ = 0; i_ < DIM4; i_++) { float4 d_ = sq[i_] - float4(x4_[i_]); s_ += dot(d_, d_); } \
            OUT = s_; \
        } \
    }

    // LPN lanes, one row: each lane takes every LPN-th float4, then a
    // shuffle-xor tree sums within the group. Must be reached by all lanes.
    #define COOP_DIST(VALID, NODE, OUT) { \
        float a_ = 0.0f; \
        if (VALID) { \
            const device VT4* x4_ = v4 + (ulong)(NODE) * DIM4; \
            for (uint i_ = sub; i_ < (uint)DIM4; i_ += LPN) { \
                float4 xv_ = float4(x4_[i_]); \
                if (COSINE) a_ += dot(sq[i_], xv_); \
                else { float4 d_ = sq[i_] - xv_; a_ += dot(d_, d_); } \
            } \
        } \
        for (uint o_ = LPN / 2; o_ > 0; o_ >>= 1) a_ += simd_shuffle_xor(a_, (ushort)o_); \
        OUT = a_; \
        if (COSINE && (VALID)) OUT = 1.0f - a_ / (qnorm * norms[NODE]); \
    }

    // Beam: slot b * 32 + lane, ascending. Empty slots are INF / SENT and
    // flagged expanded so they are never claimed.
    float bd[BPL];
    uint bi[BPL];
    uint bx[BPL];
    for (int b = 0; b < BPL; b++) { bd[b] = INFINITY; bi[b] = SENT; bx[b] = 1u; }

    #define WORST() simd_shuffle(bd[BPL - 1], (ushort)((BW - 1) & 31))

    // Uniform insert of (D, ID): rank by simd_sum, then shift everything from
    // the rank one slot up, the carry into lane 0 coming from the row below.
    // Rows go high to low so each reads its predecessor before it changes.
    #define BEAM_INSERT(D, ID) { \
        if ((D) < WORST()) { \
            uint pos_ = 0; \
            for (int b = 0; b < BPL; b++) pos_ += (uint)(bd[b] <= (D)); \
            pos_ = simd_sum(pos_); \
            for (int b = BPL - 1; b >= 0; b--) { \
                float ud_ = simd_shuffle_up(bd[b], (ushort)1); \
                uint ui_ = simd_shuffle_up(bi[b], (ushort)1); \
                uint ux_ = simd_shuffle_up(bx[b], (ushort)1); \
                if (b > 0) { \
                    float cd_ = simd_shuffle(bd[b > 0 ? b - 1 : 0], (ushort)31); \
                    uint ci_ = simd_shuffle(bi[b > 0 ? b - 1 : 0], (ushort)31); \
                    uint cx_ = simd_shuffle(bx[b > 0 ? b - 1 : 0], (ushort)31); \
                    if (lane == 0) { ud_ = cd_; ui_ = ci_; ux_ = cx_; } \
                } \
                uint slot_ = (uint)b * 32 + lane; \
                if (slot_ > pos_) { bd[b] = ud_; bi[b] = ui_; bx[b] = ux_; } \
                else if (slot_ == pos_) { bd[b] = (D); bi[b] = (ID); bx[b] = 0u; } \
                if (slot_ >= (uint)BW) { bd[b] = INFINITY; bi[b] = SENT; bx[b] = 1u; } \
            } \
        } \
    }

    // Merge every flagged lane's (D, ID) in lane order.
    #define MERGE_LANES(OK, D, ID) { \
        uint m_ = (uint)(ulong)simd_ballot(OK); \
        while (m_ != 0) { \
            ushort src_ = (ushort)ctz(m_); \
            m_ &= m_ - 1; \
            float dd_ = simd_shuffle((D), src_); \
            uint ii_ = simd_shuffle((ID), src_); \
            BEAM_INSERT(dd_, ii_); \
        } \
    }

    // Score the first NC ids in `cand`, LPN lanes per id, and merge them.
    #define SCORE_CAND(NC) { \
        for (uint sc0_ = 0; sc0_ < (NC); sc0_ += NPP) { \
            uint sc_ = sc0_ + grp; \
            bool sv_ = sc_ < (NC); \
            uint sid_ = sv_ ? cand[sc_] : 0u; \
            float sd_; \
            COOP_DIST(sv_, sid_, sd_); \
            MERGE_LANES(sv_ && sub == 0 && sd_ < WORST(), sd_, sid_); \
        } \
    }

    const device uint* ep = entries + (ulong)qi * N_ENTRY;
    uint hcount = 0;
    if (R_TREES > 0) {
        constexpr uint NPART = 1u << R_DEPTH;
        uint excl = ep[0];
        for (int t = 0; t < R_TREES; t++) {
            uint pid = 0;
            for (int lv = 0; lv < R_DEPTH; lv++) {
                const device float4* p4 =
                    (const device float4*)rproj + ((ulong)t * R_DEPTH + lv) * DIM4;
                float a = 0.0f;
                for (uint i = lane; i < (uint)DIM4; i += 32) a += dot(sq[i], p4[i]);
                a = simd_sum(a);
                float med = rmed[(uint)t * (NPART - 1) + ((1u << lv) - 1) + pid];
                pid = 2 * pid + (a > med ? 1u : 0u);
            }
            uint lo = loff[(uint)t * (NPART + 1) + pid];
            uint hi = loff[(uint)t * (NPART + 1) + pid + 1];
            for (uint c0 = lo; c0 < hi; c0 += 32) {
                uint c = c0 + lane;
                bool nw = false;
                uint id = SENT;
                if (c < hi) {
                    id = lids[c];
                    if (id < (uint)N && id != excl) HASH_INSERT(id, nw);
                }
                uint m = (uint)(ulong)simd_ballot(nw);
                if (nw) cand[popcount(m & ((1u << lane) - 1u))] = id;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                SCORE_CAND(popcount(m));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (int b = 0; b < BPL; b++) {
            if ((uint)b * 32 + lane >= (uint)KEEP) { bd[b] = INFINITY; bi[b] = SENT; bx[b] = 1u; }
        }
        if (ENTRIES_ONLY) {
            device uint* oe = out_idx + (ulong)qi * K_OUT;
            for (int b = 0; b < BPL; b++) {
                uint slot = (uint)b * 32 + lane;
                if (slot < (uint)K_OUT) oe[slot] = bi[b];
            }
            for (uint s = (uint)BPL * 32 + lane; s < (uint)K_OUT; s += 32) oe[s] = SENT;
            return;
        }
        // Scored but not kept is not visited: the graph may still reach it.
        for (uint i = lane; i < HASH; i += 32) atomic_store_explicit(&vis[i], SENT, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kept = 0;
        for (int b = 0; b < BPL; b++) {
            if (bi[b] != SENT) { bool nw; HASH_INSERT(bi[b], nw); kept++; }
        }
        hcount = simd_sum(kept);
    }

    for (int e0 = 0; e0 < N_ENTRY; e0 += 32) {
        uint e = (uint)e0 + lane;
        uint id = SENT;
        float d = INFINITY;
        bool ok = false;
        if (e < (uint)N_ENTRY) {
            id = ep[e];
            if (id < (uint)N) {
                bool nw;
                HASH_INSERT(id, nw);
                if (nw) { DIST(id, d); ok = true; }
            }
        }
        hcount += simd_sum((uint)ok);
        MERGE_LANES(ok, d, id);
    }

    for (int it = 0; it < MAX_ITERS; it++) {
        if (hcount + TOTAL > RESET_AT) {
            for (uint i = lane; i < HASH; i += 32) atomic_store_explicit(&vis[i], SENT, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c = 0;
            for (int b = 0; b < BPL; b++) {
                if (bi[b] != SENT) { bool nw; HASH_INSERT(bi[b], nw); c++; }
            }
            hcount = simd_sum(c);
        }

        // Claim up to EXPAND unexpanded entries in beam order.
        uint parents[EXPAND];
        uint claimed = 0;
        for (int b = 0; b < BPL; b++) {
            uint m = (uint)(ulong)simd_ballot(bx[b] == 0u);
            while (m != 0 && claimed < (uint)EXPAND) {
                ushort src = (ushort)ctz(m);
                m &= m - 1;
                parents[claimed] = simd_shuffle(bi[b], src);
                if (lane == src) bx[b] = 1u;
                claimed++;
            }
        }
        if (claimed == 0) break;

        // Compact the unvisited neighbours in slot order, so the scoring
        // passes below carry no empty slots.
        uint ncand = 0;
        for (int r = 0; r < SPL; r++) {
            uint s = (uint)r * 32 + lane;
            uint p = s / DEG;
            bool nw = false;
            uint nbr = SENT;
            if (p < claimed) {
                nbr = graph[(ulong)parents[p] * DEG + (s - p * DEG)];
                if (nbr < (uint)N) HASH_INSERT(nbr, nw);
            }
            uint m = (uint)(ulong)simd_ballot(nw);
            if (nw) cand[ncand + popcount(m & ((1u << lane) - 1u))] = nbr;
            ncand += popcount(m);
        }
        hcount += ncand;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        SCORE_CAND(ncand);
        // `cand` is rewritten next iteration.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device uint* oi = out_idx + (ulong)qi * K_OUT;
    device float* od = out_dist + (ulong)qi * K_OUT;
    if (RERANK) {
        // Exact rescoring of the beam from the f32 copy, then a rank by
        // (distance, slot) so the write needs no sort.
        // Only the first RR slots: the rest go to the back of the ranking.
        const device float4* e4 = (const device float4*)vexact;
        for (int b = 0; b < BPL; b++) {
            float nd = INFINITY;
            for (uint j = 0; j < 32u / NPP; j++) {
                uint src = j * NPP + grp;
                uint id = simd_shuffle(bi[b], (ushort)src);
                bool ok = (uint)b * 32 + src < (uint)RR && id != SENT;
                float a = 0.0f;
                if (ok) {
                    const device float4* x4_ = e4 + (ulong)id * DIM4;
                    for (uint i_ = sub; i_ < (uint)DIM4; i_ += LPN) {
                        if (COSINE) a += dot(sq[i_], x4_[i_]);
                        else { float4 d_ = sq[i_] - x4_[i_]; a += dot(d_, d_); }
                    }
                }
                for (uint o_ = LPN / 2; o_ > 0; o_ >>= 1) a += simd_shuffle_xor(a, (ushort)o_);
                if (COSINE && ok) a = 1.0f - a / (qnorm * norms[id]);
                if (!ok) a = INFINITY;
                float got = simd_shuffle(a, (ushort)((lane % NPP) * LPN));
                if (lane / NPP == j) nd = got;
            }
            bd[b] = nd;
        }
        uint rk[BPL];
        for (int b = 0; b < BPL; b++) rk[b] = 0;
        for (int b2 = 0; b2 < BPL; b2++) {
            for (ushort l2 = 0; l2 < 32; l2++) {
                float d2 = simd_shuffle(bd[b2], l2);
                uint s2 = (uint)b2 * 32 + l2;
                for (int b = 0; b < BPL; b++) {
                    uint s1 = (uint)b * 32 + lane;
                    rk[b] += (uint)(d2 < bd[b] || (d2 == bd[b] && s2 < s1));
                }
            }
        }
        for (int b = 0; b < BPL; b++) {
            uint slot = (uint)b * 32 + lane;
            if (slot < (uint)BW && rk[b] < (uint)K_OUT) { oi[rk[b]] = bi[b]; od[rk[b]] = bd[b]; }
        }
    } else {
        for (int b = 0; b < BPL; b++) {
            uint slot = (uint)b * 32 + lane;
            if (slot < (uint)K_OUT && slot < (uint)BW) { oi[slot] = bi[b]; od[slot] = bd[b]; }
        }
    }
    for (uint s = (uint)BW + lane; s < (uint)K_OUT; s += 32) { oi[s] = SENT; od[s] = INFINITY; }
    if (OCC > 1 && lane == 0 && occ[0] == SENT) od[0] = INFINITY;
"#;

////////////
// Params //
////////////

/// Parameters for the CAGRA style beam search on MLX. Mirrors
/// `CagraGpuSearchParams`, which lives behind the `gpu` feature.
#[derive(Clone, Debug)]
pub struct CagraMlxSearchParams {
    /// Optional width of the beam. Defaults to `BEAM_WIDTH`.
    pub beam_width: Option<usize>,
    /// Optional maximum iterations. Good rule of thumb is 3x beam_width.
    /// Defaults to `MAX_BEAM_ITERS`.
    pub max_beam_iters: Option<usize>,
    /// Optional number of entry points. Defaults to `N_ENTRY_POINTS_MLX`.
    pub n_entry_points: Option<usize>,
    /// Number of beam entries expanded per iteration. Defaults to
    /// `EXPAND_PER_ITER`.
    pub expand_per_iter: Option<usize>,
    /// Walk the graph on an fp16 copy of the vectors and rescore the head of
    /// the beam in f32. `Some(true)` or `Some(false)` forces it; `None` makes
    /// the copy only while it keeps the device under
    /// `HALF_BUDGET_FRACTION` of its recommended working set.
    pub half_vectors: Option<bool>,
}

impl CagraMlxSearchParams {
    /// Generates a new instance of the search parameters
    ///
    /// ### Params
    ///
    /// * `beam_width` - Beam width for the kNN search
    /// * `max_beam_iters` - Maximum numbers of iterations to do. Rule of thumb
    ///   to be 2 to 3x beam width
    /// * `n_entry_points` - Number of entry points to use in the CAGRA graph.
    /// * `expand_per_iter` - Number of beam entries to expand per iteration.
    ///   Usually something between 1 to 4.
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
        (
            self.beam_width.unwrap_or(BEAM_WIDTH),
            self.max_beam_iters.unwrap_or(MAX_BEAM_ITERS),
            self.get_n_entry(),
            self.expand_per_iter.unwrap_or(EXPAND_PER_ITER),
        )
    }

    /// Get the number of entry points
    ///
    /// ### Returns
    ///
    /// n_entry
    pub fn get_n_entry(&self) -> usize {
        self.n_entry_points.unwrap_or(N_ENTRY_POINTS_MLX)
    }

    /// Create params with the beam scaled to the requested `k`, as the wgpu
    /// search does.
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
        Self::new(Some(beam_width), Some(beam_width * 3), None, None, None)
    }
}

impl Default for CagraMlxSearchParams {
    fn default() -> Self {
        Self::new(None, None, None, None, None)
    }
}

//////////
// Plan //
//////////

/// Lanes that cooperate on one neighbour's distance. Narrow rows keep one
/// lane per neighbour; wide ones split the row so a lane does not walk
/// hundreds of serial loads while the rest of the group waits.
///
/// ### Params
///
/// * `dim_padded` - Dimensionality padded to a multiple of 4
///
/// ### Returns
///
/// A power of 2 dividing 32
pub fn lanes_per_neighbour(dim_padded: usize) -> usize {
    match dim_padded / 4 {
        d if d <= LPN_SERIAL_MAX_DIM4 => 1,
        d if d <= LPN_MID_MAX_DIM4 => LPN_MID,
        _ => LPN_WIDE,
    }
}

/// Size the visited table against the threadgroup memory budget. The staged
/// query (`dim_padded` f32) and the compacted neighbour list (`total_slots`
/// u32) are fixed; the beam lives in registers, so the table is the only
/// elastic term and halves until it fits.
///
/// ### Params
///
/// * `dim_padded` - Dimensionality padded to a multiple of 4
/// * `total_slots` - Neighbour slots per iteration, `expand * degree`
/// * `preferred_hash` - Table size to start from (power of 2)
/// * `max_tg_bytes` - Threadgroup memory budget in bytes
///
/// ### Returns
///
/// The hash table size, or `DimTooHighForSharedMemory` when even
/// `MIN_HASH_SIZE` does not fit next to the fixed terms
pub fn plan_beam_search_threadgroup(
    dim_padded: usize,
    total_slots: usize,
    preferred_hash: usize,
    max_tg_bytes: usize,
) -> Result<usize, AnnSearchErrors> {
    let fixed = dim_padded * size_of::<f32>() + total_slots * size_of::<u32>();
    let mut hash_size = preferred_hash.max(MIN_HASH_SIZE).next_power_of_two();
    while hash_size >= MIN_HASH_SIZE {
        if fixed + hash_size * size_of::<u32>() <= max_tg_bytes {
            return Ok(hash_size);
        }
        hash_size /= 2;
    }
    Err(AnnSearchErrors::DimTooHighForSharedMemory {
        chosen_dim: dim_padded,
        required: fixed + MIN_HASH_SIZE * size_of::<u32>(),
        available: max_tg_bytes,
    })
}

/////////////
// Helpers //
/////////////

/// Upload rows with zero-padded columns as a `[rows, dim_padded]` array,
/// adding zero rows when the buffer would be under `MLX_DEVICE_MIN_ELEMS`.
///
/// ### Params
///
/// * `data` - Row-major input, `n * dim`
/// * `n` - Rows
/// * `dim` - Input row length
/// * `dim_padded` - Output row length, at least `dim`
///
/// ### Returns
///
/// The array; rows past `n` are zero
fn upload_rows(data: &[f32], n: usize, dim: usize, dim_padded: usize) -> Array {
    let rows = n.max(MLX_DEVICE_MIN_ELEMS.div_ceil(dim_padded));
    if rows == n && dim == dim_padded && data.len() == n * dim {
        return Array::from_f32(data, &[n as i32, dim as i32]);
    }
    let mut out = vec![0.0f32; rows * dim_padded];
    for (dst, src) in out.chunks_exact_mut(dim_padded).zip(data.chunks_exact(dim)) {
        dst[..dim].copy_from_slice(src);
    }
    Array::from_f32(&out, &[rows as i32, dim_padded as i32])
}

/// Upload a flat u32 buffer, zero-extended to `MLX_DEVICE_MIN_ELEMS`.
///
/// ### Params
///
/// * `data` - Values
///
/// ### Returns
///
/// The 1-D array
fn upload_u32(data: &[u32]) -> Array {
    if data.len() >= MLX_DEVICE_MIN_ELEMS {
        return Array::from_u32(data, &[data.len() as i32]);
    }
    let mut v = data.to_vec();
    v.resize(MLX_DEVICE_MIN_ELEMS, 0);
    Array::from_u32(&v, &[v.len() as i32])
}

pub use crate::utils::rp_forest::self_entry_points;

////////////////////
// CagraSearchMlx //
////////////////////

/// CAGRA beam search over a ready navigational graph, on MLX. f32 only.
///
/// Holds an MLX stream, which is thread affine: build and query on the same
/// thread. The raw handles keep this type `!Send` and `!Sync`.
pub struct CagraSearchMlx {
    /// Number of vectors
    pub n: usize,
    /// Original (unpadded) dimensionality
    pub dim: usize,
    /// Dimensionality padded to a multiple of 4 for `float4` loads
    dim_padded: usize,
    /// Navigational graph degree
    degree: usize,
    /// Distance metric
    metric: Dist,
    /// Default entry point, always first in the fallback entry set
    medoid: u32,
    /// Navigational graph on the host, `n * degree`, for the self-query
    /// fallback entries
    nav_graph: Vec<u32>,
    /// Device vectors `[n, dim_padded]`
    vectors: Array,
    /// Device L2 norms `[n]` for Cosine, a dummy `[1]` otherwise
    norms: Array,
    /// Device graph `[n, degree]`
    graph: Array,
    /// Forest router on the device, if attached
    router: Option<RouterMlx>,
    /// fp16 copy of `vectors` for the walk, made on the first search that
    /// asks for it
    vectors_half: RefCell<Option<Array>>,
    /// Whether every value fits fp16, so the copy may be made at all
    half_in_range: bool,
    /// Beam search kernel over f32 vectors, see [`BEAM_SOURCE`]
    kernel: MetalKernel,
    /// The same kernel over the fp16 copy
    kernel_half: MetalKernel,
    /// Stream every op runs on. Declared last so it drops after the arrays.
    stream: Stream,
}

/// Device copy of a [`ForestRouter`].
struct RouterMlx {
    /// Projections `[trees * depth, dim_padded]`
    proj: Array,
    /// Medians, per tree `2^depth - 1` of them, level `l` at offset `2^l - 1`
    med: Array,
    /// Leaf offsets into `ids`, per tree `2^depth + 1` of them
    offsets: Array,
    /// Leaf members, all trees concatenated
    ids: Array,
    /// Number of trees
    n_trees: usize,
    /// Levels per tree
    depth: usize,
}

impl DimensionValidation for CagraSearchMlx {
    fn dim(&self) -> usize {
        self.dim
    }
}

impl CagraSearchMlx {
    /// Upload vectors and a navigational graph for searching.
    ///
    /// ### Params
    ///
    /// * `vectors_flat` - Row-major vectors, `n * dim`, unnormalised
    /// * `n` - Number of vectors
    /// * `dim` - Dimensionality
    /// * `metric` - Distance metric. Manhattan is not supported.
    /// * `nav_graph` - Flat `n * degree` neighbour ids, `0x7FFFFFFF` in empty
    ///   slots
    /// * `degree` - Graph degree
    /// * `medoid` - Default entry point
    ///
    /// ### Returns
    ///
    /// The searcher, everything resident on the device
    pub fn new(
        vectors_flat: &[f32],
        n: usize,
        dim: usize,
        metric: Dist,
        nav_graph: Vec<u32>,
        degree: usize,
        medoid: u32,
    ) -> Result<Self, AnnSearchErrors> {
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }
        install_error_handler();
        let vectors = upload_rows(vectors_flat, n, dim, dim.next_multiple_of(4));
        Self::with_vectors(
            vectors,
            vectors_flat,
            n,
            dim,
            metric,
            nav_graph,
            degree,
            medoid,
        )
    }

    /// [`Self::new`] over vectors already on the device, so a build that
    /// uploaded them hands its copy over instead of a second one being made.
    ///
    /// ### Params
    ///
    /// * `vectors` - Device vectors `[n, dim_padded]`, unnormalised, zero
    ///   padded to a multiple of 4
    /// * `vectors_flat` - The same vectors on the host, `n * dim`, for the
    ///   cosine norms and the re-upload of a tiny input
    /// * `n` - Number of vectors
    /// * `dim` - Dimensionality
    /// * `metric` - Distance metric. Manhattan is not supported.
    /// * `nav_graph` - Flat `n * degree` neighbour ids, `0x7FFFFFFF` in empty
    ///   slots
    /// * `degree` - Graph degree
    /// * `medoid` - Default entry point
    ///
    /// ### Returns
    ///
    /// The searcher, everything resident on the device
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_vectors(
        vectors: Array,
        vectors_flat: &[f32],
        n: usize,
        dim: usize,
        metric: Dist,
        nav_graph: Vec<u32>,
        degree: usize,
        medoid: u32,
    ) -> Result<Self, AnnSearchErrors> {
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }
        install_error_handler();

        let dim_padded = dim.next_multiple_of(4);
        let stream = Stream::default_gpu();
        // The kernel wants at least `MLX_DEVICE_MIN_ELEMS`, which only the
        // padded upload guarantees.
        let vectors = if n * dim_padded < MLX_DEVICE_MIN_ELEMS {
            upload_rows(vectors_flat, n, dim, dim_padded)
        } else {
            vectors
        };
        let norms = if metric == Dist::Cosine {
            let norms: Vec<f32> = vectors_flat
                .chunks_exact(dim)
                .map(f32::calculate_l2_norm)
                .collect();
            Array::from_f32(&norms, &[n as i32])
        } else {
            Array::from_f32(&[0.0], &[1])
        };
        let graph = Array::from_u32(&nav_graph, &[n as i32, degree as i32]);
        let half_in_range = vectors_flat.iter().all(|x| x.abs() <= F16_MAX);
        eval_all(&[&vectors, &norms, &graph], false)?;
        let names = [
            "vectors", "norms", "graph", "queries", "entries", "qbase", "rproj", "rmed", "loff",
            "lids", "vexact",
        ];

        Ok(Self {
            n,
            dim,
            dim_padded,
            degree,
            metric,
            medoid,
            nav_graph,
            vectors,
            norms,
            graph,
            router: None,
            vectors_half: RefCell::new(None),
            half_in_range,
            kernel: MetalKernel::new(
                "cagra_beam_search",
                &names,
                &["out_idx", "out_dist"],
                &format!("#define VT4 float4\n{BEAM_SOURCE}"),
            ),
            kernel_half: MetalKernel::new(
                "cagra_beam_search_half",
                &names,
                &["out_idx", "out_dist"],
                &format!("#define VT4 half4\n{BEAM_SOURCE}"),
            ),
            stream,
        })
    }

    /// Upload a forest router, so that [`Self::search`] without explicit
    /// entry points routes each query on the device.
    ///
    /// ### Params
    ///
    /// * `router` - Router from the forest the graph was built with; its
    ///   dimensionality must match
    ///
    /// ### Returns
    ///
    /// `Ok(())` once the router is resident
    pub(crate) fn attach_router(
        &mut self,
        router: &ForestRouter<f32>,
    ) -> Result<(), AnnSearchErrors> {
        let FlatRouter {
            proj,
            med,
            offsets,
            ids,
            n_trees,
            depth,
        } = flatten_router(router, self.dim_padded);
        let r = RouterMlx {
            proj: upload_rows(&proj, n_trees * depth, self.dim_padded, self.dim_padded),
            med: Array::from_f32(&med, &[med.len() as i32]),
            offsets: Array::from_u32(&offsets, &[offsets.len() as i32]),
            ids: Array::from_u32(&ids, &[ids.len() as i32]),
            n_trees,
            depth,
        };
        eval_all(&[&r.proj, &r.med, &r.offsets, &r.ids], false)?;
        self.router = (n_trees > 0 && depth > 0).then_some(r);
        Ok(())
    }

    /// Fallback entry points: the medoid, then random nodes.
    ///
    /// ### Params
    ///
    /// * `n_queries` - Number of queries
    /// * `n_entry` - Entry points per query
    /// * `seed` - RNG seed
    ///
    /// ### Returns
    ///
    /// Flat `[n_queries * n_entry]` node ids
    fn default_entry_points(&self, n_queries: usize, n_entry: usize, seed: usize) -> Vec<u32> {
        let mut rng = SmallRng::seed_from_u64(seed as u64);
        (0..n_queries)
            .flat_map(|_| {
                std::iter::once(self.medoid)
                    .chain((1..n_entry).map(|_| rng.random_range(0..self.n as u32)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Search a batch of queries.
    ///
    /// ### Params
    ///
    /// * `queries_flat` - Row-major queries, `n_queries * dim`
    /// * `n_queries` - Number of queries
    /// * `k` - Neighbours per query
    /// * `query_params` - Beam parameters; `None` scales them to `k`
    /// * `entry_points` - Optional `[n_queries * n_entry]` entry ids. `None`
    ///   routes on the device when a router is attached (the medoid plus the
    ///   `n_entry - 1` closest members of the query's leaves), else uses the
    ///   medoid plus random nodes.
    /// * `seed` - Seed for the random fallback
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` per query, ascending. Unfilled slots are
    /// dropped, so a row can be shorter than `k`.
    pub fn search(
        &self,
        queries_flat: &[f32],
        n_queries: usize,
        k: usize,
        query_params: Option<CagraMlxSearchParams>,
        entry_points: Option<&[u32]>,
        seed: usize,
    ) -> KnnResult<f32> {
        if n_queries == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        self.check_dim(queries_flat.len() / n_queries)?;
        let params = query_params.unwrap_or_else(|| CagraMlxSearchParams::from_k(k));
        let n_entry = params.get_n_entry();
        let queries = upload_rows(queries_flat, n_queries, self.dim, self.dim_padded);
        match entry_points {
            Some(e) => {
                assert_eq!(e.len(), n_queries * n_entry, "entry points per query");
                self.run(
                    &queries, n_queries, e, n_entry, false, false, k, &params, HASH_SIZE,
                )
            }
            None if self.router.is_some() && n_entry > 1 => {
                let entries = vec![self.medoid; n_queries];
                self.run(
                    &queries, n_queries, &entries, 1, true, false, k, &params, HASH_SIZE,
                )
            }
            None => {
                let entries = self.default_entry_points(n_queries, n_entry, seed);
                self.run(
                    &queries, n_queries, &entries, n_entry, false, false, k, &params, HASH_SIZE,
                )
            }
        }
    }

    /// The router-selected entries, without the medoid, as the device picks
    /// them. For checking parity with host routing.
    ///
    /// ### Params
    ///
    /// * `queries_flat` - Row-major queries, `n_queries * dim`
    /// * `n_queries` - Number of queries
    /// * `n_entry` - Entries per query, medoid included
    ///
    /// ### Returns
    ///
    /// Up to `n_entry - 1` ids per query, ascending by distance
    #[cfg(test)]
    pub(crate) fn routed_entries(
        &self,
        queries_flat: &[f32],
        n_queries: usize,
        n_entry: usize,
    ) -> Result<Vec<Vec<usize>>, AnnSearchErrors> {
        let params = CagraMlxSearchParams::new(None, None, Some(n_entry), None, None);
        let queries = upload_rows(queries_flat, n_queries, self.dim, self.dim_padded);
        let entries = vec![self.medoid; n_queries];
        let keep = n_entry - 1;
        Ok(self
            .run(
                &queries, n_queries, &entries, 1, true, true, keep, &params, HASH_SIZE,
            )?
            .0)
    }

    /// Search every indexed vector against the graph (self-kNN).
    ///
    /// ### Params
    ///
    /// * `k` - Neighbours per vector, self included
    /// * `query_params` - Beam parameters; `None` scales them to `k`
    /// * `entry_points` - Optional `[n * n_entry]` entry ids, e.g. from
    ///   [`self_entry_points`] over the NN-Descent kNN graph as the wgpu path
    ///   does; `None` builds them the same way from the navigational graph
    /// * `seed` - Seed for the entry top-up
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` per vector, ascending
    pub fn self_search(
        &self,
        k: usize,
        query_params: Option<CagraMlxSearchParams>,
        entry_points: Option<&[u32]>,
        seed: usize,
    ) -> KnnResult<f32> {
        let params = query_params.unwrap_or_else(|| CagraMlxSearchParams::from_k(k));
        let n_entry = params.get_n_entry();
        let entries = match entry_points {
            Some(e) => {
                assert_eq!(e.len(), self.n * n_entry, "entry points per vector");
                e.to_vec()
            }
            None => self_entry_points(&self.nav_graph, self.degree, self.n, n_entry, seed),
        };
        // The device vectors double as the queries: no re-upload.
        self.run(
            &self.vectors,
            self.n,
            &entries,
            n_entry,
            false,
            false,
            k,
            &params,
            HASH_SIZE,
        )
    }

    /// Queue the beam search in chunks and collect the results.
    ///
    /// ### Params
    ///
    /// * `queries` - Device queries `[n_queries, dim_padded]`
    /// * `n_queries` - Number of queries
    /// * `entries` - Flat `[n_queries * n_entry]` entry ids
    /// * `n_entry` - Entries per query
    /// * `routed` - Route on the device first and keep `n_entry - 1` of the
    ///   leaf members (from `params`); needs an attached router
    /// * `entries_only` - Stop after routing and return the kept entries as
    ///   the indices (`k` must be the keep count)
    /// * `k` - Neighbours per query
    /// * `params` - Beam parameters; only width, iterations and expansion
    ///   are read
    /// * `hash_pref` - Preferred visited table size; raised to twice the
    ///   beam plus one iteration's slots, then shrunk to fit by
    ///   [`plan_beam_search_threadgroup`]
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` per query, ascending, unfilled slots dropped
    /// Whether this search walks on the fp16 copy, making the copy if needed.
    ///
    /// ### Params
    ///
    /// * `choice` - `half_vectors` from the search parameters
    ///
    /// ### Returns
    ///
    /// `true` when the fp16 copy is resident and should be used
    fn resolve_half(&self, choice: Option<bool>) -> Result<bool, AnnSearchErrors> {
        if choice == Some(false) {
            return Ok(false);
        }
        if self.vectors_half.borrow().is_some() {
            return Ok(true);
        }
        if !self.half_in_range {
            if choice == Some(true) {
                println!("[WARNING] half_vectors: a value exceeds the fp16 range; searching on f32");
            }
            return Ok(false);
        }
        let extra = self.n * self.dim_padded * 2;
        let fits = memory_budget().is_none_or(|(active, budget)| {
            (active + extra) as f64 <= HALF_BUDGET_FRACTION * budget as f64
        });
        if choice.is_none() && !fits {
            return Ok(false);
        }
        let h = self.vectors.astype(MLX_FLOAT16, &self.stream)?;
        eval_all(&[&h], false)?;
        *self.vectors_half.borrow_mut() = Some(h);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        queries: &Array,
        n_queries: usize,
        entries: &[u32],
        n_entry: usize,
        routed: bool,
        entries_only: bool,
        k: usize,
        params: &CagraMlxSearchParams,
        hash_pref: usize,
    ) -> KnnResult<f32> {
        let (width, iters, keep, expand) = params.get_vals();
        let router = self.router.as_ref().filter(|_| routed);
        let keep = if router.is_some() {
            keep.saturating_sub(1)
        } else {
            0
        };
        if k == 0 || n_queries == 0 {
            return Ok((vec![Vec::new(); n_queries], vec![Vec::new(); n_queries]));
        }
        let expand = expand.max(1);
        let half = self.resolve_half(params.half_vectors)?;
        let lpn = lanes_per_neighbour(self.dim_padded);
        let total_slots = (expand * self.degree).max(32);
        let hash_pref = if lpn == LPN_MID {
            hash_pref.max(MID_HASH_SIZE)
        } else {
            hash_pref
        };
        let hash_size = plan_beam_search_threadgroup(
            self.dim_padded,
            total_slots,
            hash_pref.max((2 * (width + expand * self.degree)).next_power_of_two()),
            MLX_MAX_THREADGROUP_BYTES,
        )?;
        let occ_words = if lpn == LPN_MID {
            let used = (self.dim_padded + total_slots + hash_size) * size_of::<u32>();
            MID_MIN_TG_BYTES.saturating_sub(used) / size_of::<u32>()
        } else {
            0
        };
        let template = [
            ("DIM4", (self.dim_padded / 4) as i32),
            ("DEG", self.degree as i32),
            ("BW", width.max(1) as i32),
            ("HASH", hash_size as i32),
            ("EXPAND", expand as i32),
            ("N_ENTRY", n_entry as i32),
            ("MAX_ITERS", iters as i32),
            ("COSINE", (self.metric == Dist::Cosine) as i32),
            ("K_OUT", k as i32),
            ("N", self.n as i32),
            ("LPN", lpn as i32),
            ("R_TREES", router.map_or(0, |r| r.n_trees) as i32),
            ("R_DEPTH", router.map_or(0, |r| r.depth) as i32),
            ("KEEP", keep as i32),
            ("ENTRIES_ONLY", entries_only as i32),
            ("OCC", occ_words.max(1) as i32),
            ("RERANK", half as i32),
            ("RR", width.max(1).min((2 * k).max(RERANK_MIN)) as i32),
        ];
        let dummy_f = upload_rows(&[], 0, 4, 4);
        let dummy_u = upload_u32(&[]);
        let (rproj, rmed, loff, lids) = match router {
            Some(r) => (&r.proj, &r.med, &r.offsets, &r.ids),
            None => (&dummy_f, &dummy_f, &dummy_u, &dummy_u),
        };
        let half_guard = self.vectors_half.borrow();
        let (kernel, walk) = match half_guard.as_ref().filter(|_| half) {
            Some(h) => (&self.kernel_half, h),
            None => (&self.kernel, &self.vectors),
        };
        let mut pending = Vec::with_capacity(n_queries.div_ceil(MLX_QUERY_CHUNK));
        for start in (0..n_queries).step_by(MLX_QUERY_CHUNK) {
            let end = (start + MLX_QUERY_CHUNK).min(n_queries);
            let n_q = end - start;
            let ent = upload_u32(&entries[start * n_entry..end * n_entry]);
            let qbase = Array::from_u32(&[start as u32], &[1]);
            let shape = [n_q as i32, k as i32];
            let mut out = kernel.apply(
                &[
                    walk,
                    &self.norms,
                    &self.graph,
                    queries,
                    &ent,
                    &qbase,
                    rproj,
                    rmed,
                    loff,
                    lids,
                    &self.vectors,
                ],
                &[
                    OutputSpec {
                        shape: &shape,
                        dtype: MLX_UINT32,
                    },
                    OutputSpec {
                        shape: &shape,
                        dtype: MLX_FLOAT32,
                    },
                ],
                [32, n_q as i32, 1],
                [32, 1, 1],
                &template,
                &self.stream,
            )?;
            let dist = out.pop().expect("kernel has two outputs");
            let idx = out.pop().expect("kernel has two outputs");
            eval_all(&[&idx, &dist], true)?;
            pending.push((idx, dist));
        }

        let mut indices = Vec::with_capacity(n_queries);
        let mut distances = Vec::with_capacity(n_queries);
        for (idx, dist) in &pending {
            eval_all(&[idx, dist], false)?;
            for (ir, dr) in idx
                .as_u32()?
                .chunks_exact(k)
                .zip(dist.as_f32()?.chunks_exact(k))
            {
                let (i, d): (Vec<usize>, Vec<f32>) = ir
                    .iter()
                    .zip(dr)
                    .filter(|(&j, _)| (j as usize) < self.n)
                    // Cosine can round a self-distance to just under zero.
                    .map(|(&j, &v)| (j as usize, v.max(0.0)))
                    .unzip();
                indices.push(i);
                distances.push(d);
            }
        }
        Ok((indices, distances))
    }

    /// Returns the size of the searcher in bytes, host copy plus device copy
    ///
    /// ### Returns
    ///
    /// Number of bytes used
    pub fn memory_usage_bytes(&self) -> usize {
        let host = self.nav_graph.capacity() * size_of::<u32>();
        let norms = if self.metric == Dist::Cosine {
            self.n
        } else {
            1
        };
        let half = self
            .vectors_half
            .borrow()
            .as_ref()
            .map_or(0, |_| self.n * self.dim_padded * 2);
        let device = (self.n * self.dim_padded + norms) * size_of::<f32>()
            + half
            + self.n * self.degree * size_of::<u32>();
        std::mem::size_of_val(self) + host + device
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;

    /// Brute-force neighbours of each query, by the given metric.
    ///
    /// ### Params
    ///
    /// * `queries` - Row-major queries
    /// * `data` - Row-major database
    /// * `dim` - Dimensionality
    /// * `k` - Neighbours per query
    /// * `cosine` - Cosine instead of squared Euclidean
    ///
    /// ### Returns
    ///
    /// The `k` nearest ids per query, ascending
    pub(super) fn brute_force(
        queries: &[f32],
        data: &[f32],
        dim: usize,
        k: usize,
        cosine: bool,
    ) -> Vec<Vec<usize>> {
        queries
            .chunks_exact(dim)
            .map(|q| {
                let mut d: Vec<(f32, usize)> = data
                    .chunks_exact(dim)
                    .enumerate()
                    .map(|(j, x)| {
                        let v = if cosine {
                            1.0 - f32::dot_simd(q, x)
                                / (f32::calculate_l2_norm(q) * f32::calculate_l2_norm(x))
                        } else {
                            f32::euclidean_simd(q, x)
                        };
                        (v, j)
                    })
                    .collect();
                d.sort_by(|a, b| a.0.total_cmp(&b.0));
                d.into_iter().take(k).map(|(_, j)| j).collect()
            })
            .collect()
    }

    /// Exact kNN graph (self excluded), padded with the sentinel.
    ///
    /// ### Params
    ///
    /// * `data` - Row-major vectors
    /// * `dim` - Dimensionality
    /// * `k` - Degree
    /// * `cosine` - Cosine instead of squared Euclidean
    ///
    /// ### Returns
    ///
    /// Flat `n * k` graph
    fn brute_force_graph(data: &[f32], dim: usize, k: usize, cosine: bool) -> Vec<u32> {
        brute_force(data, data, dim, k + 1, cosine)
            .into_iter()
            .enumerate()
            .flat_map(|(i, row)| {
                let mut r: Vec<u32> = row
                    .into_iter()
                    .filter(|&j| j != i)
                    .take(k)
                    .map(|j| j as u32)
                    .collect();
                r.resize(k, 0x7FFF_FFFF);
                r
            })
            .collect()
    }

    /// Mean recall of `found` against `truth`.
    ///
    /// ### Params
    ///
    /// * `truth` - Ground truth per query
    /// * `found` - Result per query
    ///
    /// ### Returns
    ///
    /// Fraction of truth ids found
    pub(super) fn recall(truth: &[Vec<usize>], found: &[Vec<usize>]) -> f64 {
        let hits: usize = truth
            .iter()
            .zip(found)
            .map(|(t, f)| t.iter().filter(|g| f.contains(g)).count())
            .sum();
        hits as f64 / truth.iter().map(Vec::len).sum::<usize>() as f64
    }

    /// Uniform random rows in `[-10, 10)`.
    ///
    /// ### Params
    ///
    /// * `n` - Rows
    /// * `dim` - Columns
    /// * `seed` - RNG seed
    ///
    /// ### Returns
    ///
    /// Row-major data
    fn uniform(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n * dim)
            .map(|_| rng.random_range(-10.0..10.0))
            .collect()
    }

    #[test]
    fn test_mlx_cagra_plan_shrinks_the_hash_then_errors() {
        for budget in [16_384usize, 32_768, 49_152, 65_536] {
            for dim in [32usize, 128, 512, 1024] {
                let h = plan_beam_search_threadgroup(dim, 90, 2048, budget).unwrap();
                assert!(h.is_power_of_two() && (MIN_HASH_SIZE..=2048).contains(&h));
                assert!(
                    dim * 4 + 90 * 4 + h * 4 <= budget,
                    "dim {dim} budget {budget}"
                );
            }
        }
        assert_eq!(
            plan_beam_search_threadgroup(128, 90, 2048, 32_768).unwrap(),
            2048
        );
        assert_eq!(
            plan_beam_search_threadgroup(3072, 90, 2048, 16_384).unwrap(),
            512
        );
        // A 4096-wide row alone fills 16 KiB.
        assert!(plan_beam_search_threadgroup(4096, 90, 2048, 16_384).is_err());
    }

    #[test]
    fn test_mlx_cagra_star_graph() {
        let (n, dim, deg, k) = (50, 32, 10, 5);
        let mut data = vec![0.0f32; n * dim];
        for i in 1..n {
            for j in 0..dim {
                data[i * dim + j] = i as f32 * 0.1 + j as f32 * 0.001;
            }
        }
        let graph = brute_force_graph(&data, dim, deg, false);
        let s = CagraSearchMlx::new(&data, n, dim, Dist::SquaredEuclidean, graph, deg, 25).unwrap();
        let (idx, dist) = s
            .search(
                &vec![0.0; dim],
                1,
                k,
                Some(CagraMlxSearchParams::default()),
                None,
                42,
            )
            .unwrap();
        assert_eq!(idx[0], vec![0, 1, 2, 3, 4]);
        assert!(dist[0].windows(2).all(|w| w[0] <= w[1]));
    }

    /// Rows on an 8-dim subspace of `dim`, so beam search recall stays high
    /// at any width. The projection is fixed, so base and queries share it.
    ///
    /// ### Params
    ///
    /// * `n` - Rows
    /// * `dim` - Columns
    /// * `seed` - RNG seed for the latent coordinates
    ///
    /// ### Returns
    ///
    /// Row-major data
    fn latent(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let proj = uniform(8, dim, 999);
        let z = uniform(n, 8, seed);
        z.as_chunks::<8>()
            .0
            .iter()
            .flat_map(|zr| {
                (0..dim)
                    .map(|j| (0..8).map(|l| zr[l] * proj[l * dim + j]).sum::<f32>() / 10.0)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Recall on an exact graph, and the self-query finding every point.
    /// The widths cover one, four and eight lanes per neighbour.
    ///
    /// ### Params
    ///
    /// * `metric` - Metric under test
    fn check_recall(metric: Dist) {
        for (dim, lpn) in [(30usize, 1usize), (200, LPN_MID), (300, LPN_WIDE)] {
            assert_eq!(lanes_per_neighbour(dim.next_multiple_of(4)), lpn);
            let (n, deg, k, nq) = (2000, 16, 10, 100);
            let data = latent(n, dim, 123);
            let queries = latent(nq, dim, 9);
            let cosine = metric == Dist::Cosine;
            let graph = brute_force_graph(&data, dim, deg, cosine);
            let s = CagraSearchMlx::new(&data, n, dim, metric, graph, deg, 0).unwrap();

            let (idx, dist) = s.search(&queries, nq, k, None, None, 42).unwrap();
            let r = recall(&brute_force(&queries, &data, dim, k, cosine), &idx);
            assert!(r > 0.9, "{metric:?} dim {dim} recall {r}");
            assert!(dist.iter().all(|d| d.windows(2).all(|w| w[0] <= w[1])));

            let (idx, _) = s.self_search(k, None, None, 42).unwrap();
            assert!(idx.iter().enumerate().all(|(i, row)| row[0] == i));
            let r = recall(&brute_force(&data, &data, dim, k, cosine), &idx);
            assert!(r > 0.9, "{metric:?} dim {dim} self recall {r}");
        }
    }

    #[test]
    fn test_mlx_cagra_recall_euclidean() {
        check_recall(Dist::SquaredEuclidean);
    }

    #[test]
    fn test_mlx_cagra_recall_cosine() {
        check_recall(Dist::Cosine);
    }

    /// Forest router over `data`, built the way the NN-Descent build does.
    ///
    /// ### Params
    ///
    /// * `data` - Row-major vectors
    /// * `n` - Rows
    /// * `dim` - Dimensionality
    /// * `depth` - Levels per tree
    ///
    /// ### Returns
    ///
    /// The router over the first `N_ROUTER_TREES` trees
    fn host_router(data: &[f32], n: usize, dim: usize, depth: usize) -> ForestRouter<f32> {
        use crate::utils::rp_forest::{forest_projections, partition_trees, N_ROUTER_TREES};
        let (_, vecs) = forest_projections::<f32>(N_ROUTER_TREES, depth, dim, dim, 17);
        let mut dots = Vec::with_capacity(N_ROUTER_TREES * depth * n);
        for tree in &vecs {
            for v in tree {
                dots.extend(data.chunks_exact(dim).map(|x| f32::dot_simd(x, v)));
            }
        }
        let mut router = ForestRouter::empty(depth, dim);
        partition_trees(&dots, vecs, 0, n, depth, &mut router);
        router
    }

    /// Host routing and selection: the walk `find_entry_points` does, then
    /// the `n_entry - 1` closest non-medoid candidates.
    ///
    /// ### Params
    ///
    /// * `router` - Host router
    /// * `data` - Row-major vectors
    /// * `q` - One query
    /// * `n_entry` - Entries per query, medoid included
    /// * `medoid` - Excluded id
    /// * `cosine` - Cosine instead of squared Euclidean
    ///
    /// ### Returns
    ///
    /// Selected ids, ascending by distance
    fn host_entries(
        router: &ForestRouter<f32>,
        data: &[f32],
        q: &[f32],
        n_entry: usize,
        medoid: usize,
        cosine: bool,
    ) -> Vec<usize> {
        let dim = q.len();
        let mut scored: Vec<(f32, usize)> = router
            .find_entry_points(q, n_entry * 4)
            .into_iter()
            .filter(|&c| c != medoid)
            .map(|c| {
                let x = &data[c * dim..(c + 1) * dim];
                let d = if cosine {
                    1.0 - f32::dot_simd(q, x)
                        / (f32::calculate_l2_norm(q) * f32::calculate_l2_norm(x))
                } else {
                    f32::euclidean_simd(q, x)
                };
                (d, c)
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        scored
            .into_iter()
            .take(n_entry - 1)
            .map(|(_, c)| c)
            .collect()
    }

    /// Device routing against host routing: same entry sets, and the routed
    /// search keeps its recall.
    ///
    /// ### Params
    ///
    /// * `metric` - Metric under test
    /// * `dim` - Dimensionality
    fn check_routing_matches_host(metric: Dist, dim: usize) {
        let (n, deg, k, nq, depth) = (4000, 16, 10, 300, 6);
        let cosine = metric == Dist::Cosine;
        let data = latent(n, dim, 3);
        let queries = latent(nq, dim, 4);
        let graph = brute_force_graph(&data, dim, deg, cosine);
        let router = host_router(&data, n, dim, depth);
        let mut s = CagraSearchMlx::new(&data, n, dim, metric, graph, deg, 0).unwrap();
        s.attach_router(&router).unwrap();
        let n_entry = CagraMlxSearchParams::from_k(k).get_n_entry();

        let dev = s.routed_entries(&queries, nq, n_entry).unwrap();
        let same = queries
            .chunks_exact(dim)
            .zip(&dev)
            .filter(|(q, d)| {
                let mut h = host_entries(&router, &data, q, n_entry, 0, cosine);
                let mut d = (*d).clone();
                h.sort_unstable();
                d.sort_unstable();
                h == d
            })
            .count();
        assert!(
            same as f64 >= 0.98 * nq as f64,
            "{metric:?} dim {dim}: {same}/{nq} sets match"
        );

        let (idx, _) = s.search(&queries, nq, k, None, None, 0).unwrap();
        let r = recall(&brute_force(&queries, &data, dim, k, cosine), &idx);
        assert!(r > 0.95, "{metric:?} dim {dim} routed recall {r}");
    }

    #[test]
    fn test_mlx_cagra_routing_matches_host() {
        for dim in [30, 300] {
            check_routing_matches_host(Dist::SquaredEuclidean, dim);
            check_routing_matches_host(Dist::Cosine, dim);
        }
    }

    /// A beam that visits far more nodes than the table holds: without the
    /// reset the table fills and recall collapses.
    #[test]
    fn test_mlx_cagra_outgrows_the_hash_table() {
        let (n, dim, deg, k, nq) = (2000, 32, 15, 10, 20);
        let data = uniform(n, dim, 7);
        let queries = uniform(nq, dim, 8);
        let graph = brute_force_graph(&data, dim, deg, false);
        let s = CagraSearchMlx::new(&data, n, dim, Dist::SquaredEuclidean, graph, deg, 0).unwrap();
        let params = CagraMlxSearchParams::new(Some(64), Some(192), Some(8), Some(3), None);
        let entries = s.default_entry_points(nq, 8, 3);
        let q = Array::from_f32(&queries, &[nq as i32, dim as i32]);
        let (idx, _) = s
            .run(&q, nq, &entries, 8, false, false, k, &params, 128)
            .unwrap();
        let r = recall(&brute_force(&queries, &data, dim, k, false), &idx);
        assert!(r > 0.85, "recall {r}");
    }

    #[test]
    fn test_mlx_cagra_k_above_beam_and_odd_dim() {
        let (n, dim, deg) = (500, 7, 8);
        let data = uniform(n, dim, 5);
        let graph = brute_force_graph(&data, dim, deg, false);
        let s = CagraSearchMlx::new(&data, n, dim, Dist::SquaredEuclidean, graph, deg, 0).unwrap();
        let params = CagraMlxSearchParams::new(Some(8), Some(24), None, None, None);
        let (idx, _) = s
            .search(&data[..dim * 3], 3, 12, Some(params), None, 1)
            .unwrap();
        assert!(idx.iter().all(|row| row.len() == 8));
        assert!(s.search(&data[..dim * 2], 1, 5, None, None, 1).is_err());
        assert!(
            CagraSearchMlx::new(&data, n, dim, Dist::Manhattan, vec![0; n * deg], deg, 0).is_err()
        );
    }

    /// Inputs under `MLX_DEVICE_MIN_ELEMS` reach the kernel as `constant`,
    /// which fails to compile against its `device` casts unless padded.
    #[test]
    fn test_mlx_cagra_tiny_inputs() {
        let tiny = uniform(6, 1, 2);
        let graph = brute_force_graph(&tiny, 1, 3, false);
        let mut s = CagraSearchMlx::new(&tiny, 6, 1, Dist::SquaredEuclidean, graph, 3, 0).unwrap();
        let (idx, _) = s.search(&tiny[..1], 1, 3, None, None, 0).unwrap();
        assert_eq!(idx[0][0], 0);
        s.attach_router(&host_router(&tiny, 6, 1, 1)).unwrap();
        let (idx, _) = s.search(&tiny[..1], 1, 3, None, None, 0).unwrap();
        assert_eq!(idx[0][0], 0);
    }
}

/// Cross-check against the wgpu search on the same NN-Descent graph and the
/// same entry points.
#[cfg(all(test, feature = "gpu"))]
mod wgpu_tests {
    use super::tests::{brute_force, recall};
    use super::*;
    use crate::gpu::cagra_gpu_search::CagraGpuSearchParams;
    use crate::gpu::nndescent_gpu::NNDescentGpu;
    use cubecl::wgpu::WgpuDevice;
    use rand::rngs::StdRng;

    /// Both searches on one graph, recall within noise of each other.
    ///
    /// ### Params
    ///
    /// * `metric` - Metric under test
    fn cross_check(metric: Dist) {
        let (n, dim, k, nq) = (5000, 32, 15, 500);
        let mut rng = StdRng::seed_from_u64(11);
        let data: Vec<f32> = (0..(n + nq) * dim)
            .map(|_| rng.random_range(-1.0..1.0f32))
            .collect();
        let (base, queries) = data.split_at(n * dim);
        let mut index = NNDescentGpu::<f32>::build(
            (base, n, dim),
            metric,
            Some(30),
            None,
            None,
            None,
            None,
            None,
            None,
            42,
            Verbosity::Quiet,
            true,
            WgpuDevice::default().clone().into(),
        )
        .unwrap();
        let s = CagraSearchMlx::new(
            base,
            n,
            dim,
            metric,
            index.nav_graph().to_vec(),
            index.k,
            index.medoid,
        )
        .unwrap();
        let cosine = metric == Dist::Cosine;

        let truth = brute_force(queries, base, dim, k, cosine);
        // Default beam, then a narrow one that leaves recall off the ceiling.
        for (bw, iters, expand) in [(2 * k.max(16), 6 * k.max(16), 3), (16, 24, 1)] {
            let gp = CagraGpuSearchParams::new(Some(bw), Some(iters), None, Some(expand), None);
            let mp = CagraMlxSearchParams::new(Some(bw), Some(iters), None, Some(expand), None);
            let entries = index.query_entry_points(queries, nq, gp.get_n_entry());
            let (wgpu_idx, _) = index.query_batch_gpu(queries, nq, Some(gp), k, 42).unwrap();
            let (mlx_idx, _) = s
                .search(queries, nq, k, Some(mp), Some(&entries), 42)
                .unwrap();
            let (rw, rm) = (recall(&truth, &wgpu_idx), recall(&truth, &mlx_idx));
            println!("{metric:?} beam {bw} query recall: wgpu {rw:.4}, mlx {rm:.4}");
            assert!((rw - rm).abs() < 0.01, "wgpu {rw} mlx {rm}");
        }

        let knn_rows: Vec<u32> = index.knn_graph().iter().map(|&(p, _)| p).collect();
        let self_entries = self_entry_points(&knn_rows, index.k, n, N_ENTRY_POINTS_MLX, 42);
        let (wgpu_self, _) = index.self_query_gpu(k, None, 42).unwrap();
        let (mlx_self, _) = s.self_search(k, None, Some(&self_entries), 42).unwrap();
        let truth = brute_force(base, base, dim, k, cosine);
        let (rw, rm) = (recall(&truth, &wgpu_self), recall(&truth, &mlx_self));
        println!("{metric:?} self recall: wgpu {rw:.4}, mlx {rm:.4}");
        assert!((rw - rm).abs() < 0.01, "wgpu {rw} mlx {rm}");
    }

    #[test]
    fn test_mlx_cagra_matches_wgpu_euclidean() {
        cross_check(Dist::SquaredEuclidean);
    }

    #[test]
    fn test_mlx_cagra_matches_wgpu_cosine() {
        cross_check(Dist::Cosine);
    }
}
