//! Segment plan: how many bits each contiguous block of PCA dimensions gets.
//!
//! The dimensions arrive sorted by variance, so a dynamic programme over
//! [`SEGMENT_UNIT`]-wide blocks can spend more bits on the leading components
//! and fewer, or none, on the tail. The error model is the reference's,
//! `sum(var) / 2^b` per segment, not the `4^b` of rate-distortion theory.

//////////////
// Consts //
//////////////

/// Dimensions per planning unit. Segments are whole multiples of it, and the
/// padded dimensionality is too.
pub const SEGMENT_UNIT: usize = 64;

/// Widest code a segment may get. The reference's long-code inner product
/// loses precision above it.
pub const MAX_SEGMENT_BITS: usize = 13;

/// Bits the plan charges a segment for its two per-vector float factors.
const SEGMENT_FACTOR_BITS: usize = 64;

/// A plan with more segments must beat the current best by this factor to
/// replace it. Plans are visited in increasing segment count, so this keeps
/// the plan with fewer segments on a near tie.
const PLAN_TIE_MARGIN: f64 = 1.01;

///////////////
// SaqSegment //
///////////////

/// One contiguous block of PCA dimensions and its code width.
#[cfg_attr(feature = "serialise", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaqSegment {
    /// First padded dimension the segment covers
    pub start: usize,
    /// Number of dimensions, a multiple of [`SEGMENT_UNIT`]
    pub dim: usize,
    /// Bits per dimension, `0..=MAX_SEGMENT_BITS`. Zero drops the segment:
    /// only its norm is kept.
    pub bits: usize,
}

/// Plan with one segment over every dimension, plain CAQ.
///
/// ### Params
///
/// * `padded_dim` - Dimensionality, a multiple of [`SEGMENT_UNIT`]
/// * `bits` - Bits per dimension
///
/// ### Returns
///
/// The one-segment plan
pub fn single_segment_plan(padded_dim: usize, bits: usize) -> Vec<SaqSegment> {
    vec![SaqSegment {
        start: 0,
        dim: padded_dim,
        bits,
    }]
}

/// Best segment plan for a variance profile under a bit budget.
///
/// A port of the reference's DP. State `(segments used, units covered, bits
/// spent)` holds the least error reachable; a segment of `j` units at `b`
/// bits costs `64 j b + 64` bits and adds `sum(var) / 2^b`. A trailing 0-bit
/// segment costs nothing and adds its whole variance. The segment cap is
/// `units / 2` from two bits per dimension up and `units` below.
///
/// One deviation: the cap is at least one. The reference lets it reach zero
/// when the data fits a single unit, and then returns one 0-bit segment that
/// drops every dimension.
///
/// ### Params
///
/// * `variance` - Per-dimension variance in PCA order, length a multiple of
///   [`SEGMENT_UNIT`] (padding dimensions carry zero)
/// * `avg_bits` - Average bits per dimension the plan may spend
///
/// ### Returns
///
/// Segments in dimension order, covering every dimension
pub fn plan_segments(variance: &[f64], avg_bits: f32) -> Vec<SaqSegment> {
    let padded_dim = variance.len();
    debug_assert_eq!(padded_dim % SEGMENT_UNIT, 0);
    let units = padded_dim / SEGMENT_UNIT;

    // f32 arithmetic and truncation, as in the reference
    let tot_bits = (avg_bits * padded_dim as f32 + SEGMENT_FACTOR_BITS as f32) as usize;
    let max_segs = if avg_bits < 2.0 { units } else { units / 2 }.max(1);

    let unit_var: Vec<f64> = variance
        .as_chunks::<SEGMENT_UNIT>()
        .0
        .iter()
        .map(|c| c.iter().sum())
        .collect();

    // (error, previous unit, bits of the segment ending here)
    let stride_i = tot_bits + 1;
    let stride_ns = (units + 1) * stride_i;
    let at = |ns: usize, i: usize, b: usize| ns * stride_ns + i * stride_i + b;
    let mut f = vec![(f64::INFINITY, 0usize, 0usize); (max_segs + 1) * stride_ns];
    f[at(0, 0, 0)].0 = 0.0;

    let mut ans = (0, units, tot_bits);
    for ns in 0..=max_segs {
        for i in 0..=units {
            for used in 0..=tot_bits {
                let cur = f[at(ns, i, used)].0;
                if !cur.is_finite() {
                    continue;
                }
                if i == units {
                    if cur * PLAN_TIE_MARGIN < f[at(ans.0, ans.1, ans.2)].0 {
                        ans = (ns, i, used);
                    }
                    continue;
                }
                if ns == max_segs {
                    continue;
                }

                let mut var_sum = 0.0;
                for j in 1..=(units - i) {
                    var_sum += unit_var[i + j - 1];
                    for b in 1..=MAX_SEGMENT_BITS {
                        let next = used + b * j * SEGMENT_UNIT + SEGMENT_FACTOR_BITS;
                        if next > tot_bits {
                            break;
                        }
                        let err = cur + var_sum / (1u64 << b) as f64;
                        let slot = &mut f[at(ns + 1, i + j, next)];
                        if slot.0 > err {
                            *slot = (err, i, b);
                        }
                    }
                }
                // var_sum now covers every remaining unit: the 0-bit tail
                let slot = &mut f[at(ns + 1, units, used)];
                if slot.0 > cur + var_sum {
                    *slot = (cur + var_sum, i, 0);
                }
            }
        }
    }

    let (mut ns, mut i, mut used) = ans;
    let mut plan = Vec::new();
    while i > 0 {
        let (_, prev, bits) = f[at(ns, i, used)];
        let dim = (i - prev) * SEGMENT_UNIT;
        plan.push(SaqSegment {
            start: prev * SEGMENT_UNIT,
            dim,
            bits,
        });
        ns -= 1;
        i = prev;
        if bits > 0 {
            used -= bits * dim + SEGMENT_FACTOR_BITS;
        }
    }
    plan.reverse();
    plan
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// `(dim, bits)` pairs of a plan.
    fn shape(plan: &[SaqSegment]) -> Vec<(usize, usize)> {
        plan.iter().map(|s| (s.dim, s.bits)).collect()
    }

    /// Variance profiles the reference harness was run on, built in f32 as
    /// it was there.
    fn decay512() -> Vec<f64> {
        (0..512)
            .map(|d| (1.0f32 / (1.0f32 + d as f32 / 16.0f32)) as f64)
            .collect()
    }

    fn steep1024() -> Vec<f64> {
        (0..1024)
            .map(|d| {
                let a = 1.0f32 + d as f32 / 8.0f32;
                (1.0f32 / (a * a)) as f64
            })
            .collect()
    }

    /// Plans produced by the SAQ reference's `dynamic_programming`.
    #[test]
    #[allow(clippy::type_complexity)]
    fn test_plan_matches_the_reference() {
        let cases: [(Vec<f64>, f32, Vec<(usize, usize)>); 9] = [
            (decay512(), 1.0, vec![(256, 2), (256, 0)]),
            (decay512(), 1.5, vec![(128, 3), (320, 1), (64, 0)]),
            (decay512(), 2.0, vec![(64, 5), (320, 2), (128, 0)]),
            (decay512(), 4.0, vec![(64, 6), (192, 4), (256, 3)]),
            (decay512(), 6.0, vec![(64, 8), (192, 6), (256, 5)]),
            (vec![1.0; 256], 4.0, vec![(256, 4)]),
            (steep1024(), 1.0, vec![(64, 9), (128, 3), (832, 0)]),
            (
                steep1024(),
                3.0,
                vec![(64, 11), (128, 6), (192, 4), (320, 2), (320, 0)],
            ),
            (
                (0..128)
                    .map(|d| {
                        if d < 50 {
                            (1.0f32 / (1.0f32 + d as f32 / 4.0f32)) as f64
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                4.0,
                vec![(128, 4)],
            ),
        ];
        for (var, bits, expected) in cases {
            assert_eq!(
                shape(&plan_segments(&var, bits)),
                expected,
                "avg_bits {bits}"
            );
        }
    }

    #[test]
    fn test_plan_segments_are_contiguous_and_cover_every_dim() {
        let plan = plan_segments(&decay512(), 2.0);
        let mut next = 0;
        for s in &plan {
            assert_eq!(s.start, next);
            next += s.dim;
        }
        assert_eq!(next, 512);
    }

    /// The reference drops everything here; the cap of one keeps a real plan.
    #[test]
    fn test_single_unit_keeps_its_bits() {
        let var: Vec<f64> = (0..64).map(|d| 1.0 / (1.0 + d as f64)).collect();
        assert_eq!(shape(&plan_segments(&var, 4.0)), vec![(64, 4)]);
    }

    #[test]
    fn test_flat_variance_gives_one_segment() {
        assert_eq!(shape(&plan_segments(&vec![1.0; 512], 3.0)), vec![(512, 3)]);
    }
}
