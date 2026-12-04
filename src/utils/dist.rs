//! SIMD-optimised distance calculations (and other calculations useful across
//! the different indices) for all types of architectures.

#![allow(dead_code)]

use faer::RowRef;
use num_traits::Float;
use std::fmt::Display;
use std::iter::Sum;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;
use wide::{f32x4, f64x2};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(feature = "quantised")]
use half::bf16;
#[cfg(feature = "quantised")]
use num_traits::{FromPrimitive, ToPrimitive};
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
use std::arch::aarch64::*;

//////////////////
// Tuning knobs //
//////////////////

/// Number of independent accumulator chains in the SIMD reduction loops.
///
/// Heuristic and other libraries tend to use 4 here, too.
const SIMD_ACCUMULATORS: usize = 4;

////////////
// Helper //
////////////

/// Clamp negative distances to zero, in place.
///
/// Every metric in this crate has a non-negative range, so a value below zero
/// is always roundoff rather than a real distance and no metric check is needed
/// to decide that. Cosine is the one that produces them: `1 - dot / (|x| |y|)`
/// for a point against itself rounds the ratio just above 1 and lands one `f32`
/// ulp under zero. The GPU reductions drift a little further than the CPU ones.
///
/// The scan is over the `k` values a query returns, against the `n` distances
/// the search computed to find them, so it costs nothing worth measuring.
/// Doing it here rather than inside the distance kernels keeps it out of the
/// hot loop.
///
/// Worth keeping: one negative entry makes scikit-learn reject an entire
/// precomputed distance matrix, so a kNN graph handed to `DBSCAN` or a
/// `KNeighborsTransformer` is invalid without this.
///
/// Query paths that build their results as `Vec<(Vec<usize>, Vec<T>)>` should
/// call [`crate::utils::pack_knn_results`] instead, which applies this on the
/// way through. This one is for the paths that scatter results back into
/// original positions and already hold an `Option<Vec<Vec<T>>>`.
///
/// ### Params
///
/// * `distances` - Per-query distance rows, or `None` when the caller asked
///   for indices only
pub(crate) fn fix_neg_dist<T>(distances: &mut Option<Vec<Vec<T>>>)
where
    T: num_traits::Zero + PartialOrd,
{
    let Some(rows) = distances else {
        return;
    };
    for row in rows.iter_mut() {
        for d in row.iter_mut() {
            if *d < T::zero() {
                *d = T::zero();
            }
        }
    }
}

/// Enum for the Distance metric to use
#[derive(Clone, Debug, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serialise", derive(serde::Serialize, serde::Deserialize))]
pub enum Dist {
    /// Euclidean distance
    #[default]
    SquaredEuclidean,
    /// Cosine distance
    Cosine,
    /// Manhattan
    Manhattan,
}

/// Display implementation for Dist
impl Display for Dist {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Dist::SquaredEuclidean => "squared_euclidean",
            Dist::Cosine => "cosine",
            Dist::Manhattan => "manhattan",
        };
        write!(f, "{}", s)
    }
}

/// Parsing the approximate nearest neighbour distance
///
/// Currently squared Euclidean, Cosine and Manhattan distance are available.
///
/// ### Params
///
/// * `s` - The string that defines the tied summarisation type
///
/// ### Results
///
/// The `Dist` defining the distance metric to use for the approximate
/// neighbour search.
pub fn parse_ann_dist(s: &str) -> Option<Dist> {
    match s.to_lowercase().as_str() {
        "euclidean" | "l2" => Some(Dist::SquaredEuclidean),
        "cosine" => Some(Dist::Cosine),
        "manhattan" | "l1" => Some(Dist::Manhattan),
        _ => None,
    }
}

////////////////////
// VectorDistance //
////////////////////

//////////////////////
// SIMD for f32/f64 //
//////////////////////

/// Enum for the different architectures and potential SIMD levels
///
/// A level only means what the kernel it selects was compiled for. The 256- and
/// 512-bit kernels have to be hand-written against `std::arch` and carry a
/// `#[target_feature]` attribute to be real: `wide` picks its vector width from
/// `#[cfg(target_feature = "avx")]`, a compile-time cfg, so on a crate built for
/// the x86-64 baseline its `f32x8` is a pair of `f32x4` and every operation on
/// it is two SSE ops. That is why only [`SimdLevel::Sse`] and the aarch64 path
/// still use `wide`.
///
/// The variants are ordered by width, so they compare: `Scalar < Sse < Avx2 <
/// Avx512`. [`detect_simd_level`] uses that to clamp an `ANN_SEARCH_SIMD`
/// request to what the CPU can actually run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SimdLevel {
    /// Scalar version
    Scalar,
    /// 128-bit (also covers NEON which is used by Apple)
    Sse,
    /// 256-bit
    Avx2,
    /// 512-bit
    Avx512,
}

#[cfg(target_arch = "x86_64")]
static SIMD_LEVEL: OnceLock<SimdLevel> = OnceLock::new();

/// Function to detect which SIMD implementation to use
///
/// Only x86-64 needs a runtime probe, and it must keep one: a shipped crate
/// cannot assume AVX2 without an illegal-instruction crash on older hardware.
///
/// FMA is probed alongside AVX2 because the 256- and 512-bit kernels are
/// compiled with `#[target_feature(enable = "avx2,fma")]` and use
/// `_mm256_fmadd_ps`. Every part with AVX2 has FMA, but the level has to
/// promise what the kernels it selects actually require.
///
/// ### Returns
///
/// The widest SIMD level available on this target.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn detect_simd_level() -> SimdLevel {
    *SIMD_LEVEL.get_or_init(|| {
        let detected = if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
            SimdLevel::Avx512
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            SimdLevel::Avx2
        } else if is_x86_feature_detected!("sse4.1") {
            SimdLevel::Sse
        } else {
            SimdLevel::Scalar
        };
        cap_simd_level(detected)
    })
}

/// Lower the detected level if `ANN_SEARCH_SIMD` asks for it
///
/// Downgrade only. Naming a level the CPU does not have would run an illegal
/// instruction, so a request above `detected` is refused rather than honoured.
/// This exists because the width a kernel runs at is otherwise invisible from
/// outside the process: the answers are identical either way, so the only way
/// to price one path against another is to force it. Read once, inside the
/// `OnceLock`, so it costs nothing per call.
///
/// ### Params
///
/// * `detected` - The widest level this CPU actually supports
///
/// ### Returns
///
/// The requested level when it is no wider than `detected`, else `detected`.
#[cfg(target_arch = "x86_64")]
fn cap_simd_level(detected: SimdLevel) -> SimdLevel {
    let Ok(request) = std::env::var("ANN_SEARCH_SIMD") else {
        return detected;
    };
    // Set-but-empty is how a shell passes "no opinion", so treat it as unset
    // rather than shouting about an unknown level.
    if request.trim().is_empty() {
        return detected;
    }

    let requested = match request.trim().to_lowercase().as_str() {
        "scalar" => SimdLevel::Scalar,
        "sse" => SimdLevel::Sse,
        "avx2" => SimdLevel::Avx2,
        "avx512" => SimdLevel::Avx512,
        other => {
            eprintln!("ANN_SEARCH_SIMD: unknown level {other:?}, using {detected:?}");
            return detected;
        }
    };

    if requested > detected {
        eprintln!("ANN_SEARCH_SIMD: this CPU cannot run {requested:?}, using {detected:?}");
        return detected;
    }
    requested
}

/// Function to detect which SIMD implementation to use
///
/// NEON is part of the aarch64 baseline, so this is a constant and the whole
/// dispatch folds away at compile time.
///
/// ### Returns
///
/// [`SimdLevel::Sse`], the 128-bit path, which is what NEON provides.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub const fn detect_simd_level() -> SimdLevel {
    SimdLevel::Sse
}

/// Function to detect which SIMD implementation to use
///
/// ### Returns
///
/// [`SimdLevel::Scalar`] on targets with no supported vector path.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
pub const fn detect_simd_level() -> SimdLevel {
    SimdLevel::Scalar
}

/// Trait for SIMD-optimised operations
///
/// This includes Euclidean distance, dot products, L1/2 normalisations and
/// addition/subtraction operations.
pub trait SimdDistance: Sized + Copy {
    /// Calculate (squared) Euclidean distance via SIMD
    ///
    /// ### Params
    ///
    /// * `a` - Slice of vector a
    /// * `b` - Slice of vector b
    ///
    /// ### Returns
    ///
    /// Squared Euclidean distance
    fn euclidean_simd(a: &[Self], b: &[Self]) -> Self;

    /// Calculate dot product via SIMD
    ///
    /// ### Params
    ///
    /// * `a` - Slice of vector a
    /// * `b` - Slice of vector b
    ///
    /// ### Returns
    ///
    /// Dot product
    fn dot_simd(a: &[Self], b: &[Self]) -> Self;

    /// Calculate Manhattan distance via SIMD
    ///
    /// ### Params
    ///
    /// * `a` - Slice of vector a
    /// * `b` - Slice of vector b
    ///
    /// ### Returns
    ///
    /// Manhattan distance
    fn manhattan_simd(a: &[Self], b: &[Self]) -> Self;

    /// Squared Euclidean distance against four rows at once
    ///
    /// Scoring four candidates in one pass keeps four independent accumulator
    /// chains and four outstanding row loads in flight, which matters on a
    /// graph walk where the neighbour rows are a gather. Callers that cannot
    /// fill a group of four should use [`SimdDistance::euclidean_simd`] for the
    /// remainder rather than padding.
    ///
    /// The default implementation is four separate calls, which is correct but
    /// buys nothing; override it where the batching pays.
    ///
    /// ### Params
    ///
    /// * `q` - Query row
    /// * `y` - Four candidate rows, each the same length as `q`
    ///
    /// ### Returns
    ///
    /// The four squared distances, in input order.
    #[inline]
    fn euclidean_simd_batch_4(q: &[Self], y: [&[Self]; 4]) -> [Self; 4] {
        [
            Self::euclidean_simd(q, y[0]),
            Self::euclidean_simd(q, y[1]),
            Self::euclidean_simd(q, y[2]),
            Self::euclidean_simd(q, y[3]),
        ]
    }

    /// Dot product against four rows at once
    ///
    /// See [`SimdDistance::euclidean_simd_batch_4`] for the rationale and the
    /// tail-handling contract.
    ///
    /// ### Params
    ///
    /// * `q` - Query row
    /// * `y` - Four candidate rows, each the same length as `q`
    ///
    /// ### Returns
    ///
    /// The four dot products, in input order.
    #[inline]
    fn dot_simd_batch_4(q: &[Self], y: [&[Self]; 4]) -> [Self; 4] {
        [
            Self::dot_simd(q, y[0]),
            Self::dot_simd(q, y[1]),
            Self::dot_simd(q, y[2]),
            Self::dot_simd(q, y[3]),
        ]
    }

    /// Manhattan distance against four rows at once
    ///
    /// See [`SimdDistance::euclidean_simd_batch_4`] for the rationale and the
    /// tail-handling contract.
    ///
    /// ### Params
    ///
    /// * `q` - Query row
    /// * `y` - Four candidate rows, each the same length as `q`
    ///
    /// ### Returns
    ///
    /// The four distances, in input order.
    #[inline]
    fn manhattan_simd_batch_4(q: &[Self], y: [&[Self]; 4]) -> [Self; 4] {
        [
            Self::manhattan_simd(q, y[0]),
            Self::manhattan_simd(q, y[1]),
            Self::manhattan_simd(q, y[2]),
            Self::manhattan_simd(q, y[3]),
        ]
    }

    /// Calculate Canberra distance via SIMD
    ///
    /// ### Params
    ///
    /// * `a` - Slice of vector a
    /// * `b` - Slice of vector b
    ///
    /// ### Returns
    ///
    /// Canberra distance
    fn canberra_simd(a: &[Self], b: &[Self]) -> Self;

    /// Subtracts one vector from the other
    ///
    /// ### Params
    ///
    /// * `a` - Slice of vector a
    /// * `b` - Slice of vector b
    ///
    /// ### Returns
    ///
    /// Subtracted vector
    fn subtract_simd(a: &[Self], b: &[Self]) -> Vec<Self>;

    /// Adds one vector to the other
    ///
    /// ### Params
    ///
    /// * `a` - Slice of vector a
    /// * `b` - Slice of vector b
    ///
    /// ### Returns
    ///
    /// Added vector
    fn add_simd(a: &[Self], b: &[Self]) -> Vec<Self>;

    /// Adds src to dst
    ///
    /// ### Params
    ///
    /// * `a` - Mutable reference of vector a
    /// * `b` - Slice of vector b
    fn add_assign_simd(dst: &mut [Self], src: &[Self]);

    /// Calculate the norm
    ///
    /// ### Params
    ///
    /// * `vec` - Slice of vector for which to calculate the norm
    ///
    /// ### Returns
    ///
    /// L2 Norm of the vector
    fn calculate_l2_norm(vec: &[Self]) -> Self;

    /// Calculate the L1 norm
    ///
    /// ### Params
    ///
    /// * `vec` - Slice of vector for which to calculate the norm
    ///
    /// ### Returns
    ///
    /// L1 Norm of the vector
    fn calculate_l1_norm(vec: &[Self]) -> Self;
}

///////////////////
// f32 Euclidean //
///////////////////

/// Euclidean distance - f32, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Squared euclidean distance
#[inline(always)]
fn euclidean_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// Euclidean distance - f32, optimised for 128 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Squared euclidean distance
#[inline(always)]
fn euclidean_f32_sse(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let block = 4 * SIMD_ACCUMULATORS;

    let mut acc0 = f32x4::ZERO;
    let mut acc1 = f32x4::ZERO;
    let mut acc2 = f32x4::ZERO;
    let mut acc3 = f32x4::ZERO;

    let mut offset = 0;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        while offset + block <= len {
            let d0 = f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]))
                - f32x4::from(*(b_ptr.add(offset) as *const [f32; 4]));
            let d1 = f32x4::from(*(a_ptr.add(offset + 4) as *const [f32; 4]))
                - f32x4::from(*(b_ptr.add(offset + 4) as *const [f32; 4]));
            let d2 = f32x4::from(*(a_ptr.add(offset + 8) as *const [f32; 4]))
                - f32x4::from(*(b_ptr.add(offset + 8) as *const [f32; 4]));
            let d3 = f32x4::from(*(a_ptr.add(offset + 12) as *const [f32; 4]))
                - f32x4::from(*(b_ptr.add(offset + 12) as *const [f32; 4]));

            acc0 += d0 * d0;
            acc1 += d1 * d1;
            acc2 += d2 * d2;
            acc3 += d3 * d3;
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 4 <= len {
            let d = f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]))
                - f32x4::from(*(b_ptr.add(offset) as *const [f32; 4]));
            acc0 += d * d;
            offset += 4;
        }
    }

    let mut sum = ((acc0 + acc1) + (acc2 + acc3)).reduce_add();
    for i in offset..len {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

/// Euclidean distance - f32, optimised for 256 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Squared euclidean distance
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn euclidean_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let block = 8 * SIMD_ACCUMULATORS;
    let mut offset = 0;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        while offset + block <= len {
            let d0 = _mm256_sub_ps(
                _mm256_loadu_ps(a_ptr.add(offset)),
                _mm256_loadu_ps(b_ptr.add(offset)),
            );
            let d1 = _mm256_sub_ps(
                _mm256_loadu_ps(a_ptr.add(offset + 8)),
                _mm256_loadu_ps(b_ptr.add(offset + 8)),
            );
            let d2 = _mm256_sub_ps(
                _mm256_loadu_ps(a_ptr.add(offset + 16)),
                _mm256_loadu_ps(b_ptr.add(offset + 16)),
            );
            let d3 = _mm256_sub_ps(
                _mm256_loadu_ps(a_ptr.add(offset + 24)),
                _mm256_loadu_ps(b_ptr.add(offset + 24)),
            );

            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            acc2 = _mm256_fmadd_ps(d2, d2, acc2);
            acc3 = _mm256_fmadd_ps(d3, d3, acc3);
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 8 <= len {
            let d = _mm256_sub_ps(
                _mm256_loadu_ps(a_ptr.add(offset)),
                _mm256_loadu_ps(b_ptr.add(offset)),
            );
            acc0 = _mm256_fmadd_ps(d, d, acc0);
            offset += 8;
        }

        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut sum = hsum_f32_avx2(acc);

        for i in offset..len {
            let d = a[i] - b[i];
            sum += d * d;
        }
        sum
    }
}

/// Euclidean distance - f32, optimised for 512 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Squared euclidean distance
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn euclidean_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let block = 16 * SIMD_ACCUMULATORS;
    let mut offset = 0;

    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();

        while offset + block <= len {
            let d0 = _mm512_sub_ps(
                _mm512_loadu_ps(a.as_ptr().add(offset)),
                _mm512_loadu_ps(b.as_ptr().add(offset)),
            );
            let d1 = _mm512_sub_ps(
                _mm512_loadu_ps(a.as_ptr().add(offset + 16)),
                _mm512_loadu_ps(b.as_ptr().add(offset + 16)),
            );
            let d2 = _mm512_sub_ps(
                _mm512_loadu_ps(a.as_ptr().add(offset + 32)),
                _mm512_loadu_ps(b.as_ptr().add(offset + 32)),
            );
            let d3 = _mm512_sub_ps(
                _mm512_loadu_ps(a.as_ptr().add(offset + 48)),
                _mm512_loadu_ps(b.as_ptr().add(offset + 48)),
            );

            acc0 = _mm512_fmadd_ps(d0, d0, acc0);
            acc1 = _mm512_fmadd_ps(d1, d1, acc1);
            acc2 = _mm512_fmadd_ps(d2, d2, acc2);
            acc3 = _mm512_fmadd_ps(d3, d3, acc3);
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 16 <= len {
            let d = _mm512_sub_ps(
                _mm512_loadu_ps(a.as_ptr().add(offset)),
                _mm512_loadu_ps(b.as_ptr().add(offset)),
            );
            acc0 = _mm512_fmadd_ps(d, d, acc0);
            offset += 16;
        }

        let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        let mut sum = _mm512_reduce_add_ps(acc);

        for i in offset..len {
            let d = a[i] - b[i];
            sum += d * d;
        }
        sum
    }
}

///////////////////
// f64 Euclidean //
///////////////////

/// Euclidean distance - f64, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Squared euclidean distance
#[inline(always)]
fn euclidean_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// Euclidean distance - f64, optimised for 128 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Squared euclidean distance
#[inline(always)]
fn euclidean_f64_sse(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let block = 2 * SIMD_ACCUMULATORS;

    let mut acc0 = f64x2::ZERO;
    let mut acc1 = f64x2::ZERO;
    let mut acc2 = f64x2::ZERO;
    let mut acc3 = f64x2::ZERO;

    let mut offset = 0;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        while offset + block <= len {
            let d0 = f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]))
                - f64x2::from(*(b_ptr.add(offset) as *const [f64; 2]));
            let d1 = f64x2::from(*(a_ptr.add(offset + 2) as *const [f64; 2]))
                - f64x2::from(*(b_ptr.add(offset + 2) as *const [f64; 2]));
            let d2 = f64x2::from(*(a_ptr.add(offset + 4) as *const [f64; 2]))
                - f64x2::from(*(b_ptr.add(offset + 4) as *const [f64; 2]));
            let d3 = f64x2::from(*(a_ptr.add(offset + 6) as *const [f64; 2]))
                - f64x2::from(*(b_ptr.add(offset + 6) as *const [f64; 2]));

            acc0 += d0 * d0;
            acc1 += d1 * d1;
            acc2 += d2 * d2;
            acc3 += d3 * d3;
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 2 <= len {
            let d = f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]))
                - f64x2::from(*(b_ptr.add(offset) as *const [f64; 2]));
            acc0 += d * d;
            offset += 2;
        }
    }

    let mut sum = ((acc0 + acc1) + (acc2 + acc3)).reduce_add();
    for i in offset..len {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

/// Euclidean distance - f64, optimised for 256 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Squared euclidean distance
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn euclidean_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let block = 4 * SIMD_ACCUMULATORS;
    let mut offset = 0;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();

        while offset + block <= len {
            let d0 = _mm256_sub_pd(
                _mm256_loadu_pd(a_ptr.add(offset)),
                _mm256_loadu_pd(b_ptr.add(offset)),
            );
            let d1 = _mm256_sub_pd(
                _mm256_loadu_pd(a_ptr.add(offset + 4)),
                _mm256_loadu_pd(b_ptr.add(offset + 4)),
            );
            let d2 = _mm256_sub_pd(
                _mm256_loadu_pd(a_ptr.add(offset + 8)),
                _mm256_loadu_pd(b_ptr.add(offset + 8)),
            );
            let d3 = _mm256_sub_pd(
                _mm256_loadu_pd(a_ptr.add(offset + 12)),
                _mm256_loadu_pd(b_ptr.add(offset + 12)),
            );

            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
            acc1 = _mm256_fmadd_pd(d1, d1, acc1);
            acc2 = _mm256_fmadd_pd(d2, d2, acc2);
            acc3 = _mm256_fmadd_pd(d3, d3, acc3);
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 4 <= len {
            let d = _mm256_sub_pd(
                _mm256_loadu_pd(a_ptr.add(offset)),
                _mm256_loadu_pd(b_ptr.add(offset)),
            );
            acc0 = _mm256_fmadd_pd(d, d, acc0);
            offset += 4;
        }

        let acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        let mut sum = hsum_f64_avx2(acc);

        for i in offset..len {
            let d = a[i] - b[i];
            sum += d * d;
        }
        sum
    }
}

/// Euclidean distance - f64, optimised for 512 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Squared euclidean distance
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn euclidean_f64_avx512(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let block = 8 * SIMD_ACCUMULATORS;
    let mut offset = 0;

    unsafe {
        let mut acc0 = _mm512_setzero_pd();
        let mut acc1 = _mm512_setzero_pd();
        let mut acc2 = _mm512_setzero_pd();
        let mut acc3 = _mm512_setzero_pd();

        while offset + block <= len {
            let d0 = _mm512_sub_pd(
                _mm512_loadu_pd(a.as_ptr().add(offset)),
                _mm512_loadu_pd(b.as_ptr().add(offset)),
            );
            let d1 = _mm512_sub_pd(
                _mm512_loadu_pd(a.as_ptr().add(offset + 8)),
                _mm512_loadu_pd(b.as_ptr().add(offset + 8)),
            );
            let d2 = _mm512_sub_pd(
                _mm512_loadu_pd(a.as_ptr().add(offset + 16)),
                _mm512_loadu_pd(b.as_ptr().add(offset + 16)),
            );
            let d3 = _mm512_sub_pd(
                _mm512_loadu_pd(a.as_ptr().add(offset + 24)),
                _mm512_loadu_pd(b.as_ptr().add(offset + 24)),
            );

            acc0 = _mm512_fmadd_pd(d0, d0, acc0);
            acc1 = _mm512_fmadd_pd(d1, d1, acc1);
            acc2 = _mm512_fmadd_pd(d2, d2, acc2);
            acc3 = _mm512_fmadd_pd(d3, d3, acc3);
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 8 <= len {
            let d = _mm512_sub_pd(
                _mm512_loadu_pd(a.as_ptr().add(offset)),
                _mm512_loadu_pd(b.as_ptr().add(offset)),
            );
            acc0 = _mm512_fmadd_pd(d, d, acc0);
            offset += 8;
        }

        let acc = _mm512_add_pd(_mm512_add_pd(acc0, acc1), _mm512_add_pd(acc2, acc3));
        let mut sum = _mm512_reduce_add_pd(acc);

        for i in offset..len {
            let d = a[i] - b[i];
            sum += d * d;
        }
        sum
    }
}

/////////////////////
// f32 dot product //
/////////////////////

/// Dot product - f32, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Dot product
#[inline(always)]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Dot product - f32, optimised for 128-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Dot product
#[inline(always)]
fn dot_f32_sse(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let block = 4 * SIMD_ACCUMULATORS;

    let mut acc0 = f32x4::ZERO;
    let mut acc1 = f32x4::ZERO;
    let mut acc2 = f32x4::ZERO;
    let mut acc3 = f32x4::ZERO;

    let mut offset = 0;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        while offset + block <= len {
            let a0 = f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]));
            let b0 = f32x4::from(*(b_ptr.add(offset) as *const [f32; 4]));
            let a1 = f32x4::from(*(a_ptr.add(offset + 4) as *const [f32; 4]));
            let b1 = f32x4::from(*(b_ptr.add(offset + 4) as *const [f32; 4]));
            let a2 = f32x4::from(*(a_ptr.add(offset + 8) as *const [f32; 4]));
            let b2 = f32x4::from(*(b_ptr.add(offset + 8) as *const [f32; 4]));
            let a3 = f32x4::from(*(a_ptr.add(offset + 12) as *const [f32; 4]));
            let b3 = f32x4::from(*(b_ptr.add(offset + 12) as *const [f32; 4]));

            acc0 += a0 * b0;
            acc1 += a1 * b1;
            acc2 += a2 * b2;
            acc3 += a3 * b3;
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 4 <= len {
            acc0 += f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]))
                * f32x4::from(*(b_ptr.add(offset) as *const [f32; 4]));
            offset += 4;
        }
    }

    let mut sum = ((acc0 + acc1) + (acc2 + acc3)).reduce_add();
    for i in offset..len {
        sum += a[i] * b[i];
    }
    sum
}

/// Dot product - f32, optimised for 256-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Dot product
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let block = 8 * SIMD_ACCUMULATORS;
    let mut offset = 0;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        while offset + block <= len {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a_ptr.add(offset)),
                _mm256_loadu_ps(b_ptr.add(offset)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a_ptr.add(offset + 8)),
                _mm256_loadu_ps(b_ptr.add(offset + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a_ptr.add(offset + 16)),
                _mm256_loadu_ps(b_ptr.add(offset + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a_ptr.add(offset + 24)),
                _mm256_loadu_ps(b_ptr.add(offset + 24)),
                acc3,
            );
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 8 <= len {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a_ptr.add(offset)),
                _mm256_loadu_ps(b_ptr.add(offset)),
                acc0,
            );
            offset += 8;
        }

        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut sum = hsum_f32_avx2(acc);

        for i in offset..len {
            sum += a[i] * b[i];
        }
        sum
    }
}

/// Dot product - f32, optimised for 512-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Dot product
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let block = 16 * SIMD_ACCUMULATORS;
    let mut offset = 0;

    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();

        while offset + block <= len {
            let a0 = _mm512_loadu_ps(a.as_ptr().add(offset));
            let b0 = _mm512_loadu_ps(b.as_ptr().add(offset));
            let a1 = _mm512_loadu_ps(a.as_ptr().add(offset + 16));
            let b1 = _mm512_loadu_ps(b.as_ptr().add(offset + 16));
            let a2 = _mm512_loadu_ps(a.as_ptr().add(offset + 32));
            let b2 = _mm512_loadu_ps(b.as_ptr().add(offset + 32));
            let a3 = _mm512_loadu_ps(a.as_ptr().add(offset + 48));
            let b3 = _mm512_loadu_ps(b.as_ptr().add(offset + 48));

            acc0 = _mm512_fmadd_ps(a0, b0, acc0);
            acc1 = _mm512_fmadd_ps(a1, b1, acc1);
            acc2 = _mm512_fmadd_ps(a2, b2, acc2);
            acc3 = _mm512_fmadd_ps(a3, b3, acc3);
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 16 <= len {
            acc0 = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.as_ptr().add(offset)),
                _mm512_loadu_ps(b.as_ptr().add(offset)),
                acc0,
            );
            offset += 16;
        }

        let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        let mut sum = _mm512_reduce_add_ps(acc);

        for i in offset..len {
            sum += a[i] * b[i];
        }
        sum
    }
}

/////////////////////
// f64 dot product //
/////////////////////

/// Dot product - f64, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Dot product
#[inline(always)]
fn dot_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Dot product - f64, optimised for 128-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Dot product
#[inline(always)]
fn dot_f64_sse(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let block = 2 * SIMD_ACCUMULATORS;

    let mut acc0 = f64x2::ZERO;
    let mut acc1 = f64x2::ZERO;
    let mut acc2 = f64x2::ZERO;
    let mut acc3 = f64x2::ZERO;

    let mut offset = 0;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        while offset + block <= len {
            let a0 = f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]));
            let b0 = f64x2::from(*(b_ptr.add(offset) as *const [f64; 2]));
            let a1 = f64x2::from(*(a_ptr.add(offset + 2) as *const [f64; 2]));
            let b1 = f64x2::from(*(b_ptr.add(offset + 2) as *const [f64; 2]));
            let a2 = f64x2::from(*(a_ptr.add(offset + 4) as *const [f64; 2]));
            let b2 = f64x2::from(*(b_ptr.add(offset + 4) as *const [f64; 2]));
            let a3 = f64x2::from(*(a_ptr.add(offset + 6) as *const [f64; 2]));
            let b3 = f64x2::from(*(b_ptr.add(offset + 6) as *const [f64; 2]));

            acc0 += a0 * b0;
            acc1 += a1 * b1;
            acc2 += a2 * b2;
            acc3 += a3 * b3;
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 2 <= len {
            acc0 += f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]))
                * f64x2::from(*(b_ptr.add(offset) as *const [f64; 2]));
            offset += 2;
        }
    }

    let mut sum = ((acc0 + acc1) + (acc2 + acc3)).reduce_add();
    for i in offset..len {
        sum += a[i] * b[i];
    }
    sum
}

/// Dot product - f64, optimised for 256-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Dot product
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let block = 4 * SIMD_ACCUMULATORS;
    let mut offset = 0;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();

        while offset + block <= len {
            acc0 = _mm256_fmadd_pd(
                _mm256_loadu_pd(a_ptr.add(offset)),
                _mm256_loadu_pd(b_ptr.add(offset)),
                acc0,
            );
            acc1 = _mm256_fmadd_pd(
                _mm256_loadu_pd(a_ptr.add(offset + 4)),
                _mm256_loadu_pd(b_ptr.add(offset + 4)),
                acc1,
            );
            acc2 = _mm256_fmadd_pd(
                _mm256_loadu_pd(a_ptr.add(offset + 8)),
                _mm256_loadu_pd(b_ptr.add(offset + 8)),
                acc2,
            );
            acc3 = _mm256_fmadd_pd(
                _mm256_loadu_pd(a_ptr.add(offset + 12)),
                _mm256_loadu_pd(b_ptr.add(offset + 12)),
                acc3,
            );
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 4 <= len {
            acc0 = _mm256_fmadd_pd(
                _mm256_loadu_pd(a_ptr.add(offset)),
                _mm256_loadu_pd(b_ptr.add(offset)),
                acc0,
            );
            offset += 4;
        }

        let acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        let mut sum = hsum_f64_avx2(acc);

        for i in offset..len {
            sum += a[i] * b[i];
        }
        sum
    }
}

/// Dot product - f64, optimised for 512-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Dot product
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn dot_f64_avx512(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let block = 8 * SIMD_ACCUMULATORS;
    let mut offset = 0;

    unsafe {
        let mut acc0 = _mm512_setzero_pd();
        let mut acc1 = _mm512_setzero_pd();
        let mut acc2 = _mm512_setzero_pd();
        let mut acc3 = _mm512_setzero_pd();

        while offset + block <= len {
            let a0 = _mm512_loadu_pd(a.as_ptr().add(offset));
            let b0 = _mm512_loadu_pd(b.as_ptr().add(offset));
            let a1 = _mm512_loadu_pd(a.as_ptr().add(offset + 8));
            let b1 = _mm512_loadu_pd(b.as_ptr().add(offset + 8));
            let a2 = _mm512_loadu_pd(a.as_ptr().add(offset + 16));
            let b2 = _mm512_loadu_pd(b.as_ptr().add(offset + 16));
            let a3 = _mm512_loadu_pd(a.as_ptr().add(offset + 24));
            let b3 = _mm512_loadu_pd(b.as_ptr().add(offset + 24));

            acc0 = _mm512_fmadd_pd(a0, b0, acc0);
            acc1 = _mm512_fmadd_pd(a1, b1, acc1);
            acc2 = _mm512_fmadd_pd(a2, b2, acc2);
            acc3 = _mm512_fmadd_pd(a3, b3, acc3);
            offset += block;
        }

        // Whole vectors that did not fill a block.
        while offset + 8 <= len {
            acc0 = _mm512_fmadd_pd(
                _mm512_loadu_pd(a.as_ptr().add(offset)),
                _mm512_loadu_pd(b.as_ptr().add(offset)),
                acc0,
            );
            offset += 8;
        }

        let acc = _mm512_add_pd(_mm512_add_pd(acc0, acc1), _mm512_add_pd(acc2, acc3));
        let mut sum = _mm512_reduce_add_pd(acc);

        for i in offset..len {
            sum += a[i] * b[i];
        }
        sum
    }
}

///////////////
// Manhattan //
///////////////

///////////////////
// f32 Manhattan //
///////////////////

/// Manhattan distance - f32, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Manhattan distance (L1)
#[inline(always)]
fn manhattan_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).sum()
}

/// Manhattan distance - f32, 128-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Manhattan distance (L1)
#[inline(always)]
fn manhattan_f32_sse(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 4;
    let mut acc = f32x4::ZERO;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let va = f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]));
            let vb = f32x4::from(*(b_ptr.add(offset) as *const [f32; 4]));
            acc += (va - vb).abs();
        }
    }

    let mut sum = acc.reduce_add();
    for i in (chunks * 4)..len {
        sum += (a[i] - b[i]).abs();
    }
    sum
}

/// Manhattan distance - f32, 256-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Manhattan distance (L1)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn manhattan_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        // AVX2 has no float absolute value, so clear the sign bit instead.
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let offset = i * 8;
            let diff = _mm256_sub_ps(
                _mm256_loadu_ps(a.as_ptr().add(offset)),
                _mm256_loadu_ps(b.as_ptr().add(offset)),
            );
            acc = _mm256_add_ps(acc, _mm256_andnot_ps(sign_mask, diff));
        }

        let mut sum = hsum_f32_avx2(acc);
        for i in (chunks * 8)..len {
            sum += (a[i] - b[i]).abs();
        }
        sum
    }
}

/// Manhattan distance - f32, 512-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Manhattan distance (L1)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn manhattan_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
            let diff = _mm512_sub_ps(va, vb);
            acc = _mm512_add_ps(acc, _mm512_abs_ps(diff));
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        for i in (chunks * 16)..len {
            sum += (a[i] - b[i]).abs();
        }
        sum
    }
}

///////////////////
// f64 Manhattan //
///////////////////

/// Manhattan distance - f64, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Manhattan distance (L1)
#[inline(always)]
fn manhattan_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).sum()
}

/// Manhattan distance - f64, 128-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Manhattan distance (L1)
#[inline(always)]
fn manhattan_f64_sse(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 2;
    let mut acc = f64x2::ZERO;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        for i in 0..chunks {
            let offset = i * 2;
            let va = f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]));
            let vb = f64x2::from(*(b_ptr.add(offset) as *const [f64; 2]));
            acc += (va - vb).abs();
        }
    }

    let mut sum = acc.reduce_add();
    if len % 2 == 1 {
        sum += (a[len - 1] - b[len - 1]).abs();
    }
    sum
}

/// Manhattan distance - f64, 256-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Manhattan distance (L1)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn manhattan_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // AVX2 has no float absolute value, so clear the sign bit instead.
        let sign_mask = _mm256_set1_pd(-0.0);
        let mut acc = _mm256_setzero_pd();

        for i in 0..chunks {
            let offset = i * 4;
            let diff = _mm256_sub_pd(
                _mm256_loadu_pd(a_ptr.add(offset)),
                _mm256_loadu_pd(b_ptr.add(offset)),
            );
            acc = _mm256_add_pd(acc, _mm256_andnot_pd(sign_mask, diff));
        }

        let mut sum = hsum_f64_avx2(acc);
        for i in (chunks * 4)..len {
            sum += (a[i] - b[i]).abs();
        }
        sum
    }
}

/// Manhattan distance - f64, 512-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Manhattan distance (L1)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn manhattan_f64_avx512(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm512_setzero_pd();

        for i in 0..chunks {
            let va = _mm512_loadu_pd(a.as_ptr().add(i * 8));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i * 8));
            let diff = _mm512_sub_pd(va, vb);
            acc = _mm512_add_pd(acc, _mm512_abs_pd(diff));
        }

        let mut sum = _mm512_reduce_add_pd(acc);
        for i in (chunks * 8)..len {
            sum += (a[i] - b[i]).abs();
        }
        sum
    }
}

//////////////
// Canberra //
//////////////

//////////////////
// f32 Canberra //
//////////////////

/// Canberra distance - f32, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Canberra distance
#[inline(always)]
fn canberra_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let denom = x.abs() + y.abs();
        if denom > 0.0 {
            sum += (x - y).abs() / denom;
        }
    }
    sum
}

/// Canberra distance - f32, 128-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Canberra distance
#[inline(always)]
fn canberra_f32_sse(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 4;
    let mut acc = f32x4::ZERO;
    let zero = f32x4::ZERO;
    let one = f32x4::splat(1.0);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let va = f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]));
            let vb = f32x4::from(*(b_ptr.add(offset) as *const [f32; 4]));
            let num = (va - vb).abs();
            let denom = va.abs() + vb.abs();
            let safe_denom = denom.simd_eq(zero).select(one, denom);
            acc += num / safe_denom;
        }
    }

    let mut sum = acc.reduce_add();
    for i in (chunks * 4)..len {
        let denom = a[i].abs() + b[i].abs();
        if denom > 0.0 {
            sum += (a[i] - b[i]).abs() / denom;
        }
    }
    sum
}

/// Canberra distance - f32, 256-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Canberra distance
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn canberra_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let sign_mask = _mm256_set1_ps(-0.0);
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let offset = i * 8;
            let va = _mm256_loadu_ps(a_ptr.add(offset));
            let vb = _mm256_loadu_ps(b_ptr.add(offset));
            let num = _mm256_andnot_ps(sign_mask, _mm256_sub_ps(va, vb));
            let denom = _mm256_add_ps(
                _mm256_andnot_ps(sign_mask, va),
                _mm256_andnot_ps(sign_mask, vb),
            );
            // A zero denominator means both terms were zero, so the ratio is
            // defined as zero; dividing by one keeps it there without a branch.
            let is_zero = _mm256_cmp_ps(denom, zero, _CMP_EQ_OQ);
            let safe_denom = _mm256_blendv_ps(denom, one, is_zero);
            acc = _mm256_add_ps(acc, _mm256_div_ps(num, safe_denom));
        }

        let mut sum = hsum_f32_avx2(acc);
        for i in (chunks * 8)..len {
            let denom = a[i].abs() + b[i].abs();
            if denom > 0.0 {
                sum += (a[i] - b[i]).abs() / denom;
            }
        }
        sum
    }
}

/// Canberra distance - f32, 512-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Canberra distance
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn canberra_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();
        let zero = _mm512_setzero_ps();
        let one = _mm512_set1_ps(1.0);

        for i in 0..chunks {
            let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
            let num = _mm512_abs_ps(_mm512_sub_ps(va, vb));
            let denom = _mm512_add_ps(_mm512_abs_ps(va), _mm512_abs_ps(vb));
            let mask = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(denom, zero);
            let safe_denom = _mm512_mask_blend_ps(mask, denom, one);
            acc = _mm512_add_ps(acc, _mm512_div_ps(num, safe_denom));
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        for i in (chunks * 16)..len {
            let denom = a[i].abs() + b[i].abs();
            if denom > 0.0 {
                sum += (a[i] - b[i]).abs() / denom;
            }
        }
        sum
    }
}

//////////////////
// f64 Canberra //
//////////////////

/// Canberra distance - f64, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Canberra distance
#[inline(always)]
fn canberra_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let denom = x.abs() + y.abs();
        if denom > 0.0 {
            sum += (x - y).abs() / denom;
        }
    }
    sum
}

/// Canberra distance - f64, 128-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Canberra distance
#[inline(always)]
fn canberra_f64_sse(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 2;
    let mut acc = f64x2::ZERO;
    let zero = f64x2::ZERO;
    let one = f64x2::splat(1.0);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        for i in 0..chunks {
            let offset = i * 2;
            let va = f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]));
            let vb = f64x2::from(*(b_ptr.add(offset) as *const [f64; 2]));
            let num = (va - vb).abs();
            let denom = va.abs() + vb.abs();
            let safe_denom = denom.simd_eq(zero).select(one, denom);
            acc += num / safe_denom;
        }
    }

    let mut sum = acc.reduce_add();
    if len % 2 == 1 {
        let denom = a[len - 1].abs() + b[len - 1].abs();
        if denom > 0.0 {
            sum += (a[len - 1] - b[len - 1]).abs() / denom;
        }
    }
    sum
}

/// Canberra distance - f64, 256-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Canberra distance
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn canberra_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let sign_mask = _mm256_set1_pd(-0.0);
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let mut acc = _mm256_setzero_pd();

        for i in 0..chunks {
            let offset = i * 4;
            let va = _mm256_loadu_pd(a_ptr.add(offset));
            let vb = _mm256_loadu_pd(b_ptr.add(offset));
            let num = _mm256_andnot_pd(sign_mask, _mm256_sub_pd(va, vb));
            let denom = _mm256_add_pd(
                _mm256_andnot_pd(sign_mask, va),
                _mm256_andnot_pd(sign_mask, vb),
            );
            // A zero denominator means both terms were zero, so the ratio is
            // defined as zero; dividing by one keeps it there without a branch.
            let is_zero = _mm256_cmp_pd(denom, zero, _CMP_EQ_OQ);
            let safe_denom = _mm256_blendv_pd(denom, one, is_zero);
            acc = _mm256_add_pd(acc, _mm256_div_pd(num, safe_denom));
        }

        let mut sum = hsum_f64_avx2(acc);
        for i in (chunks * 4)..len {
            let denom = a[i].abs() + b[i].abs();
            if denom > 0.0 {
                sum += (a[i] - b[i]).abs() / denom;
            }
        }
        sum
    }
}

/// Canberra distance - f64, 512-bit
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// Canberra distance
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn canberra_f64_avx512(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm512_setzero_pd();
        let zero = _mm512_setzero_pd();
        let one = _mm512_set1_pd(1.0);

        for i in 0..chunks {
            let va = _mm512_loadu_pd(a.as_ptr().add(i * 8));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i * 8));
            let num = _mm512_abs_pd(_mm512_sub_pd(va, vb));
            let denom = _mm512_add_pd(_mm512_abs_pd(va), _mm512_abs_pd(vb));
            let mask = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(denom, zero);
            let safe_denom = _mm512_mask_blend_pd(mask, denom, one);
            acc = _mm512_add_pd(acc, _mm512_div_pd(num, safe_denom));
        }

        let mut sum = _mm512_reduce_add_pd(acc);
        for i in (chunks * 8)..len {
            let denom = a[i].abs() + b[i].abs();
            if denom > 0.0 {
                sum += (a[i] - b[i]).abs() / denom;
            }
        }
        sum
    }
}

/////////////////////////
// Vector subtractions //
/////////////////////////

//////////////////
// f32 Subtract //
//////////////////

/// Vector subtraction - f32, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a - b>`
#[inline(always)]
fn subtract_f32_scalar(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

/// Vector subtraction - f32, optimised for 128 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a - b>`
#[inline(always)]
fn subtract_f32_sse(a: &[f32], b: &[f32]) -> Vec<f32> {
    let len = a.len();
    let chunks = len / 4;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let result_ptr: *mut f32 = result.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let va = f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]));
            let vb = f32x4::from(*(b_ptr.add(offset) as *const [f32; 4]));
            let diff = va - vb;
            *(result_ptr.add(offset) as *mut [f32; 4]) = diff.into();
        }

        for i in (chunks * 4)..len {
            *result_ptr.add(i) = a[i] - b[i];
        }

        result.set_len(len);
    }
    result
}

/// Vector subtraction - f32, optimised for 256 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a - b>`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn subtract_f32_avx2(a: &[f32], b: &[f32]) -> Vec<f32> {
    let len = a.len();
    let chunks = len / 8;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let result_ptr: *mut f32 = result.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 8;
            let v = _mm256_sub_ps(
                _mm256_loadu_ps(a_ptr.add(offset)),
                _mm256_loadu_ps(b_ptr.add(offset)),
            );
            _mm256_storeu_ps(result_ptr.add(offset), v);
        }

        for i in (chunks * 8)..len {
            *result_ptr.add(i) = a[i] - b[i];
        }

        result.set_len(len);
    }
    result
}

/// Vector subtraction - f32, optimised for 512 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a - b>`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn subtract_f32_avx512(a: &[f32], b: &[f32]) -> Vec<f32> {
    let len = a.len();
    let chunks = len / 16;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let result_ptr: *mut f32 = result.as_mut_ptr();

        for i in 0..chunks {
            let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
            let diff = _mm512_sub_ps(va, vb);
            _mm512_storeu_ps(result_ptr.add(i * 16), diff);
        }

        for i in (chunks * 16)..len {
            *result_ptr.add(i) = a[i] - b[i];
        }

        result.set_len(len);
    }
    result
}

//////////////////
// f64 Subtract //
//////////////////

/// Vector subtraction - f64, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a - b>`
#[inline(always)]
fn subtract_f64_scalar(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

/// Vector subtraction - f64, optimised for 128 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a - b>`
#[inline(always)]
fn subtract_f64_sse(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len();
    let chunks = len / 2;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let result_ptr: *mut f64 = result.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 2;
            let va = f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]));
            let vb = f64x2::from(*(b_ptr.add(offset) as *const [f64; 2]));
            let diff = va - vb;
            *(result_ptr.add(offset) as *mut [f64; 2]) = diff.into();
        }

        if len % 2 == 1 {
            *result_ptr.add(len - 1) = a[len - 1] - b[len - 1];
        }

        result.set_len(len);
    }
    result
}

/// Vector subtraction - f64, optimised for 256 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a - b>`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn subtract_f64_avx2(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len();
    let chunks = len / 4;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let result_ptr: *mut f64 = result.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let v = _mm256_sub_pd(
                _mm256_loadu_pd(a_ptr.add(offset)),
                _mm256_loadu_pd(b_ptr.add(offset)),
            );
            _mm256_storeu_pd(result_ptr.add(offset), v);
        }

        for i in (chunks * 4)..len {
            *result_ptr.add(i) = a[i] - b[i];
        }

        result.set_len(len);
    }
    result
}

/// Vector subtraction - f64, optimised for 512 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a - b>`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn subtract_f64_avx512(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len();
    let chunks = len / 8;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let result_ptr: *mut f64 = result.as_mut_ptr();

        for i in 0..chunks {
            let va = _mm512_loadu_pd(a.as_ptr().add(i * 8));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i * 8));
            let diff = _mm512_sub_pd(va, vb);
            _mm512_storeu_pd(result_ptr.add(i * 8), diff);
        }

        for i in (chunks * 8)..len {
            *result_ptr.add(i) = a[i] - b[i];
        }

        result.set_len(len);
    }
    result
}

/////////////
// f32 add //
/////////////

/// Vector addition - f32, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a + b>`
#[inline(always)]
fn add_f32_scalar(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

/// Vector addition - f32, optimised for 128 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a + b>`
#[inline(always)]
fn add_f32_sse(a: &[f32], b: &[f32]) -> Vec<f32> {
    let len = a.len();
    let chunks = len / 4;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let result_ptr: *mut f32 = result.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let va = f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]));
            let vb = f32x4::from(*(b_ptr.add(offset) as *const [f32; 4]));
            let diff = va + vb;
            *(result_ptr.add(offset) as *mut [f32; 4]) = diff.into();
        }

        for i in (chunks * 4)..len {
            *result_ptr.add(i) = a[i] + b[i];
        }

        result.set_len(len);
    }
    result
}

/// Vector addition - f32, optimised for 256 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a + b>`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn add_f32_avx2(a: &[f32], b: &[f32]) -> Vec<f32> {
    let len = a.len();
    let chunks = len / 8;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let result_ptr: *mut f32 = result.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 8;
            let v = _mm256_add_ps(
                _mm256_loadu_ps(a_ptr.add(offset)),
                _mm256_loadu_ps(b_ptr.add(offset)),
            );
            _mm256_storeu_ps(result_ptr.add(offset), v);
        }

        for i in (chunks * 8)..len {
            *result_ptr.add(i) = a[i] + b[i];
        }

        result.set_len(len);
    }
    result
}

/// Vector addition - f32, optimised for 512 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a + b>`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn add_f32_avx512(a: &[f32], b: &[f32]) -> Vec<f32> {
    let len = a.len();
    let chunks = len / 16;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let result_ptr: *mut f32 = result.as_mut_ptr();

        for i in 0..chunks {
            let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
            let diff = _mm512_add_ps(va, vb);
            _mm512_storeu_ps(result_ptr.add(i * 16), diff);
        }

        for i in (chunks * 16)..len {
            *result_ptr.add(i) = a[i] + b[i];
        }

        result.set_len(len);
    }
    result
}

/////////////
// f64 add //
/////////////

/// Vector addition - f64, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a + b>`
#[inline(always)]
fn add_f64_scalar(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

/// Vector addition - f64, optimised for 128 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a + b>`
#[inline(always)]
fn add_f64_sse(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len();
    let chunks = len / 2;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let result_ptr: *mut f64 = result.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 2;
            let va = f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]));
            let vb = f64x2::from(*(b_ptr.add(offset) as *const [f64; 2]));
            let diff = va + vb;
            *(result_ptr.add(offset) as *mut [f64; 2]) = diff.into();
        }

        if len % 2 == 1 {
            *result_ptr.add(len - 1) = a[len - 1] + b[len - 1];
        }

        result.set_len(len);
    }
    result
}

/// Vector addition - f64, optimised for 256 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a + b>`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn add_f64_avx2(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len();
    let chunks = len / 4;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let result_ptr: *mut f64 = result.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let v = _mm256_add_pd(
                _mm256_loadu_pd(a_ptr.add(offset)),
                _mm256_loadu_pd(b_ptr.add(offset)),
            );
            _mm256_storeu_pd(result_ptr.add(offset), v);
        }

        for i in (chunks * 4)..len {
            *result_ptr.add(i) = a[i] + b[i];
        }

        result.set_len(len);
    }
    result
}

/// Vector addition - f64, optimised for 512 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
/// * `b` - Slice of vector b
///
/// ### Returns
///
/// `Vec<a + b>`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn add_f64_avx512(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len();
    let chunks = len / 8;
    let mut result = Vec::with_capacity(len);

    unsafe {
        let result_ptr: *mut f64 = result.as_mut_ptr();

        for i in 0..chunks {
            let va = _mm512_loadu_pd(a.as_ptr().add(i * 8));
            let vb = _mm512_loadu_pd(b.as_ptr().add(i * 8));
            let diff = _mm512_add_pd(va, vb);
            _mm512_storeu_pd(result_ptr.add(i * 8), diff);
        }

        for i in (chunks * 8)..len {
            *result_ptr.add(i) = a[i] + b[i];
        }

        result.set_len(len);
    }
    result
}

////////////////////
// f32 add_assign //
////////////////////

/// In-place vector addition - f32, scalar
///
/// Computes `dst[i] += src[i]` for all elements.
///
/// ### Params
///
/// * `dst` - Mutable slice, updated in-place
/// * `src` - Slice to add
#[inline(always)]
fn add_assign_f32_scalar(dst: &mut [f32], src: &[f32]) {
    dst.iter_mut().zip(src.iter()).for_each(|(d, &s)| *d += s);
}

/// In-place vector addition - f32, optimised for 128 bits
///
/// Computes `dst[i] += src[i]` for all elements.
///
/// ### Params
///
/// * `dst` - Mutable slice, updated in-place
/// * `src` - Slice to add
#[inline(always)]
fn add_assign_f32_sse(dst: &mut [f32], src: &[f32]) {
    let len = dst.len();
    let chunks = len / 4;

    unsafe {
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let vd = f32x4::from(*(dst_ptr.add(offset) as *const [f32; 4]));
            let vs = f32x4::from(*(src_ptr.add(offset) as *const [f32; 4]));
            let sum = vd + vs;
            *(dst_ptr.add(offset) as *mut [f32; 4]) = sum.into();
        }

        for i in (chunks * 4)..len {
            *dst_ptr.add(i) += *src_ptr.add(i);
        }
    }
}

/// In-place vector addition - f32, optimised for 256 bits
///
/// Computes `dst[i] += src[i]` for all elements.
///
/// ### Params
///
/// * `dst` - Mutable slice, updated in-place
/// * `src` - Slice to add
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn add_assign_f32_avx2(dst: &mut [f32], src: &[f32]) {
    let len = dst.len();
    let chunks = len / 8;

    unsafe {
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();

        for i in 0..chunks {
            let offset = i * 8;
            let sum = _mm256_add_ps(
                _mm256_loadu_ps(dst_ptr.add(offset)),
                _mm256_loadu_ps(src_ptr.add(offset)),
            );
            _mm256_storeu_ps(dst_ptr.add(offset), sum);
        }

        for i in (chunks * 8)..len {
            *dst_ptr.add(i) += *src_ptr.add(i);
        }
    }
}

/// In-place vector addition - f32, optimised for 512 bits
///
/// Computes `dst[i] += src[i]` for all elements.
///
/// ### Params
///
/// * `dst` - Mutable slice, updated in-place
/// * `src` - Slice to add
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn add_assign_f32_avx512(dst: &mut [f32], src: &[f32]) {
    let len = dst.len();
    let chunks = len / 16;

    unsafe {
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();

        for i in 0..chunks {
            let offset = i * 16;
            let vd = _mm512_loadu_ps(dst_ptr.add(offset));
            let vs = _mm512_loadu_ps(src_ptr.add(offset));
            let sum = _mm512_add_ps(vd, vs);
            _mm512_storeu_ps(dst_ptr.add(offset), sum);
        }

        for i in (chunks * 16)..len {
            *dst_ptr.add(i) += *src_ptr.add(i);
        }
    }
}

////////////////////
// f64 add_assign //
////////////////////

/// In-place vector addition - f64, scalar
///
/// Computes `dst[i] += src[i]` for all elements.
///
/// ### Params
///
/// * `dst` - Mutable slice, updated in-place
/// * `src` - Slice to add
#[inline(always)]
fn add_assign_f64_scalar(dst: &mut [f64], src: &[f64]) {
    dst.iter_mut().zip(src.iter()).for_each(|(d, &s)| *d += s);
}

/// In-place vector addition - f64, optimised for 128 bits
///
/// Computes `dst[i] += src[i]` for all elements.
///
/// ### Params
///
/// * `dst` - Mutable slice, updated in-place
/// * `src` - Slice to add
#[inline(always)]
fn add_assign_f64_sse(dst: &mut [f64], src: &[f64]) {
    let len = dst.len();
    let chunks = len / 2;

    unsafe {
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();

        for i in 0..chunks {
            let offset = i * 2;
            let vd = f64x2::from(*(dst_ptr.add(offset) as *const [f64; 2]));
            let vs = f64x2::from(*(src_ptr.add(offset) as *const [f64; 2]));
            let sum = vd + vs;
            *(dst_ptr.add(offset) as *mut [f64; 2]) = sum.into();
        }

        if len % 2 == 1 {
            *dst_ptr.add(len - 1) += *src_ptr.add(len - 1);
        }
    }
}

/// In-place vector addition - f64, optimised for 256 bits
///
/// Computes `dst[i] += src[i]` for all elements.
///
/// ### Params
///
/// * `dst` - Mutable slice, updated in-place
/// * `src` - Slice to add
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn add_assign_f64_avx2(dst: &mut [f64], src: &[f64]) {
    let len = dst.len();
    let chunks = len / 4;

    unsafe {
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let sum = _mm256_add_pd(
                _mm256_loadu_pd(dst_ptr.add(offset)),
                _mm256_loadu_pd(src_ptr.add(offset)),
            );
            _mm256_storeu_pd(dst_ptr.add(offset), sum);
        }

        for i in (chunks * 4)..len {
            *dst_ptr.add(i) += *src_ptr.add(i);
        }
    }
}

/// In-place vector addition - f64, optimised for 512 bits
///
/// Computes `dst[i] += src[i]` for all elements.
///
/// ### Params
///
/// * `dst` - Mutable slice, updated in-place
/// * `src` - Slice to add
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn add_assign_f64_avx512(dst: &mut [f64], src: &[f64]) {
    let len = dst.len();
    let chunks = len / 8;

    unsafe {
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();

        for i in 0..chunks {
            let offset = i * 8;
            let vd = _mm512_loadu_pd(dst_ptr.add(offset));
            let vs = _mm512_loadu_pd(src_ptr.add(offset));
            let sum = _mm512_add_pd(vd, vs);
            _mm512_storeu_pd(dst_ptr.add(offset), sum);
        }

        for i in (chunks * 8)..len {
            *dst_ptr.add(i) += *src_ptr.add(i);
        }
    }
}

/////////////
// L2 norm //
/////////////

//////////////////
// f32, L2 Norm //
//////////////////

/// L2 Norm - f32, scalar
///
/// ### Params
///
/// * `vec` - Slice of vector a
///
/// ### Returns
///
/// Returns the L2 norm
#[inline(always)]
fn compute_l2_norm_f32_scalar(vec: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for &x in vec {
        sum += x * x;
    }
    sum.sqrt()
}

/// L2 Norm - f32, SSE
///
/// ### Params
///
/// * `vec` - Slice of vector a
///
/// ### Returns
///
/// Returns the L2 norm
#[inline(always)]
fn compute_l2_norm_f32_sse(vec: &[f32]) -> f32 {
    let len = vec.len();
    let chunks = len / 4;
    let mut acc = f32x4::ZERO;

    unsafe {
        let vec_ptr = vec.as_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let v_chunk = f32x4::from(*(vec_ptr.add(offset) as *const [f32; 4]));
            acc += v_chunk * v_chunk;
        }
    }

    let mut sum = acc.reduce_add();
    for i in (chunks * 4)..len {
        sum += vec[i] * vec[i];
    }
    sum.sqrt()
}

/// L2 Norm - f32, AVX2
///
/// ### Params
///
/// * `vec` - Slice of vector a
///
/// ### Returns
///
/// Returns the L2 norm
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn compute_l2_norm_f32_avx2(vec: &[f32]) -> f32 {
    let len = vec.len();
    let chunks = len / 8;

    unsafe {
        let vec_ptr = vec.as_ptr();
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let v = _mm256_loadu_ps(vec_ptr.add(i * 8));
            acc = _mm256_fmadd_ps(v, v, acc);
        }

        let mut sum = hsum_f32_avx2(acc);
        for i in (chunks * 8)..len {
            sum += vec[i] * vec[i];
        }

        sum.sqrt()
    }
}

/// L2 Norm - f32, AVX512
///
/// ### Params
///
/// * `vec` - Slice of vector a
///
/// ### Returns
///
/// Returns the L2 norm
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn compute_l2_norm_f32_avx512(vec: &[f32]) -> f32 {
    let len = vec.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let v_chunk = _mm512_loadu_ps(vec.as_ptr().add(i * 16));
            acc = _mm512_fmadd_ps(v_chunk, v_chunk, acc);
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        for i in (chunks * 16)..len {
            sum += vec[i] * vec[i];
        }
        sum.sqrt()
    }
}

//////////////////
// f64, L2 Norm //
//////////////////

/// L2 Norm - f32, scalar
///
/// ### Params
///
/// * `vec` - Slice of vector a
///
/// ### Returns
///
/// Returns the L2 norm
#[inline(always)]
fn compute_l2_norm_f64_scalar(vec: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for &x in vec {
        sum += x * x;
    }
    sum.sqrt()
}

/// L2 Norm - f64, SSE
///
/// ### Params
///
/// * `vec` - Slice of vector a
///
/// ### Returns
///
/// Returns the L2 norm
#[inline(always)]
fn compute_l2_norm_f64_sse(vec: &[f64]) -> f64 {
    let len = vec.len();
    let chunks = len / 2;
    let mut acc = f64x2::ZERO;

    // unsafe again to avoid trait errors
    unsafe {
        let vec_ptr = vec.as_ptr();

        for i in 0..chunks {
            let offset = i * 2;
            let v_chunk = f64x2::from(*(vec_ptr.add(offset) as *const [f64; 2]));
            acc += v_chunk * v_chunk;
        }
    }

    let mut sum = acc.reduce_add();
    if len % 2 == 1 {
        sum += vec[len - 1] * vec[len - 1];
    }
    sum.sqrt()
}

/// L2 Norm - f64, AVX2
///
/// ### Params
///
/// * `vec` - Slice of vector a
///
/// ### Returns
///
/// Returns the L2 norm
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn compute_l2_norm_f64_avx2(vec: &[f64]) -> f64 {
    let len = vec.len();
    let chunks = len / 4;

    unsafe {
        let vec_ptr = vec.as_ptr();
        let mut acc = _mm256_setzero_pd();

        for i in 0..chunks {
            let v = _mm256_loadu_pd(vec_ptr.add(i * 4));
            acc = _mm256_fmadd_pd(v, v, acc);
        }

        let mut sum = hsum_f64_avx2(acc);
        for i in (chunks * 4)..len {
            sum += vec[i] * vec[i];
        }

        sum.sqrt()
    }
}

/// L2 Norm - f64, AVX512
///
/// ### Params
///
/// * `vec` - Slice of vector a
///
/// ### Returns
///
/// Returns the L2 norm
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn compute_l2_norm_f64_avx512(vec: &[f64]) -> f64 {
    let len = vec.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm512_setzero_pd();

        for i in 0..chunks {
            let v_chunk = _mm512_loadu_pd(vec.as_ptr().add(i * 8));
            acc = _mm512_fmadd_pd(v_chunk, v_chunk, acc);
        }

        let mut sum = _mm512_reduce_add_pd(acc);
        for i in (chunks * 8)..len {
            sum += vec[i] * vec[i];
        }
        sum.sqrt()
    }
}

/////////////
// L1 Norm //
/////////////

/////////////////
// f32 L1 Norm //
/////////////////

/// L1 norm - f32, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
///
/// ### Returns
///
/// Sum of absolute values
#[inline(always)]
fn compute_l1_norm_f32_scalar(a: &[f32]) -> f32 {
    a.iter().map(|&x| x.abs()).sum()
}

/// L1 norm - f32, optimised for 128 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
///
/// ### Returns
///
/// Sum of absolute values
#[inline(always)]
fn compute_l1_norm_f32_sse(a: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 4;
    let mut acc = f32x4::ZERO;

    unsafe {
        let a_ptr = a.as_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let va = f32x4::from(*(a_ptr.add(offset) as *const [f32; 4]));
            acc += va.abs();
        }
    }

    let mut sum = acc.reduce_add();
    for i in (chunks * 4)..len {
        sum += a[i].abs();
    }
    sum
}

/// L1 norm - f32, optimised for 256 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
///
/// ### Returns
///
/// Sum of absolute values
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn compute_l1_norm_f32_avx2(a: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let a_ptr = a.as_ptr();
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let v = _mm256_loadu_ps(a_ptr.add(i * 8));
            acc = _mm256_add_ps(acc, _mm256_andnot_ps(sign_mask, v));
        }

        let mut sum = hsum_f32_avx2(acc);
        for i in (chunks * 8)..len {
            sum += a[i].abs();
        }
        sum
    }
}

/// L1 norm - f32, optimised for 512 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
///
/// ### Returns
///
/// Sum of absolute values
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn compute_l1_norm_f32_avx512(a: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
            let abs_va = _mm512_abs_ps(va);
            acc = _mm512_add_ps(acc, abs_va);
        }

        let mut sum = _mm512_reduce_add_ps(acc);

        for i in (chunks * 16)..len {
            sum += a[i].abs();
        }
        sum
    }
}

/////////////////
// f64 L1 Norm //
/////////////////

/// L1 norm - f64, scalar
///
/// ### Params
///
/// * `a` - Slice of vector a
///
/// ### Returns
///
/// Sum of absolute values
#[inline(always)]
fn compute_l1_norm_f64_scalar(a: &[f64]) -> f64 {
    a.iter().map(|&x| x.abs()).sum()
}

/// L1 norm - f64, optimised for 128 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
///
/// ### Returns
///
/// Sum of absolute values
#[inline(always)]
fn compute_l1_norm_f64_sse(a: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 2;
    let mut acc = f64x2::ZERO;

    unsafe {
        let a_ptr = a.as_ptr();

        for i in 0..chunks {
            let offset = i * 2;
            let va = f64x2::from(*(a_ptr.add(offset) as *const [f64; 2]));
            acc += va.abs();
        }
    }

    let mut sum = acc.reduce_add();
    if len % 2 == 1 {
        sum += a[len - 1].abs();
    }
    sum
}

/// L1 norm - f64, optimised for 256 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
///
/// ### Returns
///
/// Sum of absolute values
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn compute_l1_norm_f64_avx2(a: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let a_ptr = a.as_ptr();
        let sign_mask = _mm256_set1_pd(-0.0);
        let mut acc = _mm256_setzero_pd();

        for i in 0..chunks {
            let v = _mm256_loadu_pd(a_ptr.add(i * 4));
            acc = _mm256_add_pd(acc, _mm256_andnot_pd(sign_mask, v));
        }

        let mut sum = hsum_f64_avx2(acc);
        for i in (chunks * 4)..len {
            sum += a[i].abs();
        }
        sum
    }
}

/// L1 norm - f64, optimised for 512 bits
///
/// ### Params
///
/// * `a` - Slice of vector a
///
/// ### Returns
///
/// Sum of absolute values
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn compute_l1_norm_f64_avx512(a: &[f64]) -> f64 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm512_setzero_pd();

        for i in 0..chunks {
            let va = _mm512_loadu_pd(a.as_ptr().add(i * 8));
            let abs_va = _mm512_abs_pd(va);
            acc = _mm512_add_pd(acc, abs_va);
        }

        let mut sum = _mm512_reduce_add_pd(acc);

        for i in (chunks * 8)..len {
            sum += a[i].abs();
        }
        sum
    }
}

///////////////////////////
// Batch-4 f32 distances //
///////////////////////////

// One query against four candidate rows in a single pass. The four accumulator
// chains are independent, so their horizontal reductions overlap instead of
// serialising, and the four candidate rows are in flight together rather than
// one at a time. On a graph walk the second effect dominates: scoring a
// neighbour list is gather-bound, and four outstanding row loads hide more
// latency than one. The query is loaded once per block and reused.

/// Squared Euclidean against four rows, scalar fallback.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four squared distances, in input order.
#[inline(always)]
fn euclidean_f32_batch4_scalar(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for (k, row) in y.iter().enumerate() {
        out[k] = euclidean_f32_scalar(q, row);
    }
    out
}

/// Squared Euclidean against four rows, 128-bit lanes (SSE / NEON).
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four squared distances, in input order.
#[inline(always)]
fn euclidean_f32_batch4_sse(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let len = q.len();

    let mut acc0 = f32x4::ZERO;
    let mut acc1 = f32x4::ZERO;
    let mut acc2 = f32x4::ZERO;
    let mut acc3 = f32x4::ZERO;

    let mut offset = 0;

    unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        while offset + 4 <= len {
            let qv = f32x4::from(*(qp.add(offset) as *const [f32; 4]));

            let d0 = qv - f32x4::from(*(p0.add(offset) as *const [f32; 4]));
            let d1 = qv - f32x4::from(*(p1.add(offset) as *const [f32; 4]));
            let d2 = qv - f32x4::from(*(p2.add(offset) as *const [f32; 4]));
            let d3 = qv - f32x4::from(*(p3.add(offset) as *const [f32; 4]));

            acc0 += d0 * d0;
            acc1 += d1 * d1;
            acc2 += d2 * d2;
            acc3 += d3 * d3;

            offset += 4;
        }
    }

    let mut out = [
        acc0.reduce_add(),
        acc1.reduce_add(),
        acc2.reduce_add(),
        acc3.reduce_add(),
    ];

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            let d = q[i] - row[i];
            out[k] += d * d;
        }
    }

    out
}

/// Squared Euclidean against four rows, 256-bit lanes.
///
/// Also serves [`SimdLevel::Avx512`]: the wider path would need a fifth set of
/// accumulators to pay for itself and the gather, not the arithmetic, is the
/// binding constraint here.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four squared distances, in input order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn euclidean_f32_batch4_avx2(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let len = q.len();
    let mut offset = 0;

    let mut out = unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        while offset + 8 <= len {
            let qv = _mm256_loadu_ps(qp.add(offset));

            let d0 = _mm256_sub_ps(qv, _mm256_loadu_ps(p0.add(offset)));
            let d1 = _mm256_sub_ps(qv, _mm256_loadu_ps(p1.add(offset)));
            let d2 = _mm256_sub_ps(qv, _mm256_loadu_ps(p2.add(offset)));
            let d3 = _mm256_sub_ps(qv, _mm256_loadu_ps(p3.add(offset)));

            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            acc2 = _mm256_fmadd_ps(d2, d2, acc2);
            acc3 = _mm256_fmadd_ps(d3, d3, acc3);

            offset += 8;
        }

        [
            hsum_f32_avx2(acc0),
            hsum_f32_avx2(acc1),
            hsum_f32_avx2(acc2),
            hsum_f32_avx2(acc3),
        ]
    };

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            let d = q[i] - row[i];
            out[k] += d * d;
        }
    }

    out
}

/// Dot product against four rows, scalar fallback.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four dot products, in input order.
#[inline(always)]
fn dot_f32_batch4_scalar(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for (k, row) in y.iter().enumerate() {
        out[k] = dot_f32_scalar(q, row);
    }
    out
}

/// Dot product against four rows, 128-bit lanes (SSE / NEON).
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four dot products, in input order.
#[inline(always)]
fn dot_f32_batch4_sse(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let len = q.len();

    let mut acc0 = f32x4::ZERO;
    let mut acc1 = f32x4::ZERO;
    let mut acc2 = f32x4::ZERO;
    let mut acc3 = f32x4::ZERO;

    let mut offset = 0;

    unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        while offset + 4 <= len {
            let qv = f32x4::from(*(qp.add(offset) as *const [f32; 4]));

            acc0 += qv * f32x4::from(*(p0.add(offset) as *const [f32; 4]));
            acc1 += qv * f32x4::from(*(p1.add(offset) as *const [f32; 4]));
            acc2 += qv * f32x4::from(*(p2.add(offset) as *const [f32; 4]));
            acc3 += qv * f32x4::from(*(p3.add(offset) as *const [f32; 4]));

            offset += 4;
        }
    }

    let mut out = [
        acc0.reduce_add(),
        acc1.reduce_add(),
        acc2.reduce_add(),
        acc3.reduce_add(),
    ];

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            out[k] += q[i] * row[i];
        }
    }

    out
}

/// Dot product against four rows, 256-bit lanes.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four dot products, in input order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_f32_batch4_avx2(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let len = q.len();
    let mut offset = 0;

    let mut out = unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        while offset + 8 <= len {
            let qv = _mm256_loadu_ps(qp.add(offset));

            acc0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p0.add(offset)), acc0);
            acc1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p1.add(offset)), acc1);
            acc2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p2.add(offset)), acc2);
            acc3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(p3.add(offset)), acc3);

            offset += 8;
        }

        [
            hsum_f32_avx2(acc0),
            hsum_f32_avx2(acc1),
            hsum_f32_avx2(acc2),
            hsum_f32_avx2(acc3),
        ]
    };

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            out[k] += q[i] * row[i];
        }
    }

    out
}

/// Manhattan distance against four rows, scalar fallback.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[inline(always)]
fn manhattan_f32_batch4_scalar(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for (k, row) in y.iter().enumerate() {
        out[k] = manhattan_f32_scalar(q, row);
    }
    out
}

/// Manhattan distance against four rows, 128-bit lanes.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[inline(always)]
fn manhattan_f32_batch4_sse(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let len = q.len();

    let mut acc0 = f32x4::ZERO;
    let mut acc1 = f32x4::ZERO;
    let mut acc2 = f32x4::ZERO;
    let mut acc3 = f32x4::ZERO;

    let mut offset = 0;

    unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        while offset + 4 <= len {
            let qv = f32x4::from(*(qp.add(offset) as *const [f32; 4]));

            acc0 += (qv - f32x4::from(*(p0.add(offset) as *const [f32; 4]))).abs();
            acc1 += (qv - f32x4::from(*(p1.add(offset) as *const [f32; 4]))).abs();
            acc2 += (qv - f32x4::from(*(p2.add(offset) as *const [f32; 4]))).abs();
            acc3 += (qv - f32x4::from(*(p3.add(offset) as *const [f32; 4]))).abs();

            offset += 4;
        }
    }

    let mut out = [
        acc0.reduce_add(),
        acc1.reduce_add(),
        acc2.reduce_add(),
        acc3.reduce_add(),
    ];

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            out[k] += (q[i] - row[i]).abs();
        }
    }

    out
}

/// Manhattan distance against four rows, 256-bit lanes.
///
/// Also serves [`SimdLevel::Avx512`]: the gather, not the arithmetic, is the
/// binding constraint, so a wider lane buys little here.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn manhattan_f32_batch4_avx2(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
    let len = q.len();
    let mut offset = 0;

    let mut out = unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        // AVX2 has no float absolute value, so clear the sign bit instead.
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        while offset + 8 <= len {
            let qv = _mm256_loadu_ps(qp.add(offset));

            let d0 = _mm256_sub_ps(qv, _mm256_loadu_ps(p0.add(offset)));
            let d1 = _mm256_sub_ps(qv, _mm256_loadu_ps(p1.add(offset)));
            let d2 = _mm256_sub_ps(qv, _mm256_loadu_ps(p2.add(offset)));
            let d3 = _mm256_sub_ps(qv, _mm256_loadu_ps(p3.add(offset)));

            acc0 = _mm256_add_ps(acc0, _mm256_andnot_ps(sign_mask, d0));
            acc1 = _mm256_add_ps(acc1, _mm256_andnot_ps(sign_mask, d1));
            acc2 = _mm256_add_ps(acc2, _mm256_andnot_ps(sign_mask, d2));
            acc3 = _mm256_add_ps(acc3, _mm256_andnot_ps(sign_mask, d3));

            offset += 8;
        }

        [
            hsum_f32_avx2(acc0),
            hsum_f32_avx2(acc1),
            hsum_f32_avx2(acc2),
            hsum_f32_avx2(acc3),
        ]
    };

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            out[k] += (q[i] - row[i]).abs();
        }
    }

    out
}

/// Squared Euclidean against four rows, scalar fallback.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[inline(always)]
fn euclidean_f64_batch4_scalar(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for (k, row) in y.iter().enumerate() {
        out[k] = euclidean_f64_scalar(q, row);
    }
    out
}

/// Squared Euclidean against four rows, 128-bit lanes.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[inline(always)]
fn euclidean_f64_batch4_sse(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let len = q.len();

    let mut acc0 = f64x2::ZERO;
    let mut acc1 = f64x2::ZERO;
    let mut acc2 = f64x2::ZERO;
    let mut acc3 = f64x2::ZERO;

    let mut offset = 0;

    unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        while offset + 2 <= len {
            let qv = f64x2::from(*(qp.add(offset) as *const [f64; 2]));

            let d0 = qv - f64x2::from(*(p0.add(offset) as *const [f64; 2]));
            let d1 = qv - f64x2::from(*(p1.add(offset) as *const [f64; 2]));
            let d2 = qv - f64x2::from(*(p2.add(offset) as *const [f64; 2]));
            let d3 = qv - f64x2::from(*(p3.add(offset) as *const [f64; 2]));

            acc0 += d0 * d0;
            acc1 += d1 * d1;
            acc2 += d2 * d2;
            acc3 += d3 * d3;

            offset += 2;
        }
    }

    let mut out = [
        acc0.reduce_add(),
        acc1.reduce_add(),
        acc2.reduce_add(),
        acc3.reduce_add(),
    ];

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            let d = q[i] - row[i];
            out[k] += d * d;
        }
    }

    out
}

/// Squared Euclidean against four rows, 256-bit lanes.
///
/// Also serves [`SimdLevel::Avx512`]: the gather, not the arithmetic, is the
/// binding constraint, so a wider lane buys little here.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn euclidean_f64_batch4_avx2(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let len = q.len();
    let mut offset = 0;

    let mut out = unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();

        while offset + 4 <= len {
            let qv = _mm256_loadu_pd(qp.add(offset));

            let d0 = _mm256_sub_pd(qv, _mm256_loadu_pd(p0.add(offset)));
            let d1 = _mm256_sub_pd(qv, _mm256_loadu_pd(p1.add(offset)));
            let d2 = _mm256_sub_pd(qv, _mm256_loadu_pd(p2.add(offset)));
            let d3 = _mm256_sub_pd(qv, _mm256_loadu_pd(p3.add(offset)));

            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
            acc1 = _mm256_fmadd_pd(d1, d1, acc1);
            acc2 = _mm256_fmadd_pd(d2, d2, acc2);
            acc3 = _mm256_fmadd_pd(d3, d3, acc3);

            offset += 4;
        }

        [
            hsum_f64_avx2(acc0),
            hsum_f64_avx2(acc1),
            hsum_f64_avx2(acc2),
            hsum_f64_avx2(acc3),
        ]
    };

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            let d = q[i] - row[i];
            out[k] += d * d;
        }
    }

    out
}

/// Dot product against four rows, scalar fallback.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[inline(always)]
fn dot_f64_batch4_scalar(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for (k, row) in y.iter().enumerate() {
        out[k] = dot_f64_scalar(q, row);
    }
    out
}

/// Dot product against four rows, 128-bit lanes.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[inline(always)]
fn dot_f64_batch4_sse(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let len = q.len();

    let mut acc0 = f64x2::ZERO;
    let mut acc1 = f64x2::ZERO;
    let mut acc2 = f64x2::ZERO;
    let mut acc3 = f64x2::ZERO;

    let mut offset = 0;

    unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        while offset + 2 <= len {
            let qv = f64x2::from(*(qp.add(offset) as *const [f64; 2]));

            acc0 += qv * f64x2::from(*(p0.add(offset) as *const [f64; 2]));
            acc1 += qv * f64x2::from(*(p1.add(offset) as *const [f64; 2]));
            acc2 += qv * f64x2::from(*(p2.add(offset) as *const [f64; 2]));
            acc3 += qv * f64x2::from(*(p3.add(offset) as *const [f64; 2]));

            offset += 2;
        }
    }

    let mut out = [
        acc0.reduce_add(),
        acc1.reduce_add(),
        acc2.reduce_add(),
        acc3.reduce_add(),
    ];

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            out[k] += q[i] * row[i];
        }
    }

    out
}

/// Dot product against four rows, 256-bit lanes.
///
/// Also serves [`SimdLevel::Avx512`]: the gather, not the arithmetic, is the
/// binding constraint, so a wider lane buys little here.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_f64_batch4_avx2(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let len = q.len();
    let mut offset = 0;

    let mut out = unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();

        while offset + 4 <= len {
            let qv = _mm256_loadu_pd(qp.add(offset));

            acc0 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p0.add(offset)), acc0);
            acc1 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p1.add(offset)), acc1);
            acc2 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p2.add(offset)), acc2);
            acc3 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p3.add(offset)), acc3);

            offset += 4;
        }

        [
            hsum_f64_avx2(acc0),
            hsum_f64_avx2(acc1),
            hsum_f64_avx2(acc2),
            hsum_f64_avx2(acc3),
        ]
    };

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            out[k] += q[i] * row[i];
        }
    }

    out
}

/// Manhattan distance against four rows, scalar fallback.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[inline(always)]
fn manhattan_f64_batch4_scalar(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for (k, row) in y.iter().enumerate() {
        out[k] = manhattan_f64_scalar(q, row);
    }
    out
}

/// Manhattan distance against four rows, 128-bit lanes.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[inline(always)]
fn manhattan_f64_batch4_sse(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let len = q.len();

    let mut acc0 = f64x2::ZERO;
    let mut acc1 = f64x2::ZERO;
    let mut acc2 = f64x2::ZERO;
    let mut acc3 = f64x2::ZERO;

    let mut offset = 0;

    unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        while offset + 2 <= len {
            let qv = f64x2::from(*(qp.add(offset) as *const [f64; 2]));

            acc0 += (qv - f64x2::from(*(p0.add(offset) as *const [f64; 2]))).abs();
            acc1 += (qv - f64x2::from(*(p1.add(offset) as *const [f64; 2]))).abs();
            acc2 += (qv - f64x2::from(*(p2.add(offset) as *const [f64; 2]))).abs();
            acc3 += (qv - f64x2::from(*(p3.add(offset) as *const [f64; 2]))).abs();

            offset += 2;
        }
    }

    let mut out = [
        acc0.reduce_add(),
        acc1.reduce_add(),
        acc2.reduce_add(),
        acc3.reduce_add(),
    ];

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            out[k] += (q[i] - row[i]).abs();
        }
    }

    out
}

/// Manhattan distance against four rows, 256-bit lanes.
///
/// Also serves [`SimdLevel::Avx512`]: the gather, not the arithmetic, is the
/// binding constraint, so a wider lane buys little here.
///
/// ### Params
///
/// * `q` - Query row
/// * `y` - Four candidate rows, each the same length as `q`
///
/// ### Returns
///
/// The four results, in input order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn manhattan_f64_batch4_avx2(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
    let len = q.len();
    let mut offset = 0;

    let mut out = unsafe {
        let qp = q.as_ptr();
        let p0 = y[0].as_ptr();
        let p1 = y[1].as_ptr();
        let p2 = y[2].as_ptr();
        let p3 = y[3].as_ptr();

        // AVX2 has no float absolute value, so clear the sign bit instead.
        let sign_mask = _mm256_set1_pd(-0.0);
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();

        while offset + 4 <= len {
            let qv = _mm256_loadu_pd(qp.add(offset));

            let d0 = _mm256_sub_pd(qv, _mm256_loadu_pd(p0.add(offset)));
            let d1 = _mm256_sub_pd(qv, _mm256_loadu_pd(p1.add(offset)));
            let d2 = _mm256_sub_pd(qv, _mm256_loadu_pd(p2.add(offset)));
            let d3 = _mm256_sub_pd(qv, _mm256_loadu_pd(p3.add(offset)));

            acc0 = _mm256_add_pd(acc0, _mm256_andnot_pd(sign_mask, d0));
            acc1 = _mm256_add_pd(acc1, _mm256_andnot_pd(sign_mask, d1));
            acc2 = _mm256_add_pd(acc2, _mm256_andnot_pd(sign_mask, d2));
            acc3 = _mm256_add_pd(acc3, _mm256_andnot_pd(sign_mask, d3));

            offset += 4;
        }

        [
            hsum_f64_avx2(acc0),
            hsum_f64_avx2(acc1),
            hsum_f64_avx2(acc2),
            hsum_f64_avx2(acc3),
        ]
    };

    for i in offset..len {
        for (k, row) in y.iter().enumerate() {
            out[k] += (q[i] - row[i]).abs();
        }
    }

    out
}

//////////////////////////////////
// SimdDistance implementations //
//////////////////////////////////

/////////
// f32 //
/////////

impl SimdDistance for f32 {
    #[inline]
    fn euclidean_simd(a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => euclidean_f32_avx512(a, b),
                SimdLevel::Avx2 => euclidean_f32_avx2(a, b),
                SimdLevel::Sse => euclidean_f32_sse(a, b),
                SimdLevel::Scalar => euclidean_f32_scalar(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => euclidean_f32_sse(a, b),
            _ => euclidean_f32_scalar(a, b),
        }
    }

    #[inline]
    fn dot_simd(a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => dot_f32_avx512(a, b),
                SimdLevel::Avx2 => dot_f32_avx2(a, b),
                SimdLevel::Sse => dot_f32_sse(a, b),
                SimdLevel::Scalar => dot_f32_scalar(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => dot_f32_sse(a, b),
            _ => dot_f32_scalar(a, b),
        }
    }

    #[inline]
    fn euclidean_simd_batch_4(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 | SimdLevel::Avx2 => euclidean_f32_batch4_avx2(q, y),
                SimdLevel::Sse => euclidean_f32_batch4_sse(q, y),
                SimdLevel::Scalar => euclidean_f32_batch4_scalar(q, y),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => euclidean_f32_batch4_sse(q, y),
            _ => euclidean_f32_batch4_scalar(q, y),
        }
    }

    #[inline]
    fn dot_simd_batch_4(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 | SimdLevel::Avx2 => dot_f32_batch4_avx2(q, y),
                SimdLevel::Sse => dot_f32_batch4_sse(q, y),
                SimdLevel::Scalar => dot_f32_batch4_scalar(q, y),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => dot_f32_batch4_sse(q, y),
            _ => dot_f32_batch4_scalar(q, y),
        }
    }

    #[inline]
    fn manhattan_simd_batch_4(q: &[f32], y: [&[f32]; 4]) -> [f32; 4] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 | SimdLevel::Avx2 => manhattan_f32_batch4_avx2(q, y),
                SimdLevel::Sse => manhattan_f32_batch4_sse(q, y),
                SimdLevel::Scalar => manhattan_f32_batch4_scalar(q, y),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => manhattan_f32_batch4_sse(q, y),
            _ => manhattan_f32_batch4_scalar(q, y),
        }
    }

    #[inline]
    fn manhattan_simd(a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => manhattan_f32_avx512(a, b),
                SimdLevel::Avx2 => manhattan_f32_avx2(a, b),
                SimdLevel::Sse => manhattan_f32_sse(a, b),
                SimdLevel::Scalar => manhattan_f32_sse(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => manhattan_f32_sse(a, b),
            _ => manhattan_f32_sse(a, b),
        }
    }

    #[inline]
    fn canberra_simd(a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => canberra_f32_avx512(a, b),
                SimdLevel::Avx2 => canberra_f32_avx2(a, b),
                SimdLevel::Sse => canberra_f32_sse(a, b),
                SimdLevel::Scalar => canberra_f32_sse(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => canberra_f32_sse(a, b),
            _ => canberra_f32_sse(a, b),
        }
    }

    #[inline]
    fn subtract_simd(a: &[f32], b: &[f32]) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => subtract_f32_avx512(a, b),
                SimdLevel::Avx2 => subtract_f32_avx2(a, b),
                SimdLevel::Sse => subtract_f32_sse(a, b),
                SimdLevel::Scalar => subtract_f32_scalar(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => subtract_f32_sse(a, b),
            _ => subtract_f32_scalar(a, b),
        }
    }

    #[inline]
    fn add_simd(a: &[Self], b: &[Self]) -> Vec<Self> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => add_f32_avx512(a, b),
                SimdLevel::Avx2 => add_f32_avx2(a, b),
                SimdLevel::Sse => add_f32_sse(a, b),
                SimdLevel::Scalar => add_f32_scalar(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => add_f32_sse(a, b),
            _ => add_f32_scalar(a, b),
        }
    }

    #[inline]
    fn add_assign_simd(dst: &mut [Self], src: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => add_assign_f32_avx512(dst, src),
                SimdLevel::Avx2 => add_assign_f32_avx2(dst, src),
                SimdLevel::Sse => add_assign_f32_sse(dst, src),
                SimdLevel::Scalar => add_assign_f32_scalar(dst, src),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => add_assign_f32_sse(dst, src),
            _ => add_assign_f32_scalar(dst, src),
        }
    }

    #[inline]
    fn calculate_l2_norm(vec: &[Self]) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => compute_l2_norm_f32_avx512(vec),
                SimdLevel::Avx2 => compute_l2_norm_f32_avx2(vec),
                SimdLevel::Sse => compute_l2_norm_f32_sse(vec),
                SimdLevel::Scalar => compute_l2_norm_f32_scalar(vec),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => compute_l2_norm_f32_sse(vec),
            _ => compute_l2_norm_f32_scalar(vec),
        }
    }

    #[inline]
    fn calculate_l1_norm(vec: &[Self]) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => compute_l1_norm_f32_avx512(vec),
                SimdLevel::Avx2 => compute_l1_norm_f32_avx2(vec),
                SimdLevel::Sse => compute_l1_norm_f32_sse(vec),
                SimdLevel::Scalar => compute_l1_norm_f32_scalar(vec),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => compute_l1_norm_f32_sse(vec),
            _ => compute_l1_norm_f32_scalar(vec),
        }
    }
}

/////////
// f64 //
/////////

impl SimdDistance for f64 {
    #[inline]
    fn euclidean_simd(a: &[f64], b: &[f64]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => euclidean_f64_avx512(a, b),
                SimdLevel::Avx2 => euclidean_f64_avx2(a, b),
                SimdLevel::Sse => euclidean_f64_sse(a, b),
                SimdLevel::Scalar => euclidean_f64_scalar(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => euclidean_f64_sse(a, b),
            _ => euclidean_f64_scalar(a, b),
        }
    }

    #[inline]
    fn dot_simd(a: &[f64], b: &[f64]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => dot_f64_avx512(a, b),
                SimdLevel::Avx2 => dot_f64_avx2(a, b),
                SimdLevel::Sse => dot_f64_sse(a, b),
                SimdLevel::Scalar => dot_f64_scalar(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => dot_f64_sse(a, b),
            _ => dot_f64_scalar(a, b),
        }
    }

    #[inline]
    fn euclidean_simd_batch_4(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 | SimdLevel::Avx2 => euclidean_f64_batch4_avx2(q, y),
                SimdLevel::Sse => euclidean_f64_batch4_sse(q, y),
                SimdLevel::Scalar => euclidean_f64_batch4_scalar(q, y),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => euclidean_f64_batch4_sse(q, y),
            _ => euclidean_f64_batch4_scalar(q, y),
        }
    }

    #[inline]
    fn dot_simd_batch_4(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 | SimdLevel::Avx2 => dot_f64_batch4_avx2(q, y),
                SimdLevel::Sse => dot_f64_batch4_sse(q, y),
                SimdLevel::Scalar => dot_f64_batch4_scalar(q, y),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => dot_f64_batch4_sse(q, y),
            _ => dot_f64_batch4_scalar(q, y),
        }
    }

    #[inline]
    fn manhattan_simd_batch_4(q: &[f64], y: [&[f64]; 4]) -> [f64; 4] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 | SimdLevel::Avx2 => manhattan_f64_batch4_avx2(q, y),
                SimdLevel::Sse => manhattan_f64_batch4_sse(q, y),
                SimdLevel::Scalar => manhattan_f64_batch4_scalar(q, y),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => manhattan_f64_batch4_sse(q, y),
            _ => manhattan_f64_batch4_scalar(q, y),
        }
    }

    #[inline]
    fn manhattan_simd(a: &[f64], b: &[f64]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => manhattan_f64_avx512(a, b),
                SimdLevel::Avx2 => manhattan_f64_avx2(a, b),
                SimdLevel::Sse => manhattan_f64_sse(a, b),
                SimdLevel::Scalar => manhattan_f64_sse(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => manhattan_f64_sse(a, b),
            _ => manhattan_f64_sse(a, b),
        }
    }

    #[inline]
    fn canberra_simd(a: &[f64], b: &[f64]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => canberra_f64_avx512(a, b),
                SimdLevel::Avx2 => canberra_f64_avx2(a, b),
                SimdLevel::Sse => canberra_f64_sse(a, b),
                SimdLevel::Scalar => canberra_f64_sse(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => canberra_f64_sse(a, b),
            _ => canberra_f64_sse(a, b),
        }
    }

    #[inline]
    fn subtract_simd(a: &[f64], b: &[f64]) -> Vec<f64> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => subtract_f64_avx512(a, b),
                SimdLevel::Avx2 => subtract_f64_avx2(a, b),
                SimdLevel::Sse => subtract_f64_sse(a, b),
                SimdLevel::Scalar => subtract_f64_scalar(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => subtract_f64_sse(a, b),
            _ => subtract_f64_scalar(a, b),
        }
    }

    #[inline]
    fn add_simd(a: &[Self], b: &[Self]) -> Vec<Self> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => add_f64_avx512(a, b),
                SimdLevel::Avx2 => add_f64_avx2(a, b),
                SimdLevel::Sse => add_f64_sse(a, b),
                SimdLevel::Scalar => add_f64_scalar(a, b),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => add_f64_sse(a, b),
            _ => add_f64_scalar(a, b),
        }
    }

    #[inline]
    fn add_assign_simd(dst: &mut [Self], src: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => add_assign_f64_avx512(dst, src),
                SimdLevel::Avx2 => add_assign_f64_avx2(dst, src),
                SimdLevel::Sse => add_assign_f64_sse(dst, src),
                SimdLevel::Scalar => add_assign_f64_scalar(dst, src),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => add_assign_f64_sse(dst, src),
            _ => add_assign_f64_scalar(dst, src),
        }
    }

    #[inline]
    fn calculate_l2_norm(vec: &[Self]) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => compute_l2_norm_f64_avx512(vec),
                SimdLevel::Avx2 => compute_l2_norm_f64_avx2(vec),
                SimdLevel::Sse => compute_l2_norm_f64_sse(vec),
                SimdLevel::Scalar => compute_l2_norm_f64_scalar(vec),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => compute_l2_norm_f64_sse(vec),
            _ => compute_l2_norm_f64_scalar(vec),
        }
    }

    #[inline]
    fn calculate_l1_norm(vec: &[Self]) -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match detect_simd_level() {
                SimdLevel::Avx512 => compute_l1_norm_f64_avx512(vec),
                SimdLevel::Avx2 => compute_l1_norm_f64_avx2(vec),
                SimdLevel::Sse => compute_l1_norm_f64_sse(vec),
                SimdLevel::Scalar => compute_l1_norm_f64_scalar(vec),
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        match detect_simd_level() {
            SimdLevel::Sse => compute_l1_norm_f64_sse(vec),
            _ => compute_l1_norm_f64_scalar(vec),
        }
    }
}

//////////////////////////
// VectorDistance Trait //
//////////////////////////

/// Trait for computing distances between Floats
pub trait VectorDistance<T>
where
    T: Float + Sum + SimdDistance,
{
    /// Get the internal flat vector representation
    fn vectors_flat(&self) -> &[T];

    /// Get the internal dimensions
    fn dim(&self) -> usize;

    /// Get the normalised values
    fn norms(&self) -> &[T];

    ///////////////
    // Euclidean //
    ///////////////

    /// Euclidean distance between two internal vectors (squared)
    ///
    /// ### Params
    ///
    /// * `i` - Sample index i
    /// * `j` - Sample index j
    ///
    /// ### Returns
    ///
    /// The squared Euclidean distance between the two samples
    #[inline(always)]
    fn euclidean_distance(&self, i: usize, j: usize) -> T {
        let start_i = i * self.dim();
        let start_j = j * self.dim();
        let vec_i = &self.vectors_flat()[start_i..start_i + self.dim()];
        let vec_j = &self.vectors_flat()[start_j..start_j + self.dim()];
        T::euclidean_simd(vec_i, vec_j)
    }

    /// Euclidean distance between query vector and internal vector (squared)
    ///
    /// ### Params
    ///
    /// * `internal_idx` - Index of internal vector
    /// * `query` - Query vector slice
    ///
    /// ### Returns
    ///
    /// The squared Euclidean distance
    #[inline(always)]
    fn euclidean_distance_to_query(&self, internal_idx: usize, query: &[T]) -> T {
        let start = internal_idx * self.dim();
        let vec = &self.vectors_flat()[start..start + self.dim()];
        T::euclidean_simd(vec, query)
    }

    ////////////
    // Cosine //
    ////////////

    /// Cosine distance between two internal vectors
    ///
    /// Uses pre-computed norms.
    ///
    /// ### Params
    ///
    /// * `i` - Sample index i
    /// * `j` - Sample index j
    ///
    /// ### Returns
    ///
    /// The Cosine distance between the two samples
    #[inline(always)]
    fn cosine_distance(&self, i: usize, j: usize) -> T {
        let start_i = i * self.dim();
        let start_j = j * self.dim();
        let vec_i = &self.vectors_flat()[start_i..start_i + self.dim()];
        let vec_j = &self.vectors_flat()[start_j..start_j + self.dim()];
        let dot = T::dot_simd(vec_i, vec_j);
        cosine_from_dot(dot, self.norms()[i] * self.norms()[j])
    }

    /// Cosine distance between query vector and internal vector
    ///
    /// ### Params
    ///
    /// * `internal_idx` - Index of internal vector
    /// * `query` - Query vector slice
    /// * `query_norm` - Pre-computed norm of query vector
    ///
    /// ### Returns
    ///
    /// The Cosine distance
    #[inline(always)]
    fn cosine_distance_to_query(&self, internal_idx: usize, query: &[T], query_norm: T) -> T {
        let start = internal_idx * self.dim();
        let vec = &self.vectors_flat()[start..start + self.dim()];
        let dot = T::dot_simd(vec, query);
        cosine_from_dot(dot, query_norm * self.norms()[internal_idx])
    }

    //////////////////
    // Batched rows //
    //////////////////

    /// Four consecutive internal rows against the query, squared Euclidean
    ///
    /// `base` is a starting row rather than four ids: this is for scans over a
    /// contiguous block, such as an IVF Voronoi cell, where the four rows are
    /// one `4 * dim` slab. See [`SimdDistance::euclidean_simd_batch_4`] for why
    /// batching pays. Callers handle a tail of fewer than four rows with
    /// [`Self::euclidean_distance_to_query`].
    ///
    /// ### Params
    ///
    /// * `base` - First of the four rows; `base + 4` must not exceed the row count
    /// * `query` - Query vector slice, length `dim`
    ///
    /// ### Returns
    ///
    /// The four squared distances, for rows `base ..= base + 3`.
    #[inline(always)]
    fn euclidean_distance_to_query_4(&self, base: usize, query: &[T]) -> [T; 4] {
        T::euclidean_simd_batch_4(query, self.rows_4(base))
    }

    /// Four consecutive internal rows against the query, Cosine
    ///
    /// Only the dot product batches; the divide is still paid per row.
    ///
    /// ### Params
    ///
    /// * `base` - First of the four rows; `base + 4` must not exceed the row count
    /// * `query` - Query vector slice, length `dim`
    /// * `query_norm` - Pre-computed norm of the query vector
    ///
    /// ### Returns
    ///
    /// The four Cosine distances, for rows `base ..= base + 3`.
    #[inline(always)]
    fn cosine_distance_to_query_4(&self, base: usize, query: &[T], query_norm: T) -> [T; 4] {
        let dots = T::dot_simd_batch_4(query, self.rows_4(base));
        let norms = self.norms();
        let mut out = [T::zero(); 4];
        for k in 0..4 {
            out[k] = cosine_from_dot(dots[k], query_norm * norms[base + k]);
        }
        out
    }

    /// Borrow four consecutive rows out of the flat store
    ///
    /// ### Params
    ///
    /// * `base` - First of the four rows; `base + 4` must not exceed the row count
    ///
    /// ### Returns
    ///
    /// The four row slices, each of length `dim`.
    #[inline(always)]
    fn rows_4(&self, base: usize) -> [&[T]; 4] {
        let dim = self.dim();
        let flat = self.vectors_flat();
        let s = base * dim;
        [
            &flat[s..s + dim],
            &flat[s + dim..s + 2 * dim],
            &flat[s + 2 * dim..s + 3 * dim],
            &flat[s + 3 * dim..s + 4 * dim],
        ]
    }

    //////////////////////////
    // Batched gathered rows //
    //////////////////////////

    /// Borrow four arbitrary rows out of the flat store
    ///
    /// The gathered twin of [`Self::rows_4`], for graph walks where the four
    /// rows are wherever the adjacency points rather than a contiguous slab.
    ///
    /// ### Params
    ///
    /// * `ids` - Four row indices, in any order
    ///
    /// ### Returns
    ///
    /// The four row slices, in input order, each of length `dim`.
    #[inline(always)]
    fn rows_4_gathered(&self, ids: [usize; 4]) -> [&[T]; 4] {
        let dim = self.dim();
        let flat = self.vectors_flat();
        [
            &flat[ids[0] * dim..ids[0] * dim + dim],
            &flat[ids[1] * dim..ids[1] * dim + dim],
            &flat[ids[2] * dim..ids[2] * dim + dim],
            &flat[ids[3] * dim..ids[3] * dim + dim],
        ]
    }

    /// Hint the cache to start loading row `id`, and its norm under cosine.
    ///
    /// For graph walks: gather a node's unvisited neighbours, call this on
    /// each, then score them, so the random row loads overlap. A row of up to
    /// 16 lines is fetched whole, a longer one only its first 8; the hardware
    /// prefetcher streams the rest, and whole long rows measured slower.
    ///
    /// ### Params
    ///
    /// * `id` - Row index
    #[inline(always)]
    fn prefetch_row(&self, id: usize) {
        let dim = self.dim();
        let row = &self.vectors_flat()[id * dim..id * dim + dim];
        let start = row.as_ptr() as usize & !63;
        let end = row.as_ptr() as usize + std::mem::size_of_val(row);
        let lines = (end - 1 - start) / 64 + 1;
        let take = if lines <= 16 { lines } else { 8 };
        for l in 0..take {
            crate::utils::prefetch_read((start + l * 64) as *const u8);
        }
        if let Some(norm) = self.norms().get(id) {
            crate::utils::prefetch_read(norm as *const T);
        }
    }

    /// Distances from an external query to a list of gathered rows.
    ///
    /// Fours through [`Self::query_distances_4_gathered`], the tail one at a
    /// time. Pairs with [`Self::prefetch_row`] in graph walks.
    ///
    /// ### Params
    ///
    /// * `query` - Query vector slice, length `dim`
    /// * `ids` - Row indices
    /// * `query_norm` - Pre-computed norm of the query vector (Cosine only)
    /// * `metric` - Distance metric
    /// * `out` - Cleared, then filled with one distance per id, in order
    #[inline(always)]
    fn query_distances_gathered(
        &self,
        query: &[T],
        ids: &[usize],
        query_norm: T,
        metric: Dist,
        out: &mut Vec<T>,
    ) {
        out.clear();
        let mut chunks = ids.chunks_exact(4);
        for c in &mut chunks {
            let four = [c[0], c[1], c[2], c[3]];
            out.extend(self.query_distances_4_gathered(query, four, query_norm, metric));
        }
        for &id in chunks.remainder() {
            out.push(match metric {
                Dist::SquaredEuclidean => self.euclidean_distance_to_query(id, query),
                Dist::Cosine => self.cosine_distance_to_query(id, query, query_norm),
                Dist::Manhattan => self.manhattan_distance_to_query(id, query),
            });
        }
    }

    /// Distance from an external query to four gathered rows
    ///
    /// Batching four is worth more than the arithmetic it saves: a graph walk
    /// gathers rows at random out of a store far larger than L2, so the four
    /// loads issue together and their latencies overlap instead of serialising
    /// behind an unpredictable branch. Cosine still pays its divide per row.
    ///
    /// ### Params
    ///
    /// * `query` - Query vector slice, length `dim`
    /// * `ids` - Four row indices
    /// * `query_norm` - Pre-computed norm of the query vector (Cosine only)
    /// * `metric` - Distance metric
    ///
    /// ### Returns
    ///
    /// The four distances, in input order.
    #[inline(always)]
    fn query_distances_4_gathered(
        &self,
        query: &[T],
        ids: [usize; 4],
        query_norm: T,
        metric: Dist,
    ) -> [T; 4] {
        let rows = self.rows_4_gathered(ids);
        match metric {
            Dist::SquaredEuclidean => T::euclidean_simd_batch_4(query, rows),
            Dist::Manhattan => T::manhattan_simd_batch_4(query, rows),
            Dist::Cosine => {
                let dots = T::dot_simd_batch_4(query, rows);
                let norms = self.norms();
                let mut out = [T::zero(); 4];
                for k in 0..4 {
                    out[k] = cosine_from_dot(dots[k], query_norm * norms[ids[k]]);
                }
                out
            }
        }
    }

    /// Distance from one internal row to four gathered rows
    ///
    /// The construction-time twin of [`Self::query_distances_4_gathered`].
    ///
    /// ### Params
    ///
    /// * `node` - Row the distances are measured from
    /// * `ids` - Four row indices
    /// * `metric` - Distance metric
    ///
    /// ### Returns
    ///
    /// The four distances, in input order.
    #[inline(always)]
    fn node_distances_4_gathered(&self, node: usize, ids: [usize; 4], metric: Dist) -> [T; 4] {
        let dim = self.dim();
        let start = node * dim;
        let src = &self.vectors_flat()[start..start + dim];
        let rows = self.rows_4_gathered(ids);
        match metric {
            Dist::SquaredEuclidean => T::euclidean_simd_batch_4(src, rows),
            Dist::Manhattan => T::manhattan_simd_batch_4(src, rows),
            Dist::Cosine => {
                let dots = T::dot_simd_batch_4(src, rows);
                let norms = self.norms();
                let mut out = [T::zero(); 4];
                for k in 0..4 {
                    out[k] = cosine_from_dot(dots[k], norms[node] * norms[ids[k]]);
                }
                out
            }
        }
    }

    ///////////////
    // Manhattan //
    ///////////////

    /// Manhattan distance between two internal vectors
    ///
    /// ### Params
    ///
    /// * `i` - Sample index i
    /// * `j` - Sample index j
    ///
    /// ### Returns
    ///
    /// The Manhattan distance between the two samples
    #[inline(always)]
    fn manhattan_distance(&self, i: usize, j: usize) -> T {
        let start_i = i * self.dim();
        let start_j = j * self.dim();
        let vec_i = &self.vectors_flat()[start_i..start_i + self.dim()];
        let vec_j = &self.vectors_flat()[start_j..start_j + self.dim()];
        T::manhattan_simd(vec_i, vec_j)
    }

    /// Manhattan distance between query vector and internal vector
    ///
    /// ### Params
    ///
    /// * `internal_idx` - Index of internal vector
    /// * `query` - Query vector slice
    ///
    /// ### Returns
    ///
    /// The Manhattan distance
    #[inline(always)]
    fn manhattan_distance_to_query(&self, internal_idx: usize, query: &[T]) -> T {
        let start = internal_idx * self.dim();
        let vec = &self.vectors_flat()[start..start + self.dim()];
        T::manhattan_simd(vec, query)
    }
}

////////////////////////
// VectorDistanceBf16 //
////////////////////////

//////////
// SIMD //
//////////

/////////////////////////
// Bit shift functions //
/////////////////////////

/// Convert 4 bf16 values to 4 f32 values using SSE
///
/// bf16 is the upper 16 bits of f32, so conversion is just a left shift by 16.
///
/// ### Params
///
/// * `ptr` - Pointer to 4 consecutive bf16 values
///
/// ### Safety
///
/// Caller must ensure `ptr` points to at least 4 valid bf16 values.
///
/// ### Returns
///
/// 128-bit register containing 4 f32 values
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn bf16x4_to_f32x4_sse(ptr: *const bf16) -> __m128 {
    // Load 64 bits (4 x bf16) into lower half of 128-bit register
    let raw = _mm_loadl_epi64(ptr as *const __m128i);
    // Zero-extend each 16-bit value to 32-bit
    let extended = _mm_cvtepu16_epi32(raw);
    // Shift left by 16 to place bf16 bits in correct f32 position
    let shifted = _mm_slli_epi32(extended, 16);
    // Reinterpret as f32
    _mm_castsi128_ps(shifted)
}

/// Horizontal sum of 4 f32 values in SSE register
///
/// Not bf16-specific despite living here: the 256-bit reduction and the f32
/// AVX2 kernels both end on it.
///
/// ### Params
///
/// * `v` - 128-bit register containing 4 f32 values
///
/// ### Safety
///
/// None beyond normal SSE requirements.
///
/// ### Returns
///
/// Sum of all 4 f32 values
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum_f32_sse(v: __m128) -> f32 {
    // [a, b, c, d] -> [b, b, d, d]
    let shuf = _mm_movehdup_ps(v);
    // [a+b, b+b, c+d, d+d]
    let sums = _mm_add_ps(v, shuf);
    // [c+d, d+d, c+d, d+d]
    let shuf2 = _mm_movehl_ps(sums, sums);
    // [a+b+c+d, ...]
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

/// Convert 8 bf16 values to 8 f32 values using AVX2
///
/// ### Params
///
/// * `ptr` - Pointer to 8 consecutive bf16 values
///
/// ### Safety
///
/// Caller must ensure `ptr` points to at least 8 valid bf16 values.
///
/// ### Returns
///
/// 256-bit register containing 8 f32 values
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn bf16x8_to_f32x8_avx2(ptr: *const bf16) -> __m256 {
    // Load 128 bits (8 x bf16)
    let raw = _mm_loadu_si128(ptr as *const __m128i);
    // Zero-extend each 16-bit value to 32-bit (produces 256-bit result)
    let extended = _mm256_cvtepu16_epi32(raw);
    // Shift left by 16
    let shifted = _mm256_slli_epi32(extended, 16);
    // Reinterpret as f32
    _mm256_castsi256_ps(shifted)
}

/// Horizontal sum of 8 f32 values in AVX2 register
///
/// ### Params
///
/// * `v` - 256-bit register containing 8 f32 values
///
/// ### Safety
///
/// None beyond normal AVX2 requirements.
///
/// ### Returns
///
/// Sum of all 8 f32 values
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum_f32_avx2(v: __m256) -> f32 {
    // Extract high and low 128-bit lanes
    let low = _mm256_castps256_ps128(v);
    let high = _mm256_extractf128_ps(v, 1);
    // Sum the lanes
    let sum128 = _mm_add_ps(low, high);
    // Use SSE horizontal sum for the rest
    hsum_f32_sse(sum128)
}

/// Horizontal sum of 4 f64 values in AVX2 register
///
/// ### Params
///
/// * `v` - 256-bit register containing 4 f64 values
///
/// ### Safety
///
/// None beyond normal AVX2 requirements.
///
/// ### Returns
///
/// Sum of all 4 f64 values
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum_f64_avx2(v: __m256d) -> f64 {
    let low = _mm256_castpd256_pd128(v);
    let high = _mm256_extractf128_pd(v, 1);
    let sum = _mm_add_pd(low, high);
    _mm_cvtsd_f64(_mm_add_sd(sum, _mm_unpackhi_pd(sum, sum)))
}

/// Convert 16 bf16 values to 16 f32 values using AVX-512
///
/// ### Params
///
/// * `ptr` - Pointer to 16 consecutive bf16 values
///
/// ### Safety
///
/// Caller must ensure `ptr` points to at least 16 valid bf16 values.
///
/// ### Returns
///
/// 512-bit register containing 16 f32 values
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn bf16x16_to_f32x16_avx512(ptr: *const bf16) -> __m512 {
    // Load 256 bits (16 x bf16)
    let raw = _mm256_loadu_si256(ptr as *const __m256i);
    // Zero-extend each 16-bit value to 32-bit (produces 512-bit result)
    let extended = _mm512_cvtepu16_epi32(raw);
    // Shift left by 16
    let shifted = _mm512_slli_epi32(extended, 16);
    // Reinterpret as f32
    _mm512_castsi512_ps(shifted)
}

/// Convert 4 bf16 values to 4 f32 values using NEON
///
/// ### Params
///
/// * `ptr` - Pointer to 4 consecutive bf16 values
///
/// ### Safety
///
/// Caller must ensure `ptr` points to at least 4 valid bf16 values.
///
/// ### Returns
///
/// NEON register containing 4 f32 values
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn bf16x4_to_f32x4_neon(ptr: *const bf16) -> float32x4_t {
    // Load 4 x bf16 as u16
    let raw = vld1_u16(ptr as *const u16);
    // Zero-extend to u32
    let extended = vmovl_u16(raw);
    // Shift left by 16
    let shifted = vshlq_n_u32(extended, 16);
    // Reinterpret as f32
    vreinterpretq_f32_u32(shifted)
}

/// Horizontal sum of 4 f32 values in NEON register
///
/// ### Params
///
/// * `v` - NEON register containing 4 f32 values
///
/// ### Safety
///
/// None beyond normal NEON requirements.
///
/// ### Returns
///
/// Sum of all 4 f32 values
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn hsum_f32_neon(v: float32x4_t) -> f32 {
    vaddvq_f32(v)
}

///////////////////
// Distance func //
///////////////////

///////////////
// Euclidean //
///////////////

/// Euclidean distance between bf16 vectors - scalar fallback
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(feature = "quantised")]
#[inline(always)]
fn euclidean_bf16_scalar(a: &[bf16], b: &[bf16]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            // ignore rust analyser
            let d = f32::from(*x) - f32::from(*y);
            d * d
        })
        .sum()
}

/// Euclidean distance between bf16 vectors - SSE (128-bit)
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn euclidean_bf16_sse(a: &[bf16], b: &[bf16]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = _mm_setzero_ps();

        for i in 0..chunks {
            let va = bf16x4_to_f32x4_sse(a.as_ptr().add(i * 4));
            let vb = bf16x4_to_f32x4_sse(b.as_ptr().add(i * 4));
            let diff = _mm_sub_ps(va, vb);
            // acc += diff * diff
            acc = _mm_add_ps(acc, _mm_mul_ps(diff, diff));
        }

        let mut sum = hsum_f32_sse(acc);

        // Handle remainder
        for i in (chunks * 4)..len {
            let diff = a[i].to_f32() - b[i].to_f32();
            sum += diff * diff;
        }
        sum
    }
}

/// Euclidean distance between bf16 vectors - AVX2 (256-bit)
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
fn euclidean_bf16_avx2(a: &[bf16], b: &[bf16]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let va = bf16x8_to_f32x8_avx2(a.as_ptr().add(i * 8));
            let vb = bf16x8_to_f32x8_avx2(b.as_ptr().add(i * 8));
            let diff = _mm256_sub_ps(va, vb);
            // FMA: acc = diff * diff + acc
            acc = _mm256_fmadd_ps(diff, diff, acc);
        }

        let mut sum = hsum_f32_avx2(acc);

        // Handle remainder
        for i in (chunks * 8)..len {
            let diff = a[i].to_f32() - b[i].to_f32();
            sum += diff * diff;
        }
        sum
    }
}

/// Euclidean distance between bf16 vectors - AVX-512 (512-bit)
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
fn euclidean_bf16_avx512(a: &[bf16], b: &[bf16]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let va = bf16x16_to_f32x16_avx512(a.as_ptr().add(i * 16));
            let vb = bf16x16_to_f32x16_avx512(b.as_ptr().add(i * 16));
            let diff = _mm512_sub_ps(va, vb);
            acc = _mm512_fmadd_ps(diff, diff, acc);
        }

        let mut sum = _mm512_reduce_add_ps(acc);

        // Handle remainder
        for i in (chunks * 16)..len {
            let diff = a[i].to_f32() - b[i].to_f32();
            sum += diff * diff;
        }
        sum
    }
}
/// Euclidean distance between bf16 vectors - NEON (128-bit, aarch64)
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
#[inline(always)]
fn euclidean_bf16_neon(a: &[bf16], b: &[bf16]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = vdupq_n_f32(0.0);

        for i in 0..chunks {
            let va = bf16x4_to_f32x4_neon(a.as_ptr().add(i * 4));
            let vb = bf16x4_to_f32x4_neon(b.as_ptr().add(i * 4));
            let diff = vsubq_f32(va, vb);
            // FMA: acc = diff * diff + acc
            acc = vfmaq_f32(acc, diff, diff);
        }

        let mut sum = hsum_f32_neon(acc);

        // Handle remainder
        for i in (chunks * 4)..len {
            let diff = a[i].to_f32() - b[i].to_f32();
            sum += diff * diff;
        }
        sum
    }
}

/// Dispatch Euclidean distance calculation to appropriate SIMD implementation
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(feature = "quantised")]
#[inline]
pub fn euclidean_bf16_simd(a: &[bf16], b: &[bf16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match crate::detect_simd_level() {
            crate::SimdLevel::Avx512 => euclidean_bf16_avx512(a, b),
            crate::SimdLevel::Avx2 => euclidean_bf16_avx2(a, b),
            crate::SimdLevel::Sse => euclidean_bf16_sse(a, b),
            crate::SimdLevel::Scalar => euclidean_bf16_scalar(a, b),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        euclidean_bf16_neon(a, b)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        euclidean_bf16_scalar(a, b)
    }
}

//////////////////////////
// bf16 vs f32 routines //
//////////////////////////

/// Euclidean distance: bf16 vs f32 - scalar fallback
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(feature = "quantised")]
#[inline(always)]
fn euclidean_bf16_f32_scalar(a: &[bf16], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = f32::from(*x) - y;
            d * d
        })
        .sum()
}

/// Euclidean distance: bf16 vs f32 - SSE (128-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn euclidean_bf16_f32_sse(a: &[bf16], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = _mm_setzero_ps();

        for i in 0..chunks {
            let va = bf16x4_to_f32x4_sse(a.as_ptr().add(i * 4));
            let vb = _mm_loadu_ps(b.as_ptr().add(i * 4));
            let diff = _mm_sub_ps(va, vb);
            acc = _mm_add_ps(acc, _mm_mul_ps(diff, diff));
        }

        let mut sum = hsum_f32_sse(acc);
        for i in (chunks * 4)..len {
            let diff = a[i].to_f32() - b[i];
            sum += diff * diff;
        }
        sum
    }
}

/// Euclidean distance: bf16 vs f32 - AVX2 (256-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
fn euclidean_bf16_f32_avx2(a: &[bf16], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let va = bf16x8_to_f32x8_avx2(a.as_ptr().add(i * 8));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));
            let diff = _mm256_sub_ps(va, vb);
            acc = _mm256_fmadd_ps(diff, diff, acc);
        }

        let mut sum = hsum_f32_avx2(acc);
        for i in (chunks * 8)..len {
            let diff = a[i].to_f32() - b[i];
            sum += diff * diff;
        }
        sum
    }
}

/// Euclidean distance: bf16 vs f32 - AVX512 (512-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
fn euclidean_bf16_f32_avx512(a: &[bf16], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let va = bf16x16_to_f32x16_avx512(a.as_ptr().add(i * 16));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
            let diff = _mm512_sub_ps(va, vb);
            acc = _mm512_fmadd_ps(diff, diff, acc);
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        for i in (chunks * 16)..len {
            let diff = a[i].to_f32() - b[i];
            sum += diff * diff;
        }
        sum
    }
}
/// Euclidean distance: bf16 vs f32 - NEON (128-bit, aarch64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
#[inline(always)]
fn euclidean_bf16_f32_neon(a: &[bf16], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = vdupq_n_f32(0.0);

        for i in 0..chunks {
            let va = bf16x4_to_f32x4_neon(a.as_ptr().add(i * 4));
            let vb = vld1q_f32(b.as_ptr().add(i * 4));
            let diff = vsubq_f32(va, vb);
            acc = vfmaq_f32(acc, diff, diff);
        }

        let mut sum = hsum_f32_neon(acc);
        for i in (chunks * 4)..len {
            let diff = a[i].to_f32() - b[i];
            sum += diff * diff;
        }
        sum
    }
}

//////////////////////////
// bf16 vs f64 routines //
//////////////////////////

/// Euclidean distance: bf16 vs f64 - scalar fallback
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance (f64 converted to f32)
#[cfg(feature = "quantised")]
#[inline(always)]
fn euclidean_bf16_f64_scalar(a: &[bf16], b: &[f64]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = f32::from(*x) - (*y as f32);
            d * d
        })
        .sum()
}

/// Euclidean distance: bf16 vs f64 - SSE (128-bit, x86_64)
///
/// Processes 4 elements per iteration: bf16x4 → f32x4, f64x2+f64x2 → f32x4
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance (f64 converted to f32)
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn euclidean_bf16_f64_sse(a: &[bf16], b: &[f64]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = _mm_setzero_ps();

        for i in 0..chunks {
            let offset = i * 4;

            // Load and convert bf16 → f32
            let va = bf16x4_to_f32x4_sse(a.as_ptr().add(offset));

            // Load f64x2 twice, convert each to f32x2, combine into f32x4
            let b_lo = _mm_loadu_pd(b.as_ptr().add(offset)); // 2 f64
            let b_hi = _mm_loadu_pd(b.as_ptr().add(offset + 2)); // 2 f64
            let b_lo_f32 = _mm_cvtpd_ps(b_lo); // lower 2 floats valid
            let b_hi_f32 = _mm_cvtpd_ps(b_hi); // lower 2 floats valid
                                               // Combine: [lo0, lo1, hi0, hi1]
            let vb = _mm_movelh_ps(b_lo_f32, b_hi_f32);

            let diff = _mm_sub_ps(va, vb);
            acc = _mm_add_ps(acc, _mm_mul_ps(diff, diff));
        }

        let mut sum = hsum_f32_sse(acc);
        for i in (chunks * 4)..len {
            let diff = a[i].to_f32() - (b[i] as f32);
            sum += diff * diff;
        }
        sum
    }
}

/// Euclidean distance: bf16 vs f64 - AVX2 (256-bit, x86_64)
///
/// Processes 8 elements per iteration: bf16x8 → f32x8, f64x4+f64x4 → f32x8
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance (f64 converted to f32)
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
fn euclidean_bf16_f64_avx2(a: &[bf16], b: &[f64]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let offset = i * 8;

            // bf16x8 → f32x8
            let va = bf16x8_to_f32x8_avx2(a.as_ptr().add(offset));

            // f64x4 → f32x4 (returns 128-bit), do twice
            let b_lo = _mm256_loadu_pd(b.as_ptr().add(offset));
            let b_hi = _mm256_loadu_pd(b.as_ptr().add(offset + 4));
            let b_lo_f32 = _mm256_cvtpd_ps(b_lo); // __m128
            let b_hi_f32 = _mm256_cvtpd_ps(b_hi); // __m128

            // Combine two __m128 into __m256
            let vb = _mm256_insertf128_ps(_mm256_castps128_ps256(b_lo_f32), b_hi_f32, 1);

            let diff = _mm256_sub_ps(va, vb);
            acc = _mm256_fmadd_ps(diff, diff, acc);
        }

        let mut sum = hsum_f32_avx2(acc);
        for i in (chunks * 8)..len {
            let diff = a[i].to_f32() - (b[i] as f32);
            sum += diff * diff;
        }
        sum
    }
}

/// Euclidean distance: bf16 vs f64 - AVX512 (512-bit, x86_64)
///
/// Processes 16 elements per iteration: bf16x16 → f32x16, f64x8+f64x8 → f32x16
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance (f64 converted to f32)
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
fn euclidean_bf16_f64_avx512(a: &[bf16], b: &[f64]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let offset = i * 16;

            // bf16x16 → f32x16
            let va = bf16x16_to_f32x16_avx512(a.as_ptr().add(offset));

            // f64x8 → f32x8 (returns __m256), do twice
            let b_lo = _mm512_loadu_pd(b.as_ptr().add(offset));
            let b_hi = _mm512_loadu_pd(b.as_ptr().add(offset + 8));
            let b_lo_f32 = _mm512_cvtpd_ps(b_lo); // __m256
            let b_hi_f32 = _mm512_cvtpd_ps(b_hi); // __m256

            // Combine two __m256 into __m512
            let vb = _mm512_insertf32x8(_mm512_castps256_ps512(b_lo_f32), b_hi_f32, 1);

            let diff = _mm512_sub_ps(va, vb);
            acc = _mm512_fmadd_ps(diff, diff, acc);
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        for i in (chunks * 16)..len {
            let diff = a[i].to_f32() - (b[i] as f32);
            sum += diff * diff;
        }
        sum
    }
}
/// Euclidean distance: bf16 vs f64 - NEON (128-bit, aarch64)
///
/// Processes 4 elements per iteration: bf16x4 → f32x4, f64x2+f64x2 → f32x4
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Squared Euclidean distance (f64 converted to f32)
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
#[inline(always)]
fn euclidean_bf16_f64_neon(a: &[bf16], b: &[f64]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = vdupq_n_f32(0.0);

        for i in 0..chunks {
            let offset = i * 4;

            // bf16x4 → f32x4
            let va = bf16x4_to_f32x4_neon(a.as_ptr().add(offset));

            // f64x2 → f32x2, twice
            let b_lo = vld1q_f64(b.as_ptr().add(offset)); // float64x2_t
            let b_hi = vld1q_f64(b.as_ptr().add(offset + 2)); // float64x2_t
            let b_lo_f32 = vcvt_f32_f64(b_lo); // float32x2_t
            let b_hi_f32 = vcvt_f32_f64(b_hi); // float32x2_t

            // Combine two float32x2_t into float32x4_t
            let vb = vcombine_f32(b_lo_f32, b_hi_f32);

            let diff = vsubq_f32(va, vb);
            acc = vfmaq_f32(acc, diff, diff);
        }

        let mut sum = hsum_f32_neon(acc);
        for i in (chunks * 4)..len {
            let diff = a[i].to_f32() - (b[i] as f32);
            sum += diff * diff;
        }
        sum
    }
}

/////////////////
// Dispatchers //
/////////////////

/// Euclidean distance: bf16 storage vs f32 query - SIMD dispatcher
///
/// ### Params
///
/// * `a` - bf16 vector slice (storage)
/// * `b` - f32 vector slice (query)
///
/// ### Returns
///
/// Squared Euclidean distance as f32
#[cfg(feature = "quantised")]
#[inline]
pub fn euclidean_bf16_f32_simd(a: &[bf16], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match detect_simd_level() {
            SimdLevel::Avx512 => euclidean_bf16_f32_avx512(a, b),
            SimdLevel::Avx2 => euclidean_bf16_f32_avx2(a, b),
            SimdLevel::Sse => euclidean_bf16_f32_sse(a, b),
            SimdLevel::Scalar => euclidean_bf16_f32_scalar(a, b),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        euclidean_bf16_f32_neon(a, b)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        euclidean_bf16_f32_scalar(a, b)
    }
}

/// Euclidean distance: bf16 storage vs f64 query - SIMD dispatcher
///
/// ### Params
///
/// * `a` - bf16 vector slice (storage)
/// * `b` - f64 vector slice (query)
///
/// ### Returns
///
/// Squared Euclidean distance as f32 (f64 converted on-the-fly)
#[cfg(feature = "quantised")]
#[inline]
pub fn euclidean_bf16_f64_simd(a: &[bf16], b: &[f64]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match detect_simd_level() {
            SimdLevel::Avx512 => euclidean_bf16_f64_avx512(a, b),
            SimdLevel::Avx2 => euclidean_bf16_f64_avx2(a, b),
            SimdLevel::Sse => euclidean_bf16_f64_sse(a, b),
            SimdLevel::Scalar => euclidean_bf16_f64_scalar(a, b),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        euclidean_bf16_f64_neon(a, b)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        euclidean_bf16_f64_scalar(a, b)
    }
}

////////////
// Cosine //
////////////

/// Dot product of bf16 vectors - scalar fallback
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(feature = "quantised")]
#[inline(always)]
fn dot_bf16_scalar(a: &[bf16], b: &[bf16]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| f32::from(*x) * f32::from(*y))
        .sum()
}

/// Dot product of bf16 vectors - SSE (128-bit)
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn dot_bf16_sse(a: &[bf16], b: &[bf16]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = _mm_setzero_ps();

        for i in 0..chunks {
            let va = bf16x4_to_f32x4_sse(a.as_ptr().add(i * 4));
            let vb = bf16x4_to_f32x4_sse(b.as_ptr().add(i * 4));
            acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
        }

        let mut sum = hsum_f32_sse(acc);

        for i in (chunks * 4)..len {
            sum += a[i].to_f32() * b[i].to_f32();
        }
        sum
    }
}

/// Dot product of bf16 vectors - AVX2 (256-bit)
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
fn dot_bf16_avx2(a: &[bf16], b: &[bf16]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let va = bf16x8_to_f32x8_avx2(a.as_ptr().add(i * 8));
            let vb = bf16x8_to_f32x8_avx2(b.as_ptr().add(i * 8));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }

        let mut sum = hsum_f32_avx2(acc);

        for i in (chunks * 8)..len {
            sum += a[i].to_f32() * b[i].to_f32();
        }
        sum
    }
}

/// Dot product of bf16 vectors - AVX-512 (512-bit)
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
fn dot_bf16_avx512(a: &[bf16], b: &[bf16]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let va = bf16x16_to_f32x16_avx512(a.as_ptr().add(i * 16));
            let vb = bf16x16_to_f32x16_avx512(b.as_ptr().add(i * 16));
            acc = _mm512_fmadd_ps(va, vb, acc);
        }

        let mut sum = _mm512_reduce_add_ps(acc);

        for i in (chunks * 16)..len {
            sum += a[i].to_f32() * b[i].to_f32();
        }
        sum
    }
}
/// Dot product of bf16 vectors - NEON (128-bit, aarch64)
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
#[inline(always)]
fn dot_bf16_neon(a: &[bf16], b: &[bf16]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = vdupq_n_f32(0.0);

        for i in 0..chunks {
            let va = bf16x4_to_f32x4_neon(a.as_ptr().add(i * 4));
            let vb = bf16x4_to_f32x4_neon(b.as_ptr().add(i * 4));
            acc = vfmaq_f32(acc, va, vb);
        }

        let mut sum = hsum_f32_neon(acc);

        for i in (chunks * 4)..len {
            sum += a[i].to_f32() * b[i].to_f32();
        }
        sum
    }
}

/// Dispatch dot product calculation to appropriate SIMD implementation
///
/// ### Params
///
/// * `a` - First bf16 vector slice
/// * `b` - Second bf16 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(feature = "quantised")]
#[inline]
pub fn dot_bf16_simd(a: &[bf16], b: &[bf16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match crate::detect_simd_level() {
            crate::SimdLevel::Avx512 => dot_bf16_avx512(a, b),
            crate::SimdLevel::Avx2 => dot_bf16_avx2(a, b),
            crate::SimdLevel::Sse => dot_bf16_sse(a, b),
            crate::SimdLevel::Scalar => dot_bf16_scalar(a, b),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        dot_bf16_neon(a, b)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_bf16_scalar(a, b)
    }
}

//////////////////////////
// bf16 vs f32 dot prod //
//////////////////////////

/// Dot product: bf16 vs f32 - scalar fallback
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(feature = "quantised")]
#[inline(always)]
fn dot_bf16_f32_scalar(a: &[bf16], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| f32::from(*x) * y).sum()
}

/// Dot product: bf16 vs f32 - SSE (128-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn dot_bf16_f32_sse(a: &[bf16], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = _mm_setzero_ps();

        for i in 0..chunks {
            let va = bf16x4_to_f32x4_sse(a.as_ptr().add(i * 4));
            let vb = _mm_loadu_ps(b.as_ptr().add(i * 4));
            acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
        }

        let mut sum = hsum_f32_sse(acc);
        for i in (chunks * 4)..len {
            sum += a[i].to_f32() * b[i];
        }
        sum
    }
}

/// Dot product: bf16 vs f32 - AVX2 (256-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
fn dot_bf16_f32_avx2(a: &[bf16], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let va = bf16x8_to_f32x8_avx2(a.as_ptr().add(i * 8));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }

        let mut sum = hsum_f32_avx2(acc);
        for i in (chunks * 8)..len {
            sum += a[i].to_f32() * b[i];
        }
        sum
    }
}

/// Dot product: bf16 vs f32 - AVX512 (512-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
fn dot_bf16_f32_avx512(a: &[bf16], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let va = bf16x16_to_f32x16_avx512(a.as_ptr().add(i * 16));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
            acc = _mm512_fmadd_ps(va, vb, acc);
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        for i in (chunks * 16)..len {
            sum += a[i].to_f32() * b[i];
        }
        sum
    }
}
/// Dot product: bf16 vs f32 - NEON (128-bit, aarch64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f32 vector slice
///
/// ### Returns
///
/// Dot product
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
#[inline(always)]
fn dot_bf16_f32_neon(a: &[bf16], b: &[f32]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = vdupq_n_f32(0.0);

        for i in 0..chunks {
            let va = bf16x4_to_f32x4_neon(a.as_ptr().add(i * 4));
            let vb = vld1q_f32(b.as_ptr().add(i * 4));
            acc = vfmaq_f32(acc, va, vb);
        }

        let mut sum = hsum_f32_neon(acc);
        for i in (chunks * 4)..len {
            sum += a[i].to_f32() * b[i];
        }
        sum
    }
}

//////////////////////////
// bf16 vs f64 dot prod //
//////////////////////////

/// Dot product: bf16 vs f64 - scalar fallback
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Dot product (f64 converted to f32)
#[cfg(feature = "quantised")]
#[inline(always)]
fn dot_bf16_f64_scalar(a: &[bf16], b: &[f64]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| f32::from(*x) * (*y as f32))
        .sum()
}

/// Dot product: bf16 vs f64 - SSE (128-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Dot product (f64 converted to f32)
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn dot_bf16_f64_sse(a: &[bf16], b: &[f64]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = _mm_setzero_ps();

        for i in 0..chunks {
            let offset = i * 4;

            let va = bf16x4_to_f32x4_sse(a.as_ptr().add(offset));

            let b_lo = _mm_loadu_pd(b.as_ptr().add(offset));
            let b_hi = _mm_loadu_pd(b.as_ptr().add(offset + 2));
            let b_lo_f32 = _mm_cvtpd_ps(b_lo);
            let b_hi_f32 = _mm_cvtpd_ps(b_hi);
            let vb = _mm_movelh_ps(b_lo_f32, b_hi_f32);

            acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
        }

        let mut sum = hsum_f32_sse(acc);
        for i in (chunks * 4)..len {
            sum += a[i].to_f32() * (b[i] as f32);
        }
        sum
    }
}

/// Dot product: bf16 vs f64 - AVX2 (256-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Dot product (f64 converted to f32)
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
fn dot_bf16_f64_avx2(a: &[bf16], b: &[f64]) -> f32 {
    let len = a.len();
    let chunks = len / 8;

    unsafe {
        let mut acc = _mm256_setzero_ps();

        for i in 0..chunks {
            let offset = i * 8;

            let va = bf16x8_to_f32x8_avx2(a.as_ptr().add(offset));

            let b_lo = _mm256_loadu_pd(b.as_ptr().add(offset));
            let b_hi = _mm256_loadu_pd(b.as_ptr().add(offset + 4));
            let b_lo_f32 = _mm256_cvtpd_ps(b_lo);
            let b_hi_f32 = _mm256_cvtpd_ps(b_hi);
            let vb = _mm256_insertf128_ps(_mm256_castps128_ps256(b_lo_f32), b_hi_f32, 1);

            acc = _mm256_fmadd_ps(va, vb, acc);
        }

        let mut sum = hsum_f32_avx2(acc);
        for i in (chunks * 8)..len {
            sum += a[i].to_f32() * (b[i] as f32);
        }
        sum
    }
}

/// Dot product: bf16 vs f64 - AVX512 (512-bit, x86_64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Dot product (f64 converted to f32)
#[cfg(all(feature = "quantised", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
fn dot_bf16_f64_avx512(a: &[bf16], b: &[f64]) -> f32 {
    let len = a.len();
    let chunks = len / 16;

    unsafe {
        let mut acc = _mm512_setzero_ps();

        for i in 0..chunks {
            let offset = i * 16;

            let va = bf16x16_to_f32x16_avx512(a.as_ptr().add(offset));

            let b_lo = _mm512_loadu_pd(b.as_ptr().add(offset));
            let b_hi = _mm512_loadu_pd(b.as_ptr().add(offset + 8));
            let b_lo_f32 = _mm512_cvtpd_ps(b_lo);
            let b_hi_f32 = _mm512_cvtpd_ps(b_hi);
            let vb = _mm512_insertf32x8(_mm512_castps256_ps512(b_lo_f32), b_hi_f32, 1);

            acc = _mm512_fmadd_ps(va, vb, acc);
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        for i in (chunks * 16)..len {
            sum += a[i].to_f32() * (b[i] as f32);
        }
        sum
    }
}
/// Dot product: bf16 vs f64 - NEON (128-bit, aarch64)
///
/// ### Params
///
/// * `a` - bf16 vector slice
/// * `b` - f64 vector slice
///
/// ### Returns
///
/// Dot product (f64 converted to f32)
#[cfg(all(feature = "quantised", target_arch = "aarch64"))]
#[inline(always)]
fn dot_bf16_f64_neon(a: &[bf16], b: &[f64]) -> f32 {
    let len = a.len();
    let chunks = len / 4;

    unsafe {
        let mut acc = vdupq_n_f32(0.0);

        for i in 0..chunks {
            let offset = i * 4;

            let va = bf16x4_to_f32x4_neon(a.as_ptr().add(offset));

            let b_lo = vld1q_f64(b.as_ptr().add(offset));
            let b_hi = vld1q_f64(b.as_ptr().add(offset + 2));
            let b_lo_f32 = vcvt_f32_f64(b_lo);
            let b_hi_f32 = vcvt_f32_f64(b_hi);
            let vb = vcombine_f32(b_lo_f32, b_hi_f32);

            acc = vfmaq_f32(acc, va, vb);
        }

        let mut sum = hsum_f32_neon(acc);
        for i in (chunks * 4)..len {
            sum += a[i].to_f32() * (b[i] as f32);
        }
        sum
    }
}

/////////////////
// Dispatchers //
/////////////////

/// Dot product: bf16 storage vs f32 query - SIMD dispatcher
///
/// ### Params
///
/// * `a` - bf16 vector slice (storage)
/// * `b` - f32 vector slice (query)
///
/// ### Returns
///
/// Dot product as f32
#[cfg(feature = "quantised")]
#[inline]
pub fn dot_bf16_f32_simd(a: &[bf16], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match detect_simd_level() {
            SimdLevel::Avx512 => dot_bf16_f32_avx512(a, b),
            SimdLevel::Avx2 => dot_bf16_f32_avx2(a, b),
            SimdLevel::Sse => dot_bf16_f32_sse(a, b),
            SimdLevel::Scalar => dot_bf16_f32_scalar(a, b),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        dot_bf16_f32_neon(a, b)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_bf16_f32_scalar(a, b)
    }
}

/// Dot product: bf16 storage vs f64 query - SIMD dispatcher
///
/// ### Params
///
/// * `a` - bf16 vector slice (storage)
/// * `b` - f64 vector slice (query)
///
/// ### Returns
///
/// Dot product as f32 (f64 converted on-the-fly)
#[cfg(feature = "quantised")]
#[inline]
pub fn dot_bf16_f64_simd(a: &[bf16], b: &[f64]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match detect_simd_level() {
            SimdLevel::Avx512 => dot_bf16_f64_avx512(a, b),
            SimdLevel::Avx2 => dot_bf16_f64_avx2(a, b),
            SimdLevel::Sse => dot_bf16_f64_sse(a, b),
            SimdLevel::Scalar => dot_bf16_f64_scalar(a, b),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        dot_bf16_f64_neon(a, b)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_bf16_f64_scalar(a, b)
    }
}

////////////////////
// Bf16Compatible //
////////////////////

/// Marker trait for types we can dispatch bf16 distance to
#[cfg(feature = "quantised")]
pub trait Bf16Compatible: Float + ToPrimitive {
    /// Calculate the Euclidean distance between BF16 and a Bf16-compatible
    /// float
    ///
    /// ### Params
    ///
    /// * `a` - Slice representing the bf16-encoded vector
    /// * `b` - Slice of the Bf16-compatible  float
    ///
    /// ### Returns
    ///
    /// Euclidean distance
    fn euclidean_bf16_dispatch(a: &[bf16], b: &[Self]) -> f32;

    /// Calculate the dot product between BF16 and a Bf16-compatible float
    ///
    /// ### Params
    ///
    /// * `a` - Slice representing the bf16-encoded vector
    /// * `b` - Slice of the Bf16-compatible  float
    ///
    /// ### Returns
    ///
    /// Dot product
    fn dot_bf16_dispatch(a: &[bf16], b: &[Self]) -> f32;
}

#[cfg(feature = "quantised")]
impl Bf16Compatible for f32 {
    #[inline(always)]
    fn euclidean_bf16_dispatch(a: &[bf16], b: &[Self]) -> f32 {
        euclidean_bf16_f32_simd(a, b)
    }

    #[inline(always)]
    fn dot_bf16_dispatch(a: &[bf16], b: &[Self]) -> f32 {
        dot_bf16_f32_simd(a, b)
    }
}

#[cfg(feature = "quantised")]
impl Bf16Compatible for f64 {
    #[inline(always)]
    fn euclidean_bf16_dispatch(a: &[bf16], b: &[Self]) -> f32 {
        euclidean_bf16_f64_simd(a, b)
    }

    #[inline(always)]
    fn dot_bf16_dispatch(a: &[bf16], b: &[Self]) -> f32 {
        dot_bf16_f64_simd(a, b)
    }
}

///////////
// Trait //
///////////

#[cfg(feature = "quantised")]
/// Trait for computing distances between Floats
pub trait VectorDistanceBf16<T>
where
    T: Float + Sum + FromPrimitive + ToPrimitive + SimdDistance,
{
    /// Get the internal flat vector representation
    fn vectors_flat(&self) -> &[bf16];

    /// Get the internal dimensions
    fn dim(&self) -> usize;

    /// Get the normalised values
    fn norms(&self) -> &[T];

    ///////////////
    // Euclidean //
    ///////////////

    /// Euclidean distance between two internal vectors (squared; bf16)
    ///
    /// ### Params
    ///
    /// * `i` - Sample index i
    /// * `j` - Sample index j
    ///
    /// ### Safety
    ///
    /// Uses unsafe to retrieve the data in an unchecked manner for maximum
    /// performance.
    ///
    /// ### Returns
    ///
    /// The squared Euclidean distance between the two samples
    #[inline(always)]
    fn euclidean_distance_bf16(&self, i: usize, j: usize) -> T {
        let start_i = i * self.dim();
        let start_j = j * self.dim();
        let vec_i = &self.vectors_flat()[start_i..start_i + self.dim()];
        let vec_j = &self.vectors_flat()[start_j..start_j + self.dim()];

        let result = euclidean_bf16_simd(vec_i, vec_j);
        T::from_f32(result).unwrap()
    }

    /// Euclidean distance between query vector and internal vector
    /// (squared; bf16)
    ///
    /// ### Params
    ///
    /// * `internal_idx` - Index of internal vector
    /// * `query` - Query vector slice
    ///
    /// ### Safety
    ///
    /// Uses unsafe to retrieve the data in an unchecked manner for maximum
    /// performance.
    ///
    /// ### Returns
    ///
    /// The squared Euclidean distance
    #[inline(always)]
    fn euclidean_distance_to_query_bf16<Q>(&self, internal_idx: usize, query: &[Q]) -> T
    where
        Q: Bf16Compatible,
    {
        let start = internal_idx * self.dim();
        let vec = &self.vectors_flat()[start..start + self.dim()];
        T::from_f32(Q::euclidean_bf16_dispatch(vec, query)).unwrap()
    }

    /// Euclidean distance between query vector and internal vector
    /// (squared; bf16)
    ///
    /// ### Params
    ///
    /// * `internal_idx` - Index of internal vector
    /// * `query` - Query vector slice
    ///
    /// ### Safety
    ///
    /// Uses unsafe to retrieve the data in an unchecked manner for maximum
    /// performance.
    ///
    /// ### Returns
    ///
    /// The squared Euclidean distance
    #[inline(always)]
    fn euclidean_distance_to_query_dual_bf16(&self, internal_idx: usize, query: &[bf16]) -> T {
        let start = internal_idx * self.dim();
        let vec = &self.vectors_flat()[start..start + self.dim()];

        let result = euclidean_bf16_simd(vec, query);
        T::from_f32(result).unwrap()
    }

    ////////////
    // Cosine //
    ////////////

    /// Cosine distance between two internal vectors
    ///
    /// Uses pre-computed norms.
    ///
    /// ### Params
    ///
    /// * `i` - Sample index i
    /// * `j` - Sample index j
    ///
    /// ### Safety
    ///
    /// Uses unsafe to retrieve the data in an unchecked manner for maximum
    /// performance.
    ///
    /// ### Returns
    ///
    /// The Cosine distance between the two samples
    #[inline(always)]
    fn cosine_distance_bf16(&self, i: usize, j: usize) -> T {
        let start_i = i * self.dim();
        let start_j = j * self.dim();
        let vec_i = &self.vectors_flat()[start_i..start_i + self.dim()];
        let vec_j = &self.vectors_flat()[start_j..start_j + self.dim()];

        let dot = dot_bf16_simd(vec_i, vec_j);
        let norm_i = self.norms()[i].to_f32().unwrap();
        let norm_j = self.norms()[j].to_f32().unwrap();

        let dist = cosine_from_dot(dot, norm_i * norm_j);
        T::from_f32(dist).unwrap()
    }

    /// Cosine distance between query vector and internal vector
    ///
    /// ### Params
    ///
    /// * `internal_idx` - Index of internal vector
    /// * `query` - Query vector slice
    /// * `query_norm` - Pre-computed norm of query vector
    ///
    /// ### Safety
    ///
    /// Uses unsafe to retrieve the data in an unchecked manner for maximum
    /// performance.
    ///
    /// ### Returns
    ///
    /// The Cosine distance
    #[inline(always)]
    fn cosine_distance_to_query_bf16<Q>(&self, internal_idx: usize, query: &[Q], query_norm: T) -> T
    where
        Q: Bf16Compatible,
    {
        let start = internal_idx * self.dim();
        let vec = &self.vectors_flat()[start..start + self.dim()];
        let dot = Q::dot_bf16_dispatch(vec, query);
        let dist = cosine_from_dot(
            dot,
            query_norm.to_f32().unwrap() * self.norms()[internal_idx].to_f32().unwrap(),
        );
        T::from_f32(dist).unwrap()
    }

    /// Cosine distance between query vector and internal vector
    ///
    /// ### Params
    ///
    /// * `internal_idx` - Index of internal vector
    /// * `query` - Query vector slice
    /// * `query_norm` - Pre-computed norm of query vector
    ///
    /// ### Safety
    ///
    /// Uses unsafe to retrieve the data in an unchecked manner for maximum
    /// performance.
    ///
    /// ### Returns
    ///
    /// The Cosine distance
    #[inline(always)]
    fn cosine_distance_to_query_dual_bf16(
        &self,
        internal_idx: usize,
        query: &[bf16],
        query_norm: bf16,
    ) -> T {
        let start = internal_idx * self.dim();
        let vec = &self.vectors_flat()[start..start + self.dim()];

        let dot = dot_bf16_simd(vec, query);
        let norm_internal = self.norms()[internal_idx].to_f32().unwrap();

        let dist = cosine_from_dot(dot, query_norm.to_f32() * norm_internal);
        T::from_f32(dist).unwrap()
    }
}

///////////////////////
// VectorDistanceAdc //
///////////////////////

/// Implementation of an asymmetric distance calculation trait for the quantised
/// indices.
#[cfg(feature = "quantised")]
pub trait VectorDistanceAdc<T>
where
    T: Float + FromPrimitive + ToPrimitive + Sum + SimdDistance,
{
    /// Get the m value from the codebook
    fn codebook_m(&self) -> usize;

    /// Get the number of centroids from the codebook
    fn codebook_n_centroids(&self) -> usize;

    /// Get the subvector dimensions from the codebook
    fn codebook_subvec_dim(&self) -> usize;

    /// Get the internal flat centroids representation
    fn centroids(&self) -> &[T];

    /// Get the internal dimensions
    fn dim(&self) -> usize;

    /// Return the codebooks data
    fn codebooks(&self) -> &[Vec<T>];

    /// Get the quantised codes
    fn quantised_codes(&self) -> &[u8];

    /// The metric the index was built for
    ///
    /// Needed because the ADC sum is a squared Euclidean distance whatever the
    /// metric is, and under [`Dist::Cosine`] that has to be rescaled to a
    /// cosine distance. See [`VectorDistanceAdc::build_lookup_tables_impl`].
    fn metric(&self) -> Dist;

    /// For IVF variants - query residual against PQ centroids
    ///
    /// ### Params
    ///
    /// * `query` - The query vector
    /// * `cluster_idx`
    ///
    /// ### Returns
    ///
    /// Lookup table as flat `Vec<T>` of size `M * n_centroids`
    fn build_lookup_tables_residual(&self, query_vec: &[T], cluster_idx: usize) -> Vec<T> {
        let m = self.codebook_m();
        let subvec_dim = self.codebook_subvec_dim();
        let n_cents = self.codebook_n_centroids();

        let centroid = &self.centroids()[cluster_idx * self.dim()..(cluster_idx + 1) * self.dim()];
        let query_residual = T::subtract_simd(query_vec, centroid);

        self.build_lookup_tables_impl(&query_residual, m, subvec_dim, n_cents)
    }

    /// For Exhaustive/OPQ variants - query directly against PQ centroids
    ///
    /// ### Params
    ///
    /// * `query_vec`: The query vector to build the lookup tables for.
    ///
    /// ### Returns
    ///
    /// Lookup table as flat `Vec<T>` of size M * n_centroids
    fn build_lookup_tables_direct(&self, query_vec: &[T]) -> Vec<T> {
        let m = self.codebook_m();
        let subvec_dim = self.codebook_subvec_dim();
        let n_cents = self.codebook_n_centroids();

        self.build_lookup_tables_impl(query_vec, m, subvec_dim, n_cents)
    }

    /// Shared implementation
    ///
    /// ### Note
    ///
    /// The table entries are squared Euclidean sub-distances whatever the
    /// index metric is. Under [`Dist::Cosine`] both the data and the query are
    /// unit-normalised before they reach here, so the ADC sum estimates
    /// `||q - v||^2 = 2 (1 - cos)`, which is twice the cosine distance. The
    /// halving is applied to the table rather than to each candidate: it is
    /// exact, since `sum(0.5 * t_i) == 0.5 * sum(t_i)`, and costs
    /// `m * n_centroids` multiplies per query instead of one per candidate.
    ///
    /// ### Params
    ///
    /// * `query_vec`: The query vector to build the lookup tables for.
    /// * `m`: The number of subspaces.
    /// * `subvec_dim`: The dimension of each subvector.
    /// * `n_cents`: The number of centroids.
    ///
    /// ### Returns
    ///
    /// Lookup table as flat `Vec<T>` of size M * n_centroids
    fn build_lookup_tables_impl(
        &self,
        query_vec: &[T],
        m: usize,
        subvec_dim: usize,
        n_cents: usize,
    ) -> Vec<T> {
        let mut table = vec![T::zero(); m * n_cents];

        let scale = match self.metric() {
            Dist::Cosine => T::one() / (T::one() + T::one()),
            _ => T::one(),
        };

        for subspace in 0..m {
            let query_sub = &query_vec[subspace * subvec_dim..(subspace + 1) * subvec_dim];
            let table_offset = subspace * n_cents;

            for centroid_idx in 0..n_cents {
                let centroid_start = centroid_idx * subvec_dim;
                let pq_centroid =
                    &self.codebooks()[subspace][centroid_start..centroid_start + subvec_dim];

                let dist = T::euclidean_simd(query_sub, pq_centroid);
                table[table_offset + centroid_idx] = dist * scale;
            }
        }

        table
    }

    /// Compute distance using ADC lookup tables
    ///
    /// Same four-accumulator kernel the query paths use.
    ///
    /// ### Params
    ///
    /// * `vec_idx` - Index of database vector
    /// * `lookup_tables` - Precomputed distance table (flat layout)
    ///
    /// ### Returns
    ///
    /// Approximate distance
    #[inline(always)]
    fn compute_distance_adc(&self, vec_idx: usize, lookup_table: &[T]) -> T {
        let m = self.codebook_m();
        let codes = &self.quantised_codes()[vec_idx * m..(vec_idx + 1) * m];
        crate::quantised::pq_search::adc_dist(codes, lookup_table, self.codebook_n_centroids())
    }
}

///////////////
// Functions //
///////////////

/////////////
// Helpers //
/////////////

/// Static Euclidean distance between two arbitrary vectors (squared)
///
/// ### Params
///
/// * `a` - Slice of vector one
/// * `b` - Slice of vector two
///
/// ### Returns
///
/// Squared euclidean distance
#[inline(always)]
pub fn euclidean_distance_static<T>(a: &[T], b: &[T]) -> T
where
    T: Float + SimdDistance,
{
    assert!(a.len() == b.len(), "Vectors a and b need to have same len!");

    T::euclidean_simd(a, b)
}

/// Cosine distance from a dot product and the product of the two norms
///
/// A zero-norm vector has no direction, so the pair counts as orthogonal
/// (distance 1) rather than `0 / 0 = NaN`. A NaN is not a total order and
/// breaks every sort, heap and select over distances downstream. Same rule as
/// the NN-Descent build join.
///
/// ### Params
///
/// * `dot` - Dot product of the two vectors
/// * `norm_product` - Product of their L2 norms
///
/// ### Returns
///
/// `1 - dot / norm_product`, or 1 when `norm_product` is not positive.
#[inline(always)]
pub(crate) fn cosine_from_dot<T: Float>(dot: T, norm_product: T) -> T {
    if norm_product > T::zero() {
        T::one() - dot / norm_product
    } else {
        T::one()
    }
}

/// Static Cosine distance between two arbitrary vectors
///
/// Computes norms on the fly
///
/// ### Params
///
/// * `a` - Slice of vector one
/// * `b` - Slice of vector two
///
/// ### Returns
///
/// Squared cosine distance
#[inline(always)]
pub fn cosine_distance_static<T>(a: &[T], b: &[T]) -> T
where
    T: Float + SimdDistance,
{
    assert!(a.len() == b.len(), "Vectors a and b need to have same len!");

    let dot: T = T::dot_simd(a, b);
    let norm_a = T::calculate_l2_norm(a);
    let norm_b = T::calculate_l2_norm(b);

    cosine_from_dot(dot, norm_a * norm_b)
}

/// Static Cosine distance between two arbitrary vectors
///
/// This version accepts pre-calculated norms
///
/// Computes norms on the fly
///
/// ### Params
///
/// * `a` - Slice of vector one
/// * `b` - Slice of vector two
///
/// ### Returns
///
/// Squared cosine distance
pub fn cosine_distance_static_norm<T>(a: &[T], b: &[T], norm_a: &T, norm_b: &T) -> T
where
    T: Float + SimdDistance,
{
    assert!(a.len() == b.len(), "Vectors a and b need to have same len!");

    let dot: T = T::dot_simd(a, b);

    cosine_from_dot(dot, *norm_a * *norm_b)
}

/// Helper to normalise vector in place
///
/// ### Params
///
/// * `vec` - The vector to normalise
#[inline(always)]
pub fn normalise_vector<T>(vec: &mut [T])
where
    T: Float + Sum + SimdDistance,
{
    let norm = compute_l2_norm(vec);
    if norm > T::zero() {
        vec.iter_mut().for_each(|v| *v = *v / norm);
    }
}

/// Compute the L2 norm of a slice
///
/// ### Params
///
/// * `vec` - Slice for which to calculate L2 norm
///
/// ### Returns
///
/// L2 norm
#[inline(always)]
pub fn compute_l2_norm<T>(vec: &[T]) -> T
where
    T: Float + SimdDistance,
{
    T::calculate_l2_norm(vec)
}

/// Compute the L2 norm of a row reference
///
/// ### Params
///
/// * `row` - Row for which to calculate L2 norm
///
/// ### Returns
///
/// L2 norm
#[inline(always)]
pub fn compute_norm_row<T>(row: RowRef<T>) -> T
where
    T: Float + SimdDistance,
{
    // optimised unsafe path
    if row.col_stride() == 1 {
        let slice = unsafe { std::slice::from_raw_parts(row.as_ptr(), row.ncols()) };
        return T::calculate_l2_norm(slice);
    }
    // clone and use SIMD
    let vec: Vec<T> = row.iter().cloned().collect();
    T::calculate_l2_norm(&vec)
}

/// Compute the L1 norm of a slice
///
/// ### Params
///
/// * `vec` - Slice for which to calculate L2 norm
///
/// ### Returns
///
/// L1 norm
#[inline(always)]
pub fn compute_l1_norm<T>(vec: &[T]) -> T
where
    T: Float + SimdDistance,
{
    T::calculate_l1_norm(vec)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    struct TestVectors {
        data: Vec<f32>,
        dim: usize,
        norms: Vec<f32>,
    }

    impl VectorDistance<f32> for TestVectors {
        fn vectors_flat(&self) -> &[f32] {
            &self.data
        }

        fn dim(&self) -> usize {
            self.dim
        }

        fn norms(&self) -> &[f32] {
            &self.norms
        }
    }

    #[test]
    fn test_parse_ann_dist_euclidean() {
        assert_eq!(parse_ann_dist("euclidean"), Some(Dist::SquaredEuclidean));
        assert_eq!(parse_ann_dist("Euclidean"), Some(Dist::SquaredEuclidean));
        assert_eq!(parse_ann_dist("EUCLIDEAN"), Some(Dist::SquaredEuclidean));
    }

    #[test]
    fn test_parse_ann_dist_cosine() {
        assert_eq!(parse_ann_dist("cosine"), Some(Dist::Cosine));
        assert_eq!(parse_ann_dist("Cosine"), Some(Dist::Cosine));
        assert_eq!(parse_ann_dist("COSINE"), Some(Dist::Cosine));
    }

    #[test]
    fn test_parse_ann_dist_invalid() {
        assert_eq!(parse_ann_dist("manhatten"), None);
        assert_eq!(parse_ann_dist(""), None);
        assert_eq!(parse_ann_dist("cosine "), None); // Trailing space
        assert_eq!(parse_ann_dist(" euclidean"), None); // Leading space
    }

    #[test]
    fn test_euclidean_distance_basic() {
        let data = vec![
            1.0, 0.0, 0.0, // Vector 0: [1, 0, 0]
            0.0, 1.0, 0.0, // Vector 1: [0, 1, 0]
            1.0, 1.0, 0.0, // Vector 2: [1, 1, 0]
        ];

        let vecs = TestVectors {
            data,
            dim: 3,
            norms: vec![],
        };

        // Distance between [1,0,0] and [0,1,0] should be sqrt(2) squared = 2
        let dist_01 = vecs.euclidean_distance(0, 1);
        assert_relative_eq!(dist_01, 2.0, epsilon = 1e-6);

        // Distance between [1,0,0] and [1,1,0] should be 1
        let dist_02 = vecs.euclidean_distance(0, 2);
        assert_relative_eq!(dist_02, 1.0, epsilon = 1e-6);

        // Distance to itself should be 0
        let dist_00 = vecs.euclidean_distance(0, 0);
        assert_relative_eq!(dist_00, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_euclidean_distance_symmetry() {
        let data = vec![2.0, 3.0, 5.0, 1.0, 4.0, 2.0];

        let vecs = TestVectors {
            data,
            dim: 3,
            norms: vec![],
        };

        let dist_01 = vecs.euclidean_distance(0, 1);
        let dist_10 = vecs.euclidean_distance(1, 0);

        assert_relative_eq!(dist_01, dist_10, epsilon = 1e-6);
    }

    #[test]
    fn test_euclidean_distance_unrolled() {
        // Test with dimension not divisible by 4 to test both unrolled and remainder loops
        let data = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, // 5 dimensions
            5.0, 4.0, 3.0, 2.0, 1.0,
        ];

        let vecs = TestVectors {
            data,
            dim: 5,
            norms: vec![],
        };

        let dist = vecs.euclidean_distance(0, 1);
        // Expected: (1-5)^2 + (2-4)^2 + (3-3)^2 + (4-2)^2 + (5-1)^2 = 16 + 4 + 0 + 4 + 16 = 40
        assert_relative_eq!(dist, 40.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_distance_basic() {
        let data = vec![
            1.0, 0.0, 0.0, // Vector 0
            0.0, 1.0, 0.0, // Vector 1
            1.0, 1.0, 0.0, // Vector 2 (45 degrees from both)
        ];

        // Pre-compute norms
        let norm0 = (1.0_f32 * 1.0 + 0.0 * 0.0 + 0.0 * 0.0).sqrt();
        let norm1 = (0.0_f32 * 0.0 + 1.0 * 1.0 + 0.0 * 0.0).sqrt();
        let norm2 = (1.0_f32 * 1.0 + 1.0 * 1.0 + 0.0 * 0.0).sqrt();

        let vecs = TestVectors {
            data,
            dim: 3,
            norms: vec![norm0, norm1, norm2],
        };

        // Orthogonal vectors: cosine similarity = 0, distance = 1
        let dist_01 = vecs.cosine_distance(0, 1);
        assert_relative_eq!(dist_01, 1.0, epsilon = 1e-6);

        // 45 degree angle: cosine similarity = 1/sqrt(2), distance = 1 - 1/sqrt(2)
        let dist_02 = vecs.cosine_distance(0, 2);
        assert_relative_eq!(dist_02, 1.0 - 1.0 / 2.0_f32.sqrt(), epsilon = 1e-5);

        // Same vector: cosine similarity = 1, distance = 0
        let dist_00 = vecs.cosine_distance(0, 0);
        assert_relative_eq!(dist_00, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_norm() {
        let data_1 = vec![1.5, 2.5, 2.0];
        let data_2 = vec![2.5, 0.5, 1.0];
        let data_3 = vec![1.0, 0.0, 1.0];

        let norm_1 = &data_1.iter().map(|x| *x * *x).sum::<f64>().sqrt();
        let norm_2 = &data_2.iter().map(|x| *x * *x).sum::<f64>().sqrt();
        let norm_3 = &data_3.iter().map(|x| *x * *x).sum::<f64>().sqrt();

        assert_relative_eq!(*norm_1, compute_l2_norm(&data_1), epsilon = 1e-5);
        assert_relative_eq!(*norm_2, compute_l2_norm(&data_2), epsilon = 1e-5);
        assert_relative_eq!(*norm_3, compute_l2_norm(&data_3), epsilon = 1e-5);
    }

    #[test]
    fn test_cosine_distance_symmetry() {
        let data = vec![2.0, 3.0, 5.0, 1.0, 4.0, 2.0];

        let norm0 = (2.0_f32 * 2.0 + 3.0 * 3.0 + 5.0 * 5.0).sqrt();
        let norm1 = (1.0_f32 * 1.0 + 4.0 * 4.0 + 2.0 * 2.0).sqrt();

        let vecs = TestVectors {
            data,
            dim: 3,
            norms: vec![norm0, norm1],
        };

        let dist_01 = vecs.cosine_distance(0, 1);
        let dist_10 = vecs.cosine_distance(1, 0);

        assert_relative_eq!(dist_01, dist_10, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_distance_unrolled() {
        // Test with dimension not divisible by 4
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0];

        let norm0 = (1.0_f32 + 4.0 + 9.0 + 16.0 + 25.0).sqrt();
        let norm1 = (25.0_f32 + 16.0 + 9.0 + 4.0 + 1.0).sqrt();

        let vecs = TestVectors {
            data,
            dim: 5,
            norms: vec![norm0, norm1],
        };

        // Dot product: 1*5 + 2*4 + 3*3 + 4*2 + 5*1 = 5 + 8 + 9 + 8 + 5 = 35
        // Cosine similarity: 35 / (norm0 * norm1)
        let dist = vecs.cosine_distance(0, 1);
        let expected = 1.0 - (35.0 / (norm0 * norm1));
        assert_relative_eq!(dist, expected, epsilon = 1e-5);
    }

    #[test]
    fn test_parallel_vectors() {
        let data = vec![
            1.0, 2.0, 3.0, 2.0, 4.0, 6.0, // Parallel to first (scaled by 2)
        ];

        let norm0 = (1.0_f32 + 4.0 + 9.0).sqrt();
        let norm1 = (4.0_f32 + 16.0 + 36.0).sqrt();

        let vecs = TestVectors {
            data,
            dim: 3,
            norms: vec![norm0, norm1],
        };

        // Parallel vectors should have cosine distance ≈ 0
        let dist = vecs.cosine_distance(0, 1);
        assert_relative_eq!(dist, 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_opposite_vectors() {
        let data = vec![
            1.0, 2.0, 3.0, -1.0, -2.0, -3.0, // Opposite direction
        ];

        let norm0 = (1.0_f32 + 4.0 + 9.0).sqrt();
        let norm1 = (1.0_f32 + 4.0 + 9.0).sqrt();

        let vecs = TestVectors {
            data,
            dim: 3,
            norms: vec![norm0, norm1],
        };

        // Opposite vectors should have cosine distance ≈ 2
        let dist = vecs.cosine_distance(0, 1);
        assert_relative_eq!(dist, 2.0, epsilon = 1e-5);
    }

    #[test]
    fn test_large_dimension() {
        // Test with larger dimension to stress the unrolling
        let dim = 100;
        let mut data = Vec::with_capacity(dim * 2);

        for i in 0..dim {
            data.push(i as f32);
        }
        for i in 0..dim {
            data.push((dim - i) as f32);
        }

        let norm0 = data[0..dim].iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm1 = data[dim..].iter().map(|x| x * x).sum::<f32>().sqrt();

        let vecs = TestVectors {
            data,
            dim,
            norms: vec![norm0, norm1],
        };

        // Just verify it computes without crashing and is symmetric
        let dist_01 = vecs.euclidean_distance(0, 1);
        let dist_10 = vecs.euclidean_distance(1, 0);
        assert_relative_eq!(dist_01, dist_10, epsilon = 1e-3);

        let cos_01 = vecs.cosine_distance(0, 1);
        let cos_10 = vecs.cosine_distance(1, 0);
        assert_relative_eq!(cos_01, cos_10, epsilon = 1e-5);
    }

    #[test]
    fn test_euclidean_distance_to_query() {
        let data = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

        let vecs = TestVectors {
            data,
            dim: 3,
            norms: vec![],
        };

        let query = vec![1.0, 1.0, 0.0];

        // Distance from [1,0,0] to [1,1,0] should be 1
        let dist_0 = vecs.euclidean_distance_to_query(0, &query);
        assert_relative_eq!(dist_0, 1.0, epsilon = 1e-6);

        // Distance from [0,1,0] to [1,1,0] should be 1
        let dist_1 = vecs.euclidean_distance_to_query(1, &query);
        assert_relative_eq!(dist_1, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_distance_to_query() {
        let data = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];

        let norm0 = 1.0;
        let norm1 = 1.0;
        let norm2 = 2.0_f32.sqrt();

        let vecs = TestVectors {
            data,
            dim: 3,
            norms: vec![norm0, norm1, norm2],
        };

        let query = vec![1.0, 1.0, 0.0];
        let query_norm = 2.0_f32.sqrt();

        // Orthogonal: cosine distance should be 1
        let dist_0 = vecs.cosine_distance_to_query(0, &query, query_norm);
        assert_relative_eq!(dist_0, 1.0 - 1.0 / 2.0_f32.sqrt(), epsilon = 1e-6);

        // Same vector: cosine distance should be 0
        let dist_2 = vecs.cosine_distance_to_query(2, &query, query_norm);
        assert_relative_eq!(dist_2, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_euclidean_distance_static() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];

        // (1-4)^2 + (2-5)^2 + (3-6)^2 = 9 + 9 + 9 = 27
        let dist = euclidean_distance_static(&a, &b);
        assert_relative_eq!(dist, 27.0, epsilon = 1e-6);

        // Zero distance to self
        let dist_self = euclidean_distance_static(&a, &a);
        assert_relative_eq!(dist_self, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_distance_static() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];

        // Orthogonal vectors
        let dist = cosine_distance_static(&a, &b);
        assert_relative_eq!(dist, 1.0, epsilon = 1e-6);

        // Parallel vectors
        let c = vec![2.0, 0.0, 0.0];
        let dist_parallel = cosine_distance_static(&a, &c);
        assert_relative_eq!(dist_parallel, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_zero_vector_is_orthogonal_not_nan() {
        let zero = vec![0.0f32; 3];
        let a = vec![1.0f32, 2.0, 3.0];
        assert_eq!(cosine_distance_static(&zero, &a), 1.0);
        assert_eq!(cosine_distance_static(&zero, &zero), 1.0);
        assert_eq!(cosine_from_dot(0.0f64, 0.0), 1.0);
    }

    #[test]
    fn test_normalise_vector() {
        let mut vec = vec![3.0, 4.0, 0.0];
        normalise_vector(&mut vec);

        // Should be [0.6, 0.8, 0.0]
        assert_relative_eq!(vec[0], 0.6, epsilon = 1e-6);
        assert_relative_eq!(vec[1], 0.8, epsilon = 1e-6);
        assert_relative_eq!(vec[2], 0.0, epsilon = 1e-6);

        // Norm should be 1
        let norm = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert_relative_eq!(norm, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_normalise_vector_zero() {
        let mut vec = vec![0.0, 0.0, 0.0];
        normalise_vector(&mut vec);

        // Zero vector should remain zero
        assert_relative_eq!(vec[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vec[1], 0.0, epsilon = 1e-6);
        assert_relative_eq!(vec[2], 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_add_simd_f32_basic() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b: Vec<f32> = vec![5.0, 4.0, 3.0, 2.0, 1.0];

        let result = f32::add_simd(&a, &b);

        assert_eq!(result.len(), 5);
        for i in 0..5 {
            assert_relative_eq!(result[i], 6.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_add_simd_f32_zeros() {
        let a: Vec<f32> = vec![1.0, -2.0, 3.0];
        let b: Vec<f32> = vec![0.0, 0.0, 0.0];

        let result = f32::add_simd(&a, &b);

        assert_relative_eq!(result[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(result[1], -2.0, epsilon = 1e-6);
        assert_relative_eq!(result[2], 3.0, epsilon = 1e-6);
    }

    #[test]
    fn test_add_simd_f32_negatives() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0];
        let b: Vec<f32> = vec![-1.0, -2.0, -3.0];

        let result = f32::add_simd(&a, &b);

        for val in &result {
            assert_relative_eq!(*val, 0.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_add_simd_f32_large_dimension() {
        let dim = 128;
        let a: Vec<f32> = (0..dim).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..dim).map(|i| (dim - i) as f32).collect();

        let result = f32::add_simd(&a, &b);

        assert_eq!(result.len(), dim);
        for val in &result {
            assert_relative_eq!(*val, dim as f32, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_add_simd_f64_basic() {
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b: Vec<f64> = vec![5.0, 4.0, 3.0, 2.0, 1.0];

        let result = f64::add_simd(&a, &b);

        assert_eq!(result.len(), 5);
        for i in 0..5 {
            assert_relative_eq!(result[i], 6.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_add_assign_simd_f32_basic() {
        let mut dst: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let src: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0, 50.0];

        f32::add_assign_simd(&mut dst, &src);

        assert_relative_eq!(dst[0], 11.0, epsilon = 1e-6);
        assert_relative_eq!(dst[1], 22.0, epsilon = 1e-6);
        assert_relative_eq!(dst[2], 33.0, epsilon = 1e-6);
        assert_relative_eq!(dst[3], 44.0, epsilon = 1e-6);
        assert_relative_eq!(dst[4], 55.0, epsilon = 1e-6);
    }

    #[test]
    fn test_add_assign_simd_f32_zeros() {
        let mut dst: Vec<f32> = vec![1.0, 2.0, 3.0];
        let src: Vec<f32> = vec![0.0, 0.0, 0.0];

        f32::add_assign_simd(&mut dst, &src);

        assert_relative_eq!(dst[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(dst[1], 2.0, epsilon = 1e-6);
        assert_relative_eq!(dst[2], 3.0, epsilon = 1e-6);
    }

    #[test]
    fn test_add_assign_simd_f32_accumulate() {
        let mut dst: Vec<f32> = vec![0.0; 8];
        let src: Vec<f32> = vec![1.0; 8];

        for _ in 0..100 {
            f32::add_assign_simd(&mut dst, &src);
        }

        for val in &dst {
            assert_relative_eq!(*val, 100.0, epsilon = 1e-4);
        }
    }

    #[test]
    fn test_add_assign_simd_f32_large_dimension() {
        let dim = 128;
        let mut dst: Vec<f32> = vec![1.0; dim];
        let src: Vec<f32> = vec![2.0; dim];

        f32::add_assign_simd(&mut dst, &src);

        for val in &dst {
            assert_relative_eq!(*val, 3.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_add_assign_simd_f64_basic() {
        let mut dst: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let src: Vec<f64> = vec![10.0, 20.0, 30.0, 40.0, 50.0];

        f64::add_assign_simd(&mut dst, &src);

        assert_relative_eq!(dst[0], 11.0, epsilon = 1e-10);
        assert_relative_eq!(dst[1], 22.0, epsilon = 1e-10);
        assert_relative_eq!(dst[2], 33.0, epsilon = 1e-10);
        assert_relative_eq!(dst[3], 44.0, epsilon = 1e-10);
        assert_relative_eq!(dst[4], 55.0, epsilon = 1e-10);
    }

    #[test]
    fn test_add_assign_simd_f64_accumulate() {
        let mut dst: Vec<f64> = vec![0.0; 8];
        let src: Vec<f64> = vec![1.0; 8];

        for _ in 0..100 {
            f64::add_assign_simd(&mut dst, &src);
        }

        for val in &dst {
            assert_relative_eq!(*val, 100.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_canberra_f32_basic() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f32> = vec![2.0, 4.0, 6.0, 8.0];
        // |1-2|/(1+2) + |2-4|/(2+4) + |3-6|/(3+6) + |4-8|/(4+8)
        // = 1/3 + 1/3 + 1/3 + 1/3 = 4/3
        assert_relative_eq!(f32::canberra_simd(&a, &b), 4.0 / 3.0, epsilon = 1e-5);
    }

    #[test]
    fn test_canberra_f32_identity() {
        let a: Vec<f32> = (1..33).map(|i| i as f32).collect();
        assert_relative_eq!(f32::canberra_simd(&a, &a), 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_canberra_f32_zero_denominator() {
        // Lanes where both a_i and b_i are zero must contribute 0,
        // not NaN
        let a: Vec<f32> = vec![0.0, 1.0, 0.0, 2.0];
        let b: Vec<f32> = vec![0.0, 3.0, 0.0, 4.0];
        // 0 + |1-3|/(1+3) + 0 + |2-4|/(2+4) = 0.5 + 1/3
        let expected = 0.5 + 1.0 / 3.0;
        let result = f32::canberra_simd(&a, &b);
        assert!(result.is_finite(), "got non-finite: {}", result);
        assert_relative_eq!(result, expected, epsilon = 1e-5);
    }

    #[test]
    fn test_canberra_f32_all_zeros() {
        let a: Vec<f32> = vec![0.0; 17];
        let b: Vec<f32> = vec![0.0; 17];
        let result = f32::canberra_simd(&a, &b);
        assert!(result.is_finite());
        assert_relative_eq!(result, 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_canberra_f32_signs() {
        // Denominator uses |a| + |b|, so signs of components matter
        // but denom stays positive
        let a: Vec<f32> = vec![-1.0, 2.0];
        let b: Vec<f32> = vec![1.0, -2.0];
        // |-1-1|/(1+1) + |2-(-2)|/(2+2) = 1 + 1 = 2
        assert_relative_eq!(f32::canberra_simd(&a, &b), 2.0, epsilon = 1e-5);
    }

    #[test]
    fn test_canberra_f32_various_lengths() {
        for len in [1usize, 3, 4, 7, 8, 15, 16, 17, 31, 33, 64, 100, 257] {
            // Offset by 1 so we don't trip the zero-denominator branch
            let a: Vec<f32> = (0..len).map(|i| (i as f32) + 1.0).collect();
            let b: Vec<f32> = (0..len).map(|i| (i as f32) * 0.5 + 1.0).collect();

            let simd = f32::canberra_simd(&a, &b);
            let scalar: f32 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let denom = x.abs() + y.abs();
                    if denom > 0.0 {
                        (x - y).abs() / denom
                    } else {
                        0.0
                    }
                })
                .sum();

            assert_relative_eq!(simd, scalar, epsilon = 1e-4);
        }
    }

    #[test]
    fn test_canberra_f32_mixed_zeros_various_lengths() {
        // Sprinkle zero pairs across the vector to hit the
        // safe_denom path in different SIMD lanes
        for len in [4usize, 8, 16, 17, 33, 65] {
            let mut a: Vec<f32> = (0..len).map(|i| (i as f32) + 1.0).collect();
            let mut b: Vec<f32> = (0..len).map(|i| (i as f32) * 0.5 + 1.0).collect();
            for i in (0..len).step_by(3) {
                a[i] = 0.0;
                b[i] = 0.0;
            }

            let simd = f32::canberra_simd(&a, &b);
            let scalar: f32 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let denom = x.abs() + y.abs();
                    if denom > 0.0 {
                        (x - y).abs() / denom
                    } else {
                        0.0
                    }
                })
                .sum();

            assert!(simd.is_finite());
            assert_relative_eq!(simd, scalar, epsilon = 1e-4);
        }
    }

    #[test]
    fn test_canberra_f64_basic() {
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f64> = vec![2.0, 4.0, 6.0, 8.0];
        assert_relative_eq!(f64::canberra_simd(&a, &b), 4.0 / 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_canberra_f64_identity() {
        let a: Vec<f64> = (1..33).map(|i| i as f64).collect();
        assert_relative_eq!(f64::canberra_simd(&a, &a), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_canberra_f64_zero_denominator() {
        let a: Vec<f64> = vec![0.0, 1.0, 0.0, 2.0];
        let b: Vec<f64> = vec![0.0, 3.0, 0.0, 4.0];
        let expected = 0.5 + 1.0 / 3.0;
        let result = f64::canberra_simd(&a, &b);
        assert!(result.is_finite(), "got non-finite: {}", result);
        assert_relative_eq!(result, expected, epsilon = 1e-10);
    }

    #[test]
    fn test_canberra_f64_all_zeros() {
        let a: Vec<f64> = vec![0.0; 17];
        let b: Vec<f64> = vec![0.0; 17];
        let result = f64::canberra_simd(&a, &b);
        assert!(result.is_finite());
        assert_relative_eq!(result, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_canberra_f64_signs() {
        let a: Vec<f64> = vec![-1.0, 2.0];
        let b: Vec<f64> = vec![1.0, -2.0];
        assert_relative_eq!(f64::canberra_simd(&a, &b), 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_canberra_f64_various_lengths() {
        for len in [1usize, 2, 3, 4, 7, 8, 15, 16, 17, 31, 33, 64, 100, 257] {
            let a: Vec<f64> = (0..len).map(|i| (i as f64) + 1.0).collect();
            let b: Vec<f64> = (0..len).map(|i| (i as f64) * 0.5 + 1.0).collect();

            let simd = f64::canberra_simd(&a, &b);
            let scalar: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let denom = x.abs() + y.abs();
                    if denom > 0.0 {
                        (x - y).abs() / denom
                    } else {
                        0.0
                    }
                })
                .sum();

            assert_relative_eq!(simd, scalar, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_canberra_f64_mixed_zeros_various_lengths() {
        for len in [4usize, 8, 16, 17, 33, 65] {
            let mut a: Vec<f64> = (0..len).map(|i| (i as f64) + 1.0).collect();
            let mut b: Vec<f64> = (0..len).map(|i| (i as f64) * 0.5 + 1.0).collect();
            for i in (0..len).step_by(3) {
                a[i] = 0.0;
                b[i] = 0.0;
            }

            let simd = f64::canberra_simd(&a, &b);
            let scalar: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let denom = x.abs() + y.abs();
                    if denom > 0.0 {
                        (x - y).abs() / denom
                    } else {
                        0.0
                    }
                })
                .sum();

            assert!(simd.is_finite());
            assert_relative_eq!(simd, scalar, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_manhattan_f32_basic() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f32> = vec![2.0, 4.0, 6.0, 8.0];
        // |1-2| + |2-4| + |3-6| + |4-8| = 1 + 2 + 3 + 4 = 10
        assert_relative_eq!(f32::manhattan_simd(&a, &b), 10.0, epsilon = 1e-5);
    }

    #[test]
    fn test_manhattan_f32_identity() {
        let a: Vec<f32> = (0..32).map(|i| i as f32).collect();
        assert_relative_eq!(f32::manhattan_simd(&a, &a), 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_manhattan_f32_signs() {
        // Mixed signs should still produce |diff|
        let a: Vec<f32> = vec![-3.0, 2.0, -1.0, 4.0];
        let b: Vec<f32> = vec![1.0, -2.0, 1.0, -4.0];
        // 4 + 4 + 2 + 8 = 18
        assert_relative_eq!(f32::manhattan_simd(&a, &b), 18.0, epsilon = 1e-5);
    }

    #[test]
    fn test_manhattan_f32_various_lengths() {
        // Exercise SIMD chunks + scalar tail across all paths
        for len in [1usize, 3, 4, 7, 8, 15, 16, 17, 31, 33, 64, 100, 257] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32) * 0.5).collect();
            let b: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25).collect();

            let simd = f32::manhattan_simd(&a, &b);
            let scalar: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).sum();

            assert_relative_eq!(simd, scalar, epsilon = 1e-4);
        }
    }

    #[test]
    fn test_manhattan_f64_basic() {
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f64> = vec![2.0, 4.0, 6.0, 8.0];
        assert_relative_eq!(f64::manhattan_simd(&a, &b), 10.0, epsilon = 1e-10);
    }

    #[test]
    fn test_manhattan_f64_identity() {
        let a: Vec<f64> = (0..32).map(|i| i as f64).collect();
        assert_relative_eq!(f64::manhattan_simd(&a, &a), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_manhattan_f64_signs() {
        let a: Vec<f64> = vec![-3.0, 2.0, -1.0, 4.0];
        let b: Vec<f64> = vec![1.0, -2.0, 1.0, -4.0];
        assert_relative_eq!(f64::manhattan_simd(&a, &b), 18.0, epsilon = 1e-10);
    }

    #[test]
    fn test_manhattan_f64_various_lengths() {
        for len in [1usize, 2, 3, 4, 7, 8, 15, 16, 17, 31, 33, 64, 100, 257] {
            let a: Vec<f64> = (0..len).map(|i| (i as f64) * 0.5).collect();
            let b: Vec<f64> = (0..len).map(|i| (i as f64) * 0.25).collect();

            let simd = f64::manhattan_simd(&a, &b);
            let scalar: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).sum();

            assert_relative_eq!(simd, scalar, epsilon = 1e-10);
        }
    }

    /// The batch-4 kernels must agree with the single-row kernels they replace.
    ///
    /// Dimensions deliberately straddle the lane widths (2, 4 and 8) so the
    /// vector body, the remainder loop and the empty-body case are all
    /// exercised. A transposed row pointer inside a batch kernel is invisible
    /// any other way: the result is still plausible, just attached to the wrong
    /// candidate.
    #[test]
    fn test_batch4_agrees_with_single_kernels() {
        for dim in [1usize, 2, 3, 4, 7, 8, 15, 16, 32, 33, 128] {
            let q32: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.37 - 1.5).collect();
            let rows32: Vec<Vec<f32>> = (0..4)
                .map(|r| {
                    (0..dim)
                        .map(|i| ((i * 7 + r * 13) % 11) as f32 * 0.29 - 1.1)
                        .collect()
                })
                .collect();
            let y32 = [
                rows32[0].as_slice(),
                rows32[1].as_slice(),
                rows32[2].as_slice(),
                rows32[3].as_slice(),
            ];

            let got = f32::euclidean_simd_batch_4(&q32, y32);
            let got_dot = f32::dot_simd_batch_4(&q32, y32);
            let got_l1 = f32::manhattan_simd_batch_4(&q32, y32);
            // `epsilon` alone leaves `max_relative` at f32::EPSILON, which is
            // about one ulp: too tight for two different summation orders over
            // the same data. At a dot product of ~1000 an f32 ulp is already
            // 6e-5, so the absolute bound was under two of them, and the x86
            // 8-wide path and the aarch64 4-wide path disagree by more than
            // that while both being correct. A real kernel bug is orders of
            // magnitude larger than 1e-5 relative.
            for k in 0..4 {
                assert_relative_eq!(
                    got[k],
                    f32::euclidean_simd(&q32, y32[k]),
                    epsilon = 1e-4,
                    max_relative = 1e-5
                );
                assert_relative_eq!(
                    got_dot[k],
                    f32::dot_simd(&q32, y32[k]),
                    epsilon = 1e-4,
                    max_relative = 1e-5
                );
                assert_relative_eq!(
                    got_l1[k],
                    f32::manhattan_simd(&q32, y32[k]),
                    epsilon = 1e-4,
                    max_relative = 1e-5
                );
            }

            let q64: Vec<f64> = q32.iter().map(|&x| x as f64).collect();
            let rows64: Vec<Vec<f64>> = rows32
                .iter()
                .map(|r| r.iter().map(|&x| x as f64).collect())
                .collect();
            let y64 = [
                rows64[0].as_slice(),
                rows64[1].as_slice(),
                rows64[2].as_slice(),
                rows64[3].as_slice(),
            ];

            let got = f64::euclidean_simd_batch_4(&q64, y64);
            let got_dot = f64::dot_simd_batch_4(&q64, y64);
            let got_l1 = f64::manhattan_simd_batch_4(&q64, y64);
            // Same reasoning as the f32 block, and it bites harder here. Both
            // kernels fuse their multiply and add, so each rounds once instead
            // of twice, and the two summation orders no longer agree to the
            // bit: the single-row kernel carries four accumulators over 16-wide
            // blocks, the batch kernel one per row over 4-wide steps. At a
            // squared distance of ~8e4 an f64 ulp is 1.5e-11, so `epsilon`
            // alone demanded better than bit-equality and `max_relative`
            // defaulted to about one ulp. Summation-order spread grows like
            // `sqrt(dim) * f64::EPSILON`, ~3e-15 relative at these lengths;
            // 1e-12 leaves headroom for that and is still far tighter than any
            // real kernel bug, which moves the value by a relative 1e-3 or more.
            for k in 0..4 {
                assert_relative_eq!(
                    got[k],
                    f64::euclidean_simd(&q64, y64[k]),
                    epsilon = 1e-9,
                    max_relative = 1e-12
                );
                assert_relative_eq!(
                    got_dot[k],
                    f64::dot_simd(&q64, y64[k]),
                    epsilon = 1e-9,
                    max_relative = 1e-12
                );
                assert_relative_eq!(
                    got_l1[k],
                    f64::manhattan_simd(&q64, y64[k]),
                    epsilon = 1e-9,
                    max_relative = 1e-12
                );
            }
        }
    }

    /// Each batch slot must carry its own row, not a neighbour's.
    ///
    /// Uses four rows at wildly different distances so any permutation of the
    /// outputs shows up as an ordering failure rather than a rounding one.
    #[test]
    fn test_batch4_keeps_rows_in_order() {
        let dim = 16;
        let q: Vec<f32> = vec![0.0; dim];
        let rows: Vec<Vec<f32>> = (0..4).map(|r| vec![(r + 1) as f32; dim]).collect();
        let y = [
            rows[0].as_slice(),
            rows[1].as_slice(),
            rows[2].as_slice(),
            rows[3].as_slice(),
        ];

        let got = f32::euclidean_simd_batch_4(&q, y);
        for k in 0..4 {
            let expected = dim as f32 * ((k + 1) as f32).powi(2);
            assert_relative_eq!(got[k], expected, epsilon = 1e-4);
        }
        assert!(got[0] < got[1] && got[1] < got[2] && got[2] < got[3]);
    }

    /// Minimal [`VectorDistance`] carrier, so the trait's batched row scan can
    /// be tested without standing up a whole index.
    struct FlatRows {
        /// Row-major store, `n * dim`
        data: Vec<f32>,
        /// Row width
        dim: usize,
        /// Per-row L2 norms
        norms: Vec<f32>,
    }

    impl VectorDistance<f32> for FlatRows {
        fn vectors_flat(&self) -> &[f32] {
            &self.data
        }

        fn dim(&self) -> usize {
            self.dim
        }

        fn norms(&self) -> &[f32] {
            &self.norms
        }
    }

    /// The batched row scan must agree with the single-row one it replaces in
    /// the IVF cluster walk, and must not transpose rows.
    ///
    /// `dim` is deliberately not a multiple of any lane width, so the scalar
    /// remainder inside each kernel is exercised on every call.
    #[test]
    fn test_vector_distance_batch_4_agrees_with_single_rows() {
        for dim in [1, 3, 8, 13, 37] {
            let n = 12;
            // The `+ 0.5` keeps every row off the origin: a zero-norm row makes
            // Cosine 0/0 on both sides and the comparison becomes NaN vs NaN
            let data: Vec<f32> = (0..n * dim)
                .map(|i| ((i * 37 % 23) as f32 - 11.0) / 4.0 + 0.5)
                .collect();
            let norms: Vec<f32> = data.chunks_exact(dim).map(f32::calculate_l2_norm).collect();
            let index = FlatRows { data, dim, norms };

            let query: Vec<f32> = (0..dim).map(|j| (j as f32) / 3.0 - 1.5).collect();
            let query_norm = f32::calculate_l2_norm(&query);

            for base in (0..n).step_by(4) {
                let batched = index.euclidean_distance_to_query_4(base, &query);
                let batched_cos = index.cosine_distance_to_query_4(base, &query, query_norm);

                for k in 0..4 {
                    assert_relative_eq!(
                        batched[k],
                        index.euclidean_distance_to_query(base + k, &query),
                        epsilon = 1e-5
                    );
                    assert_relative_eq!(
                        batched_cos[k],
                        index.cosine_distance_to_query(base + k, &query, query_norm),
                        epsilon = 1e-5
                    );
                }
            }
        }
    }
}
