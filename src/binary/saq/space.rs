//! Parameters and the PCA frame every SAQ index encodes in.

use faer::{Accum, Mat, MatRef, Par, Side};
use rayon::prelude::*;
use std::time::Instant;

use crate::binary::binariser::{feature_mean, gram_matrix, training_sample_indices};
use crate::binary::saq::plan::*;
use crate::prelude::*;
use crate::utils::gemm::gemm;

/// Rows projected per GEMM tile in the PCA transform.
const PROJECT_TILE: usize = 4096;

/// Mixed into the seed per segment so every segment gets its own rotation.
pub(crate) const SEGMENT_SEED_STRIDE: u64 = 7919;

///////////////
// SaqParams //
///////////////

/// Parameters of the SAQ quantiser.
#[cfg_attr(feature = "serialise", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug)]
pub struct SaqParams {
    /// Average bits per dimension, `(0, 13]`. Includes the plan's charge for
    /// the per-segment factors.
    pub avg_bits: f32,
    /// Split the principal components into variance-planned segments.
    /// `false` is plain CAQ: one segment at `floor(avg_bits)` bits.
    pub segmentation: bool,
    /// Code-adjustment round limit; zero skips the adjustment
    pub adjust_rounds: usize,
    /// Relative slack an adjustment step must clear
    pub adjust_eps: f64,
    /// Width of the variance-only bound, in standard deviations of
    /// `<o, q>`. Larger prunes less and is more accurate. Unused by the
    /// graph index, which has no block scan to prune.
    pub var_bound_m: f32,
}

impl SaqParams {
    /// Parameters with the reference's defaults except `avg_bits`.
    ///
    /// ### Params
    ///
    /// * `avg_bits` - Average bits per dimension, `(0, 13]`
    /// * `segmentation` - Plan segments from the variance, or one segment
    ///
    /// ### Returns
    ///
    /// The parameters
    pub fn new(avg_bits: f32, segmentation: bool) -> Self {
        Self {
            avg_bits,
            segmentation,
            ..Self::default()
        }
    }
}

impl Default for SaqParams {
    /// Four bits per dimension, segmentation on, six adjustment rounds,
    /// `eps = 1e-8` and a bound of four standard deviations, the reference's
    /// values apart from the bit budget.
    fn default() -> Self {
        Self {
            avg_bits: 4.0,
            segmentation: true,
            adjust_rounds: 6,
            adjust_eps: 1e-8,
            var_bound_m: 4.0,
        }
    }
}

/// Reject parameters the quantiser cannot honour.
///
/// ### Params
///
/// * `params` - Quantiser parameters
///
/// ### Returns
///
/// `Ok` or the first offending parameter
pub(crate) fn validate_params(params: &SaqParams) -> Result<(), AnnSearchErrors> {
    let bits = params.avg_bits;
    if !(bits > 0.0 && bits <= MAX_SEGMENT_BITS as f32) {
        return Err(AnnSearchErrors::InvalidSaqParam {
            name: "avg_bits",
            value: bits as f64,
            reason: "must lie in (0, 13]",
        });
    }
    if !params.segmentation && bits < 1.0 {
        return Err(AnnSearchErrors::InvalidSaqParam {
            name: "avg_bits",
            value: bits as f64,
            reason: "must be at least 1 without segmentation",
        });
    }
    if params.var_bound_m.is_nan() || params.var_bound_m < 0.0 {
        return Err(AnnSearchErrors::InvalidSaqParam {
            name: "var_bound_m",
            value: params.var_bound_m as f64,
            reason: "must be non-negative",
        });
    }
    Ok(())
}

//////////////
// SaqSpace //
//////////////

/// The fitted PCA frame and the segment plan over it.
pub(crate) struct SaqSpace<T> {
    /// PCA mean, `dim`
    pub mean: Vec<T>,
    /// Principal axes as rows, `dim * dim`, by decreasing variance
    pub components: Vec<T>,
    /// Per-dimension variance in PCA space, `padded_dim`
    pub variance: Vec<T>,
    /// Segments in dimension order
    pub plan: Vec<SaqSegment>,
}

/// Fit the PCA frame, project every row into it and plan the segments.
///
/// ### Params
///
/// * `vectors` - Rows, row-major, `n * dim`, already normalised for cosine
/// * `n` - Number of rows
/// * `dim` - Dimensionality
/// * `params` - Quantiser parameters
/// * `seed` - Subsampling seed
/// * `verbosity` - Prints the PCA and plan stage lines at `Detailed`
///
/// ### Returns
///
/// The frame and the projected rows, row-major `n * padded_dim`
pub(crate) fn fit_space<T: AnnSearchFloat>(
    vectors: &[T],
    n: usize,
    dim: usize,
    params: &SaqParams,
    seed: usize,
    verbosity: Verbosity,
) -> (SaqSpace<T>, Vec<T>) {
    let padded_dim = dim.next_multiple_of(SEGMENT_UNIT);
    let start = Instant::now();
    let (mean, components) = fit_pca(vectors, n, dim, seed);
    let pca = project_all(vectors, n, dim, padded_dim, &mean, &components);
    let variance = column_variance(&pca, n, padded_dim);
    if verbosity.detailed_verbosity() {
        println!(" Fitted PCA ({dim} dims) in {:.2?}", start.elapsed());
    }

    let plan = if params.segmentation {
        plan_segments(&variance, params.avg_bits)
    } else {
        single_segment_plan(padded_dim, params.avg_bits as usize)
    };
    if verbosity.detailed_verbosity() {
        let shape: Vec<String> = plan
            .iter()
            .map(|s| format!("{}x{}b", s.dim, s.bits))
            .collect();
        println!(" Segment plan: {}", shape.join(" "));
    }

    let space = SaqSpace {
        mean,
        components,
        variance: variance.iter().map(|&v| T::from_f64(v).unwrap()).collect(),
        plan,
    };
    (space, pca)
}

/// Fit a full-rank PCA on a subsample.
///
/// ### Params
///
/// * `data` - Rows, row-major, `n * dim`
/// * `n` - Number of rows
/// * `dim` - Dimensionality
/// * `seed` - Subsampling seed
///
/// ### Returns
///
/// `(mean, components)`, components as `dim` rows of length `dim` by
/// decreasing eigenvalue
pub(crate) fn fit_pca<T: AnnSearchFloat>(
    data: &[T],
    n: usize,
    dim: usize,
    seed: usize,
) -> (Vec<T>, Vec<T>) {
    let idx = training_sample_indices(n, seed);
    let mean = feature_mean(data, dim, &idx);
    let mut sample = Vec::with_capacity(idx.len() * dim);
    for &i in &idx {
        sample.extend_from_slice(&data[i * dim..(i + 1) * dim]);
    }
    let gram = gram_matrix(&sample, &mean, dim);

    // An eigendecomposition failure leaves the identity: the plan then runs
    // on the raw coordinates, which is still a valid (if unordered) basis.
    let mut components = vec![T::zero(); dim * dim];
    match gram.as_ref().self_adjoint_eigen(Side::Lower) {
        Ok(eigen) => {
            let u = eigen.U();
            for j in 0..dim {
                let col = dim - 1 - j;
                for i in 0..dim {
                    components[j * dim + i] = T::from_f64(u[(i, col)]).unwrap();
                }
            }
        }
        Err(_) => (0..dim).for_each(|j| components[j * dim + j] = T::one()),
    }
    (mean, components)
}

/// Project every row into PCA space, padded with zeros.
///
/// ### Params
///
/// * `data` - Rows, row-major, `n * dim`
/// * `n` - Number of rows
/// * `dim` - Dimensionality
/// * `padded_dim` - Output row length
/// * `mean` - PCA mean
/// * `components` - Principal axes as rows
///
/// ### Returns
///
/// Row-major `n * padded_dim`
pub(crate) fn project_all<T: AnnSearchFloat>(
    data: &[T],
    n: usize,
    dim: usize,
    padded_dim: usize,
    mean: &[T],
    components: &[T],
) -> Vec<T> {
    let comp = MatRef::from_row_major_slice(components, dim, dim);
    let mut out = vec![T::zero(); n * padded_dim];
    out.par_chunks_mut(PROJECT_TILE * padded_dim)
        .zip(data.par_chunks(PROJECT_TILE * dim))
        .for_each(|(out_tile, rows)| {
            let r = rows.len() / dim;
            let mut centred = Vec::with_capacity(rows.len());
            for row in rows.chunks_exact(dim) {
                centred.extend(row.iter().zip(mean).map(|(&x, &m)| x - m));
            }
            let tile = MatRef::from_row_major_slice(&centred, r, dim);
            let mut prod = Mat::<T>::zeros(r, dim);
            gemm(
                prod.as_mut(),
                Accum::Replace,
                tile,
                comp.transpose(),
                T::one(),
                Par::Seq,
            );
            for (i, o) in out_tile.chunks_exact_mut(padded_dim).enumerate() {
                for j in 0..dim {
                    o[j] = prod[(i, j)];
                }
            }
        });
    out
}

/// PCA coordinates of one (already normalised) query.
///
/// ### Params
///
/// * `q` - Query, `dim` long
/// * `mean` - PCA mean
/// * `components` - Principal axes as rows
/// * `padded_dim` - Output length
///
/// ### Returns
///
/// `padded_dim` coordinates, zero past `dim`
pub(crate) fn project_one<T: AnnSearchFloat>(
    q: &[T],
    mean: &[T],
    components: &[T],
    padded_dim: usize,
) -> Vec<T> {
    let centred: Vec<T> = q.iter().zip(mean).map(|(&x, &m)| x - m).collect();
    let mut out = vec![T::zero(); padded_dim];
    for (o, row) in out.iter_mut().zip(components.chunks_exact(q.len())) {
        *o = T::dot_simd(row, &centred);
    }
    out
}

/// Per-column variance, accumulated in `f64`.
///
/// ### Params
///
/// * `data` - Rows, row-major, `n * dim`
/// * `n` - Number of rows
/// * `dim` - Row length
///
/// ### Returns
///
/// Population variance per column
pub(crate) fn column_variance<T: AnnSearchFloat>(data: &[T], n: usize, dim: usize) -> Vec<f64> {
    // Fixed tiles summed in index order, so a seed reproduces the plan.
    let partials: Vec<(Vec<f64>, Vec<f64>)> = data
        .par_chunks(PROJECT_TILE * dim)
        .map(|rows| {
            let (mut s1, mut s2) = (vec![0.0; dim], vec![0.0; dim]);
            for row in rows.chunks_exact(dim) {
                for (j, &x) in row.iter().enumerate() {
                    let x = x.to_f64().unwrap();
                    s1[j] += x;
                    s2[j] += x * x;
                }
            }
            (s1, s2)
        })
        .collect();
    let (mut s1, mut s2) = (vec![0.0; dim], vec![0.0; dim]);
    for (a, b) in &partials {
        for j in 0..dim {
            s1[j] += a[j];
            s2[j] += b[j];
        }
    }
    let nf = n.max(1) as f64;
    (0..dim)
        .map(|j| {
            let m = s1[j] / nf;
            (s2[j] / nf - m * m).max(0.0)
        })
        .collect()
}

/// Normalise rows to unit length in place; near-zero rows are left alone.
///
/// ### Params
///
/// * `rows` - Row-major rows
/// * `dim` - Row length
pub(crate) fn normalise_rows<T: AnnSearchFloat>(rows: &mut [T], dim: usize) {
    rows.par_chunks_mut(dim).for_each(|q| {
        let norm = compute_l2_norm(q);
        if norm > T::epsilon() {
            q.iter_mut().for_each(|x| *x /= norm);
        }
    });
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

    #[test]
    fn test_pca_orders_components_by_variance() {
        let (n, dim) = (2_000, 16);
        let mut rng = StdRng::seed_from_u64(1);
        let data: Vec<f32> = (0..n * dim)
            .map(|i| {
                let z: f64 = rng.sample(StandardNormal);
                (z / (1.0 + (i % dim) as f64 / 8.0)) as f32
            })
            .collect();
        let (mean, comp) = fit_pca(&data, n, dim, 0);
        let pca = project_all(&data, n, dim, 64, &mean, &comp);
        let var = column_variance(&pca, n, 64);
        for j in 1..dim {
            assert!(var[j] <= var[j - 1] * 1.0001, "dim {j}");
        }
        assert!(var[dim..].iter().all(|&v| v == 0.0));
        let total_in: f64 = column_variance(&data, n, dim).iter().sum();
        let total_out: f64 = var.iter().sum();
        assert!((total_in - total_out).abs() < 1e-3 * total_in);
    }
}
