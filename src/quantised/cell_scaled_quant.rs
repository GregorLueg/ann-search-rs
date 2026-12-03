//! Cell-residual scalar quantisation with one step size per Voronoi cell.
//!
//! A global grid has to span the spread between populations, whereas kNN
//! ranking only needs resolution at the scale neighbours differ by. Coding
//! the residual to the cell centroid puts the grid at the cell's own scale.
//! Residuals of PCA embeddings are close to white, so one step pooled over
//! every dimension is the right shape; per-dimension steps buy nothing there.
//!
//! The step comes from a quantile of the cell's pooled `|residual|` rather
//! than its maximum, so one outlier does not coarsen the whole cell. A vector
//! with any coordinate past the code range is an *escape*: the caller stores
//! it exactly instead of clipping it.

use rayon::prelude::*;
use std::cmp::Ordering;

use crate::prelude::*;
use crate::utils::k_means_utils::build_csr_layout;

////////////
// Consts //
////////////

/// Half the number of code levels: codes lie in `[-HALF_LEVELS, HALF_LEVELS - 1]`.
pub const HALF_LEVELS: i32 = 128;

/// Default fraction of each cell's pooled `|residual|` values left above the
/// step's range. Pooled over 32 dimensions, a per-value trim of 1e-3 already
/// sends a few percent of the vectors to the escape list.
pub const DEFAULT_STEP_TRIM: f64 = 1e-4;

//////////////////////////
// CellScaledQuantiser //
//////////////////////////

/// Per-cell step sizes for signed 8-bit residual codes.
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "")
)]
pub struct CellScaledQuantiser<T>
where
    T: AnnSearchFloat,
{
    /// Step size of each cell, in data units.
    steps: Vec<T>,
    /// Reciprocal of each step, so encoding multiplies.
    inv_steps: Vec<T>,
    /// Dimensionality.
    dim: usize,
}

impl<T> CellScaledQuantiser<T>
where
    T: AnnSearchFloat,
{
    /// Fix one step per cell from the cell's own residuals.
    ///
    /// ### Params
    ///
    /// * `data` - Row-major vectors, length `n * dim`
    /// * `cells` - Cell of each row, length `n`
    /// * `centroids` - Row-major centroids, length `nlist * dim`
    /// * `dim` - Dimensionality
    /// * `step_trim` - Fraction of each cell's pooled `|residual|` values
    ///   allowed past the code range, in `[0, 0.5)`. `0` takes the maximum and
    ///   produces no escapes.
    ///
    /// ### Returns
    ///
    /// The calibrated quantiser, or an error if `step_trim` is out of range.
    pub fn train(
        data: &[T],
        cells: &[u32],
        centroids: &[T],
        dim: usize,
        step_trim: f64,
    ) -> Result<Self, AnnSearchErrors> {
        if !(0.0..0.5).contains(&step_trim) || !step_trim.is_finite() {
            return Err(AnnSearchErrors::InvalidDropRatio {
                drop_ratio: step_trim,
            });
        }
        let nlist = centroids.len() / dim;
        let (rows, offsets) = build_csr_layout(cells.to_vec(), cells.len(), nlist);
        // The quantile value lands on code 127, not on the 127.5 rounding edge,
        // so the point that set the step never escapes itself.
        let top = T::from_i32(HALF_LEVELS - 1).unwrap();

        let steps: Vec<T> = (0..nlist)
            .into_par_iter()
            .map(|c| {
                let (lo, hi) = (offsets[c] as usize, offsets[c + 1] as usize);
                let mu = &centroids[c * dim..(c + 1) * dim];
                let mut abs: Vec<T> = rows[lo..hi]
                    .iter()
                    .flat_map(|&i| {
                        let row = &data[i as usize * dim..(i as usize + 1) * dim];
                        row.iter().zip(mu).map(|(&x, &m)| (x - m).abs())
                    })
                    .collect();
                if abs.is_empty() {
                    return T::one();
                }
                let m = abs.len();
                let upper = m - 1 - ((m as f64 * step_trim).floor() as usize).min((m - 1) / 2);
                let cmp = |a: &T, b: &T| a.partial_cmp(b).unwrap_or(Ordering::Equal);
                let (_, a, _) = abs.select_nth_unstable_by(upper, cmp);
                // A cell whose points all sit on the centroid has no scale;
                // any step encodes it as zeros.
                if *a > T::zero() {
                    *a / top
                } else {
                    T::one()
                }
            })
            .collect();
        let inv_steps = steps.iter().map(|&s| T::one() / s).collect();

        Ok(Self {
            steps,
            inv_steps,
            dim,
        })
    }

    /// Step size of a cell.
    ///
    /// ### Params
    ///
    /// * `cell` - Cell id
    ///
    /// ### Returns
    ///
    /// The step, in data units
    #[inline]
    pub fn step(&self, cell: usize) -> T {
        self.steps[cell]
    }

    /// Encode a vector's residual to its cell's grid.
    ///
    /// ### Params
    ///
    /// * `vec` - The vector
    /// * `centroid` - Centroid of the cell `vec` belongs to
    /// * `cell` - Cell id
    /// * `out` - Code buffer of length `dim`; contents are unspecified on an
    ///   escape
    ///
    /// ### Returns
    ///
    /// `true` if every coordinate fit the code range, `false` for an escape
    pub fn encode_into(&self, vec: &[T], centroid: &[T], cell: usize, out: &mut [i8]) -> bool {
        let inv = self.inv_steps[cell];
        for j in 0..self.dim {
            let u = ((vec[j] - centroid[j]) * inv)
                .round()
                .to_i32()
                .unwrap_or(i32::MAX);
            if !(-HALF_LEVELS..HALF_LEVELS).contains(&u) {
                return false;
            }
            out[j] = u as i8;
        }
        true
    }

    /// Decode a code back to data space.
    ///
    /// ### Params
    ///
    /// * `code` - Code of length `dim`
    /// * `centroid` - Centroid of the code's cell
    /// * `cell` - Cell id
    /// * `out` - Output buffer of length `dim`
    pub fn decode_into(&self, code: &[i8], centroid: &[T], cell: usize, out: &mut [T]) {
        let s = self.steps[cell];
        for j in 0..self.dim {
            out[j] = centroid[j] + s * T::from_i8(code[j]).unwrap();
        }
    }

    /// Bytes held by the quantiser.
    ///
    /// ### Returns
    ///
    /// Heap plus inline size
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + (self.steps.capacity() + self.inv_steps.capacity()) * std::mem::size_of::<T>()
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// Two cells of 1-D points at very different scales.
    fn two_cells() -> (Vec<f32>, Vec<u32>, Vec<f32>) {
        let mut data: Vec<f32> = (0..100).map(|i| (i as f32 - 50.0) * 0.001).collect();
        data.extend((0..100).map(|i| 100.0 + (i as f32 - 50.0) * 1.0));
        let cells = (0..200).map(|i| (i / 100) as u32).collect();
        (data, cells, vec![0.0, 100.0])
    }

    #[test]
    fn test_step_tracks_cell_scale() {
        let (data, cells, cent) = two_cells();
        let q = CellScaledQuantiser::train(&data, &cells, &cent, 1, 0.0).unwrap();
        // Max |residual| is 0.05 and 50, so the steps differ by 1000x.
        assert!((q.step(0) - 0.05 / 127.0).abs() < 1e-7);
        assert!((q.step(1) - 50.0 / 127.0).abs() < 1e-4);
    }

    #[test]
    fn test_round_trip_within_half_step() {
        let (data, cells, cent) = two_cells();
        let q = CellScaledQuantiser::train(&data, &cells, &cent, 1, 0.0).unwrap();
        let mut code = [0i8; 1];
        let mut out = [0f32; 1];
        for c in 0..2 {
            for i in c * 100..(c + 1) * 100 {
                assert!(q.encode_into(&data[i..i + 1], &cent[c..c + 1], c, &mut code));
                q.decode_into(&code, &cent[c..c + 1], c, &mut out);
                assert!((out[0] - data[i]).abs() <= 0.5 * q.step(c) * 1.0001);
            }
        }
    }

    #[test]
    fn test_trim_produces_escapes_not_clipping() {
        let mut data: Vec<f32> = (0..999).map(|i| (i as f32 - 499.0) * 0.01).collect();
        data.push(1_000.0);
        let q = CellScaledQuantiser::train(&data, &[0; 1000], &[0.0], 1, 0.01).unwrap();
        let mut code = [0i8; 1];
        assert!(!q.encode_into(&[1_000.0], &[0.0], 0, &mut code));
        assert!(q.encode_into(&[0.5], &[0.0], 0, &mut code));
    }

    #[test]
    fn test_invalid_trim_is_an_error() {
        let (data, cells, cent) = two_cells();
        for bad in [-0.1, 0.5, f64::NAN] {
            assert!(matches!(
                CellScaledQuantiser::train(&data, &cells, &cent, 1, bad),
                Err(AnnSearchErrors::InvalidDropRatio { .. })
            ));
        }
    }
}
