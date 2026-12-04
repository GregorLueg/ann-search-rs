//! SAQ: segmented CAQ over PCA-ordered dimensions.
//!
//! The data is rotated into its principal components, a dynamic programme
//! splits the components into contiguous segments with their own code widths
//! ([`plan`]), each segment gets its own random rotation, and each residual
//! segment is encoded with CAQ ([`caq`]). The top bit of every code doubles
//! as a one-bit plane scanned with fast-scan; the remaining low bits are
//! packed here and read by [`long_inner_product`].
//!
//! ### References
//!
//! "SAQ: Pushing the Limits of Vector Quantization through Code
//! Adjustment and Dimension Segmentation", SIGMOD 2026, arXiv:2509.12086.

pub mod caq;
#[cfg(feature = "quantised")]
pub mod codec;
pub mod plan;
pub(crate) mod scan;
pub mod space;

pub use caq::*;
pub use plan::*;
pub use space::SaqParams;

use crate::prelude::*;

/// Levels per byte-aligned group of packed long codes: eight levels of `w`
/// bits are exactly `w` bytes.
const LONG_GROUP: usize = 8;

/// Readable bytes past the last long code. Every group is then read with one
/// fixed 16-byte load; copying exactly `width` bytes instead compiles to a
/// `memcpy` call per eight dimensions.
pub const LONG_CODE_PAD: usize = 16;

/// Bytes a packed long code occupies.
///
/// ### Params
///
/// * `dim` - Dimensions, a multiple of 8
/// * `width` - Bits per level
///
/// ### Returns
///
/// Byte count
#[inline]
pub fn long_code_bytes(dim: usize, width: usize) -> usize {
    dim * width / 8
}

/// Pack levels of `width` bits, eight to a `width`-byte group, little-endian.
///
/// ### Params
///
/// * `levels` - One level per dimension, length a multiple of 8
/// * `width` - Bits per level, `1..=13`
/// * `out` - Destination, [`long_code_bytes`] long
pub fn pack_long_code(levels: &[u16], width: usize, out: &mut [u8]) {
    for (group, bytes) in levels
        .as_chunks::<LONG_GROUP>()
        .0
        .iter()
        .zip(out.chunks_exact_mut(width))
    {
        let mut word = 0u128;
        for (j, &l) in group.iter().enumerate() {
            word |= (l as u128) << (j * width);
        }
        bytes.copy_from_slice(&word.to_le_bytes()[..width]);
    }
}

/// Inner product of a query with one packed long code.
///
/// Reads the code in place, one `width`-byte group per eight dimensions, with
/// a 16-byte load that runs past the group. Dispatches to a kernel with the
/// width fixed at compile time, so the shifts are constants.
///
/// ### Params
///
/// * `query` - Rotated query segment, length a multiple of 8
/// * `code` - Packed levels, see [`pack_long_code`], followed by at least
///   [`LONG_CODE_PAD`] readable bytes
/// * `width` - Bits per level, `1..=13`
///
/// ### Returns
///
/// `<q, levels>`
#[inline]
pub fn long_inner_product<T: AnnSearchFloat>(query: &[T], code: &[u8], width: usize) -> T {
    match width {
        1 => long_ip::<T, 1>(query, code),
        2 => long_ip::<T, 2>(query, code),
        3 => long_ip::<T, 3>(query, code),
        4 => long_ip::<T, 4>(query, code),
        5 => long_ip::<T, 5>(query, code),
        6 => long_ip::<T, 6>(query, code),
        7 => long_ip::<T, 7>(query, code),
        8 => long_ip::<T, 8>(query, code),
        9 => long_ip::<T, 9>(query, code),
        10 => long_ip::<T, 10>(query, code),
        11 => long_ip::<T, 11>(query, code),
        12 => long_ip::<T, 12>(query, code),
        13 => long_ip::<T, 13>(query, code),
        _ => panic!("long code width {width} outside 1..=13"),
    }
}

/// [`long_inner_product`] at a fixed width.
///
/// Up to 8 bits the eight levels of a group fit one `u64`; above, a `u128`.
///
/// ### Params
///
/// * `query` - Rotated query segment, length a multiple of 8
/// * `code` - Packed levels plus [`LONG_CODE_PAD`] readable bytes
///
/// ### Returns
///
/// `<q, levels>`
#[inline]
fn long_ip<T: AnnSearchFloat, const W: usize>(query: &[T], code: &[u8]) -> T {
    // One accumulator per lane so the adds do not form one serial chain.
    let mut acc = [T::zero(); LONG_GROUP];
    for (g, q) in query.as_chunks::<LONG_GROUP>().0.iter().enumerate() {
        let at = g * W;
        if W <= 8 {
            let word = u64::from_le_bytes(code[at..at + 8].try_into().unwrap());
            let mask = (1u64 << W) - 1;
            for j in 0..LONG_GROUP {
                let level = ((word >> (j * W)) & mask) as u32;
                acc[j] += q[j] * T::from_u32(level).unwrap_or_else(T::zero);
            }
        } else {
            let word = u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
            let mask = (1u128 << W) - 1;
            for j in 0..LONG_GROUP {
                let level = ((word >> (j * W)) & mask) as u32;
                acc[j] += q[j] * T::from_u32(level).unwrap_or_else(T::zero);
            }
        }
    }
    acc.iter().fold(T::zero(), |a, &b| a + b)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_long_code_round_trips_through_the_inner_product() {
        for width in 1..=13 {
            let dim = 64;
            let levels: Vec<u16> = (0..dim)
                .map(|j| ((j * 7 + 3) % (1 << width)) as u16)
                .collect();
            let q: Vec<f64> = (0..dim).map(|j| (j as f64 * 0.37).sin()).collect();
            let mut code = vec![0u8; long_code_bytes(dim, width) + LONG_CODE_PAD];
            pack_long_code(&levels, width, &mut code[..long_code_bytes(dim, width)]);
            let expected: f64 = levels.iter().zip(&q).map(|(&l, &x)| l as f64 * x).sum();
            let got = long_inner_product(&q, &code, width);
            assert!((got - expected).abs() < 1e-9, "width {width}");
        }
    }
}
