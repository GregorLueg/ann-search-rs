//! CAQ: per-segment uniform scalar code with coordinate-descent adjustment.
//!
//! Each residual coordinate is quantised on a symmetric grid of `2^b` cells
//! over `[-max|o|, max|o|]`. The code is then nudged one level at a time,
//! per coordinate, while `<o, o_a>^2 / |o_a|^2` (the cosine between the
//! residual and its reconstruction) keeps rising. The top bit of each code is
//! its sign, so the codes double as a one-bit RaBitQ-style plane for
//! fast-scan, with the low bits refining it.

/////////////
// CaqCode //
/////////////

/// One encoded residual segment, with the grid normalised to `max|o| = 1`.
pub struct CaqCode {
    /// Grid level per dimension, `0..2^bits`
    pub codes: Vec<u16>,
    /// Grid step after normalisation, `2 / 2^bits`
    pub delta: f64,
    /// `<o, o_a>` after normalisation
    pub ip_o_oa: f64,
    /// `|o_a|^2` after normalisation
    pub oa_l2sqr: f64,
    /// `|o|^2 / <o, o_a> * max|o|`: maps `<q, o_a>` on the normalised grid to
    /// an estimate of `<q, o>`
    pub fac_rescale: f64,
    /// `|o|`
    pub o_l2norm: f64,
}

/// Encode one residual segment.
///
/// A port of the reference `CAQEncoder::encode` plus the factor step of
/// `encode_and_fac`. The initial floor is taken in `f32`, as the reference
/// does through Eigen; everything after is `f64`.
///
/// ### Params
///
/// * `o` - Rotated residual of the segment
/// * `bits` - Code width, `1..=MAX_SEGMENT_BITS`
/// * `rounds` - Adjustment round limit; zero skips the adjustment
/// * `eps` - Relative slack an adjustment step must clear
///
/// ### Returns
///
/// The code and its factors
pub fn caq_encode(o: &[f32], bits: usize, rounds: usize, eps: f64) -> CaqCode {
    let dim = o.len();
    let code_max = (1u32 << bits) - 1;

    let v_mx = o.iter().fold(0.0f32, |m, &x| m.max(x.abs())) as f64;
    let v_mi = -v_mx;
    let mut delta = (v_mx - v_mi) / (code_max + 1) as f64;

    let mut codes = vec![0u16; dim];
    let mut ip_o_code = 0.0f64;
    let mut code_l2sqr = 0u64;
    let mut code_sum = 0u64;
    if delta > 0.0 {
        let (vmi_f, delta_f) = (v_mi as f32, delta as f32);
        for (c, &x) in codes.iter_mut().zip(o) {
            let level = ((x - vmi_f) / delta_f).floor().min(code_max as f32);
            ip_o_code += (level * x) as f64;
            *c = level as u16;
            code_l2sqr += (*c as u64) * (*c as u64);
            code_sum += *c as u64;
        }
    }
    let vec_sum: f64 = o.iter().map(|&x| x as f64).sum();
    let n = dim as f64;

    let mut ip_o_oa = ip_o_code * delta + (v_mi + 0.5 * delta) * vec_sum;
    let mut oa_l2sqr = delta * delta * code_l2sqr as f64
        + (delta * delta + 2.0 * delta * v_mi) * code_sum as f64
        + (0.25 * delta * delta + delta * v_mi + v_mi * v_mi) * n;

    if rounds > 0 && oa_l2sqr != 0.0 {
        adjust_codes(
            o,
            &mut codes,
            code_max as u16,
            v_mi,
            delta,
            &mut ip_o_oa,
            &mut oa_l2sqr,
            rounds,
            eps,
        );
    }

    let o_l2sqr: f64 = o.iter().map(|&x| x as f64 * x as f64).sum();
    let mut fac_rescale = if ip_o_oa != 0.0 {
        o_l2sqr / ip_o_oa
    } else {
        0.0
    };

    if v_mx != 0.0 {
        let s = 1.0 / v_mx;
        delta *= s;
        ip_o_oa *= s;
        oa_l2sqr *= s * s;
        fac_rescale *= v_mx;
    }

    CaqCode {
        codes,
        delta,
        ip_o_oa,
        oa_l2sqr,
        fac_rescale,
        o_l2norm: o_l2sqr.sqrt(),
    }
}

/// Coordinate-descent pass over the code, the reference `code_adjustment`.
///
/// Per coordinate, step the level up while that raises
/// `<o, o_a>^2 / |o_a|^2`, then down while that does. A round ends with an
/// exact recompute of both running sums so drift cannot accumulate.
///
/// ### Params
///
/// * `o` - Rotated residual of the segment
/// * `codes` - Levels, adjusted in place
/// * `code_max` - Highest level
/// * `v_mi` - Grid origin, `-max|o|`
/// * `delta` - Grid step
/// * `ip` - Running `<o, o_a>`, updated in place
/// * `l2sqr` - Running `|o_a|^2`, updated in place
/// * `rounds` - Round limit
/// * `eps` - Relative slack an adjustment step must clear
#[allow(clippy::too_many_arguments)]
fn adjust_codes(
    o: &[f32],
    codes: &mut [u16],
    code_max: u16,
    v_mi: f64,
    delta: f64,
    ip: &mut f64,
    l2sqr: &mut f64,
    rounds: usize,
    eps: f64,
) {
    let re_eps = eps * *l2sqr;
    let mut round = 1;
    loop {
        let mut changed = 0usize;
        for (c_ref, &x) in codes.iter_mut().zip(o) {
            let x = x as f64;
            let mut c = *c_ref;
            let mut oa = (c as f64 + 0.5) * delta + v_mi;
            let rest = *l2sqr - oa * oa;
            let ip_delta = delta * x;
            let mut steps = 0usize;

            while c < code_max {
                let new_q = oa + delta;
                let new_len = rest + new_q * new_q;
                let new_ip = *ip + ip_delta;
                if (*ip * *ip + re_eps) * new_len >= new_ip * new_ip * *l2sqr {
                    break;
                }
                c += 1;
                *ip = new_ip;
                oa = new_q;
                *l2sqr = new_len;
                steps += 1;
            }
            while c > 0 {
                let new_q = oa - delta;
                let new_len = rest + new_q * new_q;
                let new_ip = *ip - ip_delta;
                if (*ip * *ip + re_eps) * new_len >= new_ip * new_ip * *l2sqr {
                    break;
                }
                c -= 1;
                *ip = new_ip;
                oa = new_q;
                *l2sqr = new_len;
                steps += 1;
            }
            if *c_ref != c {
                *c_ref = c;
                changed += steps;
            }
        }
        if changed == 0 || round >= rounds {
            break;
        }

        let (mut check_ip, mut check_l2) = (0.0, 0.0);
        for (&c, &x) in codes.iter().zip(o) {
            let q = (c as f64 + 0.5) * delta + v_mi;
            check_ip += q * x as f64;
            check_l2 += q * q;
        }
        *ip = check_ip;
        *l2sqr = check_l2;
        round += 1;
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// The two test vectors of the reference harness.
    fn vec_a(d: usize) -> Vec<f32> {
        (0..d)
            .map(|j| ((j * 37 + 11) % 101) as i32 - 50)
            .map(|v| v as f32 / 50.0)
            .collect()
    }

    fn vec_b(d: usize) -> Vec<f32> {
        (0..d)
            .map(|j| ((j * j * 13 + 7 * j + 3) % 97) as i32 - 48)
            .map(|v| v as f32 / 30.0)
            .collect()
    }

    /// Relative closeness for the reference factors, printed at 9 digits.
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-6 * b.abs().max(1.0)
    }

    /// Codes and factors from the SAQ reference `CAQEncoder` (6 rounds,
    /// eps 1e-8), see the module doc.
    #[test]
    #[allow(clippy::type_complexity)]
    fn test_caq_matches_the_reference() {
        #[rustfmt::skip]
        let cases: [(&str, usize, &[u16], f64, f64, f64); 6] = [
            ("a", 1, &[0,0,1,0,1,1,0,1,0,0,1,0,1,1,0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1,0,0,1,0,1,1,0,1,0,0,1,0,1,1,0,1,1,0,1,0,0,1,0,1,1,0,1,1,0,1,0,0,1,0],
                16.22, 16.0, 1.34885331),
            ("b", 2, &[0,0,2,1,1,2,1,0,0,2,0,0,0,2,1,1,2,3,3,3,0,2,1,2,3,2,2,2,0,3,3,0,2,1,1,2,1,0,1,2,1,1,1,3,2,2,3,1,1,1,2,1,0,1,2,1,1,2,0,3,3,0,2,2],
                25.9083333, 16.0, 1.76000856),
            ("a", 4, &[1,7,13,3,9,15,4,10,0,6,12,2,8,14,3,9,15,5,11,1,7,12,2,8,14,4,10,0,5,11,1,7,13,3,9,15,4,10,0,6,12,2,8,13,3,9,15,5,11,0,6,12,2,8,14,4,10,15,5,11,1,7,13,3],
                21.7725001, 21.75, 1.00486397),
            ("b", 4, &[0,3,11,7,7,12,4,1,2,8,2,0,2,10,4,4,8,15,12,12,1,10,7,9,15,9,8,11,1,13,13,0,9,5,6,11,5,2,4,11,5,4,7,15,10,10,15,7,4,5,11,4,2,5,11,6,5,9,0,13,13,1,11,8],
                29.4437499, 19.09375, 1.54867802),
            ("b", 6, &[2,15,45,29,30,47,18,7,12,34,10,3,12,39,20,17,32,63,48,50,5,41,31,37,61,38,32,43,8,53,52,4,37,23,26,47,20,11,19,44,22,18,30,60,43,43,60,30,18,22,44,19,11,20,47,26,23,37,4,52,53,8,43,32],
                28.0713541, 17.2851562, 1.62439219),
            ("a", 9, &[56,245,435,107,296,486,158,348,20,209,399,71,261,450,122,312,501,174,363,35,225,414,87,276,465,138,327,0,189,378,51,240,430,102,291,481,153,343,15,204,394,66,256,445,117,307,496,168,358,30,220,409,81,271,460,133,322,511,184,373,46,235,424,97],
                21.8715626, 21.8648071, 1.00031265),
        ];
        for (name, bits, codes, ip, l2, rescale) in cases {
            let o = if name == "a" { vec_a(64) } else { vec_b(64) };
            let caq = caq_encode(&o, bits, 6, 1e-8);
            assert_eq!(caq.codes, codes, "{name} bits {bits}");
            assert!(
                close(caq.ip_o_oa, ip),
                "{name} {bits}: ip {} vs {ip}",
                caq.ip_o_oa
            );
            assert!(
                close(caq.oa_l2sqr, l2),
                "{name} {bits}: l2 {} vs {l2}",
                caq.oa_l2sqr
            );
            assert!(
                close(caq.fac_rescale, rescale),
                "{name} {bits}: rescale {} vs {rescale}",
                caq.fac_rescale
            );
            assert!(close(caq.delta, 2.0 / (1u32 << bits) as f64));
        }
    }

    /// 128 dimensions at 5 bits, the longest reference case.
    #[test]
    fn test_caq_matches_the_reference_at_128_dims() {
        let caq = caq_encode(&vec_b(128), 5, 6, 1e-8);
        assert!(close(caq.ip_o_oa, 62.2604167));
        assert!(close(caq.oa_l2sqr, 38.1484375));
        assert!(close(caq.fac_rescale, 1.63392561));
        assert!(close(caq.o_l2norm, 10.086074));
    }

    /// The estimator `fac_rescale * <q, o_a>` recovers `<q, o>` for `q = o`.
    #[test]
    fn test_rescale_recovers_the_norm_for_q_equals_o() {
        let o = vec_b(64);
        let caq = caq_encode(&o, 4, 6, 1e-8);
        let oa: Vec<f64> = caq
            .codes
            .iter()
            .map(|&c| (c as f64 + 0.5) * caq.delta - 1.0)
            .collect();
        let ip: f64 = oa.iter().zip(&o).map(|(a, &b)| a * b as f64).sum();
        let est = caq.fac_rescale * ip;
        assert!(close(est, caq.o_l2norm * caq.o_l2norm));
    }

    #[test]
    fn test_zero_residual_encodes_to_zero() {
        let caq = caq_encode(&[0.0; 64], 4, 6, 1e-8);
        assert!(caq.codes.iter().all(|&c| c == 0));
        assert_eq!(caq.fac_rescale, 0.0);
        assert_eq!(caq.o_l2norm, 0.0);
    }
}
