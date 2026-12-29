//! Portable vectorized `f32` softmax for attention.
//!
//! It is plain Rust written so that LLVM can vectorize it. On x86-64 it is
//! compiled a second time with AVX2 and FMA enabled and that version is selected at runtime.

/// `exp(x)` with a maximum error of about 1 ulp for normal results.
///
/// Results below the smallest normal number are flushed to zero; `-inf` gives `0` and NaN
/// propagates. There are no branches or table lookups so that loops over it vectorize.
#[inline(always)]
fn exp_f32<const FMA: bool>(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23
    let clamped = if x > 88.8 { 88.8 } else { x };
    let clamped = if clamped < -87.4 { -87.4 } else { clamped };
    let shifted = mul_add::<FMA>(clamped, core::f32::consts::LOG2_E, ROUND);
    let n = shifted - ROUND;
    let r = mul_add::<FMA>(n, -LN2_HI, clamped);
    let r = mul_add::<FMA>(n, -LN2_LO, r);
    let mut p = 1.0 / 5040.0;
    p = mul_add::<FMA>(p, r, 1.0 / 720.0);
    p = mul_add::<FMA>(p, r, 1.0 / 120.0);
    p = mul_add::<FMA>(p, r, 1.0 / 24.0);
    p = mul_add::<FMA>(p, r, 1.0 / 6.0);
    p = mul_add::<FMA>(p, r, 0.5);
    p = mul_add::<FMA>(p, r, 1.0);
    p = mul_add::<FMA>(p, r, 1.0);
    // Scale by 2^n in two steps so that n = 128 does not overflow the exponent field early.
    let n = shifted.to_bits().wrapping_sub(ROUND.to_bits()) as i32;
    let half = n >> 1;
    let s1 = f32::from_bits(((half + 127) as u32) << 23);
    let s2 = f32::from_bits(((n - half + 127) as u32) << 23);
    let y = p * s1 * s2;
    let y = if x < -87.336_54 { 0.0 } else { y };
    let y = if x > 88.722_84 { f32::INFINITY } else { y };
    if x.is_nan() { x } else { y }
}

#[inline(always)]
fn mul_add<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    // Without `std` there is no guaranteed hardware `mul_add`, and `FMA` is never set.
    #[cfg(feature = "std")]
    if FMA {
        return a.mul_add(b, c);
    }
    a * b + c
}

/// `row = softmax(row * scale)`. A row of only `-inf` becomes zero, as for a fully masked row.
#[inline(always)]
fn scaled_softmax_impl<const FMA: bool>(row: &mut [f32], scale: f32) {
    const LANES: usize = 16;
    let mut maxs = [f32::NEG_INFINITY; LANES];
    let mut max = f32::NEG_INFINITY;
    let mut chunks = row.chunks_exact_mut(LANES);
    for chunk in &mut chunks {
        for (m, x) in maxs.iter_mut().zip(chunk) {
            *x *= scale;
            *m = if *x > *m { *x } else { *m };
        }
    }
    for x in chunks.into_remainder() {
        *x *= scale;
        max = if *x > max { *x } else { max };
    }
    for m in maxs {
        max = if m > max { m } else { max };
    }
    if max == f32::NEG_INFINITY {
        row.fill(0.0);
        return;
    }
    for x in row.iter_mut() {
        *x = exp_f32::<FMA>(*x - max);
    }
    let mut sums = [0f32; LANES];
    let chunks = row.chunks_exact(LANES);
    let mut sum = chunks.remainder().iter().sum::<f32>();
    for chunk in chunks {
        for (s, &y) in sums.iter_mut().zip(chunk) {
            *s += y;
        }
    }
    sum += sums.iter().sum::<f32>();
    let inv_sum = 1.0 / sum;
    for y in row {
        *y *= inv_sum;
    }
}

macro_rules! dispatch {
    ($(#[$doc:meta])* $name:ident, $imp:ident, $avx:ident) => {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $avx(xs: &mut [f32], arg: f32) {
            $imp::<true>(xs, arg)
        }

        $(#[$doc])*
        pub(crate) fn $name(xs: &mut [f32], arg: f32) {
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: the required CPU features were just detected.
                return unsafe { $avx(xs, arg) };
            }
            // Fused multiply-add is part of the aarch64 baseline.
            $imp::<{ cfg!(all(feature = "std", target_arch = "aarch64")) }>(xs, arg)
        }
    };
}

dispatch!(
    /// `row = softmax(row * scale)`; a row of only `-inf` becomes zero.
    scaled_softmax_inplace,
    scaled_softmax_impl,
    scaled_softmax_avx2
);

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn ulps(a: f32, b: f32) -> u32 {
        if a == b || (a.is_nan() && b.is_nan()) {
            0
        } else {
            (a.to_bits() as i32).abs_diff(b.to_bits() as i32)
        }
    }

    fn sweep() -> impl Iterator<Item = f32> {
        (0..=u32::MAX).step_by(997).map(f32::from_bits)
    }

    #[test]
    fn exp_matches_libm() {
        for x in sweep() {
            for y in [exp_f32::<true>(x), exp_f32::<false>(x)] {
                let e = libm::expf(x);
                let e = if e < f32::MIN_POSITIVE { 0. } else { e };
                let near_zero = y < 2. * f32::MIN_POSITIVE && e < 2. * f32::MIN_POSITIVE;
                assert!(ulps(y, e) <= 2 || near_zero, "{x} {y} {e}");
            }
        }
        assert_eq!(exp_f32::<true>(f32::NEG_INFINITY), 0.);
        assert_eq!(exp_f32::<true>(0.), 1.);
    }

    #[test]
    fn softmax_handles_all_lengths_and_masks() {
        for n in 1..70 {
            let mut xs: Vec<f32> = (0..n).map(|i| ((i * 37 % 23) as f32 - 11.) / 3.).collect();
            if n > 2 {
                xs[1] = f32::NEG_INFINITY;
            }
            let mut ys = xs.clone();
            scaled_softmax_inplace(&mut ys, 0.5);
            let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 * 0.5;
            let sum: f64 = xs.iter().map(|&x| (x as f64 * 0.5 - max).exp()).sum();
            for (&x, &y) in xs.iter().zip(&ys) {
                assert!((y as f64 - (x as f64 * 0.5 - max).exp() / sum).abs() < 2e-7);
            }
        }
        let mut ys = [1., f32::NAN, 2.];
        scaled_softmax_inplace(&mut ys, 1.0);
        assert!(ys.iter().all(|y| y.is_nan()));
        let mut ys = [f32::NEG_INFINITY; 3];
        scaled_softmax_inplace(&mut ys, 1.0);
        assert_eq!(ys, [0.0; 3]);
    }
}
