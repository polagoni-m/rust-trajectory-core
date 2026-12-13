//! Monomial-basis helpers for polynomials in normalised time `tau` in `[0, 1]`.
//!
//! A segment polynomial is `p(tau) = sum_k c_k tau^k`. Its `d`-th derivative
//! is `sum_{k >= d} c_k * k!/(k-d)! * tau^(k-d)`.

use nalgebra::DMatrix;

/// Falling factorial `k! / (k-d)!`, which is `0` when `d > k`.
///
/// ```
/// use trajcore::poly::falling_factorial;
/// assert_eq!(falling_factorial(5, 2), 20.0); // 5 * 4
/// assert_eq!(falling_factorial(3, 0), 1.0);
/// assert_eq!(falling_factorial(2, 3), 0.0);
/// ```
#[must_use]
pub fn falling_factorial(k: usize, d: usize) -> f64 {
    if d > k {
        return 0.0;
    }
    ((k - d + 1)..=k).fold(1.0, |acc, i| acc * i as f64)
}

/// Writes the derivative basis row `b[k] = d^d/dtau^d tau^k` at `tau` into `out`.
///
/// `out.len()` is the number of coefficients (polynomial degree + 1).
///
/// ```
/// use trajcore::poly::basis_row;
/// let mut row = [0.0; 4];
/// basis_row(1, 0.5, &mut row); // derivative of [1, tau, tau^2, tau^3]
/// assert_eq!(row, [0.0, 1.0, 1.0, 0.75]);
/// ```
pub fn basis_row(d: usize, tau: f64, out: &mut [f64]) {
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = if k < d {
            0.0
        } else {
            falling_factorial(k, d) * powi(tau, k - d)
        };
    }
}

/// Hessian of `integral_0^1 (d^r/dtau^r p(tau))^2 dtau` with respect to the
/// coefficients of a polynomial with `n_coeffs` coefficients.
///
/// ```
/// use trajcore::poly::cost_hessian;
/// // Minimum acceleration (r = 2) for a cubic: entries for k = 2, 3 only.
/// let q = cost_hessian(4, 2);
/// assert_eq!(q[(2, 2)], 4.0);  // 2*2 / 1
/// assert_eq!(q[(3, 3)], 12.0); // 6*6 / 3
/// assert_eq!(q[(0, 0)], 0.0);
/// ```
#[must_use]
pub fn cost_hessian(n_coeffs: usize, r: usize) -> DMatrix<f64> {
    DMatrix::from_fn(n_coeffs, n_coeffs, |i, j| {
        if i < r || j < r {
            0.0
        } else {
            falling_factorial(i, r) * falling_factorial(j, r) / (i + j - 2 * r + 1) as f64
        }
    })
}

/// `x^n` for a small non-negative integer exponent.
#[inline]
#[must_use]
pub fn powi(x: f64, n: usize) -> f64 {
    // Exponents here are at most 2r - 1 <= 9, so the conversion cannot fail.
    x.powi(i32::try_from(n).unwrap_or(i32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falling_factorial_matches_definition() {
        assert_eq!(falling_factorial(7, 4), 7.0 * 6.0 * 5.0 * 4.0);
        assert_eq!(falling_factorial(4, 4), 24.0);
        assert_eq!(falling_factorial(0, 0), 1.0);
        assert_eq!(falling_factorial(0, 1), 0.0);
    }

    #[test]
    fn basis_row_at_zero_picks_out_one_coefficient() {
        let mut row = [0.0; 8];
        for d in 0..8 {
            basis_row(d, 0.0, &mut row);
            for (k, v) in row.iter().enumerate() {
                let expected = if k == d { falling_factorial(d, d) } else { 0.0 };
                assert!((v - expected).abs() < 1e-15, "d={d} k={k}");
            }
        }
    }

    #[test]
    fn cost_hessian_is_symmetric_and_psd_diagonal() {
        let q = cost_hessian(8, 4);
        for i in 0..8 {
            assert!(q[(i, i)] >= 0.0);
            for j in 0..8 {
                assert!((q[(i, j)] - q[(j, i)]).abs() < 1e-12);
            }
        }
        // integral of (24)^2 over [0,1] for p = tau^4 is 576.
        assert!((q[(4, 4)] - 576.0).abs() < 1e-9);
    }
}
