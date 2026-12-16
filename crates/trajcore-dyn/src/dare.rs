//! Discrete algebraic Riccati equation
//!
//! ```text
//!   P = A^T P A - A^T P B (R + B^T P B)^-1 B^T P A + Q
//! ```
//!
//! solved by the structured doubling algorithm (SDA; Chu, Fan and Lin,
//! 2005), which converges quadratically for a stabilisable `(A, B)` and
//! detectable `(A, Q^1/2)`:
//!
//! ```text
//!   A0 = A, G0 = B R^-1 B^T, H0 = Q,
//!   W  = I + G_k H_k,
//!   A_{k+1} = A_k W^-1 A_k,
//!   G_{k+1} = G_k + A_k W^-1 G_k A_k^T,
//!   H_{k+1} = H_k + A_k^T H_k W^-1 A_k   ->  P.
//! ```
//!
//! The plain Riccati value iteration is kept for cross-checking.

use nalgebra::DMatrix;

/// Errors from the Riccati solvers.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DareError {
    /// A matrix that must be invertible was not.
    #[error("singular matrix in Riccati iteration")]
    Singular,
    /// No convergence within the iteration limit.
    #[error("no convergence after {0} iterations")]
    NoConvergence(usize),
    /// Inconsistent dimensions.
    #[error("dimension mismatch")]
    Dimensions,
}

fn check_dims(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    q: &DMatrix<f64>,
    r: &DMatrix<f64>,
) -> Result<(), DareError> {
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n || b.nrows() != n || q.shape() != (n, n) || r.shape() != (m, m) {
        return Err(DareError::Dimensions);
    }
    Ok(())
}

fn symmetrise(p: &DMatrix<f64>) -> DMatrix<f64> {
    (p + p.transpose()) * 0.5
}

/// Solves the DARE by structured doubling. Returns `(P, iterations)`.
///
/// ```
/// use nalgebra::DMatrix;
/// use trajcore_dyn::dare::{dare_residual, solve_dare};
///
/// // Scalar check: a = 2, b = 1, q = 1, r = 1 gives p = 2 + sqrt(5).
/// let one = DMatrix::from_element(1, 1, 1.0);
/// let a = DMatrix::from_element(1, 1, 2.0);
/// let (p, _) = solve_dare(&a, &one, &one, &one, 1e-12, 50)?;
/// assert!((p[(0, 0)] - (2.0 + 5f64.sqrt())).abs() < 1e-12);
/// assert!(dare_residual(&a, &one, &one, &one, &p) < 1e-12);
/// # Ok::<(), trajcore_dyn::dare::DareError>(())
/// ```
///
/// # Errors
/// Dimension mismatch, a singular `R` or `I + G H`, or no convergence to
/// relative tolerance `tol` within `max_iter` doublings.
pub fn solve_dare(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    q: &DMatrix<f64>,
    r: &DMatrix<f64>,
    tol: f64,
    max_iter: usize,
) -> Result<(DMatrix<f64>, usize), DareError> {
    check_dims(a, b, q, r)?;
    let n = a.nrows();
    let r_inv = r.clone().try_inverse().ok_or(DareError::Singular)?;
    let eye = DMatrix::<f64>::identity(n, n);
    let mut ak = a.clone();
    let mut gk = symmetrise(&(b * r_inv * b.transpose()));
    let mut hk = symmetrise(q);
    for it in 1..=max_iter {
        let w = &eye + &gk * &hk;
        let lu = w.lu();
        let w_inv_a = lu.solve(&ak).ok_or(DareError::Singular)?;
        let w_inv_g = lu.solve(&gk).ok_or(DareError::Singular)?;
        let a_next = &ak * &w_inv_a;
        let g_next = symmetrise(&(&gk + &ak * w_inv_g * ak.transpose()));
        let h_next = symmetrise(&(&hk + ak.transpose() * &hk * &w_inv_a));
        let change = (&h_next - &hk).norm();
        let scale = 1.0 + h_next.norm();
        ak = a_next;
        gk = g_next;
        hk = h_next;
        if !hk.iter().all(|v| v.is_finite()) {
            return Err(DareError::NoConvergence(it));
        }
        if change <= tol * scale {
            return Ok((hk, it));
        }
    }
    Err(DareError::NoConvergence(max_iter))
}

/// Solves the DARE by the plain Riccati recursion from `P = Q` (linear
/// convergence). Returns `(P, iterations)`.
///
/// # Errors
/// As [`solve_dare`].
pub fn solve_dare_iterative(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    q: &DMatrix<f64>,
    r: &DMatrix<f64>,
    tol: f64,
    max_iter: usize,
) -> Result<(DMatrix<f64>, usize), DareError> {
    check_dims(a, b, q, r)?;
    let mut p = q.clone();
    for it in 1..=max_iter {
        let next = riccati_step(a, b, q, r, &p)?;
        let change = (&next - &p).norm();
        let scale = 1.0 + next.norm();
        p = next;
        if change <= tol * scale {
            return Ok((p, it));
        }
    }
    Err(DareError::NoConvergence(max_iter))
}

fn riccati_step(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    q: &DMatrix<f64>,
    r: &DMatrix<f64>,
    p: &DMatrix<f64>,
) -> Result<DMatrix<f64>, DareError> {
    let bt_p = b.transpose() * p;
    let s = r + &bt_p * b;
    let k = s.lu().solve(&(&bt_p * a)).ok_or(DareError::Singular)?;
    let at_p = a.transpose() * p;
    Ok(symmetrise(&(&at_p * a - &at_p * b * k + q)))
}

/// Relative residual `||RHS(P) - P||_F / (1 + ||P||_F)` of the DARE.
#[must_use]
pub fn dare_residual(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    q: &DMatrix<f64>,
    r: &DMatrix<f64>,
    p: &DMatrix<f64>,
) -> f64 {
    match riccati_step(a, b, q, r, p) {
        Ok(rhs) => (rhs - p).norm() / (1.0 + p.norm()),
        Err(_) => f64::INFINITY,
    }
}

/// LQR gain `K = (R + B^T P B)^-1 B^T P A` for the control law `u = -K x`.
///
/// # Errors
/// [`DareError::Singular`] if `R + B^T P B` is singular.
pub fn lqr_gain(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    r: &DMatrix<f64>,
    p: &DMatrix<f64>,
) -> Result<DMatrix<f64>, DareError> {
    let bt_p = b.transpose() * p;
    (r + &bt_p * b)
        .lu()
        .solve(&(&bt_p * a))
        .ok_or(DareError::Singular)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double_integrator(dt: f64) -> (DMatrix<f64>, DMatrix<f64>) {
        (
            DMatrix::from_row_slice(2, 2, &[1.0, dt, 0.0, 1.0]),
            DMatrix::from_row_slice(2, 1, &[0.5 * dt * dt, dt]),
        )
    }

    #[test]
    fn doubling_agrees_with_value_iteration() {
        let (a, b) = double_integrator(0.1);
        let q = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![10.0, 1.0]));
        let r = DMatrix::from_element(1, 1, 0.5);
        let (p1, it1) = solve_dare(&a, &b, &q, &r, 1e-13, 100).unwrap();
        let (p2, it2) = solve_dare_iterative(&a, &b, &q, &r, 1e-14, 100_000).unwrap();
        assert!((&p1 - &p2).norm() < 1e-8 * p1.norm(), "{p1} vs {p2}");
        assert!(dare_residual(&a, &b, &q, &r, &p1) < 1e-13);
        assert!(it1 < 20 && it2 > it1, "doubling {it1}, iteration {it2}");
    }

    #[test]
    fn closed_loop_is_stable() {
        let (a, b) = double_integrator(0.05);
        let q = DMatrix::identity(2, 2);
        let r = DMatrix::from_element(1, 1, 1.0);
        let (p, _) = solve_dare(&a, &b, &q, &r, 1e-13, 100).unwrap();
        let k = lqr_gain(&a, &b, &r, &p).unwrap();
        let acl = &a - &b * k;
        let eig = acl.complex_eigenvalues();
        assert!(eig.iter().all(|z| z.norm() < 1.0));
    }

    #[test]
    fn rejects_bad_dimensions() {
        let a = DMatrix::identity(2, 2);
        let b = DMatrix::zeros(3, 1);
        let one = DMatrix::identity(1, 1);
        assert_eq!(
            solve_dare(&a, &b, &a, &one, 1e-12, 10).unwrap_err(),
            DareError::Dimensions
        );
    }
}
