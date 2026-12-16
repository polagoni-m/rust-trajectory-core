//! The structured-doubling DARE solver against `SciPy`'s
//! `solve_discrete_are` (vectors from `tools/dare_vectors.py`).

#![allow(clippy::many_single_char_names)]

mod common;

use nalgebra::{DMatrix, DVector};
use trajcore_dyn::dare::{dare_residual, lqr_gain, solve_dare, solve_dare_iterative};

const N: usize = 4;
const M: usize = 2;

#[test]
fn doubling_matches_scipy() {
    let (_, rows) = common::read_csv("dare_vectors.csv");
    assert_eq!(rows.len(), 12);
    let mut worst = 0.0_f64;
    for row in &rows {
        let (rest, tail) = row.split_at(N * N);
        let a = DMatrix::from_row_slice(N, N, rest);
        let (rest, tail) = tail.split_at(N * M);
        let b = DMatrix::from_row_slice(N, M, rest);
        let (rest, tail) = tail.split_at(N);
        let q = DMatrix::from_diagonal(&DVector::from_row_slice(rest));
        let (rest, tail) = tail.split_at(M);
        let r = DMatrix::from_diagonal(&DVector::from_row_slice(rest));
        let p_ref = DMatrix::from_row_slice(N, N, tail);
        let (p, iters) = solve_dare(&a, &b, &q, &r, 1e-13, 100).expect("SDA converges");
        let rel = (&p - &p_ref).norm() / p_ref.norm();
        worst = worst.max(rel);
        assert!(iters <= 30, "{iters} doublings");
        assert!(dare_residual(&a, &b, &q, &r, &p) < 1e-12);
        // The plain recursion converges to the same matrix, only slower.
        let (p_it, _) =
            solve_dare_iterative(&a, &b, &q, &r, 1e-14, 1_000_000).expect("iteration converges");
        assert!((&p - &p_it).norm() < 1e-8 * p.norm());
        // Stabilising: closed-loop spectral radius below one.
        let k = lqr_gain(&a, &b, &r, &p).unwrap();
        let rho = (&a - &b * k)
            .complex_eigenvalues()
            .iter()
            .map(|z| z.norm())
            .fold(0.0, f64::max);
        assert!(rho < 1.0, "closed-loop spectral radius {rho}");
    }
    println!("max relative difference to SciPy: {worst:.2e}");
    assert!(worst < 1e-9);
}
