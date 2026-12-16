//! The Rust model against test vectors from `tools/eom_sympy.py`.
//!
//! The vectors come from an independent derivation: Lagrange's equations in
//! maximal coordinates with multipliers (for `f`) and the symbolic Jacobian
//! of the projected equations (for `df/dx`, `df/du`), over 48 random states,
//! inputs and parameter sets (each parameter scaled by 0.7 to 1.3).

#![allow(clippy::many_single_char_names)]

mod common;

use trajcore_dyn::model::{InputVec, NU, NX, Params, StateVec, TractorTrailer};

#[test]
fn dynamics_and_jacobians_match_sympy() {
    let (header, rows) = common::read_csv("eom_vectors.csv");
    assert_eq!(header.len(), 9 + NX + NU + NX + NX * NX + NX * NU);
    assert!(rows.len() >= 40, "only {} vectors", rows.len());
    let (mut worst_f, mut worst_a, mut worst_b) = (0.0_f64, 0.0_f64, 0.0_f64);
    for row in &rows {
        let p = Params::from_array(row[0..9].try_into().unwrap());
        let x = StateVec::from_column_slice(&row[9..15]);
        let u = InputVec::from_column_slice(&row[15..17]);
        let f_ref = &row[17..23];
        let a_ref = &row[23..59];
        let b_ref = &row[59..71];
        let model = TractorTrailer::new(p);
        let f = model.f(&x, &u);
        let (a, b) = model.jacobians(&x, &u);
        for i in 0..NX {
            worst_f = worst_f.max((f[i] - f_ref[i]).abs() / (1.0 + f_ref[i].abs()));
            for j in 0..NX {
                let r = a_ref[i * NX + j];
                worst_a = worst_a.max((a[(i, j)] - r).abs() / (1.0 + r.abs()));
            }
            for j in 0..NU {
                // df/dF is ~1e-5: compare relative to the entry itself.
                let r = b_ref[i * NU + j];
                worst_b = worst_b.max((b[(i, j)] - r).abs() / (r.abs() + 1e-12));
            }
        }
    }
    println!("max rel diff: f {worst_f:.2e}, A {worst_a:.2e}, B {worst_b:.2e}");
    assert!(worst_f < 1e-10, "f differs by {worst_f:e}");
    assert!(worst_a < 1e-9, "A differs by {worst_a:e}");
    assert!(worst_b < 1e-9, "B differs by {worst_b:e}");
}
