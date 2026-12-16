//! # trajcore-dyn
//!
//! Dynamics and tracking control of an articulated vehicle (a
//! tractor-semitrailer), built on the `trajcore` minimum-snap planner.
//!
//! * [`model`]: equations of motion from Lagrange's equations with three
//!   no-slip constraints, reduced to one velocity degree of freedom, with
//!   analytic Jacobians. Derivation: `docs/eom.md`; symbolic cross-check:
//!   `tools/eom_sympy.py`.
//! * [`integrate`]: RK4 and the exact Jacobian of the discrete RK4 map.
//! * [`reference`]: a dynamically feasible reference from a minimum-snap path
//!   of the tractor rear axle (flat output of the tractor), with the trailer
//!   heading integrated along it.
//! * [`dare`]: discrete algebraic Riccati equation by structured doubling.
//! * [`lqr`]: gain-scheduled LQR along the reference.
//! * [`mpc`]: linear time-varying MPC as a sparse QP solved with Clarabel,
//!   with force, steering-rate, steering-angle and force-slew constraints.
//! * [`sim`]: closed-loop simulation with saturation, parameter mismatch and
//!   disturbances.
//! * [`scenario`]: the evaluation set-up used by the experiment binary.
//!
//! ```
//! use trajcore_dyn::integrate::step;
//! use trajcore_dyn::model::{InputVec, StateVec, TractorTrailer};
//!
//! // Coast with the steering swept: kinetic energy is conserved.
//! let model = TractorTrailer::default();
//! let mut x = StateVec::from([0.0, 0.0, 0.0, 0.0, 4.0, 0.0]);
//! let e0 = model.kinetic_energy(&x);
//! for _ in 0..200 {
//!     x = step(&model, &x, &InputVec::new(0.0, 0.1), 0.01);
//! }
//! assert!((model.kinetic_energy(&x) - e0).abs() < 1e-6 * e0);
//! ```

#![forbid(unsafe_code)]
// Variable names follow the maths in docs/eom.md (x, u, A, B, Q, R, P, K,
// k2_p / k2_d / m_pd, ...), which clippy's naming lints would otherwise flag.
#![allow(clippy::many_single_char_names, clippy::similar_names)]

pub mod control;
pub mod dare;
pub mod integrate;
pub mod lqr;
pub mod model;
pub mod mpc;
pub mod reference;
pub mod scenario;
pub mod sim;

use std::f64::consts::PI;

/// Wraps an angle to `(-pi, pi]`.
#[must_use]
pub fn wrap(a: f64) -> f64 {
    let w = (a + PI).rem_euclid(2.0 * PI) - PI;
    if w <= -PI { w + 2.0 * PI } else { w }
}
