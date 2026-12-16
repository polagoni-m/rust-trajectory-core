//! Shared pieces of the tracking controllers: weights, actuator limits, the
//! linearisation of the discrete model along the reference, and the
//! [`Controller`] trait used by the closed-loop simulation.

use nalgebra::{SMatrix, SVector};

use crate::integrate::discretize;
use crate::model::{InputVec, MatA, MatB, NU, NX, StateVec, TractorTrailer};
use crate::reference::Reference;

/// Quadratic tracking weights on the state and input errors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weights {
    /// State error weight (diagonal).
    pub q: SVector<f64, NX>,
    /// Input error weight (diagonal).
    pub r: SVector<f64, NU>,
}

impl Default for Weights {
    /// Bryson's rule: one over the square of the acceptable error, with
    /// 0.25 m on position, 0.05 rad on tractor heading, 0.1 rad on trailer
    /// heading, 0.5 m/s on speed, 0.1 rad on steering, 5 kN on force and
    /// 0.1 rad/s on steering rate.
    fn default() -> Self {
        let inv2 = |e: f64| 1.0 / (e * e);
        Self {
            q: SVector::<f64, NX>::from([
                inv2(0.25),
                inv2(0.25),
                inv2(0.05),
                inv2(0.1),
                inv2(0.5),
                inv2(0.1),
            ]),
            r: SVector::<f64, NU>::from([inv2(5000.0), inv2(0.1)]),
        }
    }
}

/// Actuator limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// Drive/brake force bound `|F| <= f_max` [N].
    pub f_max: f64,
    /// Steering-rate bound `|omega| <= omega_max` [rad/s].
    pub omega_max: f64,
    /// Steering-angle bound `|delta| <= delta_max` [rad].
    pub delta_max: f64,
    /// Force slew-rate bound `|F_k - F_{k-1}| <= f_rate_max dt` [N/s].
    pub f_rate_max: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            f_max: 15_000.0,
            omega_max: 0.25,
            delta_max: 0.55,
            f_rate_max: 10_000.0,
        }
    }
}

/// Discrete model linearised about one reference sample:
/// `e_{k+1} = A e_k + B du_k + c`, where `c = Phi(x_ref_k, u_ref_k) - x_ref_{k+1}`
/// is the one-step defect of the reference under the discrete model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearPoint {
    /// `dPhi/dx` at the reference.
    pub a: MatA,
    /// `dPhi/du` at the reference.
    pub b: MatB,
    /// Reference defect.
    pub c: StateVec,
}

/// Linearises the zero-order-hold RK4 model (`substeps` steps of
/// `dt / substeps`) about every reference sample.
#[must_use]
pub fn linearize_along(
    model: &TractorTrailer,
    reference: &Reference,
    substeps: usize,
) -> Vec<LinearPoint> {
    let h = reference.dt / substeps as f64;
    (0..reference.len())
        .map(|k| {
            let (xn, a, b) = discretize(model, &reference.x[k], &reference.u[k], h, substeps);
            let c = if k + 1 < reference.len() {
                xn - reference.x[k + 1]
            } else {
                StateVec::zeros()
            };
            LinearPoint { a, b, c }
        })
        .collect()
}

/// A controller's output for one sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Command {
    /// Commanded input (before actuator saturation).
    pub u: InputVec,
    /// False if the optimiser did not report success (the command is then a
    /// fallback).
    pub ok: bool,
}

/// A tracking controller evaluated once per reference sample.
pub trait Controller {
    /// Short name for reports.
    fn name(&self) -> &'static str;
    /// Command at reference index `k` for measured state `x`; `u_prev` is the
    /// input applied in the previous sample.
    fn command(&mut self, k: usize, x: &StateVec, u_prev: &InputVec) -> Command;
}

/// Diagonal matrix from a vector.
#[must_use]
pub fn diag<const N: usize>(v: &SVector<f64, N>) -> SMatrix<f64, N, N> {
    SMatrix::<f64, N, N>::from_diagonal(v)
}
