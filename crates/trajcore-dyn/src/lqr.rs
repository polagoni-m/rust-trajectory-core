//! Gain-scheduled LQR tracking.
//!
//! At every reference sample the discrete model is linearised about the
//! reference state and input and frozen; the infinite-horizon DARE of that
//! frozen model gives the gain `K_k`. The control law is
//! `u = u_ref_k - K_k (x - x_ref_k)`. The schedule is computed once,
//! offline; online cost is one 2x6 matrix-vector product.

use nalgebra::{DMatrix, SMatrix};

use crate::control::{Command, Controller, LinearPoint, Weights, diag};
use crate::dare::{DareError, lqr_gain, solve_dare};
use crate::model::{InputVec, MatA, NU, NX, StateVec};
use crate::reference::Reference;

/// LQR gain `u = -K e`.
pub type Gain = SMatrix<f64, NU, NX>;

/// Gain-scheduled LQR along a reference.
#[derive(Debug, Clone)]
pub struct GainScheduledLqr {
    reference: Reference,
    gains: Vec<Gain>,
    costs: Vec<MatA>,
    /// Largest DARE relative residual over the schedule.
    pub max_residual: f64,
    /// Largest closed-loop spectral radius `rho(A_k - B_k K_k)` over the schedule.
    pub max_spectral_radius: f64,
}

impl GainScheduledLqr {
    /// Solves one DARE per reference sample.
    ///
    /// # Errors
    /// Any [`DareError`] from the per-sample Riccati solve.
    pub fn new(reference: &Reference, lin: &[LinearPoint], w: &Weights) -> Result<Self, DareError> {
        let q = DMatrix::from_iterator(NX, NX, diag(&w.q).iter().copied());
        let r = DMatrix::from_iterator(NU, NU, diag(&w.r).iter().copied());
        let mut gains = Vec::with_capacity(lin.len());
        let mut costs = Vec::with_capacity(lin.len());
        let mut max_residual = 0.0_f64;
        let mut max_rho = 0.0_f64;
        for lp in lin {
            let a = DMatrix::from_iterator(NX, NX, lp.a.iter().copied());
            let b = DMatrix::from_iterator(NX, NU, lp.b.iter().copied());
            let (p, _) = solve_dare(&a, &b, &q, &r, 1e-12, 200)?;
            max_residual = max_residual.max(crate::dare::dare_residual(&a, &b, &q, &r, &p));
            let k = lqr_gain(&a, &b, &r, &p)?;
            let acl = &a - &b * &k;
            let rho = acl
                .complex_eigenvalues()
                .iter()
                .map(|z| z.norm())
                .fold(0.0, f64::max);
            max_rho = max_rho.max(rho);
            gains.push(Gain::from_iterator(k.iter().copied()));
            costs.push(MatA::from_iterator(p.iter().copied()));
        }
        Ok(Self {
            reference: reference.clone(),
            gains,
            costs,
            max_residual,
            max_spectral_radius: max_rho,
        })
    }

    /// Gain at reference index `k`.
    #[must_use]
    pub fn gain(&self, k: usize) -> &Gain {
        &self.gains[k.min(self.gains.len() - 1)]
    }

    /// Riccati solution (cost-to-go) at reference index `k`.
    #[must_use]
    pub fn cost_to_go(&self, k: usize) -> &MatA {
        &self.costs[k.min(self.costs.len() - 1)]
    }
}

impl Controller for GainScheduledLqr {
    fn name(&self) -> &'static str {
        "LQR"
    }

    fn command(&mut self, k: usize, x: &StateVec, _u_prev: &InputVec) -> Command {
        let k = k.min(self.reference.len() - 1);
        let e = x - self.reference.x[k];
        Command {
            u: self.reference.u[k] - self.gain(k) * e,
            ok: true,
        }
    }
}
