//! Linear time-varying MPC solved as a sparse QP with Clarabel.
//!
//! At sample `i` with measured error `e_0 = x - x_ref_i`, the QP over the
//! input corrections `du_0..du_{N-1}` and predicted errors `e_1..e_N` is
//!
//! ```text
//!   min   sum_{k=1}^{N-1} e_k^T Q e_k + e_N^T P_N e_N + sum_{k=0}^{N-1} du_k^T R du_k
//!   s.t.  e_{k+1} = A_{i+k} e_k + B_{i+k} du_k + c_{i+k}           (LTV model)
//!         |F_ref + dF_k| <= F_max,  |omega_ref + domega_k| <= omega_max   (inputs)
//!         |delta_ref + e_k,delta| <= delta_max                        (steering angle)
//!         |F_k - F_{k-1}| <= F_rate_max dt,  F_{-1} = applied force   (force slew)
//! ```
//!
//! `A, B, c` come from the exact Jacobian of the RK4 map along the reference
//! (see [`crate::control::linearize_along`]), `Q, R` are the LQR weights and
//! `P_N` is the LQR cost-to-go at the end of the horizon. The force
//! correction is scaled by 1 kN inside the QP for conditioning.

use std::time::Instant;

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettings, DefaultSolver, IPSolver, SolverStatus, SupportedConeT::NonnegativeConeT,
    SupportedConeT::ZeroConeT,
};

use crate::control::{Command, Controller, Limits, LinearPoint, Weights};
use crate::lqr::GainScheduledLqr;
use crate::model::{InputVec, NU, NX, StateVec, idx};
use crate::reference::Reference;

/// Force scaling inside the QP [N per unit].
const F_SCALE: f64 = 1000.0;

/// Statistics of the last solve.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SolveInfo {
    /// Interior-point iterations.
    pub iterations: u32,
    /// Wall time of QP assembly and solve [s].
    pub wall_time: f64,
    /// True for `Solved` (or `AlmostSolved`).
    pub solved: bool,
}

/// Linear time-varying MPC.
#[derive(Debug, Clone)]
pub struct LtvMpc {
    reference: Reference,
    lin: Vec<LinearPoint>,
    weights: Weights,
    limits: Limits,
    horizon: usize,
    terminal: GainScheduledLqr,
    /// Statistics of the most recent solve.
    pub last: SolveInfo,
    /// Number of solves that did not succeed (LQR fallback used).
    pub failures: usize,
}

struct Triplets {
    i: Vec<usize>,
    j: Vec<usize>,
    v: Vec<f64>,
}

impl Triplets {
    fn new() -> Self {
        Self {
            i: Vec::new(),
            j: Vec::new(),
            v: Vec::new(),
        }
    }
    fn push(&mut self, i: usize, j: usize, v: f64) {
        if v != 0.0 {
            self.i.push(i);
            self.j.push(j);
            self.v.push(v);
        }
    }
    fn into_csc(self, m: usize, n: usize) -> CscMatrix<f64> {
        CscMatrix::new_from_triplets(m, n, self.i, self.j, self.v)
    }
}

impl LtvMpc {
    /// MPC with horizon `horizon` along `reference`. `terminal` supplies the
    /// terminal cost and the fallback command if a solve fails.
    #[must_use]
    pub fn new(
        reference: &Reference,
        lin: &[LinearPoint],
        weights: Weights,
        limits: Limits,
        horizon: usize,
        terminal: GainScheduledLqr,
    ) -> Self {
        Self {
            reference: reference.clone(),
            lin: lin.to_vec(),
            weights,
            limits,
            horizon,
            terminal,
            last: SolveInfo::default(),
            failures: 0,
        }
    }

    /// Horizon length in samples.
    #[must_use]
    pub const fn horizon(&self) -> usize {
        self.horizon
    }

    fn w_index(k: usize, j: usize) -> usize {
        NU * k + j
    }

    fn e_index(&self, k: usize, i: usize) -> usize {
        // e_k for k = 1..N.
        NU * self.horizon + NX * (k - 1) + i
    }

    /// Solves the QP at reference index `i0`. Returns the first input
    /// correction, or `None` if the solver did not converge.
    ///
    /// # Panics
    /// If `i0 + horizon` is past the end of the reference.
    // One linear pass that assembles cost, dynamics and each constraint
    // family in the order of the module docs; splitting it would scatter the
    // row bookkeeping.
    #[allow(clippy::too_many_lines)]
    pub fn solve(&mut self, i0: usize, x: &StateVec, u_prev: &InputVec) -> Option<InputVec> {
        let start = Instant::now();
        let n_h = self.horizon;
        assert!(
            i0 + n_h < self.reference.len(),
            "horizon runs past the reference"
        );
        let nvar = (NU + NX) * n_h;
        let e0 = x - self.reference.x[i0];
        let scale = [F_SCALE, 1.0];
        let dt = self.reference.dt;
        let lim = self.limits;

        // Cost: 1/2 z^T P z (upper triangle).
        let mut p = Triplets::new();
        for k in 0..n_h {
            for (j, s) in scale.iter().enumerate() {
                let c = Self::w_index(k, j);
                p.push(c, c, self.weights.r[j] * s * s);
            }
        }
        for k in 1..n_h {
            for i in 0..NX {
                let c = self.e_index(k, i);
                p.push(c, c, self.weights.q[i]);
            }
        }
        let pn = self.terminal.cost_to_go(i0 + n_h);
        for c in 0..NX {
            for r in 0..=c {
                p.push(self.e_index(n_h, r), self.e_index(n_h, c), pn[(r, c)]);
            }
        }
        let p = p.into_csc(nvar, nvar);
        let q = vec![0.0; nvar];

        // Constraints A z + s = b.
        let mut a = Triplets::new();
        let mut b = Vec::new();
        let mut row = 0;
        // Dynamics (zero cone).
        for k in 0..n_h {
            let lp = &self.lin[i0 + k];
            let mut rhs = lp.c;
            if k == 0 {
                rhs += lp.a * e0;
            }
            for i in 0..NX {
                a.push(row + i, self.e_index(k + 1, i), 1.0);
                if k >= 1 {
                    for j in 0..NX {
                        a.push(row + i, self.e_index(k, j), -lp.a[(i, j)]);
                    }
                }
                for (j, s) in scale.iter().enumerate() {
                    a.push(row + i, Self::w_index(k, j), -lp.b[(i, j)] * s);
                }
                b.push(rhs[i]);
            }
            row += NX;
        }
        let n_eq = row;
        // Inequalities (nonnegative cone): a^T z <= b.
        let mut ineq = |a: &mut Triplets, b: &mut Vec<f64>, entries: &[(usize, f64)], rhs: f64| {
            for &(c, v) in entries {
                a.push(row, c, v);
            }
            b.push(rhs);
            row += 1;
        };
        for k in 0..n_h {
            let ur = self.reference.u[i0 + k];
            let wf = Self::w_index(k, idx::F);
            let wo = Self::w_index(k, idx::OMEGA);
            ineq(&mut a, &mut b, &[(wf, F_SCALE)], lim.f_max - ur[idx::F]);
            ineq(&mut a, &mut b, &[(wf, -F_SCALE)], lim.f_max + ur[idx::F]);
            ineq(&mut a, &mut b, &[(wo, 1.0)], lim.omega_max - ur[idx::OMEGA]);
            ineq(
                &mut a,
                &mut b,
                &[(wo, -1.0)],
                lim.omega_max + ur[idx::OMEGA],
            );
            let df = lim.f_rate_max * dt;
            if k == 0 {
                let gap = u_prev[idx::F] - ur[idx::F];
                ineq(&mut a, &mut b, &[(wf, F_SCALE)], gap + df);
                ineq(&mut a, &mut b, &[(wf, -F_SCALE)], df - gap);
            } else {
                let prev = Self::w_index(k - 1, idx::F);
                let dref = ur[idx::F] - self.reference.u[i0 + k - 1][idx::F];
                ineq(
                    &mut a,
                    &mut b,
                    &[(wf, F_SCALE), (prev, -F_SCALE)],
                    df - dref,
                );
                ineq(
                    &mut a,
                    &mut b,
                    &[(wf, -F_SCALE), (prev, F_SCALE)],
                    df + dref,
                );
            }
            let dr = self.reference.x[i0 + k + 1][idx::DELTA];
            let ed = self.e_index(k + 1, idx::DELTA);
            ineq(&mut a, &mut b, &[(ed, 1.0)], lim.delta_max - dr);
            ineq(&mut a, &mut b, &[(ed, -1.0)], lim.delta_max + dr);
        }
        let n_ineq = row - n_eq;
        let a = a.into_csc(row, nvar);
        let cones = [ZeroConeT(n_eq), NonnegativeConeT(n_ineq)];
        let settings = DefaultSettings {
            verbose: false,
            ..DefaultSettings::default()
        };
        let result = DefaultSolver::new(&p, &q, &a, &b, &cones, settings)
            .ok()
            .and_then(|mut solver| {
                solver.solve();
                let ok = matches!(
                    solver.solution.status,
                    SolverStatus::Solved | SolverStatus::AlmostSolved
                );
                self.last.iterations = solver.solution.iterations;
                ok.then(|| {
                    InputVec::new(
                        solver.solution.x[Self::w_index(0, idx::F)] * F_SCALE,
                        solver.solution.x[Self::w_index(0, idx::OMEGA)],
                    )
                })
            });
        self.last.wall_time = start.elapsed().as_secs_f64();
        self.last.solved = result.is_some();
        result
    }
}

impl Controller for LtvMpc {
    fn name(&self) -> &'static str {
        "MPC"
    }

    fn command(&mut self, k: usize, x: &StateVec, u_prev: &InputVec) -> Command {
        if let Some(du) = self.solve(k, x, u_prev) {
            Command {
                u: self.reference.u[k] + du,
                ok: true,
            }
        } else {
            self.failures += 1;
            let mut c = self.terminal.command(k, x, u_prev);
            c.ok = false;
            c
        }
    }
}
