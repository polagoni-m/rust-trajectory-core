//! Dynamically feasible references from a minimum-snap path.
//!
//! The tractor alone is a car-like system, which is differentially flat with
//! the rear-axle centre `p(t)` as flat output: heading, speed, curvature,
//! steering angle, steering rate and (through the speed equation) drive force
//! all follow algebraically from `p` and its first three derivatives. The
//! minimum-snap planner provides `p(t)` with continuous derivatives through
//! the sixth, so every reference input is continuous.
//!
//! The trailer heading is not taken from a flat output. It is obtained by
//! integrating the trailer kinematics `theta2' = v k2(phi, delta)` along the
//! tractor reference, which is asymptotically stable when driving forwards.
//! Because the drive force is then computed from the full model at that
//! state, the reference satisfies the full equations of motion (up to the
//! RK4 error of the trailer integration).
//!
//! The planner starts and ends at rest, where heading and curvature are
//! undefined (curvature grows like `1/t^3` near a rest point), so the
//! reference is the window in which the planned speed is at least `v_min`.

use trajcore::PolynomialTrajectory;

use crate::integrate::rk4;
use crate::model::{InputVec, StateVec, TractorTrailer, idx};

/// Flat quantities of the tractor at one instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlatPoint {
    /// Position of the rear-axle centre [m].
    pub x: f64,
    /// Position of the rear-axle centre [m].
    pub y: f64,
    /// Heading `atan2(y', x')` [rad], in `(-pi, pi]`.
    pub theta: f64,
    /// Speed [m/s].
    pub v: f64,
    /// Tangential acceleration [m/s^2].
    pub vdot: f64,
    /// Steering angle [rad].
    pub delta: f64,
    /// Steering rate [rad/s].
    pub omega: f64,
}

/// Evaluates the flat map of the tractor at time `t` of the planned path.
#[must_use]
pub fn flat_point(traj: &PolynomialTrajectory, wheelbase: f64, t: f64) -> FlatPoint {
    let p = traj.position(t);
    let d1 = traj.derivative(t, 1);
    let d2 = traj.derivative(t, 2);
    let d3 = traj.derivative(t, 3);
    let (vx, vy) = (d1.x, d1.y);
    let v = vx.hypot(vy);
    let cross = vx * d2.y - vy * d2.x;
    let dot = vx * d2.x + vy * d2.y;
    let kappa = cross / (v * v * v);
    // d/dt (cross / v^3) with cross' = x' y''' - y' x''' and v' = dot / v.
    let kappa_dot = (vx * d3.y - vy * d3.x) / (v * v * v) - 3.0 * kappa * dot / (v * v);
    let lk = wheelbase * kappa;
    FlatPoint {
        x: p.x,
        y: p.y,
        theta: vy.atan2(vx),
        v,
        vdot: dot / v,
        delta: lk.atan(),
        omega: wheelbase * kappa_dot / (1.0 + lk * lk),
    }
}

/// A sampled state and input reference.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    /// Sample period [s].
    pub dt: f64,
    /// Time stamps [s] (time of the planned path).
    pub t: Vec<f64>,
    /// Reference states.
    pub x: Vec<StateVec>,
    /// Reference inputs (held over each sample period).
    pub u: Vec<InputVec>,
}

impl Reference {
    /// Number of samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.t.len()
    }

    /// True when there are no samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }
}

/// Errors from reference construction.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ReferenceError {
    /// The planned speed never reaches the requested minimum.
    #[error("planned speed never reaches {0} m/s")]
    TooSlow(f64),
    /// The window is shorter than one sample.
    #[error("reference window shorter than one sample")]
    TooShort,
}

/// First and last time at which the planned speed is at least `v_min`,
/// found on a 1 ms grid.
///
/// # Errors
/// [`ReferenceError::TooSlow`] if the speed never reaches `v_min`.
pub fn speed_window(traj: &PolynomialTrajectory, v_min: f64) -> Result<(f64, f64), ReferenceError> {
    // Durations are positive and finite (the planner validates them).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (traj.duration() / 1e-3).ceil() as usize;
    let speed = |k: usize| {
        let t = (k as f64 * 1e-3).min(traj.duration());
        let d = traj.derivative(t, 1);
        (t, d.x.hypot(d.y))
    };
    let first = (0..=n).map(speed).find(|&(_, v)| v >= v_min);
    let last = (0..=n).rev().map(speed).find(|&(_, v)| v >= v_min);
    match (first, last) {
        (Some((a, _)), Some((b, _))) if b > a => Ok((a, b)),
        _ => Err(ReferenceError::TooSlow(v_min)),
    }
}

/// Builds the reference on `[t0, t1]` with sample period `dt`.
///
/// The tractor states and inputs come from the flat map; the trailer heading
/// starts aligned with the tractor (`phi = 0`) and is integrated with RK4 at
/// `dt / substeps`; the drive force comes from the model's speed equation.
///
/// # Errors
/// [`ReferenceError::TooShort`] when the window holds fewer than two samples.
pub fn build(
    traj: &PolynomialTrajectory,
    model: &TractorTrailer,
    t0: f64,
    t1: f64,
    dt: f64,
    substeps: usize,
) -> Result<Reference, ReferenceError> {
    if !(t1 - t0 >= dt && dt > 0.0) {
        return Err(ReferenceError::TooShort);
    }
    // Checked above: the ratio is at least one and finite.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = ((t1 - t0) / dt).floor() as usize + 1;
    if n < 2 {
        return Err(ReferenceError::TooShort);
    }
    let l1 = model.params.l1;
    let p = model.params;
    let mut out = Reference {
        dt,
        t: Vec::with_capacity(n),
        x: Vec::with_capacity(n),
        u: Vec::with_capacity(n),
    };
    // Unwrap the tractor heading against the previous sample.
    let unwrap = |prev: f64, a: f64| prev + crate::wrap(a - prev);
    let fp0 = flat_point(traj, l1, t0);
    let mut theta_prev = fp0.theta;
    let mut theta2 = fp0.theta;
    let h = dt / substeps as f64;
    for k in 0..n {
        let t = t0 + k as f64 * dt;
        let fp = flat_point(traj, l1, t);
        let theta1 = unwrap(theta_prev, fp.theta);
        theta_prev = theta1;
        let x = StateVec::from([fp.x, fp.y, theta1, theta2, fp.v, fp.delta]);
        let force = model.drive_force(&x, fp.vdot, fp.omega);
        out.t.push(t);
        out.x.push(x);
        out.u.push(InputVec::new(force, fp.omega));
        // Advance the trailer heading to the next sample. The scalar ODE is
        // embedded in a state vector so the shared RK4 can be used.
        for s in 0..substeps {
            let ts = t + s as f64 * h;
            let state = StateVec::from([theta2, 0.0, 0.0, 0.0, 0.0, 0.0]);
            let next = rk4(
                |tt, z| {
                    let f = flat_point(traj, l1, tt);
                    let th1 = unwrap(theta1, f.theta);
                    let tm = crate::model::Terms::new(&p, th1 - z[0], f.delta);
                    StateVec::from([f.v * tm.k2, 0.0, 0.0, 0.0, 0.0, 0.0])
                },
                ts,
                &state,
                h,
            );
            theta2 = next[0];
        }
    }
    debug_assert!(out.x.iter().all(|x| x[idx::V] > 0.0));
    Ok(out)
}
