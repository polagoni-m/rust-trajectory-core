//! Classical fourth-order Runge-Kutta integration and the exact Jacobian of
//! the zero-order-hold RK4 map, used as the discrete-time model by the
//! controllers.

use crate::model::{InputVec, MatA, MatB, StateVec, TractorTrailer};

/// One RK4 step of a time-varying system `x' = f(t, x)`.
///
/// ```
/// use trajcore_dyn::integrate::rk4;
/// use trajcore_dyn::model::StateVec;
///
/// // x' = x from x = 1: e after 100 steps of 0.01 (global error ~ h^4).
/// let mut x = StateVec::from([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
/// for k in 0..100 {
///     x = rk4(|_, s| *s * 1.0, f64::from(k) * 0.01, &x, 0.01);
/// }
/// assert!((x[0] - 1f64.exp()).abs() < 1e-9);
/// ```
#[must_use]
pub fn rk4<F: Fn(f64, &StateVec) -> StateVec>(f: F, t: f64, x: &StateVec, h: f64) -> StateVec {
    let k1 = f(t, x);
    let k2 = f(t + 0.5 * h, &(x + k1 * (0.5 * h)));
    let k3 = f(t + 0.5 * h, &(x + k2 * (0.5 * h)));
    let k4 = f(t + h, &(x + k3 * h));
    x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6.0)
}

/// One RK4 step of the vehicle with the input held constant.
#[must_use]
pub fn step(model: &TractorTrailer, x: &StateVec, u: &InputVec, h: f64) -> StateVec {
    rk4(|_, s| model.f(s, u), 0.0, x, h)
}

/// The discrete map `x+ = Phi(x, u)` of `substeps` RK4 steps of length `h`
/// with zero-order hold on `u`, together with its exact Jacobians
/// `(dPhi/dx, dPhi/du)` obtained by differentiating the RK4 stages with the
/// analytic continuous-time Jacobians (chain rule, no finite differences).
#[must_use]
pub fn discretize(
    model: &TractorTrailer,
    x: &StateVec,
    u: &InputVec,
    h: f64,
    substeps: usize,
) -> (StateVec, MatA, MatB) {
    let mut xs = *x;
    let mut ax = MatA::identity();
    let mut bx = MatB::zeros();
    let eye = MatA::identity();
    for _ in 0..substeps {
        let k1 = model.f(&xs, u);
        let (a1, b1) = model.jacobians(&xs, u);
        let x2 = xs + k1 * (0.5 * h);
        let k2 = model.f(&x2, u);
        let (a2, b2) = model.jacobians(&x2, u);
        let x3 = xs + k2 * (0.5 * h);
        let k3 = model.f(&x3, u);
        let (a3, b3) = model.jacobians(&x3, u);
        let x4 = xs + k3 * h;
        let k4 = model.f(&x4, u);
        let (a4, b4) = model.jacobians(&x4, u);

        // Stage sensitivities with respect to the step's initial state ...
        let dk1x = a1;
        let dk2x = a2 * (eye + dk1x * (0.5 * h));
        let dk3x = a3 * (eye + dk2x * (0.5 * h));
        let dk4x = a4 * (eye + dk3x * h);
        // ... and to the held input.
        let dk1u = b1;
        let dk2u = a2 * dk1u * (0.5 * h) + b2;
        let dk3u = a3 * dk2u * (0.5 * h) + b3;
        let dk4u = a4 * dk3u * h + b4;

        let sx = eye + (dk1x + dk2x * 2.0 + dk3x * 2.0 + dk4x) * (h / 6.0);
        let su = (dk1u + dk2u * 2.0 + dk3u * 2.0 + dk4u) * (h / 6.0);
        // Chain through the previous sub-steps.
        bx = sx * bx + su;
        ax = sx * ax;
        xs += (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6.0);
    }
    (xs, ax, bx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NU, NX};

    #[test]
    fn discrete_jacobians_match_finite_differences() {
        let m = TractorTrailer::default();
        let x = StateVec::from([1.0, 2.0, 0.4, 0.1, 5.0, 0.15]);
        let u = InputVec::new(3000.0, 0.1);
        let (xn, a, b) = discretize(&m, &x, &u, 0.01, 5);
        let mut xr = x;
        for _ in 0..5 {
            xr = step(&m, &xr, &u, 0.01);
        }
        assert!((xn - xr).norm() < 1e-14);
        for j in 0..NX {
            let e = 1e-6;
            let (mut xp, mut xm) = (x, x);
            xp[j] += e;
            xm[j] -= e;
            let col = (discretize(&m, &xp, &u, 0.01, 5).0 - discretize(&m, &xm, &u, 0.01, 5).0)
                / (2.0 * e);
            for i in 0..NX {
                assert!((col[i] - a[(i, j)]).abs() < 1e-7 * (1.0 + a[(i, j)].abs()));
            }
        }
        for j in 0..NU {
            let e = if j == 0 { 1e-2 } else { 1e-6 };
            let (mut up, mut um) = (u, u);
            up[j] += e;
            um[j] -= e;
            let col = (discretize(&m, &x, &up, 0.01, 5).0 - discretize(&m, &x, &um, 0.01, 5).0)
                / (2.0 * e);
            for i in 0..NX {
                assert!((col[i] - b[(i, j)]).abs() < 1e-7 * (1.0 + b[(i, j)].abs()));
            }
        }
    }
}
