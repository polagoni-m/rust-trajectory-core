//! Tractor-semitrailer equations of motion with ideal no-slip axles.
//!
//! Generalised coordinates `q = (x, y, theta1, theta2)`: the tractor
//! rear-axle centre, the tractor heading and the trailer heading. Three
//! no-lateral-slip constraints (tractor rear axle, steered front axle,
//! trailer axle) leave one velocity degree of freedom, the rear-axle speed
//! `v`, so `q' = S(q, delta) v` with
//!
//! ```text
//!   S = (cos theta1, sin theta1, k1, k2),
//!   k1 = tan(delta) / L1,
//!   k2 = (sin phi + h k1 cos phi) / L2,        phi = theta1 - theta2.
//! ```
//!
//! Projecting Lagrange's equations onto the null space of the constraints
//! (equivalently, power balance, since ideal rolling constraints do no work)
//! gives the single dynamic equation
//!
//! ```text
//!   m(phi, delta) v' = F - 1/2 v (dm/dphi phi' + dm/ddelta delta'),
//!   m = m1 + J1 k1^2 + m2 g^2 + J2 k2^2,   g = cos phi - h k1 sin phi,
//! ```
//!
//! where `m` is the effective mass seen at the drive axle. The full
//! derivation is in `docs/eom.md`, and `tools/eom_sympy.py` re-derives it from
//! the Lagrangian with multipliers and writes the test vectors used in
//! `tests/eom_vectors.rs`.
//!
//! The state is `x = (x, y, theta1, theta2, v, delta)` and the input is
//! `u = (F, omega)`: the longitudinal drive force at the tractor rear axle
//! and the steering rate. Angles are not wrapped, so they stay continuous
//! along a path.

use nalgebra::{SMatrix, SVector, Vector2};

/// Number of states.
pub const NX: usize = 6;
/// Number of inputs.
pub const NU: usize = 2;

/// State vector `(x, y, theta1, theta2, v, delta)`.
pub type StateVec = SVector<f64, NX>;
/// Input vector `(F, omega)`.
pub type InputVec = SVector<f64, NU>;
/// State Jacobian `df/dx`.
pub type MatA = SMatrix<f64, NX, NX>;
/// Input Jacobian `df/du`.
pub type MatB = SMatrix<f64, NX, NU>;

/// Indices into [`StateVec`] and [`InputVec`].
pub mod idx {
    /// Tractor rear-axle x [m].
    pub const X: usize = 0;
    /// Tractor rear-axle y [m].
    pub const Y: usize = 1;
    /// Tractor heading [rad].
    pub const THETA1: usize = 2;
    /// Trailer heading [rad].
    pub const THETA2: usize = 3;
    /// Tractor rear-axle speed [m/s].
    pub const V: usize = 4;
    /// Front-wheel steering angle [rad].
    pub const DELTA: usize = 5;
    /// Drive force input [N].
    pub const F: usize = 0;
    /// Steering-rate input [rad/s].
    pub const OMEGA: usize = 1;
}

/// Physical parameters. Lengths in metres, masses in kg, inertias in kg m^2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Tractor mass.
    pub m1: f64,
    /// Tractor yaw inertia about its centre of mass.
    pub i1: f64,
    /// Tractor centre of mass ahead of the rear axle.
    pub b1: f64,
    /// Tractor wheelbase.
    pub l1: f64,
    /// Hitch (fifth wheel) ahead of the tractor rear axle; negative = behind.
    pub h: f64,
    /// Trailer mass.
    pub m2: f64,
    /// Trailer yaw inertia about its centre of mass.
    pub i2: f64,
    /// Hitch to trailer axle.
    pub l2: f64,
    /// Hitch to trailer centre of mass.
    pub d2: f64,
}

impl Default for Params {
    /// A loaded tractor-semitrailer (22 t in total); the same values as
    /// `NOMINAL` in `tools/eom_sympy.py`.
    fn default() -> Self {
        Self {
            m1: 7000.0,
            i1: 25000.0,
            b1: 1.2,
            l1: 3.8,
            h: 0.3,
            m2: 15000.0,
            i2: 200_000.0,
            l2: 8.0,
            d2: 4.5,
        }
    }
}

impl Params {
    /// Parameters in the order of `PARAM_NAMES` in `tools/eom_sympy.py`.
    #[must_use]
    pub fn from_array(a: [f64; 9]) -> Self {
        Self {
            m1: a[0],
            i1: a[1],
            b1: a[2],
            l1: a[3],
            h: a[4],
            m2: a[5],
            i2: a[6],
            l2: a[7],
            d2: a[8],
        }
    }

    /// Scales both masses and both yaw inertias by `s` (geometry unchanged).
    #[must_use]
    pub fn with_mass_scale(self, s: f64) -> Self {
        Self {
            m1: self.m1 * s,
            i1: self.i1 * s,
            m2: self.m2 * s,
            i2: self.i2 * s,
            ..self
        }
    }

    /// Tractor yaw inertia about the rear-axle centre, `I1 + m1 b1^2`.
    #[must_use]
    pub fn j1(&self) -> f64 {
        self.i1 + self.m1 * self.b1 * self.b1
    }

    /// Trailer yaw inertia about the trailer-axle centre, `I2 + m2 (L2 - d2)^2`.
    #[must_use]
    pub fn j2(&self) -> f64 {
        let r = self.l2 - self.d2;
        self.i2 + self.m2 * r * r
    }
}

/// The configuration-dependent terms of the reduced model and their first
/// and second partial derivatives in `phi` and `delta`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Terms {
    /// Tractor curvature `tan(delta) / L1`.
    pub k1: f64,
    /// `dk1/ddelta`.
    pub k1_d: f64,
    /// `d2k1/ddelta2`.
    pub k1_dd: f64,
    /// Trailer yaw rate per unit speed, `theta2' / v`.
    pub k2: f64,
    /// `dk2/dphi`.
    pub k2_p: f64,
    /// `dk2/ddelta`.
    pub k2_d: f64,
    /// Longitudinal hitch speed in the trailer frame per unit `v`.
    pub g: f64,
    /// Effective mass `m(phi, delta)` [kg].
    pub m: f64,
    /// `dm/dphi`.
    pub m_p: f64,
    /// `dm/ddelta`.
    pub m_d: f64,
    /// `d2m/dphi2`.
    pub m_pp: f64,
    /// `d2m/dphi ddelta`.
    pub m_pd: f64,
    /// `d2m/ddelta2`.
    pub m_dd: f64,
}

impl Terms {
    /// Evaluates every term at articulation angle `phi` and steering `delta`.
    #[must_use]
    pub fn new(p: &Params, phi: f64, delta: f64) -> Self {
        let (sp, cp) = phi.sin_cos();
        let t = delta.tan();
        let sec2 = 1.0 + t * t;
        let k1 = t / p.l1;
        let k1_d = sec2 / p.l1;
        let k1_dd = 2.0 * t * sec2 / p.l1;
        let h = p.h;
        let l2 = p.l2;

        let k2 = (sp + h * k1 * cp) / l2;
        let g = cp - h * k1 * sp;
        // First derivatives.
        let k2_p = g / l2;
        let k2_d = h * k1_d * cp / l2;
        let g_p = -l2 * k2;
        let g_d = -h * k1_d * sp;
        // Second derivatives.
        let k2_pp = -k2;
        let k2_pd = g_d / l2;
        let k2_dd = h * k1_dd * cp / l2;
        let g_pp = -g;
        let g_pd = -l2 * k2_d;
        let g_dd = -h * k1_dd * sp;

        let (m1, m2, j1, j2) = (p.m1, p.m2, p.j1(), p.j2());
        let m = m1 + j1 * k1 * k1 + m2 * g * g + j2 * k2 * k2;
        let m_p = 2.0 * (m2 * g * g_p + j2 * k2 * k2_p);
        let m_d = 2.0 * (j1 * k1 * k1_d + m2 * g * g_d + j2 * k2 * k2_d);
        let m_pp = 2.0 * (m2 * (g_p * g_p + g * g_pp) + j2 * (k2_p * k2_p + k2 * k2_pp));
        let m_pd = 2.0 * (m2 * (g_d * g_p + g * g_pd) + j2 * (k2_d * k2_p + k2 * k2_pd));
        let m_dd = 2.0
            * (j1 * (k1_d * k1_d + k1 * k1_dd)
                + m2 * (g_d * g_d + g * g_dd)
                + j2 * (k2_d * k2_d + k2 * k2_dd));
        Self {
            k1,
            k1_d,
            k1_dd,
            k2,
            k2_p,
            k2_d,
            g,
            m,
            m_p,
            m_d,
            m_pp,
            m_pd,
            m_dd,
        }
    }
}

/// The vehicle model: parameters plus the state equation and its Jacobians.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TractorTrailer {
    /// Physical parameters.
    pub params: Params,
}

impl TractorTrailer {
    /// A model with the given parameters.
    #[must_use]
    pub const fn new(params: Params) -> Self {
        Self { params }
    }

    /// State derivative `x' = f(x, u)`.
    ///
    /// ```
    /// use trajcore_dyn::model::{InputVec, StateVec, TractorTrailer};
    ///
    /// // Straight ahead: F = m a with the total mass.
    /// let model = TractorTrailer::default();
    /// let x = StateVec::from([0.0, 0.0, 0.0, 0.0, 5.0, 0.0]);
    /// let xd = model.f(&x, &InputVec::new(2200.0, 0.0));
    /// assert!((xd[0] - 5.0).abs() < 1e-12);
    /// assert!((xd[4] - 0.1).abs() < 1e-12); // 2200 N / 22000 kg
    /// ```
    #[must_use]
    pub fn f(&self, x: &StateVec, u: &InputVec) -> StateVec {
        let (s1, c1) = x[idx::THETA1].sin_cos();
        let v = x[idx::V];
        let tm = Terms::new(&self.params, x[idx::THETA1] - x[idx::THETA2], x[idx::DELTA]);
        let om = u[idx::OMEGA];
        let n = u[idx::F] - 0.5 * v * v * tm.m_p * (tm.k1 - tm.k2) - 0.5 * v * tm.m_d * om;
        StateVec::from([v * c1, v * s1, v * tm.k1, v * tm.k2, n / tm.m, om])
    }

    /// Analytic Jacobians `(df/dx, df/du)`.
    #[must_use]
    pub fn jacobians(&self, x: &StateVec, u: &InputVec) -> (MatA, MatB) {
        let (s1, c1) = x[idx::THETA1].sin_cos();
        let v = x[idx::V];
        let om = u[idx::OMEGA];
        let tm = Terms::new(&self.params, x[idx::THETA1] - x[idx::THETA2], x[idx::DELTA]);
        let dk = tm.k1 - tm.k2;
        let n = u[idx::F] - 0.5 * v * v * tm.m_p * dk - 0.5 * v * tm.m_d * om;
        let vd = n / tm.m;
        let n_p = -0.5 * v * v * (tm.m_pp * dk - tm.m_p * tm.k2_p) - 0.5 * v * om * tm.m_pd;
        let n_d =
            -0.5 * v * v * (tm.m_pd * dk + tm.m_p * (tm.k1_d - tm.k2_d)) - 0.5 * v * om * tm.m_dd;
        let n_v = -v * tm.m_p * dk - 0.5 * tm.m_d * om;
        let vd_p = (n_p - vd * tm.m_p) / tm.m;
        let vd_d = (n_d - vd * tm.m_d) / tm.m;

        let mut a = MatA::zeros();
        a[(idx::X, idx::THETA1)] = -v * s1;
        a[(idx::X, idx::V)] = c1;
        a[(idx::Y, idx::THETA1)] = v * c1;
        a[(idx::Y, idx::V)] = s1;
        a[(idx::THETA1, idx::V)] = tm.k1;
        a[(idx::THETA1, idx::DELTA)] = v * tm.k1_d;
        a[(idx::THETA2, idx::THETA1)] = v * tm.k2_p;
        a[(idx::THETA2, idx::THETA2)] = -v * tm.k2_p;
        a[(idx::THETA2, idx::V)] = tm.k2;
        a[(idx::THETA2, idx::DELTA)] = v * tm.k2_d;
        a[(idx::V, idx::THETA1)] = vd_p;
        a[(idx::V, idx::THETA2)] = -vd_p;
        a[(idx::V, idx::V)] = n_v / tm.m;
        a[(idx::V, idx::DELTA)] = vd_d;

        let mut b = MatB::zeros();
        b[(idx::V, idx::F)] = 1.0 / tm.m;
        b[(idx::V, idx::OMEGA)] = -0.5 * v * tm.m_d / tm.m;
        b[(idx::DELTA, idx::OMEGA)] = 1.0;
        (a, b)
    }

    /// Drive force that produces the acceleration `vdot` at state `x` with
    /// steering rate `omega` (inverse dynamics of the speed equation).
    #[must_use]
    pub fn drive_force(&self, x: &StateVec, vdot: f64, omega: f64) -> f64 {
        let v = x[idx::V];
        let tm = Terms::new(&self.params, x[idx::THETA1] - x[idx::THETA2], x[idx::DELTA]);
        tm.m * vdot + 0.5 * v * v * tm.m_p * (tm.k1 - tm.k2) + 0.5 * v * tm.m_d * omega
    }

    /// Kinetic energy `m(phi, delta) v^2 / 2` [J]. With `F = 0` it is
    /// conserved for any steering motion, because the no-slip constraint
    /// forces do no work.
    #[must_use]
    pub fn kinetic_energy(&self, x: &StateVec) -> f64 {
        let tm = Terms::new(&self.params, x[idx::THETA1] - x[idx::THETA2], x[idx::DELTA]);
        0.5 * tm.m * x[idx::V] * x[idx::V]
    }

    /// Centre of the trailer axle [m].
    #[must_use]
    pub fn trailer_axle(&self, x: &StateVec) -> Vector2<f64> {
        let p = &self.params;
        let (s1, c1) = x[idx::THETA1].sin_cos();
        let (s2, c2) = x[idx::THETA2].sin_cos();
        Vector2::new(
            x[idx::X] + p.h * c1 - p.l2 * c2,
            x[idx::Y] + p.h * s1 - p.l2 * s2,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (StateVec, InputVec) {
        (
            StateVec::from([3.0, -2.0, 0.7, 0.35, 4.2, 0.21]),
            InputVec::new(5300.0, -0.17),
        )
    }

    #[test]
    fn straight_line_is_point_mass() {
        let m = TractorTrailer::default();
        let x = StateVec::from([0.0, 0.0, 0.3, 0.3, 2.0, 0.0]);
        let t = Terms::new(&m.params, 0.0, 0.0);
        assert!((t.m - (m.params.m1 + m.params.m2)).abs() < 1e-9);
        let xd = m.f(&x, &InputVec::new(0.0, 0.0));
        assert!(xd[idx::V].abs() < 1e-15);
        assert!(xd[idx::THETA2].abs() < 1e-15);
    }

    #[test]
    fn trailer_aligns_when_driving_straight() {
        // phi' = -v sin(phi) / L2 for delta = 0: a positive hitch angle decays.
        let m = TractorTrailer::default();
        let x = StateVec::from([0.0, 0.0, 0.2, 0.0, 3.0, 0.0]);
        let xd = m.f(&x, &InputVec::zeros());
        let phidot = xd[idx::THETA1] - xd[idx::THETA2];
        assert!((phidot + 3.0 * 0.2_f64.sin() / 8.0).abs() < 1e-12);
    }

    #[test]
    fn jacobians_match_central_differences() {
        let m = TractorTrailer::default();
        let (x, u) = sample();
        let (a, b) = m.jacobians(&x, &u);
        for j in 0..NX {
            let e = 1e-6 * (1.0 + x[j].abs());
            let mut xp = x;
            let mut xm = x;
            xp[j] += e;
            xm[j] -= e;
            let col = (m.f(&xp, &u) - m.f(&xm, &u)) / (2.0 * e);
            for i in 0..NX {
                let tol = 1e-6 * (1.0 + a[(i, j)].abs());
                assert!(
                    (col[i] - a[(i, j)]).abs() < tol,
                    "A[{i},{j}]: fd {} vs {}",
                    col[i],
                    a[(i, j)]
                );
            }
        }
        for j in 0..NU {
            let e = 1e-6 * (1.0 + u[j].abs());
            let mut up = u;
            let mut um = u;
            up[j] += e;
            um[j] -= e;
            let col = (m.f(&x, &up) - m.f(&x, &um)) / (2.0 * e);
            for i in 0..NX {
                let tol = 1e-6 * (1.0 + b[(i, j)].abs());
                assert!((col[i] - b[(i, j)]).abs() < tol, "B[{i},{j}]");
            }
        }
    }

    #[test]
    fn power_balance_holds() {
        // d/dt (m v^2 / 2) = F v along any motion.
        let m = TractorTrailer::default();
        let (x, u) = sample();
        let xd = m.f(&x, &u);
        let e = 1e-6;
        let de = (m.kinetic_energy(&(x + xd * e)) - m.kinetic_energy(&(x - xd * e))) / (2.0 * e);
        assert!((de - u[idx::F] * x[idx::V]).abs() < 1e-5 * (1.0 + de.abs()));
    }

    #[test]
    fn drive_force_inverts_speed_equation() {
        let m = TractorTrailer::default();
        let (x, u) = sample();
        let vd = m.f(&x, &u)[idx::V];
        assert!((m.drive_force(&x, vd, u[idx::OMEGA]) - u[idx::F]).abs() < 1e-8);
    }
}
