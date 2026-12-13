//! Minimum-derivative piecewise-polynomial trajectories through waypoints.
//!
//! Each of the `m` segments is a polynomial of degree `2r - 1` per axis in
//! normalised time `tau = (t - t_i) / T_i`. The coefficients minimise
//!
//! ```text
//!   J = sum_i integral_0^{T_i} || d^r p_i / dt^r ||^2 dt
//!     = sum_i T_i^(1 - 2r) c_i^T Q_hat c_i
//! ```
//!
//! subject to linear equality constraints `A c = b`:
//!
//! * the first segment starts at waypoint 0 at rest (derivatives `1..r-1` zero),
//! * the last segment ends at the last waypoint at rest,
//! * every interior waypoint is hit by both adjacent segments, and
//! * derivatives `1..r-1` match across interior waypoints.
//!
//! The equality-constrained QP is solved in closed form through its KKT system
//!
//! ```text
//!   [ H  A^T ] [ c      ]   [ 0 ]
//!   [ A  0   ] [ lambda ] = [ b ]
//! ```
//!
//! (Mellinger & Kumar, 2011). The minimiser is automatically `C^(2r-2)` at the
//! interior waypoints, so a minimum-snap trajectory (`r = 4`) is continuous up
//! to and including the 6th derivative.
//!
//! This is a port of the C++17 implementation in `px4-offboard-autonomy`
//! (`trajectory.cpp`); the KKT assembly and the time rescaling loop follow it
//! line for line so the two can be compared numerically (see
//! `tests/golden.rs`). One deliberate difference: the C++ code rejects the
//! system when an LU pivot is tiny relative to the largest one, which turns
//! away many well-posed `r = 5` problems; the port instead checks the
//! residual of the solution by default ([`SingularityCheck::Residual`]).
//! [`SingularityCheck::Pivots`] restores the C++ behaviour.

use nalgebra::{DMatrix, Vector3};

use crate::error::{Error, Result};
use crate::poly::{basis_row, cost_hessian, falling_factorial, powi};
use crate::time_alloc::{TimeAllocator, TrapezoidalAllocator, segment_lengths};

/// Smallest supported minimised derivative order (minimum acceleration).
pub const MIN_ORDER: usize = 2;
/// Largest supported minimised derivative order (minimum crackle).
pub const MAX_ORDER: usize = 5;
/// Minimum snap.
pub const MIN_SNAP: usize = 4;
/// Minimum jerk.
pub const MIN_JERK: usize = 3;

/// Samples per segment used to estimate peak speed and acceleration.
pub const PEAK_SAMPLES_PER_SEGMENT: usize = 200;

/// Kinematic limits used for time allocation and rescaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// Bound on the 3D speed [m/s].
    pub max_velocity: f64,
    /// Bound on the 3D acceleration norm [m/s^2].
    pub max_acceleration: f64,
    /// Fraction of the limits targeted after time scaling, in `(0, 1]`.
    pub limit_utilisation: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_velocity: 2.0,
            max_acceleration: 2.0,
            limit_utilisation: 0.95,
        }
    }
}

impl Limits {
    /// Checks that all limits are positive and the utilisation is in `(0, 1]`.
    ///
    /// # Errors
    /// [`Error::InvalidLimits`].
    pub fn validate(&self) -> Result<()> {
        let ok = self.max_velocity > 0.0
            && self.max_acceleration > 0.0
            && self.limit_utilisation > 0.0
            && self.limit_utilisation <= 1.0
            && self.max_velocity.is_finite()
            && self.max_acceleration.is_finite();
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidLimits(
                "velocity and acceleration must be positive and finite, utilisation in (0, 1]",
            ))
        }
    }
}

/// Linear solver used for the KKT system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KktSolver {
    /// LU with full pivoting (what the C++ reference uses via Eigen).
    #[default]
    FullPivLu,
    /// LU with partial (row) pivoting: the solve alone was 1.8-3.8x faster
    /// than full pivoting in `results/bench_generation.csv`, and the two agree
    /// within the property-test tolerance.
    PartialPivLu,
}

/// How a numerically singular KKT system is detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SingularityCheck {
    /// Accept the solution if it satisfies the KKT system to a relative
    /// residual of `1e-9`. Default. A small residual guarantees that the
    /// constraints hold and the cost is optimal to rounding; it does not
    /// bound the distance to the exact minimiser when the problem itself is
    /// ill-conditioned (minimum crackle with segment durations spanning 50:1
    /// was off by up to 0.63 m in `results/singularity_accuracy.csv`).
    #[default]
    Residual,
    /// Eigen-style rank test on the LU pivots: a pivot below
    /// `eps * n * max|pivot|` counts as zero. This is what the C++ reference
    /// does (`FullPivLU::isInvertible`). The test is not scale-invariant and
    /// rejects well-posed problems: every single-segment minimum-crackle
    /// (`r = 5`) problem, whose cost block (entries up to 2.5e7) dwarfs the
    /// O(1) constraint rows, and, once durations span a wide range, most
    /// multi-segment ones (`results/singularity_sweep.csv`).
    Pivots,
}

/// Full kinematic state at one instant.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct State {
    /// Position [m].
    pub position: Vector3<f64>,
    /// Velocity [m/s].
    pub velocity: Vector3<f64>,
    /// Acceleration [m/s^2].
    pub acceleration: Vector3<f64>,
    /// Jerk [m/s^3].
    pub jerk: Vector3<f64>,
    /// Snap [m/s^4].
    pub snap: Vector3<f64>,
}

/// Configurable planner. The free functions [`plan`] and
/// [`plan_with_durations`] use the default configuration (minimum snap,
/// full-pivot LU).
///
/// ```
/// use nalgebra::Vector3;
/// use trajcore::minsnap::{KktSolver, Planner, MIN_JERK};
///
/// let wps = [Vector3::zeros(), Vector3::new(1.0, 1.0, 0.0), Vector3::new(2.0, 0.0, 0.0)];
/// let traj = Planner::new()
///     .order(MIN_JERK)
///     .solver(KktSolver::PartialPivLu)
///     .plan_with_durations(&wps, &[1.0, 1.0])?;
/// assert_eq!(traj.order(), 3);
/// assert!((traj.duration() - 2.0).abs() < 1e-12);
/// # Ok::<(), trajcore::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Planner {
    order: usize,
    solver: KktSolver,
    check: SingularityCheck,
}

impl Default for Planner {
    fn default() -> Self {
        Self::new()
    }
}

impl Planner {
    /// Minimum snap with a full-pivot LU solve.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            order: MIN_SNAP,
            solver: KktSolver::FullPivLu,
            check: SingularityCheck::Residual,
        }
    }

    /// Sets the minimised derivative order `r` (validated when planning).
    #[must_use]
    pub const fn order(mut self, r: usize) -> Self {
        self.order = r;
        self
    }

    /// Sets the KKT solver.
    #[must_use]
    pub const fn solver(mut self, solver: KktSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Sets how a singular KKT system is detected.
    #[must_use]
    pub const fn singularity_check(mut self, check: SingularityCheck) -> Self {
        self.check = check;
        self
    }

    /// Plans with fixed segment durations (no time allocation or scaling).
    ///
    /// # Errors
    /// Invalid order, fewer than two waypoints, wrong number of durations,
    /// non-positive or non-finite durations, non-finite waypoints, or a
    /// singular KKT system.
    pub fn plan_with_durations(
        &self,
        waypoints: &[Vector3<f64>],
        durations: &[f64],
    ) -> Result<PolynomialTrajectory> {
        let r = self.order;
        if !(MIN_ORDER..=MAX_ORDER).contains(&r) {
            return Err(Error::InvalidOrder {
                got: r,
                min: MIN_ORDER,
                max: MAX_ORDER,
            });
        }
        if waypoints.len() < 2 {
            return Err(Error::TooFewWaypoints(waypoints.len()));
        }
        if durations.len() != waypoints.len() - 1 {
            return Err(Error::DurationCountMismatch {
                expected: waypoints.len() - 1,
                got: durations.len(),
            });
        }
        if let Some(i) = waypoints
            .iter()
            .position(|w| !w.iter().all(|x| x.is_finite()))
        {
            return Err(Error::NonFiniteWaypoint(i));
        }
        if let Some((index, &value)) = durations
            .iter()
            .enumerate()
            .find(|(_, t)| !(**t > 1e-6 && t.is_finite()))
        {
            return Err(Error::InvalidDuration { index, value });
        }

        let coeffs = solve_kkt(waypoints, durations, r, self.solver, self.check)?;
        Ok(PolynomialTrajectory::from_parts(
            r,
            durations.to_vec(),
            waypoints.to_vec(),
            coeffs,
        ))
    }

    /// Plans through `waypoints` without rescaling, using any
    /// [`TimeAllocator`] for the segment durations.
    ///
    /// # Errors
    /// Errors from the allocator and from [`Planner::plan_with_durations`].
    pub fn plan_with_allocator<A: TimeAllocator + ?Sized>(
        &self,
        waypoints: &[Vector3<f64>],
        allocator: &A,
    ) -> Result<PolynomialTrajectory> {
        let durations = allocator.allocate(waypoints)?;
        self.plan_with_durations(waypoints, &durations)
    }

    /// Plans through `waypoints` and rescales time so that the peak sampled
    /// speed and acceleration sit at `limit_utilisation` of the limits.
    ///
    /// Durations start from a trapezoidal-velocity heuristic per segment.
    /// Uniform time scaling by `s` maps `v -> v / s` and `a -> a / s^2` along
    /// the same geometric path, so one rescale is exact; the loop (at most
    /// four solves) only absorbs sampling effects.
    ///
    /// # Errors
    /// Invalid limits, coincident or non-finite waypoints, and every error of
    /// [`Planner::plan_with_durations`].
    pub fn plan(
        &self,
        waypoints: &[Vector3<f64>],
        limits: &Limits,
    ) -> Result<PolynomialTrajectory> {
        if waypoints.len() < 2 {
            return Err(Error::TooFewWaypoints(waypoints.len()));
        }
        limits.validate()?;
        segment_lengths(waypoints)?;
        let allocator = TrapezoidalAllocator {
            max_velocity: limits.max_velocity,
            max_acceleration: limits.max_acceleration,
        };
        let mut durations = allocator.allocate(waypoints)?;
        let mut traj = self.plan_with_durations(waypoints, &durations)?;

        let v_target = limits.limit_utilisation * limits.max_velocity;
        let a_target = limits.limit_utilisation * limits.max_acceleration;
        for _ in 0..4 {
            let s = (traj.max_speed(PEAK_SAMPLES_PER_SEGMENT) / v_target)
                .max((traj.max_acceleration(PEAK_SAMPLES_PER_SEGMENT) / a_target).sqrt());
            if (s - 1.0).abs() < 1e-3 {
                break;
            }
            for t in &mut durations {
                *t *= s;
            }
            traj = self.plan_with_durations(waypoints, &durations)?;
        }
        Ok(traj)
    }
}

/// Minimum-snap plan with trapezoidal time allocation and limit rescaling.
///
/// ```
/// use nalgebra::Vector3;
/// use trajcore::minsnap::{plan, Limits};
///
/// let wps = [
///     Vector3::new(0.0, 0.0, 1.0),
///     Vector3::new(2.0, 0.0, 1.0),
///     Vector3::new(2.0, 2.0, 1.5),
/// ];
/// let limits = Limits { max_velocity: 1.0, max_acceleration: 1.0, limit_utilisation: 0.9 };
/// let traj = plan(&wps, &limits)?;
///
/// // Starts and ends at rest on the first and last waypoint.
/// assert!((traj.position(0.0) - wps[0]).norm() < 1e-9);
/// assert!((traj.position(traj.duration()) - wps[2]).norm() < 1e-9);
/// assert!(traj.velocity(0.0).norm() < 1e-9);
/// // Peak speed is scaled to 90 % of the limit.
/// assert!(traj.max_speed(200) <= 0.9 * 1.0 + 1e-3);
/// # Ok::<(), trajcore::Error>(())
/// ```
///
/// # Errors
/// See [`Planner::plan`].
pub fn plan(waypoints: &[Vector3<f64>], limits: &Limits) -> Result<PolynomialTrajectory> {
    Planner::new().plan(waypoints, limits)
}

/// Minimum-snap plan with fixed segment durations.
///
/// # Errors
/// See [`Planner::plan_with_durations`].
pub fn plan_with_durations(
    waypoints: &[Vector3<f64>],
    durations: &[f64],
) -> Result<PolynomialTrajectory> {
    Planner::new().plan_with_durations(waypoints, durations)
}

/// Assembles and solves the KKT system; returns `m * 2r` coefficient vectors
/// (segment-major, coefficient `k` of segment `i` at index `i * 2r + k`).
fn solve_kkt(
    waypoints: &[Vector3<f64>],
    durations: &[f64],
    r: usize,
    solver: KktSolver,
    check: SingularityCheck,
) -> Result<Vec<Vector3<f64>>> {
    let nc = 2 * r;
    let ns = durations.len();
    let nx = nc * ns;
    let nrows = 2 * r + (ns - 1) * (r + 1);
    let nk = nx + nrows;

    let mut kkt = DMatrix::<f64>::zeros(nk, nk);
    let mut rhs = DMatrix::<f64>::zeros(nk, 3);

    // Cost blocks, normalised by the largest weight T_i^(1-2r). Scaling the
    // cost does not move the minimiser but keeps the KKT matrix well scaled.
    let qhat = cost_hessian(nc, r);
    let exponent = 1.0 - 2.0 * r as f64;
    let weights: Vec<f64> = durations.iter().map(|t| t.powf(exponent)).collect();
    let w_max = weights.iter().copied().fold(0.0, f64::max);
    for (i, w) in weights.iter().enumerate() {
        let scale = w / w_max;
        kkt.view_mut((i * nc, i * nc), (nc, nc))
            .zip_apply(&qhat, |k, q| *k = scale * q);
    }

    // Constraint rows A go into the bottom-left block; A^T is mirrored at the end.
    let mut basis = vec![0.0; nc];
    let mut row = nx;
    let mut put =
        |kkt: &mut DMatrix<f64>, row: usize, col0: usize, scale: f64, d: usize, tau: f64| {
            basis_row(d, tau, &mut basis);
            for (k, b) in basis.iter().enumerate() {
                kkt[(row, col0 + k)] = scale * b;
            }
        };
    let set_rhs = |rhs: &mut DMatrix<f64>, row: usize, p: &Vector3<f64>| {
        for axis in 0..3 {
            rhs[(row, axis)] = p[axis];
        }
    };

    let first = &waypoints[0];
    let last = &waypoints[waypoints.len() - 1];
    // Start at rest: tau-derivatives scale by 1/T^d, so zero stays zero.
    for d in 0..r {
        put(&mut kkt, row, 0, 1.0, d, 0.0);
        if d == 0 {
            set_rhs(&mut rhs, row, first);
        }
        row += 1;
    }
    // End at rest.
    for d in 0..r {
        put(&mut kkt, row, (ns - 1) * nc, 1.0, d, 1.0);
        if d == 0 {
            set_rhs(&mut rhs, row, last);
        }
        row += 1;
    }
    // Interior knots: both neighbours hit the waypoint, derivatives match.
    for i in 1..ns {
        let prev = (i - 1) * nc;
        let next = i * nc;
        put(&mut kkt, row, prev, 1.0, 0, 1.0);
        set_rhs(&mut rhs, row, &waypoints[i]);
        row += 1;
        put(&mut kkt, row, next, 1.0, 0, 0.0);
        set_rhs(&mut rhs, row, &waypoints[i]);
        row += 1;
        // p_prev^(d)(1) / T_prev^d == p_next^(d)(0) / T_next^d, times T_prev^d.
        let ratio = durations[i - 1] / durations[i];
        for d in 1..r {
            put(&mut kkt, row, prev, 1.0, d, 1.0);
            put(&mut kkt, row, next, -powi(ratio, d), d, 0.0);
            row += 1;
        }
    }
    debug_assert_eq!(row, nk);

    // Mirror A into the top-right block as A^T.
    for i in nx..nk {
        for j in 0..nx {
            kkt[(j, i)] = kkt[(i, j)];
        }
    }

    // The residual test needs the matrix after the in-place factorisation.
    let original = (check == SingularityCheck::Residual).then(|| kkt.clone());
    let pivots_ok = |diag: &nalgebra::DVector<f64>| match check {
        SingularityCheck::Pivots => check_pivots(diag, nk),
        SingularityCheck::Residual => Ok(()),
    };
    let sol = match solver {
        KktSolver::FullPivLu => {
            let lu = kkt.full_piv_lu();
            pivots_ok(&lu.u().diagonal())?;
            lu.solve(&rhs)
        }
        KktSolver::PartialPivLu => {
            let lu = kkt.lu();
            pivots_ok(&lu.u().diagonal())?;
            lu.solve(&rhs)
        }
    }
    .ok_or(Error::SingularSystem)?;

    if !sol.iter().all(|x| x.is_finite()) {
        return Err(Error::SingularSystem);
    }
    if let Some(k) = original {
        let residual = (&k * &sol - &rhs).amax();
        let scale = k.amax() * sol.amax() + rhs.amax();
        if residual > 1e-9 * scale {
            return Err(Error::SingularSystem);
        }
    }
    Ok((0..nx)
        .map(|k| Vector3::new(sol[(k, 0)], sol[(k, 1)], sol[(k, 2)]))
        .collect())
}

/// Rank test in the style of Eigen's `isInvertible()`: a pivot below
/// `eps * n * max|pivot|` counts as zero.
fn check_pivots(diag: &nalgebra::DVector<f64>, n: usize) -> Result<()> {
    let max = diag.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let threshold = f64::EPSILON * n as f64 * max;
    if max == 0.0 || diag.iter().any(|p| p.abs() <= threshold) {
        Err(Error::SingularSystem)
    } else {
        Ok(())
    }
}

/// A solved piecewise-polynomial trajectory.
///
/// Times outside `[0, duration]` are clamped, so the trajectory holds its
/// start and end state.
#[derive(Debug, Clone, PartialEq)]
pub struct PolynomialTrajectory {
    order: usize,
    durations: Vec<f64>,
    /// Cumulative segment end times (same summation order as the C++ code).
    ends: Vec<f64>,
    waypoints: Vec<Vector3<f64>>,
    coeffs: Vec<Vector3<f64>>,
}

impl PolynomialTrajectory {
    fn from_parts(
        order: usize,
        durations: Vec<f64>,
        waypoints: Vec<Vector3<f64>>,
        coeffs: Vec<Vector3<f64>>,
    ) -> Self {
        let ends = durations
            .iter()
            .scan(0.0, |acc, t| {
                *acc += t;
                Some(*acc)
            })
            .collect();
        Self {
            order,
            durations,
            ends,
            waypoints,
            coeffs,
        }
    }

    /// Minimised derivative order `r`.
    #[must_use]
    pub fn order(&self) -> usize {
        self.order
    }

    /// Number of polynomial coefficients per segment and axis (`2r`).
    #[must_use]
    pub fn coefficients_per_segment(&self) -> usize {
        2 * self.order
    }

    /// Total duration [s].
    #[must_use]
    pub fn duration(&self) -> f64 {
        self.ends.last().copied().unwrap_or(0.0)
    }

    /// Number of segments.
    #[must_use]
    pub fn num_segments(&self) -> usize {
        self.durations.len()
    }

    /// Segment durations [s].
    #[must_use]
    pub fn segment_durations(&self) -> &[f64] {
        &self.durations
    }

    /// Waypoints the trajectory passes through.
    #[must_use]
    pub fn waypoints(&self) -> &[Vector3<f64>] {
        &self.waypoints
    }

    /// Segment start times, plus the total duration as the last entry.
    #[must_use]
    pub fn segment_start_times(&self) -> Vec<f64> {
        std::iter::once(0.0)
            .chain(self.ends.iter().copied())
            .collect()
    }

    /// Coefficients of segment `i` in normalised time, lowest order first.
    #[must_use]
    pub fn segment_coefficients(&self, i: usize) -> Option<&[Vector3<f64>]> {
        let nc = self.coefficients_per_segment();
        self.coeffs.get(i * nc..(i + 1) * nc)
    }

    /// Segment index and normalised time for `t` (clamped to the trajectory).
    /// At a knot the earlier segment is returned, matching the C++ reference.
    #[must_use]
    pub fn locate(&self, t: f64) -> (usize, f64) {
        let total = self.duration();
        let t = t.clamp(0.0, total);
        let last = self.durations.len() - 1;
        let seg = self.ends.partition_point(|&end| end < t).min(last);
        let start = if seg == 0 { 0.0 } else { self.ends[seg - 1] };
        let tau = ((t - start) / self.durations[seg]).clamp(0.0, 1.0);
        (seg, tau)
    }

    /// `d`-th time derivative of segment `seg` at normalised time `tau`.
    ///
    /// Returns `None` if `seg` is out of range. Derivatives above the
    /// polynomial degree are exactly zero.
    #[must_use]
    pub fn segment_derivative(&self, seg: usize, tau: f64, d: usize) -> Option<Vector3<f64>> {
        let c = self.segment_coefficients(seg)?;
        let mut acc = Vector3::zeros();
        for (k, ck) in c.iter().enumerate().skip(d) {
            acc += ck * (falling_factorial(k, d) * powi(tau, k - d));
        }
        Some(acc / powi(self.durations[seg], d))
    }

    /// `d`-th time derivative at time `t` (clamped to `[0, duration]`).
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use trajcore::minsnap::plan_with_durations;
    ///
    /// let traj = plan_with_durations(&[Vector3::zeros(), Vector3::x()], &[2.0])?;
    /// // Rest-to-rest single segment: half-way at mid time, by symmetry.
    /// assert!((traj.derivative(1.0, 0).x - 0.5).abs() < 1e-12);
    /// // The 8th derivative of a degree-7 polynomial vanishes.
    /// assert_eq!(traj.derivative(1.0, 8), Vector3::zeros());
    /// # Ok::<(), trajcore::Error>(())
    /// ```
    #[must_use]
    pub fn derivative(&self, t: f64, d: usize) -> Vector3<f64> {
        let (seg, tau) = self.locate(t);
        self.segment_derivative(seg, tau, d)
            .unwrap_or_else(Vector3::zeros)
    }

    /// Position at `t`.
    #[must_use]
    pub fn position(&self, t: f64) -> Vector3<f64> {
        self.derivative(t, 0)
    }

    /// Velocity at `t`.
    #[must_use]
    pub fn velocity(&self, t: f64) -> Vector3<f64> {
        self.derivative(t, 1)
    }

    /// Acceleration at `t`.
    #[must_use]
    pub fn acceleration(&self, t: f64) -> Vector3<f64> {
        self.derivative(t, 2)
    }

    /// Position through snap at `t`.
    #[must_use]
    pub fn state(&self, t: f64) -> State {
        let (seg, tau) = self.locate(t);
        let d = |k| {
            self.segment_derivative(seg, tau, k)
                .unwrap_or_else(Vector3::zeros)
        };
        State {
            position: d(0),
            velocity: d(1),
            acceleration: d(2),
            jerk: d(3),
            snap: d(4),
        }
    }

    /// Iterator over `(t, state)` at `t = 0, dt, 2 dt, ...`, always ending
    /// exactly at the final time.
    ///
    /// The iterator borrows the trajectory, so it cannot outlive it.
    ///
    /// ```
    /// use nalgebra::Vector3;
    /// use trajcore::minsnap::plan_with_durations;
    ///
    /// let traj = plan_with_durations(&[Vector3::zeros(), Vector3::x()], &[1.0])?;
    /// let times: Vec<f64> = traj.samples(0.25).map(|(t, _)| t).collect();
    /// assert_eq!(times, vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    /// # Ok::<(), trajcore::Error>(())
    /// ```
    ///
    /// # Panics
    /// If `dt` is not strictly positive and finite.
    #[must_use]
    pub fn samples(&self, dt: f64) -> Samples<'_> {
        assert!(dt > 0.0 && dt.is_finite(), "dt must be positive and finite");
        let total = self.duration();
        // Round so that e.g. 1.0 / 0.01 yields 100 steps, not 99.
        let raw = (total / dt * (1.0 + 1e-12)).floor();
        // `raw` is finite and non-negative; sample counts far below 2^53.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = raw as usize;
        Samples {
            traj: self,
            dt,
            next: 0,
            steps,
            emitted_end: false,
        }
    }

    /// Peak sampled speed (`samples_per_segment + 1` samples per segment).
    #[must_use]
    pub fn max_speed(&self, samples_per_segment: usize) -> f64 {
        self.peak_norm(1, samples_per_segment)
    }

    /// Peak sampled acceleration norm.
    #[must_use]
    pub fn max_acceleration(&self, samples_per_segment: usize) -> f64 {
        self.peak_norm(2, samples_per_segment)
    }

    fn peak_norm(&self, d: usize, n: usize) -> f64 {
        let mut best = 0.0_f64;
        let mut t0 = 0.0;
        for &ti in &self.durations {
            for k in 0..=n {
                let t = t0 + ti * k as f64 / n as f64;
                best = best.max(self.derivative(t, d).norm());
            }
            t0 += ti;
        }
        best
    }
}

/// Borrowing iterator returned by [`PolynomialTrajectory::samples`].
#[derive(Debug, Clone)]
pub struct Samples<'a> {
    traj: &'a PolynomialTrajectory,
    dt: f64,
    next: usize,
    steps: usize,
    emitted_end: bool,
}

impl Iterator for Samples<'_> {
    type Item = (f64, State);

    fn next(&mut self) -> Option<Self::Item> {
        let total = self.traj.duration();
        if self.next <= self.steps {
            let t = (self.next as f64 * self.dt).min(total);
            self.next += 1;
            if (total - t).abs() < 1e-12 {
                self.emitted_end = true;
            }
            return Some((t, self.traj.state(t)));
        }
        if !self.emitted_end {
            self.emitted_end = true;
            return Some((total, self.traj.state(total)));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> Vec<Vector3<f64>> {
        vec![
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(2.0, 0.0, 1.0),
            Vector3::new(2.0, 2.0, 1.0),
            Vector3::new(0.0, 2.0, 1.5),
            Vector3::new(0.0, 0.0, 1.0),
        ]
    }

    #[test]
    fn single_segment_min_snap_is_the_classic_septic() {
        // Rest-to-rest over [0, 1]: x(tau) = 35 tau^4 - 84 tau^5 + 70 tau^6 - 20 tau^7.
        let traj = plan_with_durations(&[Vector3::zeros(), Vector3::x()], &[1.0]).unwrap();
        let c = traj.segment_coefficients(0).unwrap();
        let expected = [0.0, 0.0, 0.0, 0.0, 35.0, -84.0, 70.0, -20.0];
        for (k, e) in expected.iter().enumerate() {
            assert!((c[k].x - e).abs() < 1e-8, "k={k}: {} vs {e}", c[k].x);
            assert!(c[k].y.abs() < 1e-12 && c[k].z.abs() < 1e-12);
        }
    }

    #[test]
    fn single_segment_min_crackle_is_solved_although_the_pivot_test_rejects_it() {
        // One segment has 2r = 10 boundary conditions for 10 coefficients, so the
        // problem has a unique solution: the rest-to-rest nonic
        // x(tau) = 126 tau^5 - 420 tau^6 + 540 tau^7 - 315 tau^8 + 70 tau^9.
        // The Eigen-style pivot test (C++ behaviour) rejects it for every
        // duration, because the cost block (entries up to 2.5e7) dwarfs the O(1)
        // constraint rows; the default residual check accepts the exact answer.
        let wps = [Vector3::new(0.3, 4.1, 0.2), Vector3::new(2.9, 1.0, 0.7)];
        let planner = Planner::new().order(MAX_ORDER);
        for t in [0.1, 1.0, 1.5, 4.0, 30.0] {
            assert_eq!(
                planner
                    .singularity_check(SingularityCheck::Pivots)
                    .plan_with_durations(&wps, &[t]),
                Err(Error::SingularSystem),
                "T = {t}"
            );
            let traj = planner.plan_with_durations(&wps, &[t]).unwrap();
            let c = traj.segment_coefficients(0).unwrap();
            let expected = [0.0, 0.0, 0.0, 0.0, 0.0, 126.0, -420.0, 540.0, -315.0, 70.0];
            let delta = wps[1] - wps[0];
            assert!((c[0] - wps[0]).norm() < 1e-12, "T = {t}");
            for (k, e) in expected.iter().enumerate().skip(1) {
                assert!(
                    (c[k] - delta * *e).norm() < 1e-8,
                    "T = {t}, k = {k}: {:?}",
                    c[k]
                );
            }
        }
    }

    #[test]
    fn single_segment_min_jerk_is_the_classic_quintic() {
        let traj = Planner::new()
            .order(MIN_JERK)
            .plan_with_durations(&[Vector3::zeros(), Vector3::x()], &[1.0])
            .unwrap();
        let c = traj.segment_coefficients(0).unwrap();
        let expected = [0.0, 0.0, 0.0, 10.0, -15.0, 6.0];
        for (k, e) in expected.iter().enumerate() {
            assert!((c[k].x - e).abs() < 1e-9);
        }
    }

    #[test]
    fn passes_through_waypoints_and_is_smooth() {
        let wps = square();
        let traj = plan(&wps, &Limits::default()).unwrap();
        let starts = traj.segment_start_times();
        for (w, t) in wps.iter().zip(&starts) {
            assert!((traj.position(*t) - w).norm() < 1e-8);
        }
        for i in 1..traj.num_segments() {
            for d in 0..=6 {
                let left = traj.segment_derivative(i - 1, 1.0, d).unwrap();
                let right = traj.segment_derivative(i, 0.0, d).unwrap();
                let scale = 1.0 + left.norm().max(right.norm());
                assert!((left - right).norm() < 1e-6 * scale, "knot {i}, d={d}");
            }
        }
    }

    #[test]
    fn rescaling_hits_the_utilisation_target() {
        let limits = Limits {
            max_velocity: 1.5,
            max_acceleration: 1.0,
            limit_utilisation: 0.8,
        };
        let traj = plan(&square(), &limits).unwrap();
        let v = traj.max_speed(PEAK_SAMPLES_PER_SEGMENT) / (0.8 * 1.5);
        let a = traj.max_acceleration(PEAK_SAMPLES_PER_SEGMENT) / (0.8 * 1.0);
        assert!(v <= 1.0 + 2e-3 && a <= 1.0 + 2e-3);
        // At least one of the two constraints is active.
        assert!(
            (v - 1.0).abs() < 2e-3 || (a - 1.0).abs() < 2e-3,
            "v={v} a={a}"
        );
    }

    #[test]
    fn solvers_agree() {
        let wps = square();
        let d = [1.0, 2.0, 1.5, 0.7];
        let a = Planner::new().plan_with_durations(&wps, &d).unwrap();
        let b = Planner::new()
            .solver(KktSolver::PartialPivLu)
            .plan_with_durations(&wps, &d)
            .unwrap();
        for t in [0.0, 0.3, 1.0, 2.2, 4.0, 5.2] {
            for k in 0..5 {
                assert!((a.derivative(t, k) - b.derivative(t, k)).norm() < 1e-8);
            }
        }
    }

    #[test]
    fn locate_returns_the_earlier_segment_at_knots_and_clamps() {
        let wps = square();
        let traj = plan_with_durations(&wps, &[1.0, 1.0, 1.0, 1.0]).unwrap();
        assert_eq!(traj.locate(1.0), (0, 1.0));
        assert_eq!(traj.locate(1.5), (1, 0.5));
        assert_eq!(traj.locate(-3.0), (0, 0.0));
        assert_eq!(traj.locate(99.0), (3, 1.0));
    }

    #[test]
    fn input_validation() {
        let wps = square();
        assert!(matches!(
            Planner::new().order(1).plan_with_durations(&wps, &[1.0; 4]),
            Err(Error::InvalidOrder { got: 1, .. })
        ));
        assert!(matches!(
            plan_with_durations(&wps, &[1.0; 3]),
            Err(Error::DurationCountMismatch {
                expected: 4,
                got: 3
            })
        ));
        assert!(matches!(
            plan_with_durations(&wps, &[1.0, 0.0, 1.0, 1.0]),
            Err(Error::InvalidDuration { index: 1, .. })
        ));
        assert!(matches!(
            plan_with_durations(&wps[..1], &[]),
            Err(Error::TooFewWaypoints(1))
        ));
        let bad = Limits {
            limit_utilisation: 1.5,
            ..Limits::default()
        };
        assert!(matches!(plan(&wps, &bad), Err(Error::InvalidLimits(_))));
        let mut dup = wps.clone();
        dup[2] = dup[1];
        assert!(matches!(
            plan(&dup, &Limits::default()),
            Err(Error::CoincidentWaypoints {
                first: 1,
                second: 2
            })
        ));
    }

    #[test]
    fn sampling_covers_the_whole_trajectory() {
        let traj = plan_with_durations(&square(), &[1.0, 1.0, 1.0, 0.55]).unwrap();
        let samples: Vec<_> = traj.samples(0.1).collect();
        assert!((samples[0].0).abs() < 1e-15);
        assert!((samples.last().unwrap().0 - 3.55).abs() < 1e-12);
        assert!(samples.windows(2).all(|w| w[1].0 > w[0].0));
        assert_eq!(samples.len(), 37);
    }
}
