//! Property tests: invariants that must hold for *any* valid input, checked
//! on randomly generated waypoint sets, durations, limits and orders.

// Short names (v, a, j, r, d, w, t) follow the maths notation of the module docs.
#![allow(clippy::many_single_char_names)]

use nalgebra::Vector3;
use proptest::prelude::*;
use trajcore::minsnap::{MAX_ORDER, MIN_ORDER, PEAK_SAMPLES_PER_SEGMENT};
use trajcore::profile::{JerkLimitedProfile, Profile1D, TrapezoidalProfile};
use trajcore::{KktSolver, Limits, Planner, PolynomialTrajectory};

/// `|a - b| <= tol * (1 + max(|a|, |b|))`.
fn close(a: &Vector3<f64>, b: &Vector3<f64>, tol: f64) -> bool {
    (a - b).norm() <= tol * (1.0 + a.norm().max(b.norm()))
}

fn point() -> impl Strategy<Value = Vector3<f64>> {
    (-10.0..10.0, -10.0..10.0, -10.0..10.0).prop_map(|(x, y, z)| Vector3::new(x, y, z))
}

/// 2..=8 waypoints with consecutive points at least 0.5 m apart.
fn waypoints() -> impl Strategy<Value = Vec<Vector3<f64>>> {
    prop::collection::vec(point(), 2..=8).prop_filter("consecutive points too close", |w| {
        w.windows(2).all(|p| (p[1] - p[0]).norm() > 0.5)
    })
}

/// Waypoints with matching fixed durations.
fn waypoints_and_durations() -> impl Strategy<Value = (Vec<Vector3<f64>>, Vec<f64>)> {
    waypoints().prop_flat_map(|w| {
        let n = w.len() - 1;
        (Just(w), prop::collection::vec(0.3..5.0_f64, n))
    })
}

fn limits() -> impl Strategy<Value = Limits> {
    (0.5..5.0_f64, 0.5..5.0_f64, 0.5..=1.0_f64).prop_map(|(v, a, u)| Limits {
        max_velocity: v,
        max_acceleration: a,
        limit_utilisation: u,
    })
}

fn planned(w: &[Vector3<f64>], d: &[f64], r: usize) -> PolynomialTrajectory {
    Planner::new()
        .order(r)
        .plan_with_durations(w, d)
        .expect("valid input plans")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(192))]

    /// Starts and ends on the first/last waypoint at rest: derivatives
    /// 1..r-1 vanish at both ends.
    #[test]
    fn boundary_conditions_hold(
        (w, d) in waypoints_and_durations(),
        r in MIN_ORDER..=MAX_ORDER,
    ) {
        let traj = planned(&w, &d, r);
        let end = traj.duration();
        prop_assert!(close(&traj.position(0.0), &w[0], 1e-8));
        prop_assert!(close(&traj.position(end), &w[w.len() - 1], 1e-8));
        for k in 1..r {
            // Scale: typical magnitude of the k-th derivative is |dx| / T^k.
            let scale = 1.0 + 20.0 / d.iter().copied().fold(f64::INFINITY, f64::min).powi(i32::try_from(k).unwrap());
            prop_assert!(traj.derivative(0.0, k).norm() <= 1e-8 * scale, "d^{k} at start");
            prop_assert!(traj.derivative(end, k).norm() <= 1e-8 * scale, "d^{k} at end");
        }
    }

    /// The trajectory passes through every waypoint, from both sides.
    #[test]
    fn passes_through_every_waypoint(
        (w, d) in waypoints_and_durations(),
        r in MIN_ORDER..=MAX_ORDER,
    ) {
        let traj = planned(&w, &d, r);
        for (i, (t, wp)) in traj.segment_start_times().iter().zip(&w).enumerate() {
            prop_assert!(close(&traj.position(*t), wp, 1e-8), "waypoint {i}");
        }
        // Interior waypoints, evaluated from both adjacent segments.
        for (i, wp) in w.iter().enumerate().skip(1).take(traj.num_segments() - 1) {
            let left = traj.segment_derivative(i - 1, 1.0, 0).unwrap();
            let right = traj.segment_derivative(i, 0.0, 0).unwrap();
            prop_assert!(close(&left, wp, 1e-8) && close(&right, wp, 1e-8));
        }
    }

    /// Derivatives 0..r-1 are continuous by construction; optimality makes
    /// the solution C^(2r-2), so derivatives up to 2r-2 must match too
    /// (for minimum snap: continuous through the 6th derivative).
    #[test]
    fn continuous_up_to_order_2r_minus_2(
        (w, d) in waypoints_and_durations(),
        r in MIN_ORDER..=MAX_ORDER,
    ) {
        let traj = planned(&w, &d, r);
        for i in 1..traj.num_segments() {
            for k in 0..=(2 * r - 2) {
                let left = traj.segment_derivative(i - 1, 1.0, k).unwrap();
                let right = traj.segment_derivative(i, 0.0, k).unwrap();
                // Imposed constraints are met to solver precision; the
                // emergent continuity (k >= r) comes from the optimality
                // conditions and degrades with the conditioning of the KKT
                // system (segment durations spanning a wide range).
                let tol = if k < r { 1e-7 } else { 1e-3 };
                prop_assert!(close(&left, &right, tol),
                    "knot {i}, derivative {k}: {left:?} vs {right:?}");
            }
        }
    }

    /// After time allocation and rescaling, the sampled peaks respect the
    /// utilised limits and at least one limit is (nearly) active.
    #[test]
    fn rescaled_plan_respects_limits(w in waypoints(), lim in limits()) {
        let traj = Planner::new().plan(&w, &lim).unwrap();
        let v = traj.max_speed(PEAK_SAMPLES_PER_SEGMENT) / (lim.limit_utilisation * lim.max_velocity);
        let a = traj.max_acceleration(PEAK_SAMPLES_PER_SEGMENT) / (lim.limit_utilisation * lim.max_acceleration);
        prop_assert!(v <= 1.0 + 2e-3, "speed ratio {v}");
        prop_assert!(a <= 1.0 + 2e-3, "acceleration ratio {a}");
        prop_assert!(v.max(a) >= 1.0 - 2e-3, "no active limit: v={v} a={a}");
    }

    /// Stretching every duration by s traces the same path: `p_s(s t) = p(t)`,
    /// and the velocity scales by 1/s.
    #[test]
    fn uniform_time_scaling_preserves_the_path(
        (w, d) in waypoints_and_durations(),
        s in 0.5..3.0_f64,
        frac in 0.0..=1.0_f64,
    ) {
        let base = planned(&w, &d, 4);
        let stretched: Vec<f64> = d.iter().map(|t| t * s).collect();
        let slow = planned(&w, &stretched, 4);
        let t = frac * base.duration();
        prop_assert!(close(&slow.position(s * t), &base.position(t), 1e-7));
        prop_assert!(close(&(slow.velocity(s * t) * s), &base.velocity(t), 1e-6));
    }

    /// Translating every waypoint translates the trajectory.
    #[test]
    fn translation_equivariance((w, d) in waypoints_and_durations(), offset in point(), frac in 0.0..=1.0_f64) {
        let base = planned(&w, &d, 4);
        let moved: Vec<_> = w.iter().map(|p| p + offset).collect();
        let shifted = planned(&moved, &d, 4);
        let t = frac * base.duration();
        prop_assert!(close(&shifted.position(t), &(base.position(t) + offset), 1e-7));
        prop_assert!(close(&shifted.velocity(t), &base.velocity(t), 1e-6));
    }

    /// Full- and partial-pivot LU give the same trajectory.
    #[test]
    fn kkt_solvers_agree((w, d) in waypoints_and_durations(), frac in 0.0..=1.0_f64) {
        let full = planned(&w, &d, 4);
        let partial = Planner::new()
            .solver(KktSolver::PartialPivLu)
            .plan_with_durations(&w, &d)
            .unwrap();
        let t = frac * full.duration();
        for k in 0..=4 {
            prop_assert!(close(&full.derivative(t, k), &partial.derivative(t, k), 1e-6), "d^{k}");
        }
    }

    /// Trapezoidal profile: reaches the target at rest, never exceeds limits,
    /// never moves backwards.
    #[test]
    fn trapezoidal_profile_invariants(dist in 0.0..50.0_f64, v in 0.1..5.0_f64, a in 0.1..5.0_f64) {
        let p = TrapezoidalProfile::new(dist, v, a).unwrap();
        let end = p.state(p.duration());
        prop_assert!((end.position - dist).abs() <= 1e-9 * (1.0 + dist));
        prop_assert!(end.velocity.abs() <= 1e-9 * (1.0 + v));
        let n = 400;
        let mut last = 0.0;
        for i in 0..=n {
            let s = p.state(p.duration() * f64::from(i) / f64::from(n));
            prop_assert!(s.velocity <= v * (1.0 + 1e-12) && s.velocity >= -1e-12);
            prop_assert!(s.acceleration.abs() <= a * (1.0 + 1e-12));
            prop_assert!(s.position >= last - 1e-12);
            last = s.position;
        }
    }

    /// Jerk-limited profile: same, plus continuous acceleration and |jerk| <= j.
    #[test]
    fn jerk_limited_profile_invariants(
        dist in 0.0..50.0_f64, v in 0.1..5.0_f64, a in 0.1..5.0_f64, j in 0.1..20.0_f64,
    ) {
        let p = JerkLimitedProfile::new(dist, v, a, j).unwrap();
        let end = p.state(p.duration());
        prop_assert!((end.position - dist).abs() <= 1e-8 * (1.0 + dist), "{end:?}");
        prop_assert!(end.velocity.abs() <= 1e-8 * (1.0 + v));
        prop_assert!(end.acceleration.abs() <= 1e-8 * (1.0 + a));
        let n = 400;
        let dt = p.duration() / f64::from(n);
        let mut prev = p.state(0.0);
        for i in 1..=n {
            let s = p.state(dt * f64::from(i));
            prop_assert!(s.velocity <= v * (1.0 + 1e-9) && s.velocity >= -1e-9);
            prop_assert!(s.acceleration.abs() <= a * (1.0 + 1e-9));
            prop_assert!(s.jerk.abs() <= j * (1.0 + 1e-12));
            // Acceleration is continuous: bounded by j * dt per step.
            prop_assert!((s.acceleration - prev.acceleration).abs() <= j * dt * (1.0 + 1e-6) + 1e-12);
            prev = s;
        }
    }
}

/// Integrated squared snap, midpoint rule.
fn snap_cost(t: &PolynomialTrajectory) -> f64 {
    let n = 20_000;
    let dt = t.duration() / f64::from(n);
    (0..n)
        .map(|i| t.derivative((f64::from(i) + 0.5) * dt, 4).norm_squared() * dt)
        .sum()
}

/// Stopping at every waypoint is a feasible point of the same QP, so the
/// joint optimum must have lower cost (mirrors a test in the C++ repo).
#[test]
fn minimum_snap_beats_stop_and_go() {
    let w = [
        Vector3::new(0.0, 0.0, 3.0),
        Vector3::new(8.0, 0.0, 3.0),
        Vector3::new(8.0, 8.0, 4.0),
        Vector3::new(0.0, 8.0, 4.0),
        Vector3::new(0.0, 0.0, 3.0),
    ];
    let d = [4.0; 4];
    let joint = snap_cost(&planned(&w, &d, 4));
    let stop_and_go: f64 = w
        .windows(2)
        .zip(d)
        .map(|(pair, t)| snap_cost(&planned(pair, &[t], 4)))
        .sum();
    assert!(
        joint < stop_and_go,
        "joint {joint} vs stop-and-go {stop_and_go}"
    );
}
