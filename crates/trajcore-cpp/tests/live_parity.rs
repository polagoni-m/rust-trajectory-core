//! Live parity: run the C++ reference and the Rust port side by side on
//! pseudo-random waypoint sets and compare durations and derivatives 0..4.
//!
//! Set `PARITY_REPORT=<path>` to write the summary as CSV.

use std::fmt::Write as _;

use nalgebra::Vector3;
use trajcore::{Limits, Planner, SingularityCheck};
use trajcore_cpp::CppTrajectory;

/// Small deterministic generator (64-bit LCG) so the test needs no RNG crate.
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Top 53 bits -> [0, 1).
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

fn random_waypoints(rng: &mut Lcg, n: usize) -> Vec<Vector3<f64>> {
    let mut w = vec![Vector3::new(0.0, 0.0, 1.0)];
    while w.len() < n {
        let step = Vector3::new(
            rng.range(-3.0, 3.0),
            rng.range(-3.0, 3.0),
            rng.range(-0.5, 0.5),
        );
        if step.norm() > 0.5 {
            w.push(w[w.len() - 1] + step);
        }
    }
    w
}

#[derive(Default)]
struct Worst {
    compared: usize,
    cpp_rejected: usize,
    rel: f64,
    abs: [f64; 5],
    duration: f64,
}

/// Compares one planning problem. When the C++ side rejects it as singular,
/// the Rust port in C++-compatible mode must reject it too, and the default
/// (residual-checked) Rust result must still satisfy the waypoints.
fn compare(
    rust: Result<trajcore::PolynomialTrajectory, trajcore::Error>,
    rust_pivots: &Result<trajcore::PolynomialTrajectory, trajcore::Error>,
    cpp: Result<CppTrajectory, trajcore_cpp::CppError>,
    worst: &mut Worst,
) {
    let rust = rust.expect("Rust port (residual check) plans every random set");
    let Ok(cpp) = cpp else {
        assert!(
            rust_pivots.is_err(),
            "C++ rejected a set the pivot-checked port accepted"
        );
        worst.cpp_rejected += 1;
        for (i, w) in rust.waypoints().iter().enumerate() {
            let t = rust.segment_start_times()[i];
            assert!((rust.position(t) - w).norm() < 1e-6);
        }
        return;
    };
    assert!(
        rust_pivots.is_ok(),
        "pivot-checked port rejected a set C++ accepted"
    );
    worst.compared += 1;
    for (a, b) in rust.segment_durations().iter().zip(cpp.segment_durations()) {
        worst.duration = worst.duration.max((a - b).abs());
    }
    let n = 300;
    for i in 0..=n {
        let t = rust.duration() * f64::from(i) / f64::from(n);
        for (d, slot) in worst.abs.iter_mut().enumerate() {
            let (r, c) = (rust.derivative(t, d), cpp.derivative(t, d));
            let diff = (r - c).amax();
            *slot = slot.max(diff);
            worst.rel = worst.rel.max(diff / (1.0 + c.amax()));
        }
    }
}

/// The C++ rank test rejects every single-segment minimum-crackle problem,
/// although one segment with 2r boundary conditions has a unique closed-form
/// solution. The pivot-checked port rejects the same problems; the default
/// port returns the closed-form nonic.
#[test]
fn cpp_rejects_single_segment_min_crackle_that_rust_solves() {
    let w = [Vector3::new(0.3, 4.1, 0.2), Vector3::new(2.9, 1.0, 0.7)];
    let planner = Planner::new().order(5);
    for t in [0.1, 1.0, 1.5, 4.0, 30.0] {
        assert!(
            CppTrajectory::plan_with_durations(&w, &[t], 5).is_err(),
            "C++ accepted T = {t}"
        );
        assert!(
            planner
                .singularity_check(SingularityCheck::Pivots)
                .plan_with_durations(&w, &[t])
                .is_err()
        );
        let traj = planner.plan_with_durations(&w, &[t]).unwrap();
        for i in 0..=50 {
            let tau = f64::from(i) / 50.0;
            let s = tau.powi(5)
                * (126.0 + tau * (-420.0 + tau * (540.0 + tau * (-315.0 + tau * 70.0))));
            let exact = w[0] + (w[1] - w[0]) * s;
            assert!((traj.position(tau * t) - exact).norm() < 1e-9, "T = {t}");
        }
        // Order 4 (minimum snap) on the same input is accepted by both.
        assert!(CppTrajectory::plan_with_durations(&w, &[t], 4).is_ok());
    }
}

#[test]
fn rust_and_cpp_agree_on_random_waypoint_sets() {
    let mut rng = Lcg(0x5eed_2026);
    let mut report = String::from(
        "mode,order,sets,compared,cpp_rejected,max_abs_duration_s,max_abs_position_m,max_abs_velocity,max_abs_acceleration,max_abs_jerk,max_abs_snap,max_rel_any\n",
    );
    for order in [2, 3, 4, 5] {
        let (mut fixed, mut limited) = (Worst::default(), Worst::default());
        let sets = 40;
        for _ in 0..sets {
            // In [0, 14): the truncating cast is the intent.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let n = 2 + (rng.next_f64() * 14.0) as usize;
            let w = random_waypoints(&mut rng, n);
            let d: Vec<f64> = (1..n).map(|_| rng.range(0.4, 4.0)).collect();
            let planner = Planner::new().order(order);
            let pivots = planner.singularity_check(SingularityCheck::Pivots);
            compare(
                planner.plan_with_durations(&w, &d),
                &pivots.plan_with_durations(&w, &d),
                CppTrajectory::plan_with_durations(&w, &d, order),
                &mut fixed,
            );

            let lim = Limits {
                max_velocity: rng.range(0.5, 4.0),
                max_acceleration: rng.range(0.5, 4.0),
                limit_utilisation: rng.range(0.6, 1.0),
            };
            let cpp = CppTrajectory::plan(
                &w,
                lim.max_velocity,
                lim.max_acceleration,
                lim.limit_utilisation,
                order,
            );
            compare(
                planner.plan(&w, &lim),
                &pivots.plan(&w, &lim),
                cpp,
                &mut limited,
            );
        }
        for (mode, w) in [("fixed_durations", &fixed), ("plan_with_limits", &limited)] {
            writeln!(
                report,
                "{mode},{order},{sets},{},{},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e}",
                w.compared,
                w.cpp_rejected,
                w.duration,
                w.abs[0],
                w.abs[1],
                w.abs[2],
                w.abs[3],
                w.abs[4],
                w.rel
            )
            .unwrap();
            assert!(
                w.rel < 1e-7,
                "{mode} order {order}: max relative diff {:.3e}",
                w.rel
            );
            assert!(
                w.duration < 1e-7,
                "{mode} order {order}: durations differ by {:.3e}",
                w.duration
            );
        }
    }
    print!("{report}");
    if let Some(path) = std::env::var_os("PARITY_REPORT") {
        std::fs::write(path, &report).unwrap();
    }
}
