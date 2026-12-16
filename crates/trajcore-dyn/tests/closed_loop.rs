//! Closed-loop regression tests on the depot manoeuvre.
//!
//! Bounds are set with margin above the values recorded in
//! `results/vehicle_dynamics/closed_loop.json`, so a change that makes
//! tracking clearly worse fails here.

use trajcore_dyn::model::idx;
use trajcore_dyn::scenario::{self, Setup};
use trajcore_dyn::sim::{self, Plant};

fn case(name: &str) -> Plant {
    scenario::cases()
        .into_iter()
        .find(|(n, _)| n.starts_with(name))
        .map(|(_, p)| p)
        .expect("case exists")
}

#[test]
fn reference_is_feasible_and_lqr_schedule_is_stabilising() {
    let s = Setup::new();
    let r = &s.reference;
    assert!(r.len() > 900);
    for (x, u) in r.x.iter().zip(&r.u) {
        assert!(x[idx::V] >= scenario::V_MIN - 1e-9);
        assert!(x[idx::DELTA].abs() < s.limits.delta_max);
        assert!(u[idx::OMEGA].abs() < s.limits.omega_max);
        assert!(u[idx::F].abs() < s.limits.f_max);
    }
    for w in r.u.windows(2) {
        assert!((w[1][idx::F] - w[0][idx::F]).abs() <= s.limits.f_rate_max * r.dt);
    }
    assert!(
        s.lqr.max_residual < 1e-10,
        "DARE residual {}",
        s.lqr.max_residual
    );
    assert!(s.lqr.max_spectral_radius < 1.0);
}

#[test]
fn lqr_tracks_the_whole_manoeuvre() {
    let s = Setup::new();
    let mut lqr = s.lqr.clone();
    let (_, m) = sim::run(
        &s.reference,
        &case("nominal"),
        &mut lqr,
        &s.limits,
        s.steps,
        scenario::SUBSTEPS,
    );
    assert!(m.rms_position < 0.01 && m.max_trailer < 0.02, "{m:?}");

    let mut lqr = s.lqr.clone();
    let (log, m) = sim::run(
        &s.reference,
        &case("initial offset 1 m"),
        &mut lqr,
        &s.limits,
        s.steps,
        scenario::SUBSTEPS,
    );
    assert!(m.rms_position < 0.3, "{m:?}");
    let last = log.last().unwrap();
    assert!(
        (last.x[idx::X] - last.x_ref[idx::X]).hypot(last.x[idx::Y] - last.x_ref[idx::Y]) < 0.02
    );

    let mut lqr = s.lqr.clone();
    let (_, m) = sim::run(
        &s.reference,
        &case("mass and inertia +20"),
        &mut lqr,
        &s.limits,
        s.steps,
        scenario::SUBSTEPS,
    );
    assert!(m.rms_position < 0.1, "{m:?}");
}

#[test]
fn mpc_respects_constraints_and_recovers_from_offset() {
    let s = Setup::new();
    let mut mpc = s.mpc();
    let steps = 300; // 15 s, enough to settle; the full run is in the experiment binary
    let (log, m) = sim::run(
        &s.reference,
        &case("initial offset 3 m"),
        &mut mpc,
        &s.limits,
        steps,
        scenario::SUBSTEPS,
    );
    assert_eq!(m.failures, 0);
    assert_eq!(m.input_violations, 0, "{m:?}");
    assert_eq!(m.slew_violations, 0, "{m:?}");
    assert_eq!(m.steer_stop, 0);
    assert!(m.max_input_ratio <= 1.0 + 1e-6);
    let last = log.last().unwrap();
    let err = (last.x[idx::X] - last.x_ref[idx::X]).hypot(last.x[idx::Y] - last.x_ref[idx::Y]);
    assert!(err < 0.1, "position error after 15 s: {err}");
}
