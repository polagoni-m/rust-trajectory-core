//! The evaluation set-up shared by the experiment binary and the
//! closed-loop regression test: the planned manoeuvre, the controller
//! configuration and the robustness cases, plus the open-loop input
//! histories used to validate the model against the reference simulation.

use nalgebra::Vector3;
use trajcore::{Planner, PolynomialTrajectory};

use crate::control::{Limits, LinearPoint, Weights, linearize_along};
use crate::lqr::GainScheduledLqr;
use crate::model::{InputVec, Params, StateVec, TractorTrailer, idx};
use crate::mpc::LtvMpc;
use crate::reference::{self, Reference};
use crate::sim::Plant;

/// Control period [s].
pub const DT: f64 = 0.05;
/// RK4 sub-steps per control period (plant and discrete model).
pub const SUBSTEPS: usize = 5;
/// MPC horizon [samples] (2 s).
pub const HORIZON: usize = 40;
/// The reference is the part of the plan with speed at least this [m/s].
pub const V_MIN: f64 = 1.0;

/// Waypoints of the depot manoeuvre (z = 0): a run-up along x, a 3.5 m
/// lane change, a left turn of about 90 degrees and a run-out along y.
/// The minimum-snap path does not stay on the straight lines between
/// waypoints: near the rest points at either end it bends (the reference
/// window starts and ends with about 15 degrees of steering).
#[must_use]
pub fn waypoints() -> Vec<Vector3<f64>> {
    [
        (0.0, 0.0),
        (25.0, 0.0),
        (50.0, 0.0),
        (75.0, 3.5),
        (100.0, 3.5),
        (120.0, 6.0),
        (132.0, 16.0),
        (136.0, 32.0),
        (136.0, 55.0),
        (136.0, 80.0),
    ]
    .iter()
    .map(|&(x, y)| Vector3::new(x, y, 0.0))
    .collect()
}

/// Cruise speed used for the segment durations [m/s].
pub const CRUISE_SPEED: f64 = 5.0;

/// Stretch of the first and last segment, which start and end at rest. With
/// 2 the peak tangential acceleration is 0.90 m/s^2 and the reference force
/// exceeds the 15 kN limit; with 3 both stay inside the limits.
pub const END_SEGMENT_FACTOR: f64 = 3.0;

/// Segment durations: length over the cruise speed, stretched by
/// [`END_SEGMENT_FACTOR`] on the first and last segment.
///
/// The library's trapezoidal allocator treats every segment as
/// rest-to-rest, which makes the minimum-snap speed dip at each waypoint
/// (to 0.64 m/s on this path); a vehicle that should keep rolling through
/// the waypoints needs cruise-speed timing instead.
#[must_use]
pub fn durations() -> Vec<f64> {
    let w = waypoints();
    let n = w.len() - 1;
    (0..n)
        .map(|i| {
            let t = (w[i + 1] - w[i]).norm() / CRUISE_SPEED;
            if i == 0 || i == n - 1 {
                END_SEGMENT_FACTOR * t
            } else {
                t
            }
        })
        .collect()
}

/// Plans the minimum-snap path of the tractor rear axle with
/// [`durations`].
///
/// # Panics
/// If the planner rejects the fixed waypoint set (it does not).
#[must_use]
pub fn path() -> PolynomialTrajectory {
    Planner::new()
        .plan_with_durations(&waypoints(), &durations())
        .expect("planning the depot manoeuvre")
}

/// Everything the closed-loop comparison needs, built once.
#[derive(Debug, Clone)]
pub struct Setup {
    /// Nominal model used by both controllers.
    pub model: TractorTrailer,
    /// Planned path.
    pub path: PolynomialTrajectory,
    /// Sampled reference.
    pub reference: Reference,
    /// Linearisation along the reference.
    pub lin: Vec<LinearPoint>,
    /// Weights shared by LQR and MPC.
    pub weights: Weights,
    /// Actuator limits.
    pub limits: Limits,
    /// Gain-scheduled LQR.
    pub lqr: GainScheduledLqr,
    /// Number of closed-loop samples (reference length minus the horizon).
    pub steps: usize,
}

impl Setup {
    /// Builds the nominal set-up.
    ///
    /// # Panics
    /// If the reference or the LQR schedule cannot be built (they can for the
    /// fixed manoeuvre; the tests check it).
    #[must_use]
    pub fn new() -> Self {
        let model = TractorTrailer::new(Params::default());
        let path = path();
        let (t0, t1) = reference::speed_window(&path, V_MIN).expect("speed window");
        let reference = reference::build(&path, &model, t0, t1, DT, 20).expect("reference");
        let lin = linearize_along(&model, &reference, SUBSTEPS);
        let weights = Weights::default();
        let limits = Limits::default();
        let lqr = GainScheduledLqr::new(&reference, &lin, &weights).expect("LQR schedule");
        let steps = reference.len() - HORIZON - 1;
        Self {
            model,
            path,
            reference,
            lin,
            weights,
            limits,
            lqr,
            steps,
        }
    }

    /// A fresh MPC on this set-up.
    #[must_use]
    pub fn mpc(&self) -> LtvMpc {
        LtvMpc::new(
            &self.reference,
            &self.lin,
            self.weights,
            self.limits,
            HORIZON,
            self.lqr.clone(),
        )
    }
}

impl Default for Setup {
    fn default() -> Self {
        Self::new()
    }
}

/// The robustness cases: name and plant.
#[must_use]
pub fn cases() -> Vec<(&'static str, Plant)> {
    let nominal = Plant::default();
    let mut offset = StateVec::zeros();
    // 1 m to the left of the path at the start (the run-up is along +x),
    // with a 0.05 rad heading error.
    offset[idx::Y] = 1.0;
    offset[idx::THETA1] = 0.05;
    let with_offset = Plant {
        initial_offset: offset,
        ..nominal
    };
    let mut big = StateVec::zeros();
    big[idx::Y] = 3.0;
    let with_big_offset = Plant {
        initial_offset: big,
        ..nominal
    };
    let light = Plant {
        params: Params::default().with_mass_scale(0.8),
        ..nominal
    };
    let heavy = Plant {
        params: Params::default().with_mass_scale(1.2),
        ..nominal
    };
    let headwind = Plant {
        force_disturbance: -3000.0,
        ..nominal
    };
    let bias = Plant {
        steer_bias: 0.02,
        ..nominal
    };
    let combined = Plant {
        params: Params::default().with_mass_scale(1.2),
        force_disturbance: -3000.0,
        steer_bias: 0.02,
        initial_offset: offset,
    };
    vec![
        ("nominal", nominal),
        ("initial offset 1 m, 0.05 rad", with_offset),
        ("initial offset 3 m", with_big_offset),
        ("mass and inertia -20 %", light),
        ("mass and inertia +20 %", heavy),
        ("force disturbance -3 kN", headwind),
        ("steering bias 0.02 rad", bias),
        ("combined (+20 %, -3 kN, bias, offset)", combined),
    ]
}

/// Open-loop input history of the driven validation case.
#[must_use]
pub fn driven_input(t: f64) -> InputVec {
    InputVec::new(2000.0 + 4000.0 * (0.4 * t).sin(), 0.15 * (0.7 * t).sin())
}

/// Initial state of the driven validation case.
#[must_use]
pub fn driven_initial() -> StateVec {
    StateVec::from([0.0, 0.0, 0.0, 0.0, 3.0, 0.0])
}

/// Open-loop input history of the passive (unpowered) validation case:
/// no drive force, steering swept back and forth.
#[must_use]
pub fn passive_input(t: f64) -> InputVec {
    InputVec::new(0.0, 0.25 * (0.5 * t).cos())
}

/// Initial state of the passive validation case.
#[must_use]
pub fn passive_initial() -> StateVec {
    StateVec::from([0.0, 0.0, 0.0, 0.0, 4.0, 0.0])
}
