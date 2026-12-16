//! Closed-loop simulation with actuator limits, parameter mismatch and
//! disturbances, and the tracking metrics reported in the README.

use std::time::Instant;

use crate::control::{Controller, Limits};
use crate::integrate::rk4;
use crate::model::{InputVec, Params, StateVec, TractorTrailer, idx};
use crate::reference::Reference;

/// What the simulated plant does differently from the controller's model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plant {
    /// True plant parameters.
    pub params: Params,
    /// Constant longitudinal force added to the drive force [N] (grade, wind).
    pub force_disturbance: f64,
    /// Constant steering offset [rad]: the wheels sit at `delta + bias`.
    pub steer_bias: f64,
    /// Added to the reference's first state to give the initial state.
    pub initial_offset: StateVec,
}

impl Default for Plant {
    fn default() -> Self {
        Self {
            params: Params::default(),
            force_disturbance: 0.0,
            steer_bias: 0.0,
            initial_offset: StateVec::zeros(),
        }
    }
}

/// One logged control sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// Time [s].
    pub t: f64,
    /// Plant state at the start of the sample.
    pub x: StateVec,
    /// Reference state.
    pub x_ref: StateVec,
    /// Commanded input.
    pub u_cmd: InputVec,
    /// Input applied after saturation and slew limiting.
    pub u_applied: InputVec,
    /// Controller wall time [s].
    pub compute_time: f64,
}

/// Summary metrics of one closed-loop run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Metrics {
    /// RMS position error of the tractor rear axle [m].
    pub rms_position: f64,
    /// Largest position error of the tractor rear axle [m].
    pub max_position: f64,
    /// RMS position error of the trailer axle [m].
    pub rms_trailer: f64,
    /// Largest position error of the trailer axle [m].
    pub max_trailer: f64,
    /// Largest tractor heading error [rad].
    pub max_heading: f64,
    /// RMS speed error [m/s].
    pub rms_speed: f64,
    /// Samples in which the command exceeded a force or steering-rate bound.
    pub input_violations: usize,
    /// Samples in which the commanded force change exceeded the slew bound.
    pub slew_violations: usize,
    /// Samples ending with the steering at its mechanical stop.
    pub steer_stop: usize,
    /// Largest commanded `|F| / f_max` and `|omega| / omega_max`.
    pub max_input_ratio: f64,
    /// Median controller time [s].
    pub median_time: f64,
    /// 99th-percentile controller time [s].
    pub p99_time: f64,
    /// Largest controller time [s].
    pub max_time: f64,
    /// Samples in which the controller reported failure.
    pub failures: usize,
    /// Number of control samples.
    pub samples: usize,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    // p in [0, 1] and a non-empty slice: the index is in range.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pos = (p * (sorted.len() - 1) as f64).round() as usize;
    sorted[pos.min(sorted.len() - 1)]
}

/// Runs `controller` on `plant` along `reference` for `steps` samples,
/// integrating the plant with `substeps` RK4 steps per sample.
///
/// The actuator clamps the force to `f_max`, limits its change to
/// `f_rate_max dt`, clamps the steering rate to `omega_max`, and the
/// steering angle stops at `delta_max`.
#[must_use]
pub fn run(
    reference: &Reference,
    plant: &Plant,
    controller: &mut dyn Controller,
    limits: &Limits,
    steps: usize,
    substeps: usize,
) -> (Vec<Sample>, Metrics) {
    let model = TractorTrailer::new(plant.params);
    let dt = reference.dt;
    let h = dt / substeps as f64;
    let mut x = reference.x[0] + plant.initial_offset;
    let mut u_prev = reference.u[0];
    let mut log = Vec::with_capacity(steps);
    let mut m = Metrics::default();
    let tol = 1e-9;
    for k in 0..steps.min(reference.len()) {
        let t0 = Instant::now();
        let cmd = controller.command(k, &x, &u_prev);
        let compute_time = t0.elapsed().as_secs_f64();
        if !cmd.ok {
            m.failures += 1;
        }
        let u = cmd.u;
        let ratio = (u[idx::F].abs() / limits.f_max).max(u[idx::OMEGA].abs() / limits.omega_max);
        m.max_input_ratio = m.max_input_ratio.max(ratio);
        if ratio > 1.0 + tol {
            m.input_violations += 1;
        }
        let df_max = limits.f_rate_max * dt;
        if (u[idx::F] - u_prev[idx::F]).abs() > df_max * (1.0 + tol) + tol {
            m.slew_violations += 1;
        }
        let mut f = u[idx::F].clamp(-limits.f_max, limits.f_max);
        f = f.clamp(u_prev[idx::F] - df_max, u_prev[idx::F] + df_max);
        let om = u[idx::OMEGA].clamp(-limits.omega_max, limits.omega_max);
        let ua = InputVec::new(f, om);
        log.push(Sample {
            t: reference.t[k],
            x,
            x_ref: reference.x[k],
            u_cmd: u,
            u_applied: ua,
            compute_time,
        });
        let fd = plant.force_disturbance;
        let bias = plant.steer_bias;
        for _ in 0..substeps {
            x = rk4(
                |_, s| {
                    let mut sb = *s;
                    sb[idx::DELTA] += bias;
                    let mut d = model.f(&sb, &InputVec::new(ua[idx::F] + fd, ua[idx::OMEGA]));
                    // The steering rack stops at delta_max.
                    if (s[idx::DELTA] >= limits.delta_max && d[idx::DELTA] > 0.0)
                        || (s[idx::DELTA] <= -limits.delta_max && d[idx::DELTA] < 0.0)
                    {
                        d[idx::DELTA] = 0.0;
                    }
                    d
                },
                0.0,
                &x,
                h,
            );
            x[idx::DELTA] = x[idx::DELTA].clamp(-limits.delta_max, limits.delta_max);
        }
        if x[idx::DELTA].abs() >= limits.delta_max - 1e-12 {
            m.steer_stop += 1;
        }
        u_prev = ua;
    }
    finish(&TractorTrailer::new(Params::default()), &log, &mut m);
    (log, m)
}

fn finish(geom: &TractorTrailer, log: &[Sample], m: &mut Metrics) {
    let n = log.len().max(1) as f64;
    let (mut sp, mut st, mut sv) = (0.0, 0.0, 0.0);
    let mut times: Vec<f64> = Vec::with_capacity(log.len());
    for s in log {
        let dp = (s.x[idx::X] - s.x_ref[idx::X]).hypot(s.x[idx::Y] - s.x_ref[idx::Y]);
        // Trailer-axle position from the plant geometry (mass scaling does not change it).
        let dt = (geom.trailer_axle(&s.x) - geom.trailer_axle(&s.x_ref)).norm();
        let dh = (s.x[idx::THETA1] - s.x_ref[idx::THETA1]).abs();
        let dv = s.x[idx::V] - s.x_ref[idx::V];
        sp += dp * dp;
        st += dt * dt;
        sv += dv * dv;
        m.max_position = m.max_position.max(dp);
        m.max_trailer = m.max_trailer.max(dt);
        m.max_heading = m.max_heading.max(dh);
        times.push(s.compute_time);
    }
    m.rms_position = (sp / n).sqrt();
    m.rms_trailer = (st / n).sqrt();
    m.rms_speed = (sv / n).sqrt();
    times.sort_by(f64::total_cmp);
    m.median_time = percentile(&times, 0.5);
    m.p99_time = percentile(&times, 0.99);
    m.max_time = times.last().copied().unwrap_or(0.0);
    m.samples = log.len();
}
