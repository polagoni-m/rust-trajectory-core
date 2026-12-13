//! Planar tracking: a unicycle model and a time-parameterised pure-pursuit
//! controller that follows the x-y projection of a trajectory.
//!
//! This is deliberately simple. It exists to close the loop in simulation
//! and to exercise the trajectory API, not to model a real vehicle: there is
//! no actuator lag, no slip and no noise.

use std::f64::consts::PI;

use crate::error::{Error, Result};
use crate::minsnap::PolynomialTrajectory;

/// Pose of a unicycle in the plane.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UnicycleState {
    /// x [m].
    pub x: f64,
    /// y [m].
    pub y: f64,
    /// Heading [rad], wrapped to `(-pi, pi]`.
    pub theta: f64,
}

/// Forward speed and turn rate.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UnicycleCommand {
    /// Forward speed [m/s].
    pub v: f64,
    /// Yaw rate [rad/s].
    pub omega: f64,
}

impl UnicycleState {
    /// Integrates `x' = v cos(theta), y' = v sin(theta), theta' = omega`
    /// exactly over `dt` for a constant command.
    ///
    /// ```
    /// use std::f64::consts::PI;
    /// use trajcore::tracking::{UnicycleCommand, UnicycleState};
    ///
    /// // Half a circle of radius 1: v = 1, omega = 1 for pi seconds.
    /// let s = UnicycleState::default().step(UnicycleCommand { v: 1.0, omega: 1.0 }, PI);
    /// assert!(s.x.abs() < 1e-12 && (s.y - 2.0).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn step(self, cmd: UnicycleCommand, dt: f64) -> Self {
        let UnicycleCommand { v, omega } = cmd;
        let theta_next = self.theta + omega * dt;
        let (x, y) = if omega.abs() < 1e-9 {
            (
                self.x + v * self.theta.cos() * dt,
                self.y + v * self.theta.sin() * dt,
            )
        } else {
            let r = v / omega;
            (
                self.x + r * (theta_next.sin() - self.theta.sin()),
                self.y - r * (theta_next.cos() - self.theta.cos()),
            )
        };
        Self {
            x,
            y,
            theta: wrap_angle(theta_next),
        }
    }
}

/// Wraps an angle to `(-pi, pi]`.
#[must_use]
pub fn wrap_angle(a: f64) -> f64 {
    let w = (a + PI).rem_euclid(2.0 * PI) - PI;
    if w <= -PI { w + 2.0 * PI } else { w }
}

/// One point of the planar reference: time, position and speed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathPoint {
    /// Time stamp [s].
    pub t: f64,
    /// x [m].
    pub x: f64,
    /// y [m].
    pub y: f64,
    /// Planar speed [m/s].
    pub speed: f64,
}

/// Samples the x-y projection of `traj` every `dt` seconds.
///
/// # Errors
/// [`Error::InvalidParameter`] if `dt` is not positive and finite.
pub fn reference_path(traj: &PolynomialTrajectory, dt: f64) -> Result<Vec<PathPoint>> {
    if !(dt > 0.0 && dt.is_finite()) {
        return Err(Error::InvalidParameter {
            name: "dt",
            reason: "must be positive and finite",
        });
    }
    Ok(traj
        .samples(dt)
        .map(|(t, s)| PathPoint {
            t,
            x: s.position.x,
            y: s.position.y,
            speed: s.velocity.xy().norm(),
        })
        .collect())
}

/// Anything that maps the current pose and time to a command.
pub trait TrackingController {
    /// Computes the command for pose `state` at time `t`.
    fn command(&mut self, state: &UnicycleState, t: f64) -> UnicycleCommand;
}

/// Pure-pursuit gains and limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PurePursuitConfig {
    /// Look-ahead distance along the path [m].
    pub lookahead: f64,
    /// Gain on the along-track error of the time-indexed reference [1/s].
    pub along_track_gain: f64,
    /// Speed limit [m/s].
    pub max_speed: f64,
    /// Turn-rate limit [rad/s].
    pub max_omega: f64,
}

impl Default for PurePursuitConfig {
    fn default() -> Self {
        Self {
            lookahead: 0.4,
            along_track_gain: 1.0,
            max_speed: 3.0,
            max_omega: 3.0,
        }
    }
}

/// Pure pursuit on a time-stamped path.
///
/// Steering: pick the first path point at least `lookahead` ahead of the
/// closest point and command the curvature of the arc through it,
/// `kappa = 2 y_body / L^2`. Speed: the reference speed at the current time
/// plus a proportional correction of the along-track error to the
/// time-indexed reference point. The controller borrows the path, so the
/// borrow checker guarantees the path outlives it.
#[derive(Debug, Clone)]
pub struct PurePursuit<'p> {
    path: &'p [PathPoint],
    config: PurePursuitConfig,
    cursor: usize,
}

impl<'p> PurePursuit<'p> {
    /// Creates a controller for a non-empty path.
    ///
    /// # Errors
    /// [`Error::InvalidParameter`] for an empty path or non-positive limits.
    pub fn new(path: &'p [PathPoint], config: PurePursuitConfig) -> Result<Self> {
        if path.is_empty() {
            return Err(Error::InvalidParameter {
                name: "path",
                reason: "must not be empty",
            });
        }
        for (name, value) in [
            ("lookahead", config.lookahead),
            ("max_speed", config.max_speed),
            ("max_omega", config.max_omega),
        ] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(Error::InvalidParameter {
                    name,
                    reason: "must be positive and finite",
                });
            }
        }
        if !(config.along_track_gain >= 0.0 && config.along_track_gain.is_finite()) {
            return Err(Error::InvalidParameter {
                name: "along_track_gain",
                reason: "must be non-negative and finite",
            });
        }
        Ok(Self {
            path,
            config,
            cursor: 0,
        })
    }

    /// Reference point at time `t` (linear interpolation, clamped).
    fn reference_at(&self, t: f64) -> PathPoint {
        let idx = self.path.partition_point(|p| p.t < t);
        if idx == 0 {
            return self.path[0];
        }
        let Some(&next) = self.path.get(idx) else {
            return self.path[self.path.len() - 1];
        };
        let prev = self.path[idx - 1];
        let frac = if next.t > prev.t {
            (t - prev.t) / (next.t - prev.t)
        } else {
            0.0
        };
        let lerp = |from: f64, to: f64| from + frac * (to - from);
        PathPoint {
            t,
            x: lerp(prev.x, next.x),
            y: lerp(prev.y, next.y),
            speed: lerp(prev.speed, next.speed),
        }
    }
}

impl TrackingController for PurePursuit<'_> {
    fn command(&mut self, state: &UnicycleState, t: f64) -> UnicycleCommand {
        let dist2 = |p: &PathPoint| (p.x - state.x).powi(2) + (p.y - state.y).powi(2);

        // Advance the closest-point cursor monotonically within a window.
        let window_end = (self.cursor + 200).min(self.path.len());
        if let Some((i, _)) = self.path[self.cursor..window_end]
            .iter()
            .enumerate()
            .min_by(|a, b| dist2(a.1).total_cmp(&dist2(b.1)))
        {
            self.cursor += i;
        }

        let l2 = self.config.lookahead * self.config.lookahead;
        let target = self.path[self.cursor..]
            .iter()
            .find(|p| dist2(p) >= l2)
            .unwrap_or(&self.path[self.path.len() - 1]);

        let (dx, dy) = (target.x - state.x, target.y - state.y);
        let (s, c) = state.theta.sin_cos();
        let y_body = -s * dx + c * dy;
        let d2 = dx * dx + dy * dy;
        let curvature = if d2 > 1e-12 { 2.0 * y_body / d2 } else { 0.0 };

        let reference = self.reference_at(t);
        let along = c * (reference.x - state.x) + s * (reference.y - state.y);
        let v = (reference.speed + self.config.along_track_gain * along)
            .clamp(0.0, self.config.max_speed);
        let omega = (v * curvature).clamp(-self.config.max_omega, self.config.max_omega);
        UnicycleCommand { v, omega }
    }
}

/// One step of a closed-loop simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackingSample {
    /// Time [s].
    pub t: f64,
    /// Pose at `t`.
    pub state: UnicycleState,
    /// Command applied over `[t, t + dt)`.
    pub command: UnicycleCommand,
    /// Distance from the pose to the reference polyline [m].
    pub cross_track_error: f64,
}

/// Distance from `(x, y)` to the polyline through `path`.
#[must_use]
pub fn distance_to_path(path: &[PathPoint], x: f64, y: f64) -> f64 {
    if path.len() == 1 {
        return (path[0].x - x).hypot(path[0].y - y);
    }
    path.windows(2)
        .map(|w| {
            let (ax, ay, bx, by) = (w[0].x, w[0].y, w[1].x, w[1].y);
            let (ex, ey) = (bx - ax, by - ay);
            let len2 = ex * ex + ey * ey;
            let s = if len2 > 0.0 {
                (((x - ax) * ex + (y - ay) * ey) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (ax + s * ex - x).hypot(ay + s * ey - y)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Runs `controller` on the unicycle from `initial` for `duration` seconds.
///
/// # Errors
/// [`Error::InvalidParameter`] if `dt` or `duration` is not positive and finite.
pub fn simulate<C: TrackingController + ?Sized>(
    controller: &mut C,
    path: &[PathPoint],
    initial: UnicycleState,
    dt: f64,
    duration: f64,
) -> Result<Vec<TrackingSample>> {
    if !(dt > 0.0 && dt.is_finite() && duration > 0.0 && duration.is_finite()) {
        return Err(Error::InvalidParameter {
            name: "dt/duration",
            reason: "must be positive and finite",
        });
    }
    let raw = (duration / dt).ceil();
    // Finite and positive; simulation lengths are far below 2^53.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = raw as usize;
    let mut state = initial;
    let mut out = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let t = k as f64 * dt;
        let command = controller.command(&state, t);
        out.push(TrackingSample {
            t,
            state,
            command,
            cross_track_error: distance_to_path(path, state.x, state.y),
        });
        state = state.step(command, dt);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::minsnap::{Limits, plan};
    use nalgebra::Vector3;

    #[test]
    fn wrap_angle_range() {
        for a in [-7.0, -PI, -1.0, 0.0, 1.0, PI, 7.0, 100.0] {
            let w = wrap_angle(a);
            assert!(w > -PI - 1e-12 && w <= PI + 1e-12);
            assert!(
                ((w - a) / (2.0 * PI))
                    .round()
                    .mul_add(-2.0 * PI, w - a)
                    .abs()
                    < 1e-9
            );
        }
    }

    #[test]
    fn straight_line_step() {
        let s = UnicycleState::default().step(UnicycleCommand { v: 2.0, omega: 0.0 }, 0.5);
        assert!((s.x - 1.0).abs() < 1e-15 && s.y.abs() < 1e-15);
    }

    #[test]
    fn tracks_a_min_snap_path_closely() {
        let wps = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(3.0, 0.0, 0.0),
            Vector3::new(4.0, 2.0, 0.0),
            Vector3::new(2.0, 4.0, 0.0),
        ];
        let limits = Limits {
            max_velocity: 1.0,
            max_acceleration: 1.0,
            limit_utilisation: 0.9,
        };
        let traj = plan(&wps, &limits).unwrap();
        let path = reference_path(&traj, 0.02).unwrap();
        let mut pp = PurePursuit::new(&path, PurePursuitConfig::default()).unwrap();
        let log = simulate(
            &mut pp,
            &path,
            UnicycleState::default(),
            0.02,
            traj.duration() + 2.0,
        )
        .unwrap();
        let max_cte = log.iter().map(|s| s.cross_track_error).fold(0.0, f64::max);
        let end = log.last().unwrap().state;
        assert!(max_cte < 0.15, "max cross-track error {max_cte}");
        assert!((end.x - 2.0).hypot(end.y - 4.0) < 0.2, "end {end:?}");
    }

    #[test]
    fn rejects_bad_configuration() {
        let path = [PathPoint {
            t: 0.0,
            x: 0.0,
            y: 0.0,
            speed: 0.0,
        }];
        assert!(PurePursuit::new(&[], PurePursuitConfig::default()).is_err());
        let bad = PurePursuitConfig {
            lookahead: 0.0,
            ..PurePursuitConfig::default()
        };
        assert!(PurePursuit::new(&path, bad).is_err());
    }
}
