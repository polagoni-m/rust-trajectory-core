//! Rest-to-rest 1D motion profiles: trapezoidal (acceleration-limited) and
//! jerk-limited "S-curve" (seven phases).
//!
//! Both are built from phases of constant jerk, which makes evaluation exact:
//! within a phase the state follows a cubic in time. The trapezoidal profile
//! is the special case with infinite jerk (three constant-acceleration phases).

use crate::error::{Error, Result};

/// Position, velocity, acceleration and jerk along the profile.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ProfileState {
    /// Position [m].
    pub position: f64,
    /// Velocity [m/s].
    pub velocity: f64,
    /// Acceleration [m/s^2].
    pub acceleration: f64,
    /// Jerk [m/s^3] (zero for the trapezoidal profile except at switches).
    pub jerk: f64,
}

/// A time-parameterised 1D motion profile.
pub trait Profile1D {
    /// Total duration [s].
    fn duration(&self) -> f64;
    /// State at `t`, clamped to `[0, duration]`.
    fn state(&self, t: f64) -> ProfileState;
    /// Peak velocity reached.
    fn peak_velocity(&self) -> f64;
}

/// One constant-jerk phase and the state at its start.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Phase {
    t0: f64,
    duration: f64,
    jerk: f64,
    start: ProfileState,
}

/// Piecewise constant-jerk motion assembled from `(duration, jerk)` phases or
/// `(duration, acceleration)` phases.
#[derive(Debug, Clone, PartialEq)]
struct PhaseChain {
    phases: Vec<Phase>,
    total: f64,
}

impl PhaseChain {
    /// `phases` is a list of `(duration, jerk, acceleration_at_start_override)`.
    /// When the override is `Some(a)`, the phase starts with acceleration `a`
    /// (used by the trapezoidal profile, whose acceleration jumps).
    fn new(phases: &[(f64, f64, Option<f64>)]) -> Self {
        let mut state = ProfileState::default();
        let mut t0 = 0.0;
        let mut out = Vec::with_capacity(phases.len());
        for &(duration, jerk, accel) in phases {
            if let Some(a) = accel {
                state.acceleration = a;
            }
            state.jerk = jerk;
            out.push(Phase {
                t0,
                duration,
                jerk,
                start: state,
            });
            state = advance(state, jerk, duration);
            t0 += duration;
        }
        Self {
            phases: out,
            total: t0,
        }
    }

    fn state(&self, t: f64) -> ProfileState {
        let t = t.clamp(0.0, self.total);
        let idx = self
            .phases
            .iter()
            .rposition(|p| p.t0 <= t && p.duration > 0.0)
            .unwrap_or(0);
        let Some(p) = self.phases.get(idx) else {
            return ProfileState::default();
        };
        let dt = (t - p.t0).min(p.duration);
        let mut s = advance(p.start, p.jerk, dt);
        s.jerk = p.jerk;
        s
    }
}

/// Exact state after `dt` seconds of constant jerk `j`.
fn advance(s: ProfileState, j: f64, dt: f64) -> ProfileState {
    ProfileState {
        position: s.position
            + s.velocity * dt
            + 0.5 * s.acceleration * dt * dt
            + j * dt * dt * dt / 6.0,
        velocity: s.velocity + s.acceleration * dt + 0.5 * j * dt * dt,
        acceleration: s.acceleration + j * dt,
        jerk: j,
    }
}

fn check_distance(distance: f64) -> Result<()> {
    if distance >= 0.0 && distance.is_finite() {
        Ok(())
    } else {
        Err(Error::InvalidDistance(distance))
    }
}

fn check_limit(value: f64, what: &'static str) -> Result<()> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(Error::InvalidLimits(what))
    }
}

/// Acceleration-limited rest-to-rest profile (trapezoidal velocity).
///
/// ```
/// use trajcore::profile::{Profile1D, TrapezoidalProfile};
///
/// let p = TrapezoidalProfile::new(10.0, 2.0, 1.0)?;
/// assert!((p.duration() - 7.0).abs() < 1e-12); // 10/2 + 2/1
/// let end = p.state(p.duration());
/// assert!((end.position - 10.0).abs() < 1e-12 && end.velocity.abs() < 1e-12);
/// # Ok::<(), trajcore::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TrapezoidalProfile {
    chain: PhaseChain,
    peak_velocity: f64,
}

impl TrapezoidalProfile {
    /// Plans a move of `distance >= 0` with velocity and acceleration limits.
    ///
    /// # Errors
    /// [`Error::InvalidDistance`] or [`Error::InvalidLimits`].
    pub fn new(distance: f64, max_velocity: f64, max_acceleration: f64) -> Result<Self> {
        check_distance(distance)?;
        check_limit(max_velocity, "max_velocity must be positive and finite")?;
        check_limit(
            max_acceleration,
            "max_acceleration must be positive and finite",
        )?;
        let (v, a) = (max_velocity, max_acceleration);
        // Peak velocity: v_max if the ramps fit, otherwise sqrt(d * a) (triangle).
        let v_peak = if distance >= v * v / a {
            v
        } else {
            (distance * a).sqrt()
        };
        let t_ramp = v_peak / a;
        let t_cruise = if v_peak > 0.0 {
            (distance - v_peak * t_ramp) / v_peak
        } else {
            0.0
        }
        .max(0.0);
        let chain = PhaseChain::new(&[
            (t_ramp, 0.0, Some(a)),
            (t_cruise, 0.0, Some(0.0)),
            (t_ramp, 0.0, Some(-a)),
        ]);
        Ok(Self {
            chain,
            peak_velocity: v_peak,
        })
    }
}

impl Profile1D for TrapezoidalProfile {
    fn duration(&self) -> f64 {
        self.chain.total
    }

    fn state(&self, t: f64) -> ProfileState {
        let mut s = self.chain.state(t);
        if t >= self.chain.total {
            s.acceleration = 0.0;
        }
        s
    }

    fn peak_velocity(&self) -> f64 {
        self.peak_velocity
    }
}

/// Jerk-limited rest-to-rest profile (7-phase S-curve).
///
/// Phases: `+j, 0, -j` (accelerate), cruise, `-j, 0, +j` (decelerate). When
/// the distance is too short to reach the velocity or acceleration limit, the
/// peak velocity is lowered analytically; the constant-acceleration and
/// cruise phases then shrink to zero.
///
/// ```
/// use trajcore::profile::{JerkLimitedProfile, Profile1D};
///
/// let p = JerkLimitedProfile::new(5.0, 1.0, 2.0, 4.0)?;
/// let end = p.state(p.duration());
/// assert!((end.position - 5.0).abs() < 1e-9);
/// assert!(end.velocity.abs() < 1e-9 && end.acceleration.abs() < 1e-9);
/// # Ok::<(), trajcore::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct JerkLimitedProfile {
    chain: PhaseChain,
    peak_velocity: f64,
    peak_acceleration: f64,
}

impl JerkLimitedProfile {
    /// Plans a move of `distance >= 0` with velocity, acceleration and jerk limits.
    ///
    /// # Errors
    /// [`Error::InvalidDistance`] or [`Error::InvalidLimits`].
    pub fn new(
        distance: f64,
        max_velocity: f64,
        max_acceleration: f64,
        max_jerk: f64,
    ) -> Result<Self> {
        check_distance(distance)?;
        check_limit(max_velocity, "max_velocity must be positive and finite")?;
        check_limit(
            max_acceleration,
            "max_acceleration must be positive and finite",
        )?;
        check_limit(max_jerk, "max_jerk must be positive and finite")?;
        let (a, j) = (max_acceleration, max_jerk);

        // Distance needed to go 0 -> v -> 0 without cruising.
        let accel_time = |v: f64| {
            if v >= a * a / j {
                v / a + a / j
            } else {
                2.0 * (v / j).sqrt()
            }
        };
        let mut v = max_velocity;
        if v * accel_time(v) > distance {
            // Velocity limit unreachable: solve v * T_acc(v) = distance.
            // Case 1 (acceleration limit reached): v^2 / a + v a / j - d = 0.
            let v1 = 0.5 * a * (-a / j + (a * a / (j * j) + 4.0 * distance / a).sqrt());
            v = if v1 >= a * a / j {
                v1
            } else {
                // Case 2 (triangular acceleration): 2 v^(3/2) / sqrt(j) = d.
                (0.5 * distance * j.sqrt()).powf(2.0 / 3.0)
            };
        }
        let (tj, ta) = if v >= a * a / j {
            (a / j, v / a - a / j)
        } else {
            ((v / j).sqrt(), 0.0)
        };
        let a_peak = j * tj;
        let t_cruise = if v > 0.0 {
            ((distance - v * accel_time(v)) / v).max(0.0)
        } else {
            0.0
        };
        let ta = ta.max(0.0);
        let chain = PhaseChain::new(&[
            (tj, j, None),
            (ta, 0.0, None),
            (tj, -j, None),
            (t_cruise, 0.0, None),
            (tj, -j, None),
            (ta, 0.0, None),
            (tj, j, None),
        ]);
        Ok(Self {
            chain,
            peak_velocity: v,
            peak_acceleration: a_peak,
        })
    }

    /// Peak acceleration reached (`<= max_acceleration`).
    #[must_use]
    pub fn peak_acceleration(&self) -> f64 {
        self.peak_acceleration
    }
}

impl Profile1D for JerkLimitedProfile {
    fn duration(&self) -> f64 {
        self.chain.total
    }

    fn state(&self, t: f64) -> ProfileState {
        self.chain.state(t)
    }

    fn peak_velocity(&self) -> f64 {
        self.peak_velocity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trapezoid_triangle_case() {
        let p = TrapezoidalProfile::new(1.0, 2.0, 1.0).unwrap();
        assert!((p.duration() - 2.0).abs() < 1e-12);
        assert!((p.peak_velocity() - 1.0).abs() < 1e-12);
        let mid = p.state(1.0);
        assert!((mid.position - 0.5).abs() < 1e-12);
    }

    #[test]
    fn zero_distance_is_a_zero_length_profile() {
        let p = TrapezoidalProfile::new(0.0, 1.0, 1.0).unwrap();
        assert!(p.duration().abs() < 1e-15);
        assert_eq!(p.state(0.5).position, 0.0);
        let s = JerkLimitedProfile::new(0.0, 1.0, 1.0, 1.0).unwrap();
        assert!(s.duration().abs() < 1e-15);
    }

    #[test]
    fn s_curve_all_three_regimes_end_at_rest() {
        // (distance, v, a, j): cruise reached, accel-limited no cruise, jerk-only.
        for (d, v, a, j) in [
            (10.0, 1.0, 2.0, 4.0),
            (2.0, 5.0, 1.0, 10.0),
            (0.05, 5.0, 5.0, 1.0),
        ] {
            let p = JerkLimitedProfile::new(d, v, a, j).unwrap();
            let end = p.state(p.duration());
            assert!((end.position - d).abs() < 1e-9, "{d} {v} {a} {j}: {end:?}");
            assert!(end.velocity.abs() < 1e-9);
            assert!(end.acceleration.abs() < 1e-9);
            assert!(p.peak_velocity() <= v + 1e-12);
            assert!(p.peak_acceleration() <= a + 1e-12);
        }
    }

    #[test]
    fn rejects_invalid_input() {
        assert!(TrapezoidalProfile::new(-1.0, 1.0, 1.0).is_err());
        assert!(TrapezoidalProfile::new(1.0, 0.0, 1.0).is_err());
        assert!(JerkLimitedProfile::new(1.0, 1.0, 1.0, f64::INFINITY).is_err());
        assert!(JerkLimitedProfile::new(f64::NAN, 1.0, 1.0, 1.0).is_err());
    }
}
