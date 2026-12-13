//! Segment time allocation.
//!
//! The minimum-snap problem is solved for *fixed* segment durations; choosing
//! those durations is a separate (non-convex) problem. This module provides
//! simple heuristics behind the [`TimeAllocator`] trait so callers can plug in
//! their own.

use nalgebra::Vector3;

use crate::error::{Error, Result};

/// Smallest distance between consecutive waypoints that is accepted [m].
pub const MIN_WAYPOINT_SEPARATION: f64 = 1e-3;

/// Chooses a duration for every segment between consecutive waypoints.
pub trait TimeAllocator {
    /// Returns `waypoints.len() - 1` strictly positive durations [s].
    ///
    /// # Errors
    /// Implementations reject fewer than two waypoints, non-finite or
    /// coincident waypoints, and invalid parameters.
    fn allocate(&self, waypoints: &[Vector3<f64>]) -> Result<Vec<f64>>;
}

/// Rest-to-rest trapezoidal-velocity time for each segment, as in the C++
/// reference implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrapezoidalAllocator {
    /// Velocity limit [m/s].
    pub max_velocity: f64,
    /// Acceleration limit [m/s^2].
    pub max_acceleration: f64,
}

/// Constant cruise speed: `T_i = |w_{i+1} - w_i| / speed`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantSpeedAllocator {
    /// Nominal speed [m/s].
    pub speed: f64,
}

/// Time of a rest-to-rest trapezoidal velocity profile over `distance`.
///
/// Returns `0` for a non-positive distance.
///
/// # Errors
/// [`Error::InvalidLimits`] if either limit is not strictly positive.
///
/// ```
/// use trajcore::time_alloc::trapezoidal_time;
/// // Long move: cruise phase. d / v + v / a = 10 / 2 + 2 / 1 = 7 s.
/// assert!((trapezoidal_time(10.0, 2.0, 1.0).unwrap() - 7.0).abs() < 1e-12);
/// // Short move: triangular profile, 2 * sqrt(d / a).
/// assert!((trapezoidal_time(1.0, 2.0, 1.0).unwrap() - 2.0).abs() < 1e-12);
/// ```
pub fn trapezoidal_time(distance: f64, v_max: f64, a_max: f64) -> Result<f64> {
    if distance <= 0.0 {
        return Ok(0.0);
    }
    if !(v_max > 0.0 && a_max > 0.0) {
        return Err(Error::InvalidLimits("limits must be positive"));
    }
    let d_ramp = v_max * v_max / a_max;
    if distance >= d_ramp {
        Ok(distance / v_max + v_max / a_max)
    } else {
        Ok(2.0 * (distance / a_max).sqrt())
    }
}

/// Validates the waypoint list and returns the consecutive distances.
///
/// # Errors
/// [`Error::TooFewWaypoints`], [`Error::NonFiniteWaypoint`] or
/// [`Error::CoincidentWaypoints`].
pub fn segment_lengths(waypoints: &[Vector3<f64>]) -> Result<Vec<f64>> {
    if waypoints.len() < 2 {
        return Err(Error::TooFewWaypoints(waypoints.len()));
    }
    if let Some(i) = waypoints
        .iter()
        .position(|w| !w.iter().all(|x| x.is_finite()))
    {
        return Err(Error::NonFiniteWaypoint(i));
    }
    waypoints
        .windows(2)
        .enumerate()
        .map(|(i, pair)| {
            let dist = (pair[1] - pair[0]).norm();
            if dist < MIN_WAYPOINT_SEPARATION {
                Err(Error::CoincidentWaypoints {
                    first: i,
                    second: i + 1,
                })
            } else {
                Ok(dist)
            }
        })
        .collect()
}

impl TimeAllocator for TrapezoidalAllocator {
    fn allocate(&self, waypoints: &[Vector3<f64>]) -> Result<Vec<f64>> {
        segment_lengths(waypoints)?
            .into_iter()
            .map(|d| trapezoidal_time(d, self.max_velocity, self.max_acceleration))
            .collect()
    }
}

impl TimeAllocator for ConstantSpeedAllocator {
    fn allocate(&self, waypoints: &[Vector3<f64>]) -> Result<Vec<f64>> {
        if !(self.speed > 0.0 && self.speed.is_finite()) {
            return Err(Error::InvalidLimits("speed must be positive and finite"));
        }
        Ok(segment_lengths(waypoints)?
            .into_iter()
            .map(|d| d / self.speed)
            .collect())
    }
}

/// Any closure `Fn(&[Vector3<f64>]) -> Result<Vec<f64>>` is an allocator.
impl<F> TimeAllocator for F
where
    F: Fn(&[Vector3<f64>]) -> Result<Vec<f64>>,
{
    fn allocate(&self, waypoints: &[Vector3<f64>]) -> Result<Vec<f64>> {
        self(waypoints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wps() -> Vec<Vector3<f64>> {
        vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(3.0, 4.0, 0.0),
            Vector3::new(3.0, 4.0, 0.5),
        ]
    }

    #[test]
    fn trapezoidal_is_continuous_at_the_ramp_distance() {
        let (v, a) = (2.0, 1.5);
        let d = v * v / a;
        let left = trapezoidal_time(d * (1.0 - 1e-12), v, a).unwrap();
        let right = trapezoidal_time(d, v, a).unwrap();
        assert!((left - right).abs() < 1e-9);
    }

    #[test]
    fn trapezoidal_rejects_bad_limits() {
        assert!(trapezoidal_time(1.0, 0.0, 1.0).is_err());
        assert!(trapezoidal_time(1.0, 1.0, f64::NAN).is_err());
        assert_eq!(trapezoidal_time(0.0, 0.0, 0.0), Ok(0.0));
    }

    #[test]
    fn constant_speed_divides_lengths() {
        let t = ConstantSpeedAllocator { speed: 2.0 }
            .allocate(&wps())
            .unwrap();
        assert_eq!(t.len(), 2);
        assert!((t[0] - 2.5).abs() < 1e-12);
        assert!((t[1] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn closures_are_allocators() {
        let fixed = |w: &[Vector3<f64>]| Ok(vec![1.0; w.len() - 1]);
        assert_eq!(fixed.allocate(&wps()).unwrap(), vec![1.0, 1.0]);
    }

    #[test]
    fn rejects_degenerate_waypoints() {
        let mut w = wps();
        w[1] = w[0];
        assert_eq!(
            segment_lengths(&w),
            Err(Error::CoincidentWaypoints {
                first: 0,
                second: 1
            })
        );
        w[1].x = f64::NAN;
        assert_eq!(segment_lengths(&w), Err(Error::NonFiniteWaypoint(1)));
        assert_eq!(segment_lengths(&w[..1]), Err(Error::TooFewWaypoints(1)));
    }
}
