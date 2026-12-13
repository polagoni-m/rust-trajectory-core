//! Error type shared by every module of the crate.

use thiserror::Error;

/// Everything that can go wrong while planning, profiling or tracking.
///
/// The enum is `#[non_exhaustive]` so new failure modes can be added without a
/// breaking change; match on it with a wildcard arm.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum Error {
    /// Fewer than two waypoints were given.
    #[error("need at least two waypoints, got {0}")]
    TooFewWaypoints(usize),

    /// The minimised derivative order `r` is outside the supported range.
    #[error("order r must be in [{min}, {max}], got {got}")]
    InvalidOrder {
        /// Requested order.
        got: usize,
        /// Smallest supported order.
        min: usize,
        /// Largest supported order.
        max: usize,
    },

    /// The number of segment durations does not match the number of segments.
    #[error("expected {expected} segment durations, got {got}")]
    DurationCountMismatch {
        /// `waypoints.len() - 1`.
        expected: usize,
        /// Number of durations supplied.
        got: usize,
    },

    /// A segment duration is not strictly positive and finite.
    #[error("segment {index} has duration {value}; durations must be finite and > 1e-6 s")]
    InvalidDuration {
        /// Segment index.
        index: usize,
        /// Offending value.
        value: f64,
    },

    /// A waypoint contains NaN or an infinity.
    #[error("waypoint {0} is not finite")]
    NonFiniteWaypoint(usize),

    /// Two consecutive waypoints are closer than 1 mm.
    #[error("waypoints {first} and {second} coincide")]
    CoincidentWaypoints {
        /// Index of the first waypoint.
        first: usize,
        /// Index of the second waypoint.
        second: usize,
    },

    /// A velocity, acceleration, jerk or utilisation limit is invalid.
    #[error("invalid limits: {0}")]
    InvalidLimits(&'static str),

    /// The KKT matrix of the quadratic programme is numerically singular.
    #[error("KKT system is numerically singular")]
    SingularSystem,

    /// A 1D profile was asked to cover a negative or non-finite distance.
    #[error("profile distance must be finite and >= 0, got {0}")]
    InvalidDistance(f64),

    /// A controller or simulation parameter is invalid.
    #[error("invalid parameter `{name}`: {reason}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Why it was rejected.
        reason: &'static str,
    },
}

/// Convenience alias used throughout the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;
