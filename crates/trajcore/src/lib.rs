//! # trajcore
//!
//! Trajectory generation and tracking for robots, in safe Rust.
//!
//! * [`minsnap`]: minimum-snap (or minimum-jerk, ...) piecewise polynomials
//!   through 3D waypoints, solved in closed form from the KKT system of an
//!   equality-constrained QP, with time allocation and limit-based rescaling.
//! * [`time_alloc`]: segment-duration heuristics behind a [`TimeAllocator`] trait.
//! * [`profile`]: trapezoidal and jerk-limited rest-to-rest 1D profiles.
//! * [`tracking`]: a unicycle model and a pure-pursuit controller.
//!
//! ```
//! use nalgebra::Vector3;
//! use trajcore::{plan, Limits};
//!
//! let waypoints = [
//!     Vector3::new(0.0, 0.0, 1.0),
//!     Vector3::new(4.0, 0.0, 1.0),
//!     Vector3::new(4.0, 4.0, 2.0),
//! ];
//! let traj = plan(&waypoints, &Limits::default())?;
//! for (t, state) in traj.samples(0.5) {
//!     assert!(t <= traj.duration());
//!     assert!(state.velocity.norm() <= 0.95 * 2.0 + 1e-3);
//! }
//! # Ok::<(), trajcore::Error>(())
//! ```

#![forbid(unsafe_code)]

pub mod error;
pub mod minsnap;
pub mod poly;
pub mod profile;
pub mod time_alloc;
pub mod tracking;

pub use error::{Error, Result};
pub use minsnap::{
    KktSolver, Limits, Planner, PolynomialTrajectory, SingularityCheck, State, plan,
    plan_with_durations,
};
pub use profile::{JerkLimitedProfile, Profile1D, ProfileState, TrapezoidalProfile};
pub use time_alloc::{ConstantSpeedAllocator, TimeAllocator, TrapezoidalAllocator};
pub use tracking::{PurePursuit, PurePursuitConfig, TrackingController, UnicycleState};
