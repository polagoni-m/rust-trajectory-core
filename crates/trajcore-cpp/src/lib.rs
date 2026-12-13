//! Safe Rust handle to the C++ reference planner (`cpp_reference/`).
//!
//! Used only for parity tests and benchmarks. All `unsafe` code of the
//! project lives in this file, behind a small RAII wrapper: the raw pointer
//! is created by the C++ side, owned by [`CppTrajectory`], and released
//! exactly once in [`Drop`].

#![warn(clippy::undocumented_unsafe_blocks)]

use std::ffi::c_int;
use std::ptr::NonNull;

use nalgebra::Vector3;

mod ffi {
    use std::ffi::c_int;

    /// Opaque C++ object.
    #[repr(C)]
    pub struct MinsnapTrajectory {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub fn minsnap_plan(
            waypoints_xyz: *const f64,
            n_waypoints: usize,
            max_velocity: f64,
            max_acceleration: f64,
            limit_utilisation: f64,
            order: c_int,
            out: *mut *mut MinsnapTrajectory,
        ) -> c_int;
        pub fn minsnap_plan_with_durations(
            waypoints_xyz: *const f64,
            n_waypoints: usize,
            durations: *const f64,
            order: c_int,
            out: *mut *mut MinsnapTrajectory,
        ) -> c_int;
        pub fn minsnap_free(traj: *mut MinsnapTrajectory);
        pub fn minsnap_duration(traj: *const MinsnapTrajectory) -> f64;
        pub fn minsnap_num_segments(traj: *const MinsnapTrajectory) -> usize;
        pub fn minsnap_segment_durations(traj: *const MinsnapTrajectory, out: *mut f64);
        pub fn minsnap_derivative(traj: *const MinsnapTrajectory, t: f64, d: c_int, out: *mut f64);
    }
}

/// The C++ planner rejected its input (it threw `TrajectoryError`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CppError(pub i32);

impl std::fmt::Display for CppError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "C++ planner failed with code {}", self.0)
    }
}

impl std::error::Error for CppError {}

/// Owned C++ `PolynomialTrajectory`.
#[derive(Debug)]
pub struct CppTrajectory {
    ptr: NonNull<ffi::MinsnapTrajectory>,
}

// SAFETY: the C++ object is immutable after construction and all accessors
// are const, so sharing or moving it across threads is sound.
unsafe impl Send for CppTrajectory {}
// SAFETY: see above; no interior mutability on the C++ side.
unsafe impl Sync for CppTrajectory {}

fn flatten(waypoints: &[Vector3<f64>]) -> Vec<f64> {
    waypoints.iter().flat_map(|w| [w.x, w.y, w.z]).collect()
}

fn order_to_c(order: usize) -> c_int {
    c_int::try_from(order).unwrap_or(c_int::MAX)
}

impl CppTrajectory {
    fn from_raw(code: c_int, raw: *mut ffi::MinsnapTrajectory) -> Result<Self, CppError> {
        match (code, NonNull::new(raw)) {
            (0, Some(ptr)) => Ok(Self { ptr }),
            (c, _) => Err(CppError(if c == 0 { -1 } else { c })),
        }
    }

    /// `PolynomialTrajectory::plan` (trapezoidal allocation + rescaling).
    ///
    /// # Errors
    /// [`CppError`] when the C++ code throws.
    pub fn plan(
        waypoints: &[Vector3<f64>],
        max_velocity: f64,
        max_acceleration: f64,
        limit_utilisation: f64,
        order: usize,
    ) -> Result<Self, CppError> {
        let flat = flatten(waypoints);
        let mut raw = std::ptr::null_mut();
        // SAFETY: `flat` holds 3 * waypoints.len() doubles and outlives the
        // call; `raw` is a valid out-pointer. The callee copies its inputs.
        let code = unsafe {
            ffi::minsnap_plan(
                flat.as_ptr(),
                waypoints.len(),
                max_velocity,
                max_acceleration,
                limit_utilisation,
                order_to_c(order),
                &raw mut raw,
            )
        };
        Self::from_raw(code, raw)
    }

    /// `PolynomialTrajectory::planWithDurations`.
    ///
    /// # Errors
    /// [`CppError`] when the C++ code throws, or when the number of durations
    /// is not `waypoints.len() - 1` (checked here, because the C side trusts it).
    pub fn plan_with_durations(
        waypoints: &[Vector3<f64>],
        durations: &[f64],
        order: usize,
    ) -> Result<Self, CppError> {
        if waypoints.len() < 2 || durations.len() + 1 != waypoints.len() {
            return Err(CppError(3));
        }
        let flat = flatten(waypoints);
        let mut raw = std::ptr::null_mut();
        // SAFETY: `flat` has 3 * n doubles and `durations` has n - 1 doubles
        // (checked above), both alive for the duration of the call.
        let code = unsafe {
            ffi::minsnap_plan_with_durations(
                flat.as_ptr(),
                waypoints.len(),
                durations.as_ptr(),
                order_to_c(order),
                &raw mut raw,
            )
        };
        Self::from_raw(code, raw)
    }

    /// Total duration [s].
    #[must_use]
    pub fn duration(&self) -> f64 {
        // SAFETY: `ptr` is a live object owned by `self`.
        unsafe { ffi::minsnap_duration(self.ptr.as_ptr()) }
    }

    /// Segment durations [s].
    #[must_use]
    pub fn segment_durations(&self) -> Vec<f64> {
        // SAFETY: `ptr` is live; the buffer has exactly num_segments slots.
        unsafe {
            let n = ffi::minsnap_num_segments(self.ptr.as_ptr());
            let mut out = vec![0.0; n];
            ffi::minsnap_segment_durations(self.ptr.as_ptr(), out.as_mut_ptr());
            out
        }
    }

    /// `d`-th derivative at time `t`.
    #[must_use]
    pub fn derivative(&self, t: f64, d: usize) -> Vector3<f64> {
        let mut out = [0.0; 3];
        // SAFETY: `ptr` is live and `out` has room for three doubles.
        unsafe { ffi::minsnap_derivative(self.ptr.as_ptr(), t, order_to_c(d), out.as_mut_ptr()) };
        Vector3::from(out)
    }
}

impl Drop for CppTrajectory {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from the C++ allocator via minsnap_plan* and is
        // freed exactly once, here.
        unsafe { ffi::minsnap_free(self.ptr.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_and_frees() {
        let wps = [Vector3::zeros(), Vector3::new(1.0, 0.0, 0.0)];
        let t = CppTrajectory::plan_with_durations(&wps, &[2.0], 4).unwrap();
        assert!((t.duration() - 2.0).abs() < 1e-15);
        assert!((t.derivative(1.0, 0).x - 0.5).abs() < 1e-12);
        assert_eq!(t.segment_durations(), vec![2.0]);
    }

    #[test]
    fn exceptions_become_errors() {
        let wps = [Vector3::zeros(), Vector3::zeros()];
        assert!(CppTrajectory::plan(&wps, 2.0, 2.0, 0.95, 4).is_err());
        assert!(CppTrajectory::plan_with_durations(&wps, &[1.0, 2.0], 4).is_err());
        assert!(CppTrajectory::plan_with_durations(&wps, &[-1.0], 4).is_err());
    }
}
