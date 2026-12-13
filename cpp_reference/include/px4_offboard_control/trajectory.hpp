// Extracted from github.com/polagoni-m/px4-offboard-autonomy (commit ab601c8,
// src/px4_offboard_control). Copied unchanged below this notice; MIT licence.

// Piecewise-polynomial trajectory generation through a list of waypoints.
//
// Each segment is a polynomial of degree 2r-1 per axis. The coefficients
// minimise the integral of the squared r-th derivative over the whole
// trajectory (r = 3: minimum jerk, r = 4: minimum snap), subject to
//   * passing through every waypoint,
//   * starting and ending at rest (derivatives 1..r-1 are zero),
//   * continuity of derivatives 0..r-1 at interior waypoints.
// The minimiser of this variational problem is automatically C^(2r-2) at the
// interior waypoints (for minimum snap: continuous up to and including snap),
// which the unit tests check.
//
// The equality-constrained QP is solved in closed form through its KKT system
// (Mellinger & Kumar 2011, "Minimum snap trajectory generation and control for
// quadrotors"). Segment durations come from a trapezoidal-velocity heuristic
// and are then scaled uniformly so that the sampled peak speed and
// acceleration sit at a configurable fraction of the limits. Uniform time
// scaling by a factor s maps v -> v/s and a -> a/s^2 for the same geometric
// path, so one rescale is exact.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace px4_offboard_control
{

struct TrajectoryLimits
{
  double max_velocity{2.0};      ///< [m/s], norm of the 3D velocity
  double max_acceleration{2.0};  ///< [m/s^2], norm of the 3D acceleration
  /// Target fraction of the limits after time scaling (head-room for tracking).
  double limit_utilisation{0.95};
};

struct TrajectorySample
{
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
  Eigen::Vector3d acceleration{Eigen::Vector3d::Zero()};
  Eigen::Vector3d jerk{Eigen::Vector3d::Zero()};
};

class TrajectoryError : public std::runtime_error
{
public:
  using std::runtime_error::runtime_error;
};

class PolynomialTrajectory
{
public:
  /// order_r = 3 for minimum jerk, 4 for minimum snap.
  PolynomialTrajectory() = default;

  /// Plans through `waypoints` (at least two, consecutive points distinct).
  /// Throws TrajectoryError on invalid input or a singular KKT system.
  static PolynomialTrajectory plan(
    const std::vector<Eigen::Vector3d> & waypoints,
    const TrajectoryLimits & limits, int order_r = 4);

  /// Plans with fixed segment durations (no time allocation / scaling).
  static PolynomialTrajectory planWithDurations(
    const std::vector<Eigen::Vector3d> & waypoints,
    const std::vector<double> & durations, int order_r = 4);

  /// State at time t (clamped to [0, duration]).
  TrajectorySample sample(double t) const;

  /// d-th time derivative at time t (d = 0..2r-1).
  Eigen::Vector3d derivative(double t, int d) const;

  double duration() const {return total_duration_;}
  int order() const {return r_;}
  std::size_t numSegments() const {return durations_.size();}
  const std::vector<double> & segmentDurations() const {return durations_;}
  const std::vector<Eigen::Vector3d> & waypoints() const {return waypoints_;}
  bool empty() const {return durations_.empty();}

  /// Peak sampled speed / acceleration norm over the trajectory.
  double maxSpeed(int samples_per_segment = 200) const;
  double maxAcceleration(int samples_per_segment = 200) const;

  /// Start times of each segment (size numSegments()+1, last == duration()).
  std::vector<double> segmentStartTimes() const;

private:
  int r_{4};
  std::vector<double> durations_;
  std::vector<Eigen::Vector3d> waypoints_;
  // coeffs_[seg] is (2r) x 3: column = axis, row k = coefficient of tau^k,
  // where tau = (t - t_seg) / T_seg in [0, 1].
  std::vector<Eigen::MatrixXd> coeffs_;
  double total_duration_{0.0};

  std::size_t locate(double t, double & tau) const;
};

/// Segment time for a rest-to-rest trapezoidal velocity profile.
double trapezoidalTime(double distance, double v_max, double a_max);

}  // namespace px4_offboard_control
