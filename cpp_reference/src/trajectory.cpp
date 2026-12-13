// Extracted from github.com/polagoni-m/px4-offboard-autonomy (commit ab601c8,
// src/px4_offboard_control). Copied unchanged below this notice; MIT licence.

#include "px4_offboard_control/trajectory.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

#include <Eigen/LU>

namespace px4_offboard_control
{
namespace
{

/// Falling factorial k!/(k-d)!  (0 if d > k).
double fallingFactorial(int k, int d)
{
  if (d > k) {
    return 0.0;
  }
  double f = 1.0;
  for (int i = 0; i < d; ++i) {
    f *= static_cast<double>(k - i);
  }
  return f;
}

/// Row vector b with b[k] = d^d/dtau^d (tau^k) evaluated at tau.
Eigen::RowVectorXd basisRow(int n_coeffs, int d, double tau)
{
  Eigen::RowVectorXd row = Eigen::RowVectorXd::Zero(n_coeffs);
  for (int k = d; k < n_coeffs; ++k) {
    row(k) = fallingFactorial(k, d) * std::pow(tau, k - d);
  }
  return row;
}

/// Hessian of int_0^1 (d^r/dtau^r p)^2 dtau w.r.t. the coefficients.
Eigen::MatrixXd costHessian(int n_coeffs, int r)
{
  Eigen::MatrixXd q = Eigen::MatrixXd::Zero(n_coeffs, n_coeffs);
  for (int i = r; i < n_coeffs; ++i) {
    for (int j = r; j < n_coeffs; ++j) {
      q(i, j) = fallingFactorial(i, r) * fallingFactorial(j, r) /
        static_cast<double>(i + j - 2 * r + 1);
    }
  }
  return q;
}

}  // namespace

double trapezoidalTime(double distance, double v_max, double a_max)
{
  if (distance <= 0.0) {
    return 0.0;
  }
  if (v_max <= 0.0 || a_max <= 0.0) {
    throw TrajectoryError("limits must be positive");
  }
  const double d_ramp = v_max * v_max / a_max;  // distance to reach v_max and stop again
  if (distance >= d_ramp) {
    return distance / v_max + v_max / a_max;
  }
  return 2.0 * std::sqrt(distance / a_max);
}

PolynomialTrajectory PolynomialTrajectory::planWithDurations(
  const std::vector<Eigen::Vector3d> & waypoints,
  const std::vector<double> & durations, int order_r)
{
  if (order_r < 2 || order_r > 5) {
    throw TrajectoryError("order_r must be in [2, 5]");
  }
  if (waypoints.size() < 2) {
    throw TrajectoryError("need at least two waypoints");
  }
  if (durations.size() != waypoints.size() - 1) {
    throw TrajectoryError("need one duration per segment");
  }
  for (double t : durations) {
    if (!(t > 1e-6) || !std::isfinite(t)) {
      throw TrajectoryError("segment durations must be positive and finite");
    }
  }

  const int r = order_r;
  const int nc = 2 * r;                                   // coefficients per segment
  const int ns = static_cast<int>(durations.size());      // segments
  const int nx = nc * ns;                                 // unknowns per axis
  const int nrows = 2 * r + (ns - 1) * (r + 1);           // equality constraints

  // Cost: sum_i T_i^(1-2r) c_i^T Qhat c_i. Normalising by the largest weight
  // keeps the KKT matrix well scaled without changing the minimiser.
  const Eigen::MatrixXd qhat = costHessian(nc, r);
  std::vector<double> w(ns);
  double w_max = 0.0;
  for (int i = 0; i < ns; ++i) {
    w[i] = std::pow(durations[i], 1.0 - 2.0 * r);
    w_max = std::max(w_max, w[i]);
  }
  Eigen::MatrixXd h = Eigen::MatrixXd::Zero(nx, nx);
  for (int i = 0; i < ns; ++i) {
    h.block(i * nc, i * nc, nc, nc) = (w[i] / w_max) * qhat;
  }

  Eigen::MatrixXd a = Eigen::MatrixXd::Zero(nrows, nx);
  Eigen::MatrixXd b = Eigen::MatrixXd::Zero(nrows, 3);
  int row = 0;

  // Start at rest at waypoint 0: tau-derivatives scale by 1/T^d, zero stays zero.
  for (int d = 0; d < r; ++d) {
    a.block(row, 0, 1, nc) = basisRow(nc, d, 0.0);
    if (d == 0) {
      b.row(row) = waypoints.front().transpose();
    }
    ++row;
  }
  // End at rest at the last waypoint.
  for (int d = 0; d < r; ++d) {
    a.block(row, (ns - 1) * nc, 1, nc) = basisRow(nc, d, 1.0);
    if (d == 0) {
      b.row(row) = waypoints.back().transpose();
    }
    ++row;
  }
  // Interior knots.
  for (int i = 1; i < ns; ++i) {
    const int prev = (i - 1) * nc;
    const int next = i * nc;
    a.block(row, prev, 1, nc) = basisRow(nc, 0, 1.0);
    b.row(row) = waypoints[i].transpose();
    ++row;
    a.block(row, next, 1, nc) = basisRow(nc, 0, 0.0);
    b.row(row) = waypoints[i].transpose();
    ++row;
    // p_prev^(d)(1)/T_prev^d == p_next^(d)(0)/T_next^d, multiplied through by T_prev^d.
    const double ratio = durations[i - 1] / durations[i];
    for (int d = 1; d < r; ++d) {
      a.block(row, prev, 1, nc) = basisRow(nc, d, 1.0);
      a.block(row, next, 1, nc) = -std::pow(ratio, d) * basisRow(nc, d, 0.0);
      ++row;
    }
  }

  // KKT system [H A^T; A 0] [c; lambda] = [0; b].
  const int nk = nx + nrows;
  Eigen::MatrixXd kkt = Eigen::MatrixXd::Zero(nk, nk);
  kkt.topLeftCorner(nx, nx) = h;
  kkt.topRightCorner(nx, nrows) = a.transpose();
  kkt.bottomLeftCorner(nrows, nx) = a;
  Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(nk, 3);
  rhs.bottomRows(nrows) = b;

  Eigen::FullPivLU<Eigen::MatrixXd> lu(kkt);
  if (!lu.isInvertible()) {
    throw TrajectoryError("KKT system is singular (duplicate waypoints?)");
  }
  const Eigen::MatrixXd sol = lu.solve(rhs);

  PolynomialTrajectory traj;
  traj.r_ = r;
  traj.durations_ = durations;
  traj.waypoints_ = waypoints;
  traj.total_duration_ = 0.0;
  for (int i = 0; i < ns; ++i) {
    traj.coeffs_.push_back(sol.block(i * nc, 0, nc, 3));
    traj.total_duration_ += durations[i];
  }
  return traj;
}

PolynomialTrajectory PolynomialTrajectory::plan(
  const std::vector<Eigen::Vector3d> & waypoints,
  const TrajectoryLimits & limits, int order_r)
{
  if (waypoints.size() < 2) {
    throw TrajectoryError("need at least two waypoints");
  }
  if (!(limits.max_velocity > 0.0) || !(limits.max_acceleration > 0.0) ||
    !(limits.limit_utilisation > 0.0) || limits.limit_utilisation > 1.0)
  {
    throw TrajectoryError("invalid trajectory limits");
  }
  std::vector<double> durations;
  for (std::size_t i = 1; i < waypoints.size(); ++i) {
    const double dist = (waypoints[i] - waypoints[i - 1]).norm();
    if (dist < 1e-3) {
      std::ostringstream os;
      os << "waypoints " << i - 1 << " and " << i << " coincide";
      throw TrajectoryError(os.str());
    }
    durations.push_back(trapezoidalTime(dist, limits.max_velocity, limits.max_acceleration));
  }

  PolynomialTrajectory traj = planWithDurations(waypoints, durations, order_r);
  const double v_target = limits.limit_utilisation * limits.max_velocity;
  const double a_target = limits.limit_utilisation * limits.max_acceleration;
  // Uniform time scaling is exact for this problem, so this converges in one
  // step; the loop only guards against sampling effects.
  for (int iter = 0; iter < 4; ++iter) {
    const double s = std::max(
      traj.maxSpeed() / v_target, std::sqrt(traj.maxAcceleration() / a_target));
    if (std::abs(s - 1.0) < 1e-3) {
      break;
    }
    for (double & t : durations) {
      t *= s;
    }
    traj = planWithDurations(waypoints, durations, order_r);
  }
  return traj;
}

std::size_t PolynomialTrajectory::locate(double t, double & tau) const
{
  t = std::clamp(t, 0.0, total_duration_);
  double t0 = 0.0;
  for (std::size_t i = 0; i < durations_.size(); ++i) {
    if (t <= t0 + durations_[i] || i + 1 == durations_.size()) {
      tau = std::clamp((t - t0) / durations_[i], 0.0, 1.0);
      return i;
    }
    t0 += durations_[i];
  }
  tau = 1.0;
  return durations_.size() - 1;
}

Eigen::Vector3d PolynomialTrajectory::derivative(double t, int d) const
{
  if (empty()) {
    throw TrajectoryError("empty trajectory");
  }
  double tau = 0.0;
  const std::size_t seg = locate(t, tau);
  const Eigen::MatrixXd & c = coeffs_[seg];
  const Eigen::RowVectorXd row = basisRow(static_cast<int>(c.rows()), d, tau);
  return (row * c).transpose() / std::pow(durations_[seg], d);
}

TrajectorySample PolynomialTrajectory::sample(double t) const
{
  TrajectorySample s;
  s.position = derivative(t, 0);
  s.velocity = derivative(t, 1);
  s.acceleration = derivative(t, 2);
  s.jerk = derivative(t, 3);
  return s;
}

double PolynomialTrajectory::maxSpeed(int samples_per_segment) const
{
  double best = 0.0;
  double t0 = 0.0;
  for (double ti : durations_) {
    for (int k = 0; k <= samples_per_segment; ++k) {
      best = std::max(best, derivative(t0 + ti * k / samples_per_segment, 1).norm());
    }
    t0 += ti;
  }
  return best;
}

double PolynomialTrajectory::maxAcceleration(int samples_per_segment) const
{
  double best = 0.0;
  double t0 = 0.0;
  for (double ti : durations_) {
    for (int k = 0; k <= samples_per_segment; ++k) {
      best = std::max(best, derivative(t0 + ti * k / samples_per_segment, 2).norm());
    }
    t0 += ti;
  }
  return best;
}

std::vector<double> PolynomialTrajectory::segmentStartTimes() const
{
  std::vector<double> starts{0.0};
  for (double t : durations_) {
    starts.push_back(starts.back() + t);
  }
  return starts;
}

}  // namespace px4_offboard_control
