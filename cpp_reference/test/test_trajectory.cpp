// Extracted from github.com/polagoni-m/px4-offboard-autonomy (commit ab601c8,
// src/px4_offboard_control). Copied unchanged below this notice; MIT licence.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "px4_offboard_control/trajectory.hpp"

using px4_offboard_control::PolynomialTrajectory;
using px4_offboard_control::TrajectoryError;
using px4_offboard_control::TrajectoryLimits;
using px4_offboard_control::trapezoidalTime;

namespace
{

std::vector<Eigen::Vector3d> squareMission()
{
  return {
    {0.0, 0.0, 3.0}, {8.0, 0.0, 3.0}, {8.0, 8.0, 4.0}, {0.0, 8.0, 4.0}, {0.0, 0.0, 3.0}};
}

class TrajectoryOrderTest : public ::testing::TestWithParam<int> {};

}  // namespace

TEST(Trajectory, TrapezoidalTime)
{
  // Long distance: cruise phase exists.
  EXPECT_NEAR(trapezoidalTime(10.0, 2.0, 1.0), 10.0 / 2.0 + 2.0, 1e-12);
  // Short distance: triangular profile.
  EXPECT_NEAR(trapezoidalTime(1.0, 2.0, 1.0), 2.0, 1e-12);
  EXPECT_EQ(trapezoidalTime(0.0, 2.0, 1.0), 0.0);
  EXPECT_THROW(trapezoidalTime(1.0, 0.0, 1.0), TrajectoryError);
}

TEST(Trajectory, MinimumJerkMatchesClosedForm)
{
  // Rest-to-rest single segment: the minimum-jerk solution is the classic
  // quintic p(tau) = p0 + (p1 - p0)(10 tau^3 - 15 tau^4 + 6 tau^5).
  const Eigen::Vector3d p0(1.0, -2.0, 0.5);
  const Eigen::Vector3d p1(4.0, 2.0, 3.5);
  const double t_total = 3.0;
  const auto traj = PolynomialTrajectory::planWithDurations({p0, p1}, {t_total}, 3);
  for (double t = 0.0; t <= t_total; t += 0.1) {
    const double tau = t / t_total;
    const double s = 10 * std::pow(tau, 3) - 15 * std::pow(tau, 4) + 6 * std::pow(tau, 5);
    const Eigen::Vector3d expected = p0 + (p1 - p0) * s;
    EXPECT_LT((traj.derivative(t, 0) - expected).norm(), 1e-9) << "t=" << t;
  }
}

TEST(Trajectory, MinimumSnapMatchesClosedForm)
{
  // Rest-to-rest single segment, minimum snap: degree-7 polynomial with
  // s(tau) = 35 tau^4 - 84 tau^5 + 70 tau^6 - 20 tau^7.
  const Eigen::Vector3d p0(0.0, 0.0, 0.0);
  const Eigen::Vector3d p1(2.0, -1.0, 5.0);
  const double t_total = 4.0;
  const auto traj = PolynomialTrajectory::planWithDurations({p0, p1}, {t_total}, 4);
  for (double t = 0.0; t <= t_total; t += 0.1) {
    const double tau = t / t_total;
    const double s = 35 * std::pow(tau, 4) - 84 * std::pow(tau, 5) + 70 * std::pow(tau, 6) -
      20 * std::pow(tau, 7);
    EXPECT_LT((traj.derivative(t, 0) - (p0 + (p1 - p0) * s)).norm(), 1e-9) << "t=" << t;
  }
}

TEST_P(TrajectoryOrderTest, PassesThroughWaypoints)
{
  const auto wps = squareMission();
  TrajectoryLimits lim;
  const auto traj = PolynomialTrajectory::plan(wps, lim, GetParam());
  const auto starts = traj.segmentStartTimes();
  ASSERT_EQ(starts.size(), wps.size());
  for (std::size_t i = 0; i < wps.size(); ++i) {
    EXPECT_LT((traj.derivative(starts[i], 0) - wps[i]).norm(), 1e-6) << "waypoint " << i;
  }
}

TEST_P(TrajectoryOrderTest, StartsAndEndsAtRest)
{
  const int r = GetParam();
  const auto traj = PolynomialTrajectory::plan(squareMission(), TrajectoryLimits{}, r);
  for (int d = 1; d < r; ++d) {
    EXPECT_LT(traj.derivative(0.0, d).norm(), 1e-6) << "derivative " << d << " at start";
    EXPECT_LT(traj.derivative(traj.duration(), d).norm(), 1e-6) << "derivative " << d << " at end";
  }
}

TEST_P(TrajectoryOrderTest, ContinuousUpToOrderTwoRMinusTwoAtKnots)
{
  // Only C^(r-1) is imposed; optimality makes the solution C^(2r-2).
  const int r = GetParam();
  const auto traj = PolynomialTrajectory::plan(squareMission(), TrajectoryLimits{}, r);
  const auto starts = traj.segmentStartTimes();
  const double eps = 1e-7;
  for (std::size_t k = 1; k + 1 < starts.size(); ++k) {
    for (int d = 0; d <= 2 * r - 2; ++d) {
      const Eigen::Vector3d left = traj.derivative(starts[k] - eps, d);
      const Eigen::Vector3d right = traj.derivative(starts[k] + eps, d);
      const double scale = std::max(1.0, left.norm());
      EXPECT_LT((left - right).norm() / scale, 1e-3)
        << "derivative " << d << " jumps at knot " << k;
    }
  }
}

TEST_P(TrajectoryOrderTest, RespectsVelocityAndAccelerationLimits)
{
  TrajectoryLimits lim;
  lim.max_velocity = 1.5;
  lim.max_acceleration = 1.0;
  lim.limit_utilisation = 0.9;
  const auto traj = PolynomialTrajectory::plan(squareMission(), lim, GetParam());
  const double v = traj.maxSpeed(400);
  const double a = traj.maxAcceleration(400);
  EXPECT_LE(v, lim.max_velocity * lim.limit_utilisation + 1e-3);
  EXPECT_LE(a, lim.max_acceleration * lim.limit_utilisation + 1e-3);
  // Time scaling should make at least one of the limits active (no slack in time).
  EXPECT_GT(
    std::max(v / lim.max_velocity, a / lim.max_acceleration), 0.98 * lim.limit_utilisation);
}

TEST_P(TrajectoryOrderTest, SampleIsClampedOutsideDuration)
{
  const auto traj = PolynomialTrajectory::plan(squareMission(), TrajectoryLimits{}, GetParam());
  const auto before = traj.sample(-5.0);
  const auto after = traj.sample(traj.duration() + 5.0);
  EXPECT_LT((before.position - squareMission().front()).norm(), 1e-6);
  EXPECT_LT((after.position - squareMission().back()).norm(), 1e-6);
  EXPECT_LT(after.velocity.norm(), 1e-6);
}

INSTANTIATE_TEST_SUITE_P(MinJerkAndMinSnap, TrajectoryOrderTest, ::testing::Values(3, 4));

TEST(Trajectory, MinimumSnapBeatsStoppingAtEveryWaypoint)
{
  // Stopping at every waypoint (rest-to-rest min-snap per segment) is a
  // feasible point of the same problem, so the jointly optimised trajectory
  // must have a lower integrated squared snap for the same segment times.
  const auto wps = squareMission();
  const std::vector<double> durations{4.0, 4.0, 4.0, 4.0};
  auto snap_cost = [](const PolynomialTrajectory & t) {
      double c = 0.0;
      const double dt = 1e-3;
      for (double s = 0.5 * dt; s < t.duration(); s += dt) {
        c += t.derivative(s, 4).squaredNorm() * dt;
      }
      return c;
    };
  const double joint = snap_cost(PolynomialTrajectory::planWithDurations(wps, durations, 4));
  double stop_and_go = 0.0;
  for (std::size_t i = 0; i + 1 < wps.size(); ++i) {
    stop_and_go += snap_cost(
      PolynomialTrajectory::planWithDurations({wps[i], wps[i + 1]}, {durations[i]}, 4));
  }
  EXPECT_LT(joint, stop_and_go);
}

TEST(Trajectory, RejectsInvalidInput)
{
  TrajectoryLimits lim;
  EXPECT_THROW(PolynomialTrajectory::plan({{0, 0, 0}}, lim), TrajectoryError);
  EXPECT_THROW(PolynomialTrajectory::plan({{0, 0, 0}, {0, 0, 0}}, lim), TrajectoryError);
  EXPECT_THROW(
    PolynomialTrajectory::planWithDurations({{0, 0, 0}, {1, 0, 0}}, {-1.0}), TrajectoryError);
  EXPECT_THROW(
    PolynomialTrajectory::planWithDurations({{0, 0, 0}, {1, 0, 0}}, {1.0}, 7), TrajectoryError);
  lim.max_velocity = 0.0;
  EXPECT_THROW(PolynomialTrajectory::plan({{0, 0, 0}, {1, 0, 0}}, lim), TrajectoryError);
}
