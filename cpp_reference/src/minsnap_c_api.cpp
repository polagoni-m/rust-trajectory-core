// C wrapper around px4_offboard_control::PolynomialTrajectory.
#include "minsnap_c_api.h"

#include <exception>
#include <vector>

#include "px4_offboard_control/trajectory.hpp"

struct minsnap_trajectory
{
  px4_offboard_control::PolynomialTrajectory traj;
};

namespace
{

std::vector<Eigen::Vector3d> toPoints(const double * xyz, size_t n)
{
  std::vector<Eigen::Vector3d> pts;
  pts.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    pts.emplace_back(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]);
  }
  return pts;
}

}  // namespace

extern "C" {

int minsnap_plan(const double * waypoints_xyz, size_t n_waypoints,
  double max_velocity, double max_acceleration, double limit_utilisation,
  int order, minsnap_trajectory ** out)
{
  if (out == nullptr || waypoints_xyz == nullptr) {
    return 2;
  }
  try {
    px4_offboard_control::TrajectoryLimits lim;
    lim.max_velocity = max_velocity;
    lim.max_acceleration = max_acceleration;
    lim.limit_utilisation = limit_utilisation;
    *out = new minsnap_trajectory{px4_offboard_control::PolynomialTrajectory::plan(
        toPoints(waypoints_xyz, n_waypoints), lim, order)};
    return 0;
  } catch (const std::exception &) {
    *out = nullptr;
    return 1;
  }
}

int minsnap_plan_with_durations(const double * waypoints_xyz, size_t n_waypoints,
  const double * durations, int order, minsnap_trajectory ** out)
{
  if (out == nullptr || waypoints_xyz == nullptr || (n_waypoints > 1 && durations == nullptr)) {
    return 2;
  }
  try {
    const size_t ns = n_waypoints > 0 ? n_waypoints - 1 : 0;
    std::vector<double> d(durations, durations + ns);
    *out = new minsnap_trajectory{px4_offboard_control::PolynomialTrajectory::planWithDurations(
        toPoints(waypoints_xyz, n_waypoints), d, order)};
    return 0;
  } catch (const std::exception &) {
    *out = nullptr;
    return 1;
  }
}

void minsnap_free(minsnap_trajectory * traj)
{
  delete traj;
}

double minsnap_duration(const minsnap_trajectory * traj)
{
  return traj->traj.duration();
}

size_t minsnap_num_segments(const minsnap_trajectory * traj)
{
  return traj->traj.numSegments();
}

void minsnap_segment_durations(const minsnap_trajectory * traj, double * out)
{
  const auto & d = traj->traj.segmentDurations();
  for (size_t i = 0; i < d.size(); ++i) {
    out[i] = d[i];
  }
}

void minsnap_derivative(const minsnap_trajectory * traj, double t, int d, double * out)
{
  const Eigen::Vector3d v = traj->traj.derivative(t, d);
  out[0] = v.x();
  out[1] = v.y();
  out[2] = v.z();
}

}  // extern "C"
