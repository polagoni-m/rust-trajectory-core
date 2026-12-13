// Golden-data generator / checker for the Rust port.
//
//   golden_tool gen   <case-file>                 -> CSV on stdout
//   golden_tool check <case-file> <csv> [rel_tol] -> exit 1 if the stored CSV
//                                                    no longer matches
//
// Case file format (one directive per line, '#' starts a comment):
//   order <r>
//   limits <v_max> <a_max> <utilisation>     (plan with time allocation)
//   durations <T0> <T1> ...                  (or: fixed segment durations)
//   dt <sample period>
//   waypoint <x> <y> <z>                     (repeated)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "px4_offboard_control/trajectory.hpp"

using px4_offboard_control::PolynomialTrajectory;

namespace
{

struct Case
{
  int order{4};
  bool has_limits{false};
  px4_offboard_control::TrajectoryLimits limits;
  std::vector<double> durations;
  double dt{0.05};
  std::vector<Eigen::Vector3d> waypoints;
};

Case readCase(const std::string & path)
{
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open " + path);
  }
  Case c;
  std::string line;
  while (std::getline(in, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos) {
      line.erase(hash);
    }
    std::istringstream ss(line);
    std::string key;
    if (!(ss >> key)) {
      continue;
    }
    if (key == "order") {
      ss >> c.order;
    } else if (key == "limits") {
      ss >> c.limits.max_velocity >> c.limits.max_acceleration >> c.limits.limit_utilisation;
      c.has_limits = true;
    } else if (key == "durations") {
      double d;
      while (ss >> d) {
        c.durations.push_back(d);
      }
    } else if (key == "dt") {
      ss >> c.dt;
    } else if (key == "waypoint") {
      double x, y, z;
      ss >> x >> y >> z;
      c.waypoints.emplace_back(x, y, z);
    } else {
      throw std::runtime_error("unknown directive: " + key);
    }
  }
  return c;
}

PolynomialTrajectory planCase(const Case & c)
{
  if (c.has_limits) {
    return PolynomialTrajectory::plan(c.waypoints, c.limits, c.order);
  }
  return PolynomialTrajectory::planWithDurations(c.waypoints, c.durations, c.order);
}

std::vector<double> sampleTimes(const PolynomialTrajectory & traj, double dt)
{
  std::vector<double> ts;
  const double total = traj.duration();
  for (int k = 0;; ++k) {
    const double t = k * dt;
    if (t > total - 1e-12) {
      break;
    }
    ts.push_back(t);
  }
  ts.push_back(total);
  return ts;
}

// Row: t, then derivatives 0..4 (x, y, z each).
std::vector<std::vector<double>> sampleRows(const PolynomialTrajectory & traj, double dt)
{
  std::vector<std::vector<double>> rows;
  for (double t : sampleTimes(traj, dt)) {
    std::vector<double> row{t};
    for (int d = 0; d <= 4; ++d) {
      const Eigen::Vector3d v = traj.derivative(t, d);
      row.insert(row.end(), {v.x(), v.y(), v.z()});
    }
    rows.push_back(row);
  }
  return rows;
}

int generate(const std::string & case_path)
{
  const Case c = readCase(case_path);
  const PolynomialTrajectory traj = planCase(c);
  std::printf("# durations");
  for (double d : traj.segmentDurations()) {
    std::printf(" %.17g", d);
  }
  std::printf("\n");
  std::printf("t,px,py,pz,vx,vy,vz,ax,ay,az,jx,jy,jz,sx,sy,sz\n");
  for (const auto & row : sampleRows(traj, c.dt)) {
    for (std::size_t i = 0; i < row.size(); ++i) {
      std::printf(i == 0 ? "%.17g" : ",%.17g", row[i]);
    }
    std::printf("\n");
  }
  return 0;
}

int check(const std::string & case_path, const std::string & csv_path, double rel_tol)
{
  const Case c = readCase(case_path);
  const PolynomialTrajectory traj = planCase(c);
  std::ifstream in(csv_path);
  if (!in) {
    std::cerr << "cannot open " << csv_path << "\n";
    return 2;
  }
  std::string line;
  std::vector<std::vector<double>> stored;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#' || line[0] == 't') {
      continue;
    }
    std::vector<double> row;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
      row.push_back(std::strtod(cell.c_str(), nullptr));
    }
    stored.push_back(row);
  }
  const auto fresh = sampleRows(traj, c.dt);
  if (fresh.size() != stored.size()) {
    std::cerr << csv_path << ": " << stored.size() << " stored rows, " << fresh.size()
              << " regenerated\n";
    return 1;
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < fresh.size(); ++i) {
    for (std::size_t j = 0; j < fresh[i].size(); ++j) {
      const double err = std::abs(fresh[i][j] - stored[i][j]) / (1.0 + std::abs(stored[i][j]));
      worst = std::max(worst, err);
    }
  }
  std::cout << csv_path << ": max relative difference " << worst << "\n";
  return worst <= rel_tol ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv)
{
  try {
    if (argc == 3 && std::string(argv[1]) == "gen") {
      return generate(argv[2]);
    }
    if ((argc == 4 || argc == 5) && std::string(argv[1]) == "check") {
      const double tol = argc == 5 ? std::strtod(argv[4], nullptr) : 1e-9;
      return check(argv[2], argv[3], tol);
    }
  } catch (const std::exception & e) {
    std::cerr << "error: " << e.what() << "\n";
    return 2;
  }
  std::cerr << "usage: golden_tool gen <case> | golden_tool check <case> <csv> [rel_tol]\n";
  return 2;
}
