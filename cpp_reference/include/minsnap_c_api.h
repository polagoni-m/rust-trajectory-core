// Minimal C interface to the C++ reference planner, used by the Rust
// benchmark/parity crate (crates/trajcore-cpp). Not part of the original repo.
#ifndef MINSNAP_C_API_H_
#define MINSNAP_C_API_H_

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct minsnap_trajectory minsnap_trajectory;

// All planning functions return 0 on success and a non-zero code on failure
// (the C++ exception is swallowed). On success *out owns a new trajectory
// that must be released with minsnap_free.
// `waypoints_xyz` holds n_waypoints * 3 doubles (x0 y0 z0 x1 y1 z1 ...).

int minsnap_plan(const double * waypoints_xyz, size_t n_waypoints,
  double max_velocity, double max_acceleration, double limit_utilisation,
  int order, minsnap_trajectory ** out);

int minsnap_plan_with_durations(const double * waypoints_xyz, size_t n_waypoints,
  const double * durations, int order, minsnap_trajectory ** out);

void minsnap_free(minsnap_trajectory * traj);

double minsnap_duration(const minsnap_trajectory * traj);

size_t minsnap_num_segments(const minsnap_trajectory * traj);

// Writes minsnap_num_segments() doubles.
void minsnap_segment_durations(const minsnap_trajectory * traj, double * out);

// Writes the d-th derivative at time t into out[0..3].
void minsnap_derivative(const minsnap_trajectory * traj, double t, int d, double * out);

#ifdef __cplusplus
}
#endif

#endif  // MINSNAP_C_API_H_
