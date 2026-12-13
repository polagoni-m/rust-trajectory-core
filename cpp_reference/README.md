# C++ reference implementation

`include/px4_offboard_control/trajectory.hpp`, `src/trajectory.cpp` and
`test/test_trajectory.cpp` are copied unchanged from my repository
[px4-offboard-autonomy](https://github.com/polagoni-m/px4-offboard-autonomy)
(commit `ab601c8`, `src/px4_offboard_control/`, MIT licence). The only addition to
each file is a two-line notice at the top. The Rust crate `trajcore` is a port of
this code.

Added for this repository:

| File | Purpose |
|---|---|
| `include/minsnap_c_api.h`, `src/minsnap_c_api.cpp` | C interface (opaque handle, exceptions caught at the boundary) used by `crates/trajcore-cpp` |
| `tools/golden_tool.cpp` | `gen` writes the reference CSVs in `testdata/golden/`; `check` verifies the stored CSVs still match |
| `BUILD.bazel` | `rules_cc` targets against Eigen 3.4 from the Bazel Central Registry, the original GoogleTest suite, and one golden-freshness test per case |

Regenerate the golden data with `scripts/regen_golden.sh`.
