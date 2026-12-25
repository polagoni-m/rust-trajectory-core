# rust-trajectory-core

[![CI](https://github.com/polagoni-m/rust-trajectory-core/actions/workflows/ci.yml/badge.svg)](https://github.com/polagoni-m/rust-trajectory-core/actions/workflows/ci.yml)

![Minimum-snap slalom plan tracked by pure pursuit](docs/media/demo.gif)

*Simulation: the trajcore minimum-snap planner's slalom path through six waypoints, tracked by the pure-pursuit controller on a unicycle model, with speed and cross-track error, sped up (committed `results/plan_slalom.csv` and `results/track_slalom.csv`)*

A Rust library and CLI for robot trajectory generation and tracking:

- **minimum-snap** (or minimum-jerk/-acceleration/-crackle) piecewise polynomials
  through 3D waypoints, solved in closed form from the KKT system, with time
  allocation, limit-based time scaling and derivatives up to snap;
- **trapezoidal** and **jerk-limited (S-curve)** rest-to-rest 1D profiles;
- a **pure-pursuit** tracker on a unicycle model;
- a **CLI** that reads waypoints from JSON or YAML and writes a sampled trajectory as CSV.

It builds with **Cargo** and with **Bazel** (Bzlmod, `rules_rust`, `rules_cc`,
`crate_universe`). Bazel also **cross-compiles to aarch64**, and the aarch64 tests
run under QEMU. The planner is a port of the C++17 implementation in my
[px4-offboard-autonomy](https://github.com/polagoni-m/px4-offboard-autonomy)
repository. That C++ code is vendored under [`cpp_reference/`](cpp_reference/),
built by Bazel, and used as the numerical reference for golden tests, a live FFI
parity test and benchmarks.

## Motivation

The motion core of a robot (trajectory generation, limits, tracking) runs on every
control cycle and is hard to debug when it misbehaves in the field. Writing it in
Rust gives memory safety and data-race freedom from the compiler rather than from
code review. The core crates forbid `unsafe` (`unsafe_code = "forbid"` in the
workspace lints and `#![forbid(unsafe_code)]` in the crate roots, so Bazel builds
enforce it too); the only `unsafe` is the FFI shim used to compare against C++. Errors are values in
the type signature instead of exceptions. The library is thread-safe by
construction: every type is `Send + Sync` with no locks.

Bazel matters for the same reason at the team level. One build graph covers Rust and
C++, dependencies are pinned and sandboxed, the same targets cross-compile to
aarch64 (the kind of ARM companion computer a drone would carry; in this repo the
aarch64 build is only run under QEMU, not on any hardware), and the results can be
shared through a remote cache.

## Minimum snap in brief

Each of the m segments is a polynomial of degree 2r-1 per axis in normalised time
τ = (t - tᵢ)/Tᵢ ∈ [0, 1], with p⁽ᵏ⁾(t) = Tᵢ⁻ᵏ dᵏp/dτᵏ. The coefficients cᵢ minimise

```
J = Σᵢ ∫₀^Tᵢ ‖dʳpᵢ/dtʳ‖² dt = Σᵢ Tᵢ^(1-2r) cᵢᵀ Q̂ cᵢ,
Q̂[j,l] = j!/(j-r)! · l!/(l-r)! / (j+l-2r+1)        (j, l ≥ r)
```

subject to linear constraints A c = b: start and end at rest on the first and last
waypoint (derivatives 1…r-1 zero), both neighbours hit every interior waypoint, and
derivatives 1…r-1 are continuous across it. This equality-constrained QP is solved
in one shot through its KKT system

```
[ H  Aᵀ ] [ c ]   [ 0 ]
[ A  0  ] [ λ ] = [ b ]
```

with one LU factorisation for all three axes. Only C^(r-1) is imposed, but the
optimum is automatically C^(2r-2): for minimum snap (r = 4) it is continuous through
the 6th derivative, and the property tests check this. Segment durations start from
a trapezoidal-velocity heuristic. Because uniform time scaling by s maps v → v/s and
a → a/s², one rescale puts the sampled peak speed or acceleration exactly at the
chosen fraction of the limits (Mellinger & Kumar, ICRA 2011).

## Architecture

```mermaid
flowchart LR
    subgraph cli["trajcore-cli (bin: trajcore)"]
        IN["input.rs<br/>JSON / YAML → WaypointFile"] --> RUN["run(): plan · profile · track"]
        RUN --> CSV["CSV writer"]
    end
    subgraph core["trajcore (lib, forbid(unsafe))"]
        TA["time_alloc<br/>TimeAllocator trait"] --> MS["minsnap<br/>Planner → KKT → nalgebra LU"]
        PO["poly<br/>basis rows, cost Hessian"] --> MS
        MS --> TR["PolynomialTrajectory<br/>derivative(t,d), state(t), samples(dt)"]
        PR["profile<br/>Trapezoidal · JerkLimited"]
        TK["tracking<br/>unicycle + PurePursuit"]
        TR --> TK
    end
    subgraph cpp["C++ reference (Bazel rules_cc)"]
        CT["cpp_reference/trajectory.cpp<br/>(from px4-offboard-autonomy)"] --> CAPI["minsnap_c_api.h"]
        CT --> GT["golden_tool → testdata/golden/*.csv"]
    end
    RUN --> core
    CAPI --> FFI["trajcore-cpp<br/>safe RAII wrapper (only unsafe code)"]
    FFI --> PAR["live parity test<br/>criterion benches"]
    GT --> GOLD["tests/golden.rs"]
    core --> PAR
    core --> GOLD
```

| Path | What it is |
|---|---|
| `crates/trajcore/` | The library: `minsnap`, `time_alloc`, `poly`, `profile`, `tracking`, `error` |
| `crates/trajcore-cli/` | `trajcore plan` / `profile` / `track` |
| `crates/trajcore-cpp/` | FFI wrapper over the C++ reference, live parity test, criterion benches, singularity sweep |
| `cpp_reference/` | Extracted C++ planner (unchanged, with attribution), C API, golden tool, original GoogleTest suite |
| `testdata/` | Shared waypoint sets (`*.case`), C++ reference CSVs, example CLI inputs |
| `platforms/`, `toolchains/` | aarch64 platform, cross C++ toolchain, QEMU test toolchain |
| `results/` | Every number quoted in this README |

## Build and test

### Cargo

```bash
cargo build --release
cargo test                     # trajcore + CLI; no C++ needed
cargo test --workspace         # also the live C++ parity test (needs libeigen3-dev)
cargo clippy --workspace --all-targets -- -D warnings   # pedantic, see Cargo.toml
cargo fmt --all --check
```

### Bazel (via Bazelisk; `.bazelversion` pins 9.3.3)

```bash
bazel build //...
bazel test //...
bazel run //crates/trajcore-cli:trajcore -- plan -i $PWD/testdata/waypoints/square.yaml --dt 0.1
```

`MODULE.bazel` pulls `rules_rust`, `rules_cc`, `eigen` and `googletest` from the
Bazel Central Registry, downloads a pinned Rust 1.99.1 toolchain (host and aarch64),
and generates crates.io targets with `crate_universe` from the **same**
`Cargo.toml`/`Cargo.lock` that Cargo uses. The host C++ toolchain is autodetected. If
`lld` is installed, rules_cc links with it.

### CLI

```bash
trajcore plan    -i testdata/waypoints/square.yaml -o square.csv --dt 0.01
trajcore plan    -i testdata/waypoints/slalom.json --order 3 --max-velocity 1.5 --solver partial
trajcore profile --distance 5 --max-velocity 1 --max-acceleration 2 --max-jerk 4 -o s.csv
trajcore track   -i testdata/waypoints/slalom.json -o track.csv
```

Input schema (JSON or YAML): `waypoints: [[x,y,z], ...]` (required), plus the optional
fields `limits: {max_velocity, max_acceleration, limit_utilisation}`, `durations: [...]`
(fixed segment times, which skip allocation) and `order` (4 = snap). Unknown fields are
rejected. `plan` writes `t, p, v, a, j, s` (x, y, z each) as CSV. From
[`results/cli_demo.txt`](results/cli_demo.txt): the square mission plans to 4
segments and 36.67 s with peak speed 1.90 m/s (95 % of 2.0). Pure pursuit on the
slalom stays within 0.1305 m of the path (RMS 0.0330 m); the sharpest turns are where
it cuts the corner.

![tracking](results/track_slalom.png)

## Cross-compiling to aarch64

```bash
sudo apt install gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libc6-dev-arm64-cross lld qemu-user-static
bazel build --config=aarch64 //...          # --platforms=//platforms:linux_aarch64
bazel test  --config=qemu_aarch64 //...     # runs every test binary under qemu-aarch64-static
scripts/qemu_aarch64_test.sh                # the same, plus a transcript in results/
```

How it fits together:

- The **Rust** side needs nothing extra: `rust.toolchain(extra_target_triples =
  ["aarch64-unknown-linux-gnu"])` adds the aarch64 standard library, and toolchain
  resolution picks it for the aarch64 platform. Proc-macros and build scripts still
  build for the x86_64 exec platform.
- The **C++** side and the **linker** come from `toolchains/aarch64`, a
  `cc_toolchain` wrapping Ubuntu's `aarch64-linux-gnu-gcc`. It links with LLD,
  because GNU ld rejected rustc's library order ("DSO missing from command line",
  for `libstdc++` and the aarch64 stack-protector guard in `ld-linux-aarch64.so`).
- **Running the tests:** since Bazel 8, a test must run on an execution platform that
  matches its target. `toolchains/qemu` registers a test toolchain that lets the
  x86_64 host execute aarch64 tests, enabled only by `--config=qemu_aarch64`, which
  also sets `--run_under=qemu-aarch64-static`.
- Doc tests are marked incompatible with aarch64 (stable rustdoc cannot cross-build them).

Result ([`results/aarch64_qemu_test.txt`](results/aarch64_qemu_test.txt)): 15 of 16
Bazel test targets pass under QEMU, and the 16th (doc tests) is skipped by design. Per
binary: 25 unit, 10 property, 1 golden, 7 CLI, 2 FFI and 2 live-parity Rust tests, plus
the 15 original GoogleTest cases and 8 golden-freshness checks of the C++ reference,
all built as ARM aarch64 ELF files.

## Tests

| Suite | Count | What it checks |
|---|---:|---|
| Unit tests (`trajcore`) | 25 | Closed-form min-jerk/-snap/-crackle segments, validation, knot lookup, solver agreement, profiles, tracking |
| Property tests (9 proptest properties × 192 cases, 1 deterministic) | 10 | Boundary conditions; waypoint pass-through; continuity of derivatives 0…2r-2; limits after rescaling; time-scaling invariance; translation equivariance; full vs partial LU; profile limits and monotonicity; min-snap beats stop-and-go |
| Golden test | 1 (8 cases) | Rust vs stored C++ output on shared waypoint sets |
| CLI tests | 7 | Parsing JSON/YAML, CSV output, overrides, error reporting without panics |
| FFI + live parity | 2 + 2 | Rust and C++ side by side on 320 random problems; C++ rejects single-segment minimum crackle that Rust solves exactly |
| Doc tests | 12 | Every example in the API docs runs |
| C++ (Bazel only) | 15 GoogleTest cases + 8 golden-freshness tests | The extracted C++ still passes its original suite; stored CSVs still match it |

Totals: `cargo test --workspace` runs 59 Rust tests
([`results/cargo_test.txt`](results/cargo_test.txt)). `bazel test //...` passes 16/16
targets on the host ([`results/bazel_test_host.txt`](results/bazel_test_host.txt)).

### Golden agreement with the C++ reference

From [`results/golden_agreement.csv`](results/golden_agreement.csv) (max absolute
difference over all samples and axes; the test asserts a relative error ≤ 1e-7):

| case | r | segments | samples | durations [s] | position [m] | velocity | acceleration | jerk | snap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| helix_10 | 4 | 9 | 298 | 3.5e-13 | 4.3e-12 | 5.2e-12 | 1.1e-11 | 6.0e-11 | 3.0e-10 |
| min_accel_fixed | 2 | 3 | 71 | 0 | 1.8e-15 | 1.8e-15 | 1.8e-15 | 1.8e-15 | 0 |
| min_crackle_fixed | 5 | 3 | 71 | 0 | 4.3e-12 | 7.4e-12 | 1.3e-11 | 2.1e-11 | 5.5e-11 |
| random_20 | 4 | 19 | 771 | 1.7e-13 | 2.5e-12 | 1.7e-12 | 1.3e-12 | 3.5e-12 | 6.9e-12 |
| single_segment | 4 | 1 | 81 | 0 | 6.0e-13 | 3.2e-13 | 4.0e-13 | 7.4e-13 | 2.9e-12 |
| square_min_jerk | 3 | 4 | 780 | 5.3e-15 | 5.3e-14 | 6.7e-15 | 3.1e-15 | 1.2e-15 | 3.4e-16 |
| square_min_snap | 4 | 4 | 735 | 2.7e-13 | 3.1e-12 | 6.7e-13 | 1.3e-13 | 1.7e-13 | 1.5e-13 |
| zigzag_fixed | 4 | 7 | 556 | 0 | 3.7e-13 | 4.3e-13 | 7.2e-13 | 1.8e-12 | 1.0e-11 |

The largest position difference is 4.3e-12 m, and the largest relative difference on
any quantity is 6.9e-11. The live parity test
([`results/parity_live.csv`](results/parity_live.csv)) covers 320 random problems
(orders 2 to 5, fixed durations and limit-based planning). Where both sides return a
trajectory, the largest relative difference is 2.0e-9 (order 5); for orders 2 to 4 it
is at most 1.1e-10.

### A finding: the C++ rank test rejects well-posed problems

Property tests first failed with `SingularSystem` on valid minimum-crackle (r = 5)
inputs. The C++ reference rejects exactly the same inputs. Eigen's
`FullPivLU::isInvertible()` treats a pivot below `eps·n·max|pivot|` as zero, and that
test is not scale-invariant: for r = 5 the cost block has entries up to 2.5e7 against
O(1) constraint rows, and across segments the cost weights scale as `T^(1-2r)`. The
clearest case is a single segment. Its 10 boundary conditions fix the 10 coefficients
uniquely (the rest-to-rest nonic 126τ⁵ − 420τ⁶ + 540τ⁷ − 315τ⁸ + 70τ⁹), yet C++
rejects it for every duration tried, from 0.1 s to 30 s. The port therefore accepts a
solution when its KKT **residual** is below 1e-9 (relative), and keeps the C++
behaviour as `SingularityCheck::Pivots`. The parity tests assert that this mode
rejects exactly what C++ rejects, and that the default returns the closed-form nonic
where C++ refuses. From [`results/singularity_sweep.csv`](results/singularity_sweep.csv)
(400 random problems of 1 to 7 segments per row):

| r | max duration ratio | C++ rejects | Rust (pivot test) rejects | Rust (residual test, default) rejects |
|---:|---:|---:|---:|---:|
| 4 | 12 | 0 | 0 | 0 |
| 4 | 50 | 347 | 347 | 0 |
| 5 | 1.5 | 64 | 64 | 0 |
| 5 | 4 | 59 | 59 | 0 |
| 5 | 12 | 400 | 400 | 0 |
| 5 | 50 | 400 | 400 | 0 |

At ratios 1.5 and 4 the r = 5 rejections are exactly the single-segment problems in
the sample; no multi-segment problem was rejected there. Orders 2 and 3 are never
rejected.

**How far to trust what the residual test accepts.**
[`scripts/highprec_check.py`](scripts/highprec_check.py) assembles the KKT system
independently and solves it in 60-digit arithmetic for the first 12 problems per row
that C++ rejects ([`results/singularity_accuracy.csv`](results/singularity_accuracy.csv)).
At r = 5 with ratios 1.5 and 4 the Rust trajectory is within 1.0e-11 m of the exact
solution, so those rejections are spurious. At r = 4, 50:1 it is within 2.3e-5 m, and
at r = 5, 12:1 within 7.7e-8 m. At r = 5, 50:1 the constraints still hold (to 4.1e-8)
and the cost is optimal to 1.5e-12 relative, but the optimum is so flat that the
trajectory is up to **0.63 m** from the exact minimiser (condition number ~2e21). That
problem is ill-conditioned in double precision, and the residual test does not detect
it; avoid such duration spreads at r = 5. Emergent higher-derivative continuity also
degrades as durations spread, so the property test uses 1e-3 for those derivatives.

## Benchmarks: Rust vs C++

Criterion, both implementations in the same process on identical inputs (a jittered
spiral). C++ is compiled with `-O3 -DNDEBUG` against Eigen 3.4; Rust uses the
`bench` profile. The machine is an AMD Ryzen 5 8645HS under WSL2, **shared with other
jobs during the run**, so treat differences under ~10 % as noise. Source:
[`results/bench_generation.csv`](results/bench_generation.csv) and `.json`; the plot
is [`results/bench_generation.png`](results/bench_generation.png).

**`plan_with_durations`**: one KKT assembly and solve (median µs)

| waypoints | C++ Eigen FullPivLU | Rust nalgebra FullPivLU | Rust nalgebra LU | Rust full / C++ | Rust LU / C++ |
|---:|---:|---:|---:|---:|---:|
| 3 | 11.8 | 14.3 | 8.0 | 1.22 | 0.68 |
| 5 | 53.8 | 66.3 | 29.4 | 1.23 | 0.55 |
| 10 | 458.8 | 576.4 | 175.3 | 1.26 | 0.38 |
| 20 | 5683.0 | 5341.5 | 1392.5 | 0.94 | 0.25 |
| 40 | 40942.7 | 57658.8 | 18139.0 | 1.41 | 0.44 |

**`plan`**: allocation, solve, peak sampling and rescaling (median µs)

| waypoints | C++ Eigen FullPivLU | Rust nalgebra FullPivLU | Rust nalgebra LU | Rust full / C++ | Rust LU / C++ |
|---:|---:|---:|---:|---:|---:|
| 3 | 251.7 | 84.1 | 74.2 | 0.33 | 0.29 |
| 5 | 660.8 | 270.0 | 184.7 | 0.41 | 0.28 |
| 10 | 2011.4 | 1378.4 | 625.6 | 0.69 | 0.31 |
| 20 | 9209.4 | 9959.1 | 3066.6 | 1.08 | 0.33 |
| 40 | 74396.5 | 87560.2 | 28581.8 | 1.18 | 0.38 |

![benchmarks](results/bench_generation.png)

What this says, honestly:

- **Like for like (full-pivot LU), C++/Eigen is faster at the solve:** Rust took
  1.22-1.41x as long at 3, 5, 10 and 40 waypoints. The 20-waypoint row (0.94) is
  within this machine's noise. Eigen's blocked LU kernels are more mature than
  nalgebra's.
- **The full `plan` is faster in Rust for small problems** (0.33x at 3 waypoints).
  The time there goes into the peak speed/acceleration sampling, not the solve. The
  C++ `derivative()` builds a heap-allocated Eigen row vector and calls `std::pow`
  for every sample, while the port evaluates the polynomial in place. This is a
  difference between the two implementations, not between the languages. At 20+
  waypoints the O(n³) solve dominates and C++ is ahead again (1.08x, 1.18x).
- **Partial-pivot LU** (an option the port adds) is 1.8-3.8x faster than full pivot
  for the solve alone, and agrees with it within the property-test tolerance.
- Both implementations use a dense O(n³) solve on a block-banded system, so a banded
  or sparse solver is the real fix for large problems (see next steps).

Reproduce: `cargo bench -p trajcore-cpp --bench generation && python3 scripts/bench_report.py`.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs three jobs on `ubuntu-24.04`:

1. **cargo:** `fmt --check`, `clippy -D warnings` (pedantic), `cargo test`, then
   `cargo test --workspace` (with Eigen for the parity crate) and a bench compile.
2. **bazel:** `bazel build //...` and `bazel test //...` through Bazelisk, with disk
   and repository caches persisted by `bazel-contrib/setup-bazel`.
3. **aarch64:** cross toolchain plus QEMU, `bazel build --config=aarch64 //...`,
   `bazel test --config=qemu_aarch64 //...`, and a check that the CLI binary is
   ARM aarch64.

## Limits (read before quoting)

- **This is a port of my own C++ design**, not a new algorithm. It extends it with a
  residual-based singularity check, a partial-pivot solver option, 1D profiles, the
  tracker and the CLI, but the planner is the same formulation.
- **Not flown.** Nothing here has run on a vehicle. The numbers are from tests,
  QEMU and a desktop benchmark.
- **The tracking controller is deliberately simple:** pure pursuit on a kinematic
  unicycle with exact integration, with no dynamics, actuator lag, noise or slip. It
  tracks the x-y projection only.
- **The residual check is not a conditioning check:** at r = 5 with segment durations
  spanning 50:1 it accepts trajectories that satisfy every constraint but sit up to
  0.63 m from the exact minimum-crackle solution (see the finding above).
- **Time allocation is a heuristic** (trapezoidal per segment, then uniform scaling),
  not an optimised allocation. Peak limits are checked by sampling (200 per segment),
  not proven.
- **The cross C++ toolchain is not hermetic:** it uses the distro's
  `aarch64-linux-gnu-gcc` and `ld.lld` (`/usr/lib/llvm-18/bin`, Ubuntu 24.04). The Rust
  toolchains, crates and Eigen are pinned.
- Benchmarks come from a single shared machine; see the caveats above.

## Next steps

- **ROS 2 node with [`rclrs`](https://github.com/ros2-rust/ros2_rust):** subscribe to
  waypoints, publish `trajectory_msgs/MultiDOFJointTrajectory` setpoints at the
  control rate, built in the same Bazel graph.
- **`no_std` embedded target:** move the evaluation path (`PolynomialTrajectory`
  sampling, profiles) to `no_std` + `libm` with fixed-size `nalgebra` storage, so a
  planned trajectory can be evaluated on a Cortex-M flight controller. Planning stays
  on the companion computer.
- A banded/sparse KKT solve (or the unconstrained formulation of Richter et al.) for
  O(m) scaling; gradient-based time allocation.
- Hermetic C++ toolchains (`toolchains_llvm` with a sysroot) and a remote cache in CI.

## Docs

- [Design notes](docs/DESIGN_NOTES.md): pipeline, key equations, design choices and where each result comes from.
- Extension branch: [`vehicle-dynamics-control`](https://github.com/polagoni-m/rust-trajectory-core/tree/vehicle-dynamics-control) (tractor-semitrailer model with LQR and MPC tracking).

## Licence

MIT (see [LICENSE](LICENSE)). `cpp_reference/` is copied from
[px4-offboard-autonomy](https://github.com/polagoni-m/px4-offboard-autonomy) (MIT,
same author); see [`cpp_reference/README.md`](cpp_reference/README.md).
