# Design notes

These notes add the pipeline, the equations as implemented (with file and function) and a map from each headline
number to its source file. The minimum-snap background and the singularity finding are described in more detail in
the [README](../README.md).

## What it does

`trajcore` is a Rust port of a C++17 minimum-snap planner: piecewise polynomials through 3D waypoints (minimum
acceleration, jerk, snap or crackle), solved in closed form from the KKT system, with trapezoidal time allocation and
limit-based time scaling. It adds trapezoidal and jerk-limited 1D profiles, a pure-pursuit tracker on a kinematic
unicycle, and a CLI. The original C++ code is vendored in `cpp_reference/` and used as the numerical reference
(golden files, a live FFI parity test, benchmarks). Everything is computed offline on a desktop PC; the tracker is a
kinematic simulation, the aarch64 build runs only under QEMU, and nothing has been flown.

## How it works

```mermaid
flowchart LR
    WP[testdata/waypoints<br/>JSON / YAML] --> IN[trajcore-cli/src/input.rs]
    IN --> RUN[trajcore-cli/src/lib.rs<br/>plan / profile / track]
    RUN --> TA[time_alloc.rs<br/>TrapezoidalAllocator]
    TA --> MS[minsnap.rs<br/>Planner::plan_with_durations<br/>solve_kkt]
    PO[poly.rs<br/>basis_row, cost_hessian] --> MS
    MS --> PT[PolynomialTrajectory<br/>derivative, state, samples]
    MS -->|peak sampling + rescale| MS
    RUN --> PR[profile.rs<br/>Trapezoidal, JerkLimited]
    PT --> TK[tracking.rs<br/>PurePursuit + unicycle]
    PT --> CSV[CSV output]
    TK --> CSV
    CPP[cpp_reference/src/trajectory.cpp] --> GT[golden_tool.cpp] --> GOLD[testdata/golden/*.csv]
    GOLD --> GTEST[trajcore/tests/golden.rs]
    MS --> GTEST
    CPP --> CAPI[minsnap_c_api.cpp] --> FFI[trajcore-cpp/src/lib.rs]
    FFI --> PAR[tests/live_parity.rs]
    FFI --> BEN[benches/generation.rs]
    FFI --> SW[examples/singularity_sweep.rs]
    MS --> PAR
    MS --> BEN
    MS --> SW
```

Stages:

1. **Input.** [`crates/trajcore-cli/src/input.rs`](../crates/trajcore-cli/src/input.rs) parses JSON/YAML waypoint
   files (unknown keys rejected); [`crates/trajcore-cli/src/lib.rs`](../crates/trajcore-cli/src/lib.rs) runs the
   `plan`, `profile` and `track` commands and writes CSV.
2. **Time allocation.** [`crates/trajcore/src/time_alloc.rs`](../crates/trajcore/src/time_alloc.rs) gives each
   segment the duration of a rest-to-rest trapezoidal velocity profile (or a constant-speed duration), behind the
   `TimeAllocator` trait.
3. **Solve.** [`crates/trajcore/src/poly.rs`](../crates/trajcore/src/poly.rs) builds basis rows and the cost
   Hessian; [`crates/trajcore/src/minsnap.rs`](../crates/trajcore/src/minsnap.rs) assembles the KKT system, factorises
   it once for all three axes (`KktSolver` full or partial pivot LU), checks the solution (`SingularityCheck`), and
   rescales durations to the limits in `Planner::plan`.
4. **Evaluation.** `PolynomialTrajectory` evaluates position and derivatives up to snap in place.
5. **Profiles and tracking.** [`crates/trajcore/src/profile.rs`](../crates/trajcore/src/profile.rs) builds 1D
   constant-jerk phase profiles; [`crates/trajcore/src/tracking.rs`](../crates/trajcore/src/tracking.rs) closes the
   loop with pure pursuit on a unicycle.
6. **Reference checks.** [`cpp_reference/`](../cpp_reference/) is built by Bazel;
   [`cpp_reference/tools/golden_tool.cpp`](../cpp_reference/tools/golden_tool.cpp) writes the golden CSVs read by
   [`crates/trajcore/tests/golden.rs`](../crates/trajcore/tests/golden.rs);
   [`crates/trajcore-cpp/src/lib.rs`](../crates/trajcore-cpp/src/lib.rs) is the safe wrapper over
   [`cpp_reference/include/minsnap_c_api.h`](../cpp_reference/include/minsnap_c_api.h), used by the live parity test,
   the criterion benches and the singularity sweep.

## Key equations

**Normalised time per segment** (`minsnap.rs`, `PolynomialTrajectory::segment_derivative`; `poly.rs`, `basis_row`).
Segment $i$ of duration $T_i$ is a polynomial of degree $2r-1$ in $\tau = (t - t_i)/T_i \in [0, 1]$, and

$$p_i^{(k)}(t) = T_i^{-k}\,\frac{d^k p_i}{d\tau^k}$$

**Cost and its Hessian** (`poly.rs`, `cost_hessian`; weights in `minsnap.rs`, `solve_kkt`). For derivative order $r$
(4 = snap) and coefficients $c_i$:

$$J = \sum_i \int_0^{T_i} \left\lVert \frac{d^r p_i}{dt^r} \right\rVert^2 dt = \sum_i T_i^{1-2r}\, c_i^\top \hat Q\, c_i,
\qquad \hat Q_{jl} = \frac{\frac{j!}{(j-r)!}\,\frac{l!}{(l-r)!}}{j + l - 2r + 1}\ \ (j, l \ge r)$$

`solve_kkt` divides every weight $T_i^{1-2r}$ by the largest one, which does not move the minimiser but keeps the
matrix better scaled.

**KKT system** (`solve_kkt`). Constraints $Ac = b$ fix rest at both ends (derivatives $1 \dots r-1$ zero), make both
neighbours hit every interior waypoint, and make derivatives $1 \dots r-1$ continuous there:

$$\begin{bmatrix} H & A^\top \\ A & 0 \end{bmatrix} \begin{bmatrix} c \\ \lambda \end{bmatrix} = \begin{bmatrix} 0 \\ b \end{bmatrix}$$

**Residual acceptance test** (`solve_kkt`, default `SingularityCheck::Residual`). With $K$ the KKT matrix, $x$ the
solution and $\lVert\cdot\rVert_{max}$ the largest absolute entry, the solution is accepted when

$$\lVert Kx - b \rVert_{max} \le 10^{-9}\left(\lVert K\rVert_{max}\lVert x\rVert_{max} + \lVert b\rVert_{max}\right)$$

`SingularityCheck::Pivots` (`check_pivots`) instead reproduces Eigen's `FullPivLU::isInvertible` pivot threshold.

**Trapezoidal time allocation** (`time_alloc.rs`, `trapezoidal_time`), distance $d$, limits $v, a$:

$$T = \begin{cases} \dfrac{d}{v} + \dfrac{v}{a} & d \ge \dfrac{v^2}{a} \\[2mm] 2\sqrt{d/a} & \text{otherwise}\end{cases}$$

**Limit rescaling** (`minsnap.rs`, `Planner::plan`). Uniform time scaling by $s$ maps $v \to v/s$ and $a \to a/s^2$.
With peaks sampled at 200 points per segment (`PEAK_SAMPLES_PER_SEGMENT`) and utilisation $u$ (default 0.95):

$$s = \max\left(\frac{v_{peak}}{u\,v_{max}},\ \sqrt{\frac{a_{peak}}{u\,a_{max}}}\right), \qquad T_i \leftarrow s\,T_i$$

repeated (at most 4 times) until $|s - 1| < 10^{-3}$.

**Unicycle, exact integration for constant command** (`tracking.rs`, `UnicycleState::step`), for $\omega \ne 0$,
$\rho = v/\omega$, $\theta' = \theta + \omega\,\Delta t$:

$$x' = x + \rho(\sin\theta' - \sin\theta), \qquad y' = y - \rho(\cos\theta' - \cos\theta)$$

**Pure pursuit with along-track speed correction** (`tracking.rs`, `PurePursuit::command`). With the look-ahead point at
offset $(\Delta x, \Delta y)$, its lateral body-frame offset $y_b = -\sin\theta\,\Delta x + \cos\theta\,\Delta y$, the
along-track error $e_\parallel$ to the time-indexed reference and gain $k$ (default 1.0):

$$\kappa = \frac{2\,y_b}{\Delta x^2 + \Delta y^2}, \qquad v = \mathrm{clip}(v_{ref} + k\,e_\parallel,\ 0,\ v_{max}), \qquad
\omega = \mathrm{clip}(v\,\kappa,\ \pm\omega_{max})$$

## Design choices

- **Closed-form KKT solve rather than an iterative QP solver**: the problem is an equality-constrained QP, so one LU
  factorisation gives the exact optimum, shared across the three axes.
- **Residual-based acceptance rather than Eigen's pivot-rank test as the default**, because the pivot test is not
  scale-invariant and rejected well-posed minimum-crackle problems (every single-segment r = 5 case). The C++
  behaviour is kept as `SingularityCheck::Pivots`, and parity tests assert it rejects exactly what C++ rejects.
- **Partial-pivot LU as an option** next to full-pivot LU: 1.8-3.8x faster for the solve alone in the benchmarks,
  and it agrees with full pivot within the property-test tolerance.
- **In-place polynomial evaluation** rather than allocating a row vector per sample, which is why the full `plan`
  (dominated by peak sampling) is faster than the C++ version for small problems.
- **`unsafe` forbidden in the core crates** (workspace lint plus `#![forbid(unsafe_code)]` so Bazel enforces it too);
  the only `unsafe` is the FFI shim in `trajcore-cpp`.
- **One Bazel graph for Rust and C++** with `crate_universe` reading the same `Cargo.toml`/`Cargo.lock`, so the C++
  reference, the Rust crates and the aarch64 cross build share pinned dependencies.
- **Golden files and a live FFI parity test** rather than only re-deriving test values, so the port is checked
  against the original implementation on the same inputs.

## Limits and assumptions

- A port of an existing formulation, not a new algorithm.
- Not flown and not run on a vehicle or an ARM board: results come from tests, QEMU (aarch64) and a desktop
  benchmark.
- Pure pursuit uses a kinematic unicycle without dynamics, actuator lag, noise or slip, and tracks only the x-y
  projection.
- The residual check is not a conditioning check: at r = 5 with a 50:1 duration spread it accepts a trajectory up to
  0.63 m from the exact minimiser (condition number about 2e21).
- Time allocation is a heuristic; peak limits are checked by sampling (200 per segment), not proven.
- Dense O(n^3) solve on a block-banded system; a banded or sparse solve would scale better.
- Benchmarks are from one shared WSL2 machine; differences under about 10 % are treated as noise.
- The aarch64 C++ cross toolchain uses the distribution's GCC and LLD, so it is not hermetic.

## Where the numbers come from

| Headline result | Producing code | Output file |
|---|---|---|
| Golden agreement: max position difference 4.3e-12 m, max relative difference 6.9e-11 over 8 cases | [`crates/trajcore/tests/golden.rs`](../crates/trajcore/tests/golden.rs) with `GOLDEN_REPORT` | [`results/golden_agreement.csv`](../results/golden_agreement.csv) |
| Live parity on 320 random problems: max relative difference 2.0e-9 (order 5), at most 1.1e-10 for orders 2-4 | [`crates/trajcore-cpp/tests/live_parity.rs`](../crates/trajcore-cpp/tests/live_parity.rs) with `PARITY_REPORT` | [`results/parity_live.csv`](../results/parity_live.csv) |
| Singularity sweep: C++ rejects 400/400 at r = 5, 12:1; Rust residual test rejects 0 | [`crates/trajcore-cpp/examples/singularity_sweep.rs`](../crates/trajcore-cpp/examples/singularity_sweep.rs) | [`results/singularity_sweep.csv`](../results/singularity_sweep.csv) |
| Distance to the 60-digit solution (at most 1.0e-11 m at r = 5 with ratios 1.5 and 4; 6.3e-01 m at r = 5, 50:1, condition number 2.0e+21) | [`scripts/highprec_check.py`](../scripts/highprec_check.py) | [`results/singularity_accuracy.csv`](../results/singularity_accuracy.csv) |
| `plan_with_durations` at 10 waypoints: C++ 458.8 us, Rust full LU 576.4 us, Rust LU 175.3 us (medians) | [`crates/trajcore-cpp/benches/generation.rs`](../crates/trajcore-cpp/benches/generation.rs), [`scripts/bench_report.py`](../scripts/bench_report.py) | [`results/bench_generation.csv`](../results/bench_generation.csv), [`results/bench_generation.md`](../results/bench_generation.md), [`results/bench_generation.png`](../results/bench_generation.png) |
| Square mission: 4 segments, 36.67 s, peak speed 1.90 m/s | `trajcore plan` | [`results/cli_demo.txt`](../results/cli_demo.txt) |
| Slalom pure pursuit: max cross-track error 0.1305 m, RMS 0.0330 m | `trajcore track`, [`scripts/plot_track.py`](../scripts/plot_track.py) | [`results/cli_demo.txt`](../results/cli_demo.txt), [`results/track_slalom.csv`](../results/track_slalom.csv), [`results/track_slalom.png`](../results/track_slalom.png) |
| 59 Rust tests pass with `cargo test --workspace` | `cargo test --workspace` | [`results/cargo_test.txt`](../results/cargo_test.txt) |
| 16/16 Bazel test targets pass on the host | `bazel test //...` | [`results/bazel_test_host.txt`](../results/bazel_test_host.txt) |
| 15/16 targets pass under QEMU aarch64 (doc tests skipped by design) | [`scripts/qemu_aarch64_test.sh`](../scripts/qemu_aarch64_test.sh) | [`results/aarch64_qemu_test.txt`](../results/aarch64_qemu_test.txt) |
