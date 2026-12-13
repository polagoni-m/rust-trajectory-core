//! Golden tests: the Rust port against CSVs produced by the C++ reference
//! (`cpp_reference/tools/golden_tool.cpp`) for the shared waypoint sets in
//! `testdata/golden/*.case`.
//!
//! Set `GOLDEN_REPORT=<path>` to also write a per-case agreement table.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use nalgebra::Vector3;
use trajcore::{Limits, Planner, PolynomialTrajectory};

/// Relative tolerance `|rust - cpp| <= TOL * (1 + |cpp|)` on every value.
const TOL: f64 = 1e-7;

const QUANTITIES: [&str; 5] = ["position", "velocity", "acceleration", "jerk", "snap"];

#[derive(Debug, Default)]
struct Case {
    order: usize,
    limits: Option<Limits>,
    durations: Vec<f64>,
    waypoints: Vec<Vector3<f64>>,
}

fn testdata_dir() -> PathBuf {
    // Bazel runs tests from the runfiles root; Cargo from the crate directory.
    let bazel = Path::new("testdata");
    if bazel.join("golden").is_dir() {
        return bazel.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata")
}

fn numbers(it: std::str::SplitWhitespace<'_>) -> Vec<f64> {
    it.map(|s| s.parse().expect("number")).collect()
}

fn read_case(path: &Path) -> Case {
    let mut case = Case {
        order: 4,
        ..Case::default()
    };
    for line in std::fs::read_to_string(path).expect("case file").lines() {
        let line = line.split('#').next().unwrap_or("");
        let mut words = line.split_whitespace();
        match words.next() {
            Some("order") => case.order = words.next().unwrap().parse().unwrap(),
            Some("limits") => {
                let v = numbers(words);
                case.limits = Some(Limits {
                    max_velocity: v[0],
                    max_acceleration: v[1],
                    limit_utilisation: v[2],
                });
            }
            Some("durations") => case.durations = numbers(words),
            Some("waypoint") => case.waypoints.push(Vector3::from_vec(numbers(words))),
            Some("dt") | None => {}
            Some(other) => panic!("unknown directive {other}"),
        }
    }
    case
}

struct Golden {
    durations: Vec<f64>,
    rows: Vec<Vec<f64>>,
}

fn read_golden(path: &Path) -> Golden {
    let text = std::fs::read_to_string(path).expect("golden csv");
    let mut durations = Vec::new();
    let mut rows = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# durations") {
            durations = numbers(rest.split_whitespace());
        } else if !line.starts_with('#') && !line.starts_with('t') && !line.is_empty() {
            rows.push(line.split(',').map(|c| c.parse().unwrap()).collect());
        }
    }
    Golden { durations, rows }
}

fn plan(case: &Case) -> PolynomialTrajectory {
    let planner = Planner::new().order(case.order);
    match &case.limits {
        Some(l) => planner.plan(&case.waypoints, l),
        None => planner.plan_with_durations(&case.waypoints, &case.durations),
    }
    .expect("Rust planner accepts every golden case")
}

/// Per-case result: max abs diff of durations and of each derivative.
struct Agreement {
    name: String,
    samples: usize,
    duration_diff: f64,
    max_abs: [f64; 5],
    max_rel: f64,
    peak: [f64; 5],
}

fn compare(name: &str, case: &Case, golden: &Golden) -> Agreement {
    let traj = plan(case);
    assert_eq!(
        traj.segment_durations().len(),
        golden.durations.len(),
        "{name}"
    );
    let duration_diff = traj
        .segment_durations()
        .iter()
        .zip(&golden.durations)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let mut max_abs = [0.0_f64; 5];
    let mut peak = [0.0_f64; 5];
    let mut max_rel = 0.0_f64;
    for row in &golden.rows {
        let t = row[0];
        for (d, (slot, pk)) in max_abs.iter_mut().zip(peak.iter_mut()).enumerate() {
            let ours = traj.derivative(t, d);
            for axis in 0..3 {
                let theirs = row[1 + 3 * d + axis];
                let diff = (ours[axis] - theirs).abs();
                *slot = slot.max(diff);
                *pk = pk.max(theirs.abs());
                max_rel = max_rel.max(diff / (1.0 + theirs.abs()));
            }
        }
    }
    Agreement {
        name: name.to_owned(),
        samples: golden.rows.len(),
        duration_diff,
        max_abs,
        max_rel,
        peak,
    }
}

fn all_cases() -> Vec<(String, PathBuf, PathBuf)> {
    let dir = testdata_dir().join("golden");
    let mut cases: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "case"))
        .map(|p| {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            let csv = p.with_extension("csv");
            (name, p, csv)
        })
        .collect();
    cases.sort();
    cases
}

#[test]
fn rust_matches_cpp_reference_on_every_golden_case() {
    let cases = all_cases();
    assert!(
        cases.len() >= 8,
        "expected the 8 shared waypoint sets, found {}",
        cases.len()
    );
    let mut report = String::from(
        "case,order,segments,samples,max_abs_duration_s,max_abs_position_m,max_abs_velocity,\
         max_abs_acceleration,max_abs_jerk,max_abs_snap,peak_abs_snap,max_rel_any\n",
    );
    let mut failures = Vec::new();
    for (name, case_path, csv_path) in &cases {
        let case = read_case(case_path);
        let golden = read_golden(csv_path);
        let a = compare(name, &case, &golden);
        writeln!(
            report,
            "{},{},{},{},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.4e},{:.3e}",
            a.name,
            case.order,
            case.waypoints.len() - 1,
            a.samples,
            a.duration_diff,
            a.max_abs[0],
            a.max_abs[1],
            a.max_abs[2],
            a.max_abs[3],
            a.max_abs[4],
            a.peak[4],
            a.max_rel
        )
        .unwrap();
        if a.max_rel > TOL || a.duration_diff > TOL {
            failures.push(format!(
                "{name}: max_rel={:.3e} dur={:.3e}",
                a.max_rel, a.duration_diff
            ));
        }
        for (q, v) in QUANTITIES.iter().zip(a.max_abs) {
            assert!(v.is_finite(), "{name}: {q} diff is not finite");
        }
    }
    print!("{report}");
    if let Some(path) = std::env::var_os("GOLDEN_REPORT") {
        std::fs::write(&path, &report).expect("write report");
    }
    assert!(
        failures.is_empty(),
        "golden mismatches:\n{}",
        failures.join("\n")
    );
}
