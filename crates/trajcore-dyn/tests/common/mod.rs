//! Helpers shared by the integration tests.

use std::path::{Path, PathBuf};

/// `testdata/vehicle`: Bazel runs tests from the runfiles root, Cargo from
/// the crate directory.
pub fn vehicle_dir() -> PathBuf {
    let bazel = Path::new("testdata/vehicle");
    if bazel.is_dir() {
        return bazel.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/vehicle")
}

/// Reads a numeric CSV with a header row into `(header, rows)`.
pub fn read_csv(name: &str) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(vehicle_dir().join(name)).expect("test vectors");
    let mut lines = text.lines();
    let header = lines
        .next()
        .expect("header")
        .split(',')
        .map(str::to_owned)
        .collect();
    let rows = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|v| v.parse().expect("number")).collect())
        .collect();
    (header, rows)
}
