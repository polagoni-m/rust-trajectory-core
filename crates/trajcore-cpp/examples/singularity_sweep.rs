//! How often is a random planning problem rejected as "singular"?
//!
//! Compares the C++ reference (Eigen `FullPivLU::isInvertible`), the Rust
//! port with the same pivot test, and the Rust default (residual test) over
//! random waypoint sets whose segment durations span a given ratio.
//!
//! `cargo run --release -p trajcore-cpp --example singularity_sweep -- out.csv`

use std::fmt::Write as _;

use nalgebra::Vector3;
use trajcore::{Planner, SingularityCheck};
use trajcore_cpp::CppTrajectory;

struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn main() {
    let trials = 400;
    let mut rng = Lcg(1);
    let mut csv = String::from(
        "order,max_duration_ratio,trials,rust_residual_rejected,rust_pivots_rejected,cpp_rejected\n",
    );
    for order in [2_usize, 3, 4, 5] {
        for ratio in [1.5_f64, 4.0, 12.0, 50.0] {
            let (mut residual, mut pivots, mut cpp) = (0, 0, 0);
            for _ in 0..trials {
                // 2..=8 waypoints marching along x; durations in [1, ratio],
                // with the first two segments pinned to 1 and `ratio`.
                // In [0, 7): the truncating cast is the intent.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let n = 2 + (rng.next_f64() * 7.0) as usize;
                let w: Vec<_> = (0..n)
                    .map(|k| {
                        Vector3::new(
                            k as f64 * 2.0 + rng.next_f64(),
                            rng.next_f64() * 5.0,
                            rng.next_f64(),
                        )
                    })
                    .collect();
                let mut d: Vec<f64> = (1..n)
                    .map(|_| 1.0 + (ratio - 1.0) * rng.next_f64())
                    .collect();
                if d.len() > 1 {
                    d[0] = 1.0;
                    d[1] = ratio;
                }
                let planner = Planner::new().order(order);
                residual += usize::from(planner.plan_with_durations(&w, &d).is_err());
                pivots += usize::from(
                    planner
                        .singularity_check(SingularityCheck::Pivots)
                        .plan_with_durations(&w, &d)
                        .is_err(),
                );
                cpp += usize::from(CppTrajectory::plan_with_durations(&w, &d, order).is_err());
            }
            writeln!(csv, "{order},{ratio},{trials},{residual},{pivots},{cpp}").unwrap();
        }
    }
    print!("{csv}");
    if let Some(path) = std::env::args().nth(1) {
        std::fs::write(path, csv).expect("write CSV");
    }
}
