//! Rust port vs C++ reference: trajectory generation time against the number
//! of waypoints. Both sides run in the same process and see identical inputs.
//!
//! Groups:
//! * `plan_with_durations` - one KKT assembly + solve (fixed durations).
//! * `plan` - trapezoidal allocation, solve, peak sampling and rescaling.

// criterion_group!/criterion_main! expand to undocumented public items.
#![allow(missing_docs)]

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use nalgebra::Vector3;
use trajcore::{KktSolver, Limits, Planner};
use trajcore_cpp::CppTrajectory;

const COUNTS: [usize; 5] = [3, 5, 10, 20, 40];

/// Deterministic waypoint set: a jittered climbing spiral.
fn waypoints(n: usize) -> Vec<Vector3<f64>> {
    (0..n)
        .map(|k| {
            let s = k as f64;
            Vector3::new(
                3.0 * (0.9 * s).cos() + 0.1 * (2.3 * s).sin(),
                3.0 * (0.9 * s).sin() + 0.1 * (1.7 * s).cos(),
                1.0 + 0.25 * s,
            )
        })
        .collect()
}

fn durations(w: &[Vector3<f64>]) -> Vec<f64> {
    w.windows(2).map(|p| 0.5 + (p[1] - p[0]).norm()).collect()
}

fn bench_with_durations(c: &mut Criterion) {
    let mut group = c.benchmark_group("plan_with_durations");
    group
        .sample_size(30)
        .measurement_time(Duration::from_secs(4));
    for n in COUNTS {
        let w = waypoints(n);
        let d = durations(&w);
        group.bench_with_input(BenchmarkId::new("cpp_eigen_fullpivlu", n), &n, |b, _| {
            b.iter(|| CppTrajectory::plan_with_durations(black_box(&w), black_box(&d), 4).unwrap());
        });
        group.bench_with_input(
            BenchmarkId::new("rust_nalgebra_fullpivlu", n),
            &n,
            |b, _| {
                let p = Planner::new();
                b.iter(|| p.plan_with_durations(black_box(&w), black_box(&d)).unwrap());
            },
        );
        group.bench_with_input(
            BenchmarkId::new("rust_nalgebra_partialpivlu", n),
            &n,
            |b, _| {
                let p = Planner::new().solver(KktSolver::PartialPivLu);
                b.iter(|| p.plan_with_durations(black_box(&w), black_box(&d)).unwrap());
            },
        );
    }
    group.finish();
}

fn bench_plan(c: &mut Criterion) {
    let mut group = c.benchmark_group("plan");
    group
        .sample_size(20)
        .measurement_time(Duration::from_secs(5));
    let lim = Limits::default();
    for n in COUNTS {
        let w = waypoints(n);
        group.bench_with_input(BenchmarkId::new("cpp_eigen_fullpivlu", n), &n, |b, _| {
            b.iter(|| {
                CppTrajectory::plan(
                    black_box(&w),
                    lim.max_velocity,
                    lim.max_acceleration,
                    lim.limit_utilisation,
                    4,
                )
                .unwrap()
            });
        });
        group.bench_with_input(
            BenchmarkId::new("rust_nalgebra_fullpivlu", n),
            &n,
            |b, _| {
                let p = Planner::new();
                b.iter(|| p.plan(black_box(&w), black_box(&lim)).unwrap());
            },
        );
        group.bench_with_input(
            BenchmarkId::new("rust_nalgebra_partialpivlu", n),
            &n,
            |b, _| {
                let p = Planner::new().solver(KktSolver::PartialPivLu);
                b.iter(|| p.plan(black_box(&w), black_box(&lim)).unwrap());
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_with_durations, bench_plan);
criterion_main!(benches);
