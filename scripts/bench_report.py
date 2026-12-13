#!/usr/bin/env python3
"""Collects criterion estimates into results/ (CSV, JSON, Markdown, plot).

Run after `cargo bench -p trajcore-cpp --bench generation`:

    python3 scripts/bench_report.py [target/criterion] [results]
"""
import csv
import json
import pathlib
import platform
import subprocess
import sys

GROUPS = ["plan_with_durations", "plan"]
IMPLS = ["cpp_eigen_fullpivlu", "rust_nalgebra_fullpivlu", "rust_nalgebra_partialpivlu"]


def cpu_model():
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def tool_version(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    crit = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "target/criterion")
    out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "results")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for group in GROUPS:
        for impl in IMPLS:
            base = crit / group / impl
            if not base.is_dir():
                continue
            for n_dir in sorted(base.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
                est = n_dir / "new" / "estimates.json"
                if not n_dir.name.isdigit() or not est.exists():
                    continue
                e = json.loads(est.read_text())
                rows.append({
                    "group": group,
                    "implementation": impl,
                    "waypoints": int(n_dir.name),
                    "mean_us": e["mean"]["point_estimate"] / 1e3,
                    "mean_ci_low_us": e["mean"]["confidence_interval"]["lower_bound"] / 1e3,
                    "mean_ci_high_us": e["mean"]["confidence_interval"]["upper_bound"] / 1e3,
                    "median_us": e["median"]["point_estimate"] / 1e3,
                    "std_dev_us": e["std_dev"]["point_estimate"] / 1e3,
                })
    if not rows:
        sys.exit(f"no criterion estimates under {crit}")

    with open(out / "bench_generation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    meta = {
        "cpu": cpu_model(),
        "rustc": tool_version(["rustc", "--version"]),
        "cxx": tool_version(["c++", "--version"]),
        "cpp_build": "cc crate, -O3 -DNDEBUG -std=c++17, Eigen 3.4 (distro headers)",
        "rust_build": "cargo bench profile (opt-level 3)",
        "note": "Shared WSL2 machine with other jobs running; treat small differences as noise.",
        "results": rows,
    }
    (out / "bench_generation.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Markdown table: median per implementation, plus Rust/C++ ratio.
    lines = []
    for group in GROUPS:
        lines.append(f"### `{group}` (median, microseconds)\n")
        lines.append("| waypoints | C++ (Eigen FullPivLU) | Rust (nalgebra FullPivLU) | Rust (nalgebra LU) | Rust full / C++ | Rust LU / C++ |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        ns = sorted({r["waypoints"] for r in rows if r["group"] == group})
        for n in ns:
            get = {r["implementation"]: r["median_us"] for r in rows if r["group"] == group and r["waypoints"] == n}
            c, rf, rp = (get.get(i) for i in IMPLS)
            lines.append(f"| {n} | {c:.1f} | {rf:.1f} | {rp:.1f} | {rf / c:.2f} | {rp / c:.2f} |")
        lines.append("")
    (out / "bench_generation.md").write_text("\n".join(lines))
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot")
        return
    labels = {
        "cpp_eigen_fullpivlu": "C++ / Eigen FullPivLU",
        "rust_nalgebra_fullpivlu": "Rust / nalgebra FullPivLU",
        "rust_nalgebra_partialpivlu": "Rust / nalgebra LU (partial pivot)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, group in zip(axes, GROUPS):
        for impl in IMPLS:
            pts = sorted((r["waypoints"], r["median_us"], r["mean_ci_low_us"], r["mean_ci_high_us"])
                         for r in rows if r["group"] == group and r["implementation"] == impl)
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, marker="o", label=labels[impl])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("waypoints")
        ax.set_ylabel("median time per call [us]")
        ax.set_title(group)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Trajectory generation: Rust port vs C++ reference (criterion)")
    fig.tight_layout()
    fig.savefig(out / "bench_generation.png", dpi=130)
    print(f"wrote {out / 'bench_generation.png'}")


if __name__ == "__main__":
    main()
