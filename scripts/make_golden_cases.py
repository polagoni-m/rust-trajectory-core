#!/usr/bin/env python3
"""Writes the shared waypoint sets used by the golden tests.

Each case becomes testdata/golden/<name>.case (read by the C++ golden tool and
by the Rust golden test). Run scripts/regen_golden.sh afterwards to produce the
C++ reference CSVs. The random sets use a fixed seed, so the output is stable.
"""
import math
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "testdata" / "golden"


def write(name, comment, waypoints, order=4, limits=None, durations=None, dt=0.05):
    lines = [f"# {comment}", f"order {order}"]
    if limits is not None:
        lines.append("limits " + " ".join(repr(float(v)) for v in limits))
    if durations is not None:
        lines.append("durations " + " ".join(repr(float(v)) for v in durations))
    lines.append(f"dt {dt!r}")
    lines += ["waypoint " + " ".join(repr(round(float(c), 6)) for c in w) for w in waypoints]
    (OUT / f"{name}.case").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    square = [(0, 0, 3), (8, 0, 3), (8, 8, 4), (0, 8, 4), (0, 0, 3)]

    write("single_segment", "one rest-to-rest segment, fixed duration",
          [(0, 0, 0), (2, -1, 5)], durations=[4.0])
    write("square_min_snap", "square mission from px4-offboard-autonomy, default limits",
          square, limits=(2.0, 2.0, 0.95))
    write("square_min_jerk", "square mission, minimum jerk", square, order=3,
          limits=(1.5, 1.0, 0.9))
    write("helix_10", "10 points on a climbing helix",
          [(2 * math.cos(0.7 * k), 2 * math.sin(0.7 * k), 1 + 0.3 * k) for k in range(10)],
          limits=(2.0, 2.0, 0.95))
    zigzag = [(1.5 * k, (-1) ** k, 1.0 + 0.2 * (k % 3)) for k in range(8)]
    write("zigzag_fixed", "zig-zag with non-uniform fixed durations", zigzag,
          durations=[1.0, 2.5, 0.8, 1.7, 1.2, 3.0, 0.9], dt=0.02)
    write("min_accel_fixed", "minimum acceleration (r = 2)",
          [(0, 0, 0), (1, 2, 0), (3, 2, 1), (4, 0, 1)], order=2, durations=[1.0, 1.5, 1.0])
    write("min_crackle_fixed", "minimum crackle (r = 5)",
          [(0, 0, 0), (1, 2, 0), (3, 2, 1), (4, 0, 1)], order=5, durations=[1.0, 1.5, 1.0])

    rng = random.Random(20260)
    pts = [(0.0, 0.0, 1.0)]
    while len(pts) < 20:
        x, y, z = pts[-1]
        step = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-0.5, 0.5))
        if math.dist((0, 0, 0), step) > 0.5:
            pts.append((x + step[0], y + step[1], max(0.2, z + step[2])))
    write("random_20", "20 random waypoints (seed 20260)", pts, limits=(1.5, 1.0, 0.9), dt=0.1)


if __name__ == "__main__":
    main()
