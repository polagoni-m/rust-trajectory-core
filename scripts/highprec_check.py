#!/usr/bin/env python3
"""Re-solves planning problems in 60-digit arithmetic and compares the Rust port.

Input: JSON lines written by
  cargo run --release -p trajcore-cpp --example singularity_sweep -- sweep.csv cases.jsonl
Each line holds the order r, waypoints, durations and the coefficients of the
Rust default (residual-checked) solution. These are the problems the C++ rank
test rejects.

The KKT system is assembled here independently of the Rust code, with the
unnormalised cost sum_i T_i^(1-2r) c_i^T Q c_i, and solved with mpmath.

  python3 scripts/highprec_check.py cases.jsonl            # accuracy table
  python3 scripts/highprec_check.py cases.jsonl --case N   # Rust test fixture

Needs mpmath and numpy.
"""
import argparse
import json

import mpmath as mp
import numpy as np

mp.mp.dps = 60


def falling(k, d):
    out = 1
    for i in range(k - d + 1, k + 1):
        out *= i
    return out if d <= k else 0


def basis(d, tau, nc):
    tau = mp.mpf(tau)
    return [falling(k, d) * tau ** (k - d) if k >= d else mp.mpf(0) for k in range(nc)]


def kkt(case):
    """Exact KKT matrix, constraint rows and right-hand sides of one case."""
    r = case["r"]
    nc = 2 * r
    w = case["w"]
    d = [mp.mpf(t) for t in case["d"]]
    m = len(d)
    nx = nc * m
    rows, rhs = [], []

    def add(terms, b):
        row = [mp.mpf(0)] * nx
        for col0, coef, k, tau in terms:
            for j, v in enumerate(basis(k, tau, nc)):
                row[col0 + j] += coef * v
        rows.append(row)
        rhs.append(b)

    zero = [0, 0, 0]
    for k in range(r):  # start at rest on w[0]
        add([(0, 1, k, 0)], w[0] if k == 0 else zero)
    for k in range(r):  # end at rest on w[-1]
        add([((m - 1) * nc, 1, k, 1)], w[-1] if k == 0 else zero)
    for i in range(1, m):  # both neighbours hit w[i]; physical derivatives match
        add([((i - 1) * nc, 1, 0, 1)], w[i])
        add([(i * nc, 1, 0, 0)], w[i])
        for k in range(1, r):
            add([((i - 1) * nc, d[i - 1] ** -k, k, 1), (i * nc, -(d[i] ** -k), k, 0)], zero)

    q = mp.zeros(nc, nc)
    for a in range(r, nc):
        for b in range(r, nc):
            q[a, b] = mp.mpf(falling(a, r) * falling(b, r)) / (a + b - 2 * r + 1)
    nk = nx + len(rows)
    k_mat = mp.zeros(nk, nk)
    for i in range(m):
        for a in range(nc):
            for b in range(nc):
                k_mat[i * nc + a, i * nc + b] = d[i] ** (1 - 2 * r) * q[a, b]
    for a, row in enumerate(rows):
        for j in range(nx):
            k_mat[nx + a, j] = row[j]
            k_mat[j, nx + a] = row[j]
    return k_mat, q, rows, rhs, d


def solve(case):
    k_mat, q, rows, rhs, d = kkt(case)
    nx = 2 * case["r"] * len(d)
    exact = []
    for axis in range(3):
        b = mp.matrix([0] * nx + [mp.mpf(x[axis]) for x in rhs])
        x = mp.lu_solve(k_mat, b)
        exact.append([x[j] for j in range(nx)])
    return exact, k_mat, q, rows, rhs, d


def value(coeffs, seg, nc, k, tau, d):
    row = basis(k, tau, nc)
    return sum(c * b for c, b in zip(coeffs[seg * nc:(seg + 1) * nc], row)) / d[seg] ** k


def compare(case):
    r = case["r"]
    nc = 2 * r
    exact, k_mat, q, rows, rhs, d = solve(case)
    m = len(d)
    rust = [[mp.mpf(c[axis]) for c in case["c"]] for axis in range(3)]
    err = [0.0] * r
    cost_rust = cost_exact = mp.mpf(0)
    for axis in range(3):
        for seg in range(m):
            for j in range(21):
                tau = mp.mpf(j) / 20
                for k in range(r):
                    diff = value(rust[axis], seg, nc, k, tau, d) - value(exact[axis], seg, nc, k, tau, d)
                    err[k] = max(err[k], float(abs(diff)))
            cr = mp.matrix(rust[axis][seg * nc:(seg + 1) * nc])
            cx = mp.matrix(exact[axis][seg * nc:(seg + 1) * nc])
            weight = d[seg] ** (1 - 2 * r)
            cost_rust += weight * (cr.T * q * cr)[0]
            cost_exact += weight * (cx.T * q * cx)[0]
    violation = max(
        float(abs(sum(row[j] * rust[axis][j] for j in range(len(row))) - b[axis]))
        for axis in range(3)
        for row, b in zip(rows, rhs)
    )
    # Condition number of the matrix as the Rust port assembles it (cost
    # blocks divided by the largest weight).
    kn = np.array(k_mat.tolist(), dtype=float)
    w_max = max(float(t) ** (1 - 2 * r) for t in d)
    for seg in range(m):
        kn[seg * nc:(seg + 1) * nc, seg * nc:(seg + 1) * nc] /= w_max
    return err, violation, float(cost_rust / cost_exact - 1), float(np.linalg.cond(kn))


def table(cases):
    groups = {}
    for case in cases:
        groups.setdefault((case["r"], case["ratio"]), []).append(case)
    print("# Rust default solution vs 60-digit solve of the same KKT system, for problems")
    print("# the C++ rank test rejects (first 12 per row of results/singularity_sweep.csv).")
    print("# err_dK: max |Rust - exact| of the K-th derivative over 21 samples per segment.")
    print("r,max_duration_ratio,cases,err_d0_m,err_d1,err_d2,err_d3,err_d4,"
          "max_constraint_violation,max_abs_cost_gap_rel,max_cond_kkt")
    for (r, ratio), group in sorted(groups.items()):
        err, viol, gap, cond = [0.0] * 5, 0.0, 0.0, 0.0
        for case in group:
            e, v, g, c = compare(case)
            err = [max(a, b) for a, b in zip(err, e + [0.0] * (5 - len(e)))]
            viol, gap, cond = max(viol, v), max(gap, abs(g)), max(cond, c)
        errs = ",".join(f"{x:.1e}" if i < r else "" for i, x in enumerate(err))
        print(f"{r},{ratio},{len(group)},{errs},{viol:.1e},{gap:.1e},{cond:.1e}")


def fixture(case):
    """Rust constants for a regression test: exact derivatives at mid-segment."""
    r = case["r"]
    exact, *_, d = solve(case)
    m = len(d)
    print(f"// r = {r}, duration ratio {case['ratio']}; generated by scripts/highprec_check.py")
    print("const WAYPOINTS: [[f64; 3]; %d] = [" % len(case["w"]))
    for w in case["w"]:
        print("    [" + ", ".join(repr(float(x)) for x in w) + "],")
    print("];")
    print("const DURATIONS: [f64; %d] = [%s];" % (m, ", ".join(repr(float(t)) for t in case["d"])))
    print(f"/// Exact derivatives 0..{r - 1} at the middle of each segment (60-digit solve).")
    print(f"const MIDPOINTS: [[[f64; 3]; {r}]; {m}] = [")
    for seg in range(m):
        print("    [")
        for k in range(r):
            vals = [float(value(exact[axis], seg, 2 * r, k, mp.mpf("0.5"), d)) for axis in range(3)]
            print("        [" + ", ".join(repr(v) for v in vals) + "],")
        print("    ],")
    print("];")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases")
    parser.add_argument("--case", type=int, help="print a Rust fixture for line N (0-based)")
    args = parser.parse_args()
    with open(args.cases) as f:
        cases = [json.loads(line) for line in f if line.strip()]
    if args.case is None:
        table(cases)
    else:
        fixture(cases[args.case])


if __name__ == "__main__":
    main()
