#!/usr/bin/env python3
"""Writes DARE test vectors from SciPy for the Rust Riccati solver.

    python3 tools/dare_vectors.py            # (re)write testdata/vehicle/dare_vectors.csv
    python3 tools/dare_vectors.py --check    # compare with the stored file

Each row is a random system (n = 4 states, m = 2 inputs; A is scaled so some
cases are open-loop unstable) with diagonal Q and R, and SciPy's
solve_discrete_are solution P. Matrices are stored row-major.
"""

import argparse
import csv
import os
import sys

import numpy as np
from scipy.linalg import solve_discrete_are

N, M, CASES = 4, 2, 12
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "testdata", "vehicle", "dare_vectors.csv")


def rows():
    rng = np.random.default_rng(7)
    out = []
    for _ in range(CASES):
        A = rng.normal(size=(N, N))
        A *= rng.uniform(0.6, 1.4) / max(abs(np.linalg.eigvals(A)))
        B = rng.normal(size=(N, M))
        q = rng.uniform(0.1, 10.0, size=N)
        r = rng.uniform(0.1, 10.0, size=M)
        P = solve_discrete_are(A, B, np.diag(q), np.diag(r))
        out.append([*A.ravel(), *B.ravel(), *q, *r, *P.ravel()])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    new = np.array(rows())
    if args.check:
        with open(OUT) as fh:
            old = np.array([[float(v) for v in r] for r in list(csv.reader(fh))[1:]])
        err = float(np.max(np.abs(new - old) / (1 + np.abs(old))))
        print(f"stored DARE vectors: {old.shape[0]} rows, max rel diff {err:.2e}")
        if err > 1e-9:
            sys.exit("stored DARE vectors are stale: run python3 tools/dare_vectors.py")
        return
    head = [f"A_{i}{j}" for i in range(N) for j in range(N)]
    head += [f"B_{i}{j}" for i in range(N) for j in range(M)]
    head += [f"q_{i}" for i in range(N)] + [f"r_{i}" for i in range(M)]
    head += [f"P_{i}{j}" for i in range(N) for j in range(N)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(head)
        for r in new:
            w.writerow([repr(float(v)) for v in r])
    print(f"wrote {len(new)} DARE vectors to {os.path.relpath(OUT, REPO)}")


if __name__ == "__main__":
    main()
