#!/usr/bin/env python3
"""Plots a `trajcore track` CSV: path followed vs reference, and cross-track error.

    python3 scripts/plot_track.py track.csv out.png [plan.csv]

`plan.csv` (from `trajcore plan`) adds the reference path to the left panel.
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    if len(sys.argv) > 3:
        with open(sys.argv[3]) as f:
            ref = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        a.plot([r["px"] for r in ref], [r["py"] for r in ref], "k--", lw=1, label="minimum-snap reference")
    a.plot([r["x"] for r in rows], [r["y"] for r in rows], label="unicycle (pure pursuit)")
    a.set_aspect("equal")
    a.set_xlabel("x [m]")
    a.set_ylabel("y [m]")
    a.set_title("tracked path")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    b.plot([r["t"] for r in rows], [r["cross_track_error"] for r in rows])
    b.set_xlabel("t [s]")
    b.set_ylabel("cross-track error [m]")
    b.set_title("distance to the reference path")
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(dst, dpi=120)


if __name__ == "__main__":
    main()
