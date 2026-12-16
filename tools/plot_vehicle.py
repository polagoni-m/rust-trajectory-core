#!/usr/bin/env python3
"""Plots the closed-loop comparison written by `vehicle_dyn compare <dir>`.

    python3 tools/plot_vehicle.py results/vehicle_dynamics

Writes into the same directory:
  reference.png      planned path, articulation, steering, force and speed
  tracking_3m.png    LQR vs MPC from a 3 m initial offset: paths, errors, inputs vs limits
  robustness.png     RMS tractor and trailer-axle errors for every case
"""

import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main():
    d = sys.argv[1]
    res = json.load(open(os.path.join(d, "closed_loop.json")))
    lim = res["reference"]["limits"]
    ref = load(os.path.join(d, "reference.csv"))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].plot(ref["x"], ref["y"], label="tractor rear axle (minimum snap)")
    ax[0].plot(ref["trailer_x"], ref["trailer_y"], "--", label="trailer axle (integrated)")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]")
    ax[0].set_title("reference path")
    ax[0].legend(fontsize=8)
    ax[1].plot(ref["t"], ref["v"], label="speed v [m/s]")
    ax[1].plot(ref["t"], np.degrees(ref["delta"]), label="steering δ [deg]")
    ax[1].plot(ref["t"], np.degrees(ref["theta1"] - ref["theta2"]), label="articulation φ [deg]")
    ax[1].set_xlabel("t [s]")
    ax[1].set_title("reference states")
    ax[1].legend(fontsize=8)
    ax[2].plot(ref["t"], ref["F"] / 1e3, label="drive force F [kN]")
    ax[2].axhline(lim["f_max_n"] / 1e3, color="k", ls=":", lw=0.8)
    ax[2].axhline(-lim["f_max_n"] / 1e3, color="k", ls=":", lw=0.8)
    a2 = ax[2].twinx()
    a2.plot(ref["t"], ref["omega"], "C1", label="steering rate ω [rad/s]")
    a2.axhline(lim["omega_max_radps"], color="C1", ls=":", lw=0.8)
    a2.axhline(-lim["omega_max_radps"], color="C1", ls=":", lw=0.8)
    a2.set_ylabel("ω [rad/s]")
    ax[2].set_xlabel("t [s]")
    ax[2].set_ylabel("F [kN]")
    ax[2].set_title("reference inputs (dotted: limits)")
    ax[2].legend(loc="upper left", fontsize=8)
    a2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "reference.png"), dpi=110)

    tdir = os.path.join(d, "traces")

    def trace(tag, c):
        (name,) = [f for f in os.listdir(tdir) if tag in f and f.endswith(f"_{c}.csv")]
        return load(os.path.join(tdir, name))

    tr = {c: trace("initial_offset_3_m", c) for c in ("lqr", "mpc")}
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    a = ax[0, 0]
    a.plot(tr["lqr"]["x_ref"], tr["lqr"]["y_ref"], "k-", lw=2, alpha=0.3, label="reference")
    for c, s in tr.items():
        a.plot(s["x"], s["y"], label=f"{c.upper()} tractor")
        a.plot(s["trailer_x"], s["trailer_y"], "--", lw=0.8, label=f"{c.upper()} trailer axle")
    a.set_xlim(-5, 80)
    a.set_ylim(-2, 6)
    a.set_xlabel("x [m]")
    a.set_ylabel("y [m]")
    a.set_title("start: 3 m lateral offset (first 80 m)")
    a.legend(fontsize=8)
    a = ax[0, 1]
    for c, s in tr.items():
        e = np.hypot(s["x"] - s["x_ref"], s["y"] - s["y_ref"])
        e2 = np.hypot(s["trailer_x"] - s["trailer_x_ref"], s["trailer_y"] - s["trailer_y_ref"])
        a.semilogy(s["t"], np.maximum(e, 1e-6), label=f"{c.upper()} tractor")
        a.semilogy(s["t"], np.maximum(e2, 1e-6), "--", label=f"{c.upper()} trailer axle")
    a.set_xlabel("t [s]")
    a.set_ylabel("position error [m]")
    a.set_title("tracking error")
    a.legend(fontsize=8)
    a = ax[1, 0]
    for c, s in tr.items():
        a.plot(s["t"], s["omega_cmd"], label=f"{c.upper()} commanded ω")
    a.axhline(lim["omega_max_radps"], color="k", ls=":")
    a.axhline(-lim["omega_max_radps"], color="k", ls=":")
    a.set_xlim(tr["lqr"]["t"][0], tr["lqr"]["t"][0] + 15)
    a.set_xlabel("t [s]")
    a.set_ylabel("ω [rad/s]")
    a.set_title("steering-rate command (dotted: limit, actuator clips)")
    a.legend(fontsize=8)
    a = ax[1, 1]
    for c, s in tr.items():
        a.plot(s["t"], s["F_cmd"] / 1e3, label=f"{c.upper()} commanded F")
    a.axhline(lim["f_max_n"] / 1e3, color="k", ls=":")
    a.axhline(-lim["f_max_n"] / 1e3, color="k", ls=":")
    a.set_xlim(tr["lqr"]["t"][0], tr["lqr"]["t"][0] + 15)
    a.set_xlabel("t [s]")
    a.set_ylabel("F [kN]")
    a.set_title("force command")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "tracking_3m.png"), dpi=110)

    names = [c["case"] for c in res["cases"]]
    y = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for i, (key, title) in enumerate(
        (("rms_position_m", "RMS tractor position error [m]"), ("rms_trailer_axle_m", "RMS trailer-axle error [m]"))
    ):
        ax[i].barh(y - 0.2, [c["lqr"][key] for c in res["cases"]], 0.4, label="LQR")
        ax[i].barh(y + 0.2, [c["mpc"][key] for c in res["cases"]], 0.4, label="MPC")
        ax[i].set_xscale("log")
        ax[i].set_title(title)
        ax[i].legend(fontsize=8)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(names, fontsize=8)
    ax[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(d, "robustness.png"), dpi=110)


if __name__ == "__main__":
    main()
