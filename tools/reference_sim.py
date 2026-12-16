#!/usr/bin/env python3
"""Independent reference simulation of the tractor-semitrailer, compared with the Rust model.

The reference integrates the maximal-coordinate equations derived by
tools/eom_sympy.py from the Lagrangian:

    M(q) q'' + c(q, q') = Q(q) F + A(q, delta)^T lambda,   A(q, delta) q' = 0,

with q = (x, y, theta1, theta2) and state (q, q', delta). At every right-hand
side evaluation the multipliers come from the 7x7 KKT system; the velocity
constraint is stabilised with A q'' = -(A' q') - gamma A q' (Baumgarte, first
order, since the constraints are on velocities). SciPy's DOP853 integrates it
at rtol = atol = 1e-11. Nothing here uses the reduced (one-speed) model that the
Rust crate implements, so agreement checks the reduction, the hand-derived
effective mass and its derivatives, and the RK4 integration together.

    cargo run --release -p trajcore-dyn --bin vehicle_dyn -- validate <dir>
    python3 tools/reference_sim.py <dir> [--out results/vehicle_dynamics] [--check]
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eom_sympy as eom  # noqa: E402

GAMMA = 5.0  # Baumgarte gain on the velocity constraint [1/s]

# The same open-loop inputs as trajcore_dyn::scenario (driven_input, passive_input).
CASES = {
    "driven": {
        "v0": 3.0,
        "duration": 40.0,
        "F": lambda t: 2000.0 + 4000.0 * math.sin(0.4 * t),
        "omega": lambda t: 0.15 * math.sin(0.7 * t),
    },
    "passive": {
        "v0": 4.0,
        "duration": 60.0,
        "F": lambda t: 0.0,
        "omega": lambda t: 0.25 * math.cos(0.5 * t),
    },
}

# Acceptance thresholds for --check (CI). The measured values are far below.
CHECK = {
    "pos_rms_m": 1e-6,
    "angle_rms_rad": 1e-7,
    "v_rms_mps": 1e-7,
    "energy_rel_drift": 1e-8,
}


def read_rust(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def simulate(fns, p, case, t_eval):
    q0 = [0.0, 0.0, 0.0, 0.0]
    qd0 = eom.consistent_velocity(fns, p, q0, case["v0"], 0.0)
    z0 = np.concatenate([q0, qd0, [0.0]])

    def rhs(t, z):
        q, qd, dl = z[:4], z[4:8], z[8]
        om = case["omega"](t)
        qdd, _ = eom.dae_accel(fns, p, list(q), list(qd), dl, om, case["F"](t), gamma=GAMMA)
        return np.concatenate([qd, qdd, [om]])

    t0 = time.perf_counter()
    sol = solve_ivp(
        rhs,
        (0.0, t_eval[-1]),
        z0,
        method="DOP853",
        t_eval=t_eval,
        rtol=1e-11,
        atol=1e-11,
    )
    wall = time.perf_counter() - t0
    assert sol.success, sol.message
    z = sol.y
    th1 = z[2]
    v = np.cos(th1) * z[4] + np.sin(th1) * z[5]
    energy = np.array(
        [float(fns["T"](p, z[:4, k], z[4:8, k], z[8, k], 0.0, 0.0)) for k in range(z.shape[1])]
    )
    cons = np.array(
        [
            np.max(np.abs(np.array(fns["A"](p, z[:4, k], z[4:8, k], z[8, k], 0.0, 0.0), dtype=float) @ z[4:8, k]))
            for k in range(z.shape[1])
        ]
    )
    return {
        "t": sol.t,
        "x": z[0],
        "y": z[1],
        "theta1": z[2],
        "theta2": z[3],
        "v": v,
        "delta": z[8],
        "energy": energy,
        "constraint": cons,
        "nfev": int(sol.nfev),
        "wall_s": wall,
    }


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def compare(ref, rs):
    n = min(len(ref["t"]), len(rs["t"]))
    assert np.allclose(ref["t"][:n], rs["t"][:n], atol=1e-9)
    dpos = np.hypot(ref["x"][:n] - rs["x"][:n], ref["y"][:n] - rs["y"][:n])
    out = {
        "pos_rms_m": rms(dpos),
        "pos_max_m": float(np.max(dpos)),
        "theta1_rms_rad": rms(ref["theta1"][:n] - rs["theta1"][:n]),
        "theta2_rms_rad": rms(ref["theta2"][:n] - rs["theta2"][:n]),
        "v_rms_mps": rms(ref["v"][:n] - rs["v"][:n]),
        "delta_rms_rad": rms(ref["delta"][:n] - rs["delta"][:n]),
    }
    return out, dpos


def work_done(t, F, v):
    """Integral of F v dt by the trapezoidal rule (for the driven energy balance)."""
    p = F * v
    return np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(t))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rust_dir", help="directory written by `vehicle_dyn validate`")
    ap.add_argument("--out", default=None, help="write validation.json and plots here")
    ap.add_argument("--check", action="store_true", help="fail if errors exceed the CI thresholds")
    args = ap.parse_args()

    fns = eom.build_dae()
    p = [eom.NOMINAL[k] for k in eom.PARAM_NAMES]
    report = {"integrator": "scipy DOP853, rtol=atol=1e-11", "baumgarte_gamma": GAMMA, "cases": {}}
    traces = {}
    failed = []
    for name, case in CASES.items():
        r1 = read_rust(os.path.join(args.rust_dir, f"rust_{name}_h0.01.csv"))
        r2 = read_rust(os.path.join(args.rust_dir, f"rust_{name}_h0.02.csv"))
        ref = simulate(fns, p, case, r1["t"])
        err1, dpos = compare(ref, r1)
        ref2 = {k: v[::2] for k, v in ref.items() if isinstance(v, np.ndarray)}
        err2, _ = compare(ref2, r2)
        e0 = ref["energy"][0]
        entry = {
            "duration_s": case["duration"],
            "reference_nfev": ref["nfev"],
            "reference_wall_s": ref["wall_s"],
            "reference_max_constraint_residual_mps": float(np.max(ref["constraint"])),
            "rust_h0.01": err1,
            "rust_h0.02": err2,
            "rk4_order_estimate_pos": math.log2(err2["pos_rms_m"] / err1["pos_rms_m"]),
            "energy_initial_J": float(e0),
        }
        if name == "passive":
            entry["reference_energy_rel_drift"] = float(np.max(np.abs(ref["energy"] - e0)) / e0)
            entry["rust_energy_rel_drift_h0.01"] = float(np.max(np.abs(r1["energy"] - r1["energy"][0])) / e0)
            entry["rust_energy_rel_drift_h0.02"] = float(np.max(np.abs(r2["energy"] - r2["energy"][0])) / e0)
            entry["speed_range_mps"] = [float(np.min(r1["v"])), float(np.max(r1["v"]))]
            drift = entry["rust_energy_rel_drift_h0.01"]
        else:
            # Energy balance E(t) - E(0) = integral F v dt (trapezoidal rule on the 0.01 s grid).
            w = work_done(r1["t"], r1["F"], r1["v"])
            bal = r1["energy"] - e0 - w
            entry["rust_energy_balance_max_rel"] = float(np.max(np.abs(bal)) / np.max(r1["energy"]))
            wr = work_done(ref["t"], np.array([case["F"](t) for t in ref["t"]]), ref["v"])
            entry["reference_energy_balance_max_rel"] = float(
                np.max(np.abs(ref["energy"] - e0 - wr)) / np.max(ref["energy"])
            )
            drift = 0.0
        report["cases"][name] = entry
        traces[name] = (ref, r1, dpos)
        print(f"{name}: " + json.dumps(entry, indent=1))
        if args.check:
            if err1["pos_rms_m"] > CHECK["pos_rms_m"]:
                failed.append(f"{name}: position RMS {err1['pos_rms_m']:.3e}")
            for k in ("theta1_rms_rad", "theta2_rms_rad", "delta_rms_rad"):
                if err1[k] > CHECK["angle_rms_rad"]:
                    failed.append(f"{name}: {k} {err1[k]:.3e}")
            if err1["v_rms_mps"] > CHECK["v_rms_mps"]:
                failed.append(f"{name}: speed RMS {err1['v_rms_mps']:.3e}")
            if drift > CHECK["energy_rel_drift"]:
                failed.append(f"{name}: energy drift {drift:.3e}")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "validation.json"), "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        plot(traces, os.path.join(args.out, "validation.png"))
    if failed:
        sys.exit("validation failed:\n  " + "\n  ".join(failed))
    print("validation OK" if args.check else "done")


def plot(traces, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for row, name in enumerate(("driven", "passive")):
        ref, rs, dpos = traces[name]
        a = ax[row, 0]
        a.plot(ref["x"], ref["y"], "k-", lw=3, alpha=0.3, label="reference (SciPy DAE)")
        a.plot(rs["x"], rs["y"], "C0--", lw=1, label="Rust RK4, h = 0.01 s")
        a.set_aspect("equal", adjustable="datalim")
        a.set_title(f"{name}: tractor rear-axle path")
        a.set_xlabel("x [m]")
        a.set_ylabel("y [m]")
        a.legend(fontsize=8)
        a = ax[row, 1]
        a.semilogy(rs["t"], np.maximum(dpos, 1e-16), label="|position error| [m]")
        a.semilogy(rs["t"], np.maximum(np.abs(ref["v"] - rs["v"]), 1e-16), label="|speed error| [m/s]")
        a.semilogy(
            rs["t"], np.maximum(np.abs(ref["theta2"] - rs["theta2"]), 1e-16), label="|trailer heading error| [rad]"
        )
        a.set_title(f"{name}: Rust minus reference")
        a.set_xlabel("t [s]")
        a.legend(fontsize=8)
        a = ax[row, 2]
        e0 = ref["energy"][0]
        if name == "passive":
            a.plot(rs["t"], (rs["energy"] - e0) / e0, "C0", label="Rust (E - E0) / E0")
            a.plot(ref["t"], (ref["energy"] - e0) / e0, "k:", label="reference (E - E0) / E0")
            a.set_title("passive: kinetic energy (F = 0)")
            ax2 = a.twinx()
            ax2.plot(rs["t"], rs["v"], "C2", lw=0.8, alpha=0.6)
            ax2.set_ylabel("speed v [m/s] (green)")
        else:
            a.plot(rs["t"], rs["energy"] / 1e3, "C0", label="Rust kinetic energy [kJ]")
            a.plot(rs["t"], (e0 + work_done(rs["t"], rs["F"], rs["v"])) / 1e3, "k:", label="E0 + integral F v dt [kJ]")
            a.set_title("driven: energy balance")
        a.set_xlabel("t [s]")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
