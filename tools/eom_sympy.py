#!/usr/bin/env python3
"""Symbolic derivation and cross-check of the tractor-semitrailer equations of motion.

This script derives the equations of motion from the Lagrangian on its own, in
maximal coordinates q = (x, y, theta1, theta2) with three no-slip constraints
and Lagrange multipliers. It does not reuse the reduced model of docs/eom.md or
the Rust code, so it can check both:

1. the constraint matrix A(q, delta) is linear and homogeneous in q', and the
   hand-derived velocity basis S(q, delta) spans its null space (A S = 0);
2. the constrained kinetic energy S^T M S equals the hand formula
   m_tilde = m1 + J1 k1^2 + m2 g^2 + J2 k2^2 (checked symbolically);
3. the projected (reduced) acceleration agrees with the multiplier (DAE)
   solution and with the energy-balance form of docs/eom.md at random points.

It then writes test vectors for the Rust tests:

    testdata/vehicle/eom_vectors.csv   params, state, input -> f, df/dx, df/du

    python3 tools/eom_sympy.py                 # derive, check, (re)write vectors
    python3 tools/eom_sympy.py --check         # derive, check, compare with stored vectors

reference_sim.py imports derive() and build_dae() from here for the
independent simulation.
"""

import argparse
import csv
import math
import os
import sys

import numpy as np
import sympy as sp
from sympy.physics.mechanics import dynamicsymbols

PARAM_NAMES = ["m1", "I1", "b1", "L1", "h", "m2", "I2", "L2", "d2"]
# Nominal tractor-semitrailer (same values as trajcore_dyn::Params::default()).
NOMINAL = {
    "m1": 7000.0,  # tractor mass [kg]
    "I1": 25000.0,  # tractor yaw inertia about its CoM [kg m^2]
    "b1": 1.2,  # tractor CoM ahead of the rear axle [m]
    "L1": 3.8,  # tractor wheelbase [m]
    "h": 0.3,  # fifth wheel (hitch) ahead of the tractor rear axle [m]
    "m2": 15000.0,  # semitrailer mass [kg]
    "I2": 200000.0,  # semitrailer yaw inertia about its CoM [kg m^2]
    "L2": 8.0,  # hitch to trailer axle [m]
    "d2": 4.5,  # hitch to trailer CoM [m]
}
STATE_NAMES = ["x", "y", "theta1", "theta2", "v", "delta"]
INPUT_NAMES = ["F", "omega"]

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORS = os.path.join(REPO, "testdata", "vehicle", "eom_vectors.csv")


def derive():
    """Lagrange's equations with multipliers, all in SymPy. Returns a dict."""
    t = sp.symbols("t")
    x, y, th1, th2, dl = dynamicsymbols("x y theta1 theta2 delta")
    q = [x, y, th1, th2]
    qd = [s.diff(t) for s in q]
    qdd = [s.diff(t, 2) for s in q]
    p = sp.symbols(" ".join(PARAM_NAMES), positive=True)
    m1, I1, b1, L1, h, m2, I2, L2, d2 = p
    F = sp.symbols("F", real=True)

    e1 = sp.Matrix([sp.cos(th1), sp.sin(th1)])
    n1 = sp.Matrix([-sp.sin(th1), sp.cos(th1)])
    e2 = sp.Matrix([sp.cos(th2), sp.sin(th2)])
    n2 = sp.Matrix([-sp.sin(th2), sp.cos(th2)])
    nf = sp.Matrix([-sp.sin(th1 + dl), sp.cos(th1 + dl)])

    P = sp.Matrix([x, y])  # tractor rear-axle centre
    Pf = P + L1 * e1  # tractor front-axle centre
    G1 = P + b1 * e1  # tractor CoM
    H = P + h * e1  # hitch (fifth wheel / kingpin)
    G2 = H - d2 * e2  # trailer CoM
    P2 = H - L2 * e2  # trailer axle centre

    def vel(r):
        return r.diff(t)

    T = (
        m1 * vel(G1).dot(vel(G1))
        + I1 * th1.diff(t) ** 2
        + m2 * vel(G2).dot(vel(G2))
        + I2 * th2.diff(t) ** 2
    ) / 2
    lag = T  # planar motion on level ground: no potential energy

    # Euler-Lagrange operator applied to L, split into M(q) q'' + c(q, q').
    EL = sp.Matrix([sp.diff(sp.diff(lag, a), t) - sp.diff(lag, b) for a, b in zip(qd, q)])
    M = EL.jacobian(qdd)
    c = EL.subs({a: 0 for a in qdd})

    # No lateral slip at the three axles: n . (velocity of the axle centre) = 0.
    cons = sp.Matrix([n1.dot(vel(P)), nf.dot(vel(Pf)), n2.dot(vel(P2))])
    A = cons.jacobian(qd)
    assert sp.simplify(cons - A * sp.Matrix(qd)) == sp.zeros(3, 1), "constraints not Pfaffian"
    # d/dt (A q') = A q'' + (A' q'); the second part (it contains delta') is needed.
    Adqd = cons.diff(t).subs({a: 0 for a in qdd})

    # Drive force F at the rear-axle centre along the tractor heading: Q = J_P^T F e1.
    Q = sp.Matrix([(F * e1).dot(P.diff(a)) for a in q])

    xs, ys, t1s, t2s, ds = sp.symbols("x y theta1 theta2 delta", real=True)
    xds, yds, t1ds, t2ds, om = sp.symbols("xd yd theta1d theta2d omega", real=True)
    repl = {}
    for f2, s in zip(qdd, sp.symbols("xdd ydd theta1dd theta2dd")):
        repl[f2] = s
    repl[dl.diff(t)] = om
    for f1, s in zip(qd, [xds, yds, t1ds, t2ds]):
        repl[f1] = s
    for f0, s in zip([x, y, th1, th2, dl], [xs, ys, t1s, t2s, ds]):
        repl[f0] = s
    return {
        "params": p,
        "F": F,
        "q": [xs, ys, t1s, t2s],
        "qd": [xds, yds, t1ds, t2ds],
        "delta": ds,
        "omega": om,
        "T": T.subs(repl),
        "M": M.subs(repl),
        "c": c.subs(repl),
        "A": A.subs(repl),
        "Adqd": Adqd.subs(repl),
        "Q": Q.subs(repl),
    }


def hand_model(d):
    """The hand-derived quantities of docs/eom.md, written in SymPy for checking."""
    m1, I1, b1, L1, h, m2, I2, L2, d2 = d["params"]
    _, _, th1, th2 = d["q"]
    dl = d["delta"]
    phi = th1 - th2
    k1 = sp.tan(dl) / L1
    k2 = (sp.sin(phi) + h * k1 * sp.cos(phi)) / L2
    g = sp.cos(phi) - h * k1 * sp.sin(phi)
    J1 = I1 + m1 * b1**2
    J2 = I2 + m2 * (L2 - d2) ** 2
    S = sp.Matrix([sp.cos(th1), sp.sin(th1), k1, k2])
    mt = m1 + J1 * k1**2 + m2 * g**2 + J2 * k2**2
    return {"S": S, "mt": mt}


def reduced(d, hand):
    """Projects Lagrange's equations onto the null space of A: S^T (M q'' + c - Q) = 0."""
    v, vd = sp.symbols("v vd", real=True)
    S = hand["S"]
    dl, om = d["delta"], d["omega"]
    qd_sub = dict(zip(d["qd"], list(S * v)))
    # S' = dS/dq q' + dS/ddelta delta', with q' = S v on the constraint manifold.
    Sdot = S.jacobian(d["q"]) * (S * v) + S.diff(dl) * om
    qdd = S * vd + Sdot * v
    eq = (S.T * (d["M"].subs(qd_sub) * qdd + d["c"].subs(qd_sub) - d["Q"]))[0]
    vd_expr = sp.solve(sp.Eq(eq, 0), vd)[0]
    state = [*d["q"], v, dl]
    f = sp.Matrix([*(S * v), vd_expr, om])
    return {"f": f, "state": state}


def lambdify_reduced(d, red):
    args = [list(d["params"]), red["state"], [d["F"], d["omega"]]]
    fx = red["f"]
    Ax = fx.jacobian(red["state"])
    Bx = fx.jacobian([d["F"], d["omega"]])
    return (
        sp.lambdify(args, fx, "numpy", cse=True),
        sp.lambdify(args, Ax, "numpy", cse=True),
        sp.lambdify(args, Bx, "numpy", cse=True),
    )


def build_dae(d=None):
    """Numerical functions of the maximal-coordinate model, for reference_sim.py."""
    if d is None:
        d = derive()
    args = [list(d["params"]), d["q"], d["qd"], d["delta"], d["omega"], d["F"]]
    names = ("M", "c", "A", "Adqd", "Q", "T")
    return {k: sp.lambdify(args, d[k], "numpy", cse=True) for k in names}


def dae_accel(fns, p, q, qd, delta, omega, F, gamma=0.0):
    """Solves [M A^T; A 0] [q''; lambda] = [Q - c; -(A' q') - gamma A q'] numerically."""
    M = np.array(fns["M"](p, q, qd, delta, omega, F), dtype=float)
    c = np.array(fns["c"](p, q, qd, delta, omega, F), dtype=float).reshape(4)
    A = np.array(fns["A"](p, q, qd, delta, omega, F), dtype=float)
    Adqd = np.array(fns["Adqd"](p, q, qd, delta, omega, F), dtype=float).reshape(3)
    Q = np.array(fns["Q"](p, q, qd, delta, omega, F), dtype=float).reshape(4)
    K = np.zeros((7, 7))
    K[:4, :4] = M
    K[:4, 4:] = A.T
    K[4:, :4] = A
    rhs = np.concatenate([Q - c, -Adqd - gamma * (A @ np.asarray(qd, dtype=float))])
    sol = np.linalg.solve(K, rhs)
    return sol[:4], sol[4:]


def consistent_velocity(fns, p, q, v, delta):
    """q' in the null space of A (found numerically by SVD) with e1 . (x', y') = v."""
    A = np.array(fns["A"](p, q, [0, 0, 0, 0], delta, 0.0, 0.0), dtype=float)
    ns = np.linalg.svd(A)[2][-1]
    ns = ns / (math.cos(q[2]) * ns[0] + math.sin(q[2]) * ns[1])
    return v * ns


def dae_rhs_reduced_coords(fns, p, xs, u):
    """f(x, u) in the reduced coordinates, computed through the multiplier route."""
    X, Y, t1, t2, v, dl = xs
    F, om = u
    q = [X, Y, t1, t2]
    qd = consistent_velocity(fns, p, q, v, dl)
    qdd, _ = dae_accel(fns, p, q, list(qd), dl, om, F)
    # v = e1 . P'  =>  v' = e1 . P'' + theta1' (n1 . P'), and n1 . P' = 0.
    vd = math.cos(t1) * qdd[0] + math.sin(t1) * qdd[1]
    return np.array([qd[0], qd[1], qd[2], qd[3], vd, om])


def symbolic_checks(d, hand):
    S = hand["S"]
    AS = sp.simplify(d["A"] * S)
    assert AS == sp.zeros(3, 1), f"A S != 0: {AS}"
    print("check: A(q, delta) S(q, delta) = 0 (symbolic)")
    mt_sym = (S.T * d["M"] * S)[0]
    diff = sp.simplify(sp.expand_trig(sp.expand(mt_sym - hand["mt"])))
    assert diff == 0, f"S^T M S - m_tilde = {diff}"
    print("check: S^T M S == m1 + J1 k1^2 + m2 g^2 + J2 k2^2 (symbolic)")
    v = sp.symbols("v")
    T_con = d["T"].subs(dict(zip(d["qd"], list(S * v))))
    diff = sp.simplify(sp.expand_trig(sp.expand(T_con - hand["mt"] * v**2 / 2)))
    assert diff == 0
    print("check: T(q, S v) == m_tilde v^2 / 2 (symbolic)")


def hand_vdot(p, xs, u):
    """v' from the energy-balance form of docs/eom.md (m_tilde derivatives by central differences)."""
    m1, I1, b1, L1, h, m2, I2, L2, d2 = p
    _, _, t1, t2, v, dl = xs
    F, om = u

    def mt(phi, dl):
        k1 = math.tan(dl) / L1
        k2 = (math.sin(phi) + h * k1 * math.cos(phi)) / L2
        g = math.cos(phi) - h * k1 * math.sin(phi)
        return m1 + (I1 + m1 * b1**2) * k1**2 + m2 * g**2 + (I2 + m2 * (L2 - d2) ** 2) * k2**2

    phi = t1 - t2
    e = 1e-6
    m_phi = (mt(phi + e, dl) - mt(phi - e, dl)) / (2 * e)
    m_dl = (mt(phi, dl + e) - mt(phi, dl - e)) / (2 * e)
    k1 = math.tan(dl) / L1
    k2 = (math.sin(phi) + h * k1 * math.cos(phi)) / L2
    return (F - 0.5 * v * (m_phi * v * (k1 - k2) + m_dl * om)) / mt(phi, dl)


def sample_points(n, seed=20261216):
    rng = np.random.default_rng(seed)
    nominal = np.array([NOMINAL[k] for k in PARAM_NAMES])
    pts = []
    for _ in range(n):
        p = nominal * rng.uniform(0.7, 1.3, size=9)
        p[8] = min(p[8], 0.9 * p[7])  # keep the trailer CoM ahead of its axle
        t1 = rng.uniform(-math.pi, math.pi)
        xs = np.array(
            [
                rng.uniform(-50, 50),
                rng.uniform(-50, 50),
                t1,
                t1 - rng.uniform(-0.9, 0.9),
                rng.uniform(-3.0, 9.0),
                rng.uniform(-0.55, 0.55),
            ]
        )
        u = np.array([rng.uniform(-20000, 20000), rng.uniform(-0.5, 0.5)])
        pts.append((p, xs, u))
    return pts


def make_rows(d, red, n=48):
    f_l, A_l, B_l = lambdify_reduced(d, red)
    fns = build_dae(d)
    rows = []
    worst_dae, worst_hand = 0.0, 0.0
    for p, xs, u in sample_points(n):
        f_red = np.array(f_l(p, xs, u), dtype=float).reshape(6)
        f_dae = dae_rhs_reduced_coords(fns, p, xs, u)
        scale = 1.0 + np.abs(f_red)
        worst_dae = max(worst_dae, float(np.max(np.abs(f_red - f_dae) / scale)))
        worst_hand = max(worst_hand, abs(f_red[4] - hand_vdot(p, xs, u)) / (1 + abs(f_red[4])))
        A = np.array(A_l(p, xs, u), dtype=float).reshape(6, 6)
        B = np.array(B_l(p, xs, u), dtype=float).reshape(6, 2)
        rows.append([*p, *xs, *u, *f_dae, *A.ravel(), *B.ravel()])
    print(f"check: projected equations vs multiplier (DAE) solution, max rel diff {worst_dae:.2e}")
    print(f"check: projected v' vs energy-balance form, max rel diff {worst_hand:.2e}")
    assert worst_dae < 1e-9, worst_dae
    assert worst_hand < 1e-6, worst_hand
    return rows


def header():
    h = list(PARAM_NAMES) + STATE_NAMES + INPUT_NAMES
    h += [f"f_{s}" for s in STATE_NAMES]
    h += [f"A_{i}{j}" for i in range(6) for j in range(6)]
    h += [f"B_{i}{j}" for i in range(6) for j in range(2)]
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the stored vectors")
    ap.add_argument("--out", default=VECTORS)
    args = ap.parse_args()

    d = derive()
    hand = hand_model(d)
    symbolic_checks(d, hand)
    red = reduced(d, hand)
    rows = make_rows(d, red)

    if args.check:
        with open(args.out) as fh:
            old = np.array([[float(v) for v in r] for r in list(csv.reader(fh))[1:]])
        new = np.array(rows)
        assert new.shape == old.shape, f"shape {new.shape} vs stored {old.shape}"
        err = float(np.max(np.abs(new - old) / (1 + np.abs(old))))
        print(f"stored vectors: {old.shape[0]} rows, max rel diff {err:.2e}")
        if err > 1e-9:
            sys.exit("stored test vectors are stale: run python3 tools/eom_sympy.py")
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header())
        for r in rows:
            w.writerow([repr(float(v)) for v in r])
    print(f"wrote {len(rows)} vectors to {os.path.relpath(args.out, REPO)}")


if __name__ == "__main__":
    main()
