# Equations of motion of a tractor-semitrailer

This note derives the model implemented in
[`crates/trajcore-dyn/src/model.rs`](../crates/trajcore-dyn/src/model.rs) from
Lagrange's equations with nonholonomic (rolling) constraints.
[`tools/eom_sympy.py`](../tools/eom_sympy.py) repeats the derivation
symbolically from the Lagrangian without using any result below, checks the
intermediate results, and writes the test vectors that the Rust tests compare
against.

## 1. Vehicle and assumptions

A two-axle tractor pulls a single-axle semitrailer through a fifth wheel
(hitch). The model is planar, on level ground.

| Symbol | Meaning | Nominal value |
|---|---|---:|
| m1, I1 | tractor mass, yaw inertia about its centre of mass (CoM) | 7000 kg, 25 000 kg m² |
| b1 | tractor CoM ahead of the rear axle | 1.2 m |
| L1 | tractor wheelbase | 3.8 m |
| h | hitch ahead of the tractor rear axle (negative = behind) | 0.3 m |
| m2, I2 | trailer mass, yaw inertia about its CoM | 15 000 kg, 200 000 kg m² |
| L2 | hitch to trailer axle | 8.0 m |
| d2 | hitch to trailer CoM | 4.5 m |

The values describe a generic loaded tractor-semitrailer (22 t) and are not
taken from a particular vehicle.

Assumptions:

1. **Rigid bodies** moving in the plane: no roll, pitch, heave, suspension or
   frame compliance.
2. **Single-track ("bicycle") axles:** each axle is lumped into one wheel at
   the axle centre, and a tandem axle group into one equivalent axle.
3. **Ideal rolling without lateral slip:** each wheel's velocity is parallel
   to its plane. These are the constraints below. Tyres have no slip angle,
   so there is no lateral tyre force model. This is valid at low lateral
   acceleration (manoeuvring speeds); at highway speeds a tyre model is
   needed.
4. **Inputs:** a longitudinal force F at the tractor rear axle (net drive or
   brake force), and the front-wheel steering angle δ, which is a state
   driven by the steering rate ω = δ'. The wheels have no rotational inertia
   and there is no rolling resistance or aerodynamic drag in the model;
   disturbances are added to F in simulation.
5. The steered front wheel has no mass of its own: steering changes the
   constraint, not the kinetic energy directly.

## 2. Generalised coordinates and geometry

q = (x, y, θ1, θ2): position of the tractor rear-axle centre P, tractor
heading, trailer heading. With e_i = (cos θi, sin θi), n_i = (−sin θi, cos θi)
and the articulation (hitch) angle φ = θ1 − θ2:

```
P   = (x, y)                     tractor rear-axle centre
Pf  = P + L1 e1                  tractor front-axle centre
G1  = P + b1 e1                  tractor CoM
H   = P + h e1                   hitch (kingpin)
G2  = H − d2 e2                  trailer CoM
P2  = H − L2 e2                  trailer axle centre
```

Four coordinates, three constraints, one velocity degree of freedom.

## 3. Kinetic energy

```
T = ½ m1 |Ġ1|² + ½ I1 θ̇1² + ½ m2 |Ġ2|² + ½ I2 θ̇2²
```

With Ġ1 = Ṗ + b1 θ̇1 n1 and Ġ2 = Ṗ + h θ̇1 n1 − d2 θ̇2 n2, and n1·n2 = cos φ:

```
T = ½ (m1 + m2) |Ṗ|²
  + ½ (I1 + m1 b1² + m2 h²) θ̇1² + ½ (I2 + m2 d2²) θ̇2²
  + (m1 b1 + m2 h) θ̇1 (n1·Ṗ) − m2 d2 θ̇2 (n2·Ṗ) − m2 h d2 cos φ θ̇1 θ̇2
```

so T = ½ q̇ᵀ M(q) q̇ with (m = m1 + m2, a = m1 b1 + m2 h, c = m2 d2,
s_i = sin θi, c_i = cos θi)

```
        ⎡  m      0      −a s1          c s2        ⎤
M(q) =  ⎢  0      m       a c1         −c c2        ⎥
        ⎢ −a s1   a c1   I1+m1b1²+m2h²  −m2 h d2 cos φ ⎥
        ⎣  c s2  −c c2   −m2 h d2 cos φ  I2+m2d2²    ⎦
```

There is no potential energy on level ground, so the Lagrangian is L = T.

## 4. Constraints

No lateral slip at the three axles: the velocity of each axle centre has no
component along the axle (normal to the wheel plane).

```
tractor rear:   n1 · Ṗ  = −s1 ẋ + c1 ẏ                         = 0
tractor front:  nf · Ṗf = −sin(θ1+δ) ẋ + cos(θ1+δ) ẏ + L1 cos δ θ̇1 = 0
trailer:        n2 · Ṗ2 = −s2 ẋ + c2 ẏ + h cos φ θ̇1 − L2 θ̇2      = 0
```

where nf = (−sin(θ1+δ), cos(θ1+δ)) and nf·n1 = cos δ, n2·n1 = cos φ. In
Pfaffian form A(q, δ) q̇ = 0 with

```
           ⎡ −s1           c1           0          0   ⎤
A(q, δ) =  ⎢ −sin(θ1+δ)    cos(θ1+δ)    L1 cos δ   0   ⎥
           ⎣ −s2           c2           h cos φ   −L2  ⎦
```

The constraints are **nonholonomic** (not integrable to position
constraints), linear and homogeneous in q̇, and the second one depends on the
input δ.

## 5. Lagrange's equations with multipliers

For constraints A q̇ = 0, the Lagrange-d'Alembert principle gives

```
d/dt (∂L/∂q̇) − ∂L/∂q = Q + Aᵀ λ,       A(q, δ) q̇ = 0,
```

that is M(q) q̈ + c(q, q̇) = Q + Aᵀλ with c = Ṁ q̇ − ½ ∂(q̇ᵀ M q̇)/∂q (the
Coriolis and centripetal terms). λ ∈ ℝ³ are the lateral wheel forces. The
generalised force of F applied at P along e1 is, from virtual work
δW = F e1 · δP,

```
Q = (F c1, F s1, 0, 0).
```

Differentiating the constraint gives A q̈ + Ȧ q̇ = 0, where Ȧ contains δ̇ = ω.
Together these form the index-1 system that the reference simulation
integrates:

```
⎡ M   Aᵀ ⎤ ⎡ q̈  ⎤   ⎡ Q − c  ⎤
⎣ A   0  ⎦ ⎣ −λ ⎦ = ⎣ −Ȧ q̇  ⎦
```

## 6. Kinematic reduction: the velocity basis

Every admissible velocity is a multiple of one vector. Let v = e1·Ṗ be the
tractor rear-axle speed. The first constraint gives Ṗ = v e1. The second
then gives L1 cos δ θ̇1 = v sin δ, so θ̇1 = v κ1 with

```
κ1 = tan δ / L1                       (tractor path curvature)
```

The third gives L2 θ̇2 = v sin φ + h cos φ θ̇1, so θ̇2 = v κ2 with

```
κ2 = (sin φ + h κ1 cos φ) / L2.
```

Hence

```
q̇ = S(q, δ) v,       S = (cos θ1, sin θ1, κ1, κ2)ᵀ,       A S = 0.
```

This is the **kinematic tractor-trailer model** (the standard off-axle
hitching model; h = 0 gives the on-axle case). The dynamics add one equation
for v.

## 7. Projection onto the admissible directions

Since A S = 0, premultiplying Lagrange's equations by Sᵀ removes the
multipliers: Sᵀ(M q̈ + c − Q) = (A S)ᵀ λ = 0. With q̈ = S v̇ + Ṡ v this is a
scalar equation for v̇:

```
(Sᵀ M S) v̇ + Sᵀ (M Ṡ v + c(q, S v)) = Sᵀ Q = F.
```

(SᵀQ = F (cos² θ1 + sin² θ1).) Rather than expanding the middle term, use
energy. For any q̇, q̇ᵀ(M q̈ + c) = d/dt (½ q̇ᵀ M q̇) = dT/dt, because
q̇ᵀ Ṁ q̇ − ½ q̇ᵀ ∂(q̇ᵀ M q̇)/∂q = ½ q̇ᵀ Ṁ q̇. With q̇ = S v, multiplying the
projected equation by v gives

```
dT/dt = F v.
```

The constraint forces do no work (λᵀ A q̇ = 0), even though the second
constraint moves with δ, because the constraint stays homogeneous in q̇.

### Effective mass

On the constraint manifold T = ½ m̃(φ, δ) v² with m̃ = Sᵀ M S. Computing the
CoM velocities directly is shorter than multiplying out the matrix product.
The tractor CoM moves with v e1 + b1 κ1 v n1. The hitch moves with
Ḣ = v (e1 + h κ1 n1), whose components in the trailer frame are

```
e2 · Ḣ = v (cos φ − h κ1 sin φ) =: v g,      n2 · Ḣ = v L2 κ2,
```

and the trailer CoM moves with Ġ2 = Ḣ − d2 θ̇2 n2, i.e. v g along e2 and
v κ2 (L2 − d2) along n2. Therefore

```
m̃(φ, δ) = m1 + J1 κ1² + m2 g² + J2 κ2²,
J1 = I1 + m1 b1²          (tractor yaw inertia about the rear axle)
J2 = I2 + m2 (L2 − d2)²   (trailer yaw inertia about its axle)
```

Interpretations: in straight-line motion (φ = δ = 0) m̃ = m1 + m2. Steering
adds the rotational inertia of the tractor; articulation reduces the part of
the trailer mass that moves with the tractor (g < 1) and adds the trailer's
rotational inertia.

### The reduced equation

dT/dt = m̃ v v̇ + ½ ṁ̃ v² = F v. Since φ depends only on θ1 − θ2 and
ṁ̃ = m̃_φ φ̇ + m̃_δ δ̇ with φ̇ = v (κ1 − κ2), dividing by v gives

```
m̃(φ, δ) v̇ = F − ½ v [ m̃_φ v (κ1 − κ2) + m̃_δ ω ].
```

Both sides are smooth in v, so the equation also holds at v = 0 (by
continuity, and directly from the projected form, which does not divide by v).
SymPy checks this against the projected Lagrange equations and against the
multiplier solution (section 10).

The partial derivatives, with κ1' = dκ1/dδ = (1 + tan² δ)/L1:

```
∂κ2/∂φ = g / L2              ∂κ2/∂δ = h κ1' cos φ / L2
∂g/∂φ  = −L2 κ2              ∂g/∂δ  = −h κ1' sin φ
m̃_φ = 2 m2 g ∂g/∂φ + 2 J2 κ2 ∂κ2/∂φ   = 2 g κ2 (J2/L2 − m2 L2)
m̃_δ = 2 J1 κ1 κ1' + 2 m2 g ∂g/∂δ + 2 J2 κ2 ∂κ2/∂δ
```

The second derivatives used by the Jacobians follow the same pattern
(`Terms::new` in `model.rs`); they include ∂²κ2/∂φ² = −κ2 and ∂²g/∂φ² = −g.

## 8. State-space model

State x = (x, y, θ1, θ2, v, δ), input u = (F, ω):

```
ẋ  = v cos θ1
ẏ  = v sin θ1
θ̇1 = v κ1(δ)
θ̇2 = v κ2(φ, δ)
v̇  = [ F − ½ v² m̃_φ (κ1 − κ2) − ½ v m̃_δ ω ] / m̃
δ̇  = ω
```

Properties used as tests:

- **Passive energy conservation:** with F = 0, ½ m̃ v² is constant for any
  steering history. The speed changes when the effective mass changes
  (from 4.0 m/s, between 3.97 and 4.62 m/s in the passive validation run).
- **Straight line:** φ = δ = 0 gives v̇ = F/(m1 + m2).
- **Trailer stability forwards:** with δ = 0, φ̇ = −v sin φ / L2, so the
  hitch angle decays when v > 0 and grows when reversing (jack-knifing).
- **Steady turn:** φ̇ = 0 when κ2 = κ1, i.e. sin φ + h κ1 cos φ = L2 κ1.

## 9. Linearisation

`TractorTrailer::jacobians` returns ∂f/∂x and ∂f/∂u in closed form. The
non-zero entries are

```
∂ẋ/∂θ1 = −v s1,  ∂ẋ/∂v = c1,  ∂ẏ/∂θ1 = v c1,  ∂ẏ/∂v = s1
∂θ̇1/∂v = κ1,     ∂θ̇1/∂δ = v κ1'
∂θ̇2/∂θ1 = −∂θ̇2/∂θ2 = v ∂κ2/∂φ,  ∂θ̇2/∂v = κ2,  ∂θ̇2/∂δ = v ∂κ2/∂δ
∂v̇/∂θ1 = −∂v̇/∂θ2 = (N_φ − v̇ m̃_φ)/m̃,  ∂v̇/∂v = N_v/m̃,  ∂v̇/∂δ = (N_δ − v̇ m̃_δ)/m̃
∂v̇/∂F = 1/m̃,     ∂v̇/∂ω = −½ v m̃_δ / m̃,     ∂δ̇/∂ω = 1
```

where N is the numerator of v̇. The controllers use the discrete map of
5 RK4 steps of 10 ms with the input held, and its exact Jacobian by the
chain rule through the RK4 stages (`integrate::discretize`). Both Jacobians
are tested against central finite differences, and the continuous ones
against SymPy.

## 10. Verification

| Check | How | Result |
|---|---|---|
| A S = 0 | SymPy, symbolic | exact |
| Sᵀ M S = m̃ (section 7) | SymPy, symbolic simplification | exact |
| T(q, S v) = ½ m̃ v² | SymPy, symbolic | exact |
| projected equations = multiplier (KKT) solution | SymPy + NumPy, 48 random points, parameters ±30 % | max rel. diff 8.5e-15 |
| energy-balance v̇ = projected v̇ | 48 random points (m̃ derivatives by central differences) | max rel. diff 2.8e-10 |
| Rust f, ∂f/∂x, ∂f/∂u = SymPy | `tests/eom_vectors.rs`, 48 vectors | see `results/vehicle_dynamics/` |
| Rust trajectories = SciPy DAE integration | `tools/reference_sim.py` | see README |

## 11. What the model leaves out

- Tyre slip and lateral tyre forces: the model is the zero-slip limit, so it
  cannot predict understeer, trailer swing or rollover. The multipliers λ are
  the lateral forces that would be required; at higher lateral acceleration
  they exceed what tyres can supply.
- Load transfer, roll, suspension and frame compliance.
- Powertrain, brakes, wheel inertia, rolling resistance and aerodynamic drag
  (a constant force disturbance stands in for the last two in the robustness
  tests).
- Steering actuator dynamics beyond a rate limit and an angle stop.
