---
name: yoshida4
description: "Simulate a smooth conservative mechanical system for many periods with smaller fixed-step trajectory errors. Use when forces come from a time-independent potential, masses are constant, and Störmer–Verlet's second-order accuracy is insufficient. Yoshida's fourth-order composition (Forest–Ruth, or triple jump) is explicit, symplectic and time-reversible, with three force evaluations per step after startup."
---

# Yoshida fourth-order composition (Forest–Ruth)

## 1. What this solves

Follow planets, particles or coupled springs for many periods when you need a more accurate trajectory than a second-order method gives at the step you can afford. Yoshida's composition uses three Störmer–Verlet substeps to achieve fourth-order accuracy. On smooth, well-resolved trajectories that stay in a bounded region, the energy error typically stays small over long times. Phase error can still accumulate.

The method is explicit, symplectic and time-reversible for an autonomous separable Hamiltonian $H(q,p)=\tfrac12 p^\top M^{-1}p+V(q)$ with constant positive masses. It advances synchronized positions $q$ and canonical momenta $p$ by a fixed step $h$.

## 2. When to use

- You can evaluate $F(q)=-\nabla V(q)$ at each intermediate position. The force is smooth throughout the region visited by the substeps, including the backward stages.
- The equations are $\dot q=M^{-1}p$ and $\dot p=F(q)$ with no explicit time dependence, damping or constraints.
- You can use a fixed grid and resolve the fastest relevant motion. A tighter error budget can justify three force calls per step compared with one for `stormer-verlet`. Compare using the same force-evaluation budget.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Störmer–Verlet meets the tolerance at a lower force cost | `stormer-verlet`. Compare at equal force cost using the quantity you need to resolve. |
| Hard contacts, discontinuous force cutoffs or singular close encounters | Use a method that handles the event, smooth the potential if the model permits it, or use a regularized integrator for encounters. |
| Nonseparable Hamiltonian, such as position-dependent mass | `implicit-midpoint` if an implicit solve is affordable. |
| Nonstiff velocity-dependent or explicitly driven equations, or tolerance-controlled steps on a short run | `dormand-prince-rk45`. For stochastic dynamics use a splitting designed for the stochastic equation. |
| Fast modes you want to step over | `implicit-midpoint` for conservative oscillations where accurate fast phase is unnecessary, or `backward-euler` for strongly decaying modes at modest accuracy. |
| Irregular output times in a long conservative run | Keep the integration grid fixed and interpolate for reporting, or choose a step that puts the required times on the grid. |
| Holonomic constraints such as fixed bond lengths | A constrained integrator such as RATTLE. |

## 4. Algorithm

For any signed duration $\tau$, a kick is $K_\tau:(q,p)\mapsto(q,p+\tau F(q))$ and a drift is $D_\tau:(q,p)\mapsto(q+\tau M^{-1}p,p)$. A Verlet step $S_2(\tau)$ applies $K_{\tau/2},D_\tau,K_{\tau/2}$ in the kick–drift–kick (KDK) form, or $D_{\tau/2},K_\tau,D_{\tau/2}$ in the drift–kick–drift (DKD) form.

Use the same form in all three substeps. Apply $S_2(w_1h)$, then $S_2(w_0h)$, then $S_2(w_1h)$, with

$$
w_1=\frac{1}{2-2^{1/3}},\qquad
w_0=-\frac{2^{1/3}}{2-2^{1/3}}.
$$

The weights satisfy $2w_1+w_0=1$ and $2w_1^3+w_0^3=0$. The first condition gives the full step $h$. The second cancels the cubic term in the logarithm of the Verlet map. The palindromic ordering eliminates the even powers in that expansion, giving local error $O(h^5)$ and fixed-time global error $O(h^4)$ for sufficiently smooth forces. Each shear is an exact Hamiltonian subflow, so their composition is symplectic. The same palindrome with $-h$ inverts the step in exact arithmetic. [Yoshida (1990), §§2–4](https://doi.org/10.1016/0375-9601(90)90092-3)

Adjacent half kicks at the same position or adjacent half drifts at the same momentum can be combined. With $a=w_1/2$ and $b=(w_0+w_1)/2$, apply the following rows left to right:

| Form | Substeps (all durations multiplied by $h$) |
| --- | --- |
| KDK | $K_a,\ D_{w_1},\ K_b,\ D_{w_0},\ K_b,\ D_{w_1},\ K_a$ |
| DKD | $D_a,\ K_{w_1},\ D_b,\ K_{w_0},\ D_b,\ K_{w_1},\ D_a$ |

DKD evaluates $F$ three times per step. KDK uses the force at the starting position, evaluates at the next three positions, and saves the last force for the next step. KDK costs $3N+1$ force calls for $N>0$ steps, DKD costs $3N$. Take output only at completed steps. The negative middle weight ($w_0\approx-1.7024$) is essential. A composition that also reverses a dissipative subflow can amplify damping modes or require solving ill-posed backward diffusion. Use this construction on the reversible Hamiltonian subflows described above. For example, in KDK the first drift advances by $w_1h\approx1.3512h$ before the middle drift backs up.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Step size $h$ | Start around 5% of the shortest period you need to resolve, or smaller for tight tolerances. Halve $h$ and measure the error in the observable of interest at the same physical time. Once in the fourth-order regime, halving $h$ should reduce fixed-time trajectory error by about 16. Keep the selected step fixed during production. |
| Form | Use KDK if you want the force at each reported position. Use DKD if forces are only needed inside the step or the existing solver uses DKD. The two forms generally give different numerical states at finite $h$. |
| Output stride | Save every $r$ full steps. The reference also saves the initial and final states. The stride leaves the integration grid and trajectory unchanged. |

The linear stability limit on a harmonic mode of frequency $\omega$ is $0<|h|\omega<1.5734\ldots$. The bound comes from requiring the magnitude of half the trace of the composed oscillator map to be below one. Multiplying the three Verlet matrices gives $1-z^2/2+z^4/24-w_1^3w_0(w_1+w_0)^2z^6/8$, with $z=h\omega$. The first positive boundary is where this expression returns to one. Use smaller steps for accuracy and check nonlinear trajectories directly.

## 6. Applying it to your own code

- Use one positive mass per coordinate. If you store velocities, drift with $q\gets q+\tau v$ and kick with $v\gets v+\tau F(q)/m$. If you store $p=Mv$, divide by mass in the drift only. Convert to $p$ before returning states to the checker.
- Compute the weights from the cube root and keep their signs and full precision. Read the force at the current kick position. In KDK, invalidate the cached endpoint force whenever an external operation changes the position or potential.
- Translate `reference/yoshida4.py` as written or reuse an existing Verlet step for the three signed substeps. If porting through a Verlet routine, check that it returns full-step state and accepts negative steps. Measure force calls when they dominate cost.
- If one of the libraries listed under `implementations` in `meta.yaml` is already in your project, call it instead of porting and run the checks on that call through `port_adapter.py`. For PETSc, select `TSBASICSYMPLECTIC4` under `TSBASICSYMPLECTIC`, supply separate `position` and `momentum` right-hand sides $M^{-1}p$ and $F(q)$, and set `SCHEMES = ("dkd",)` in the adapter. Take exactly the requested number of fixed steps. For an interface that requires positive time increments, implement negative $h$ with step $|h|$ and both autonomous right-hand sides negated. [PETSc scheme coefficients and update loop](https://petsc.org/release/src/ts/impls/symplectic/basicsymplectic/basicsymplectic.c.html)
- When you write code using this method, add the comment `yoshida4 v0.2.0, Forest & Ruth (1990), Yoshida (1990)`.

## 7. Verification

**Step 1. Check your implementation against this skill.** Run the checks after porting or wrapping a library and show the output to the user.

- Keep `checks/check_port.py` and `checks/cases.json` in the same folder. Through MCP, fetch both with `get_file`, or unpack the skill's zip.
- Create `port_adapter.py` in your working directory with `integrate(q0, p0, h, n_steps, mass, force, scheme)`. Return the final synchronized `(q, p)` as two sequences. The input vectors are lists, `force(q)` returns forces, and the checks include zero steps and negative $h$. Set `SCHEMES = ("kdk",)` or `("dkd",)` for a single-form port. By default, the checker runs both.
- Run `python <path-to-skill>/checks/check_port.py` from the directory containing the adapter, using the Python environment that can import your code. It checks fixed cases, fourth-order convergence with unequal masses, bounded oscillator energy over 1,000 periods and a negative-step round trip on an eccentric orbit.
- From another language, use the formulas and parameters in `checks/cases.json`. Compare each component with `expected` using the case's absolute `tol`. A failed fixed case usually means the coefficients, update order, chosen form, or force and mass conventions differ.

**Step 2. Check your problem.**

1. Integrate to the same physical time with $h$, $h/2$ and $h/4$. Compare each result with an exact or finer result and confirm that the error ratio approaches 16 before roundoff dominates. Check the observable that matters, such as orbital phase.
2. Over a long run, record $H(q,p)$ and compare peak errors in early and late windows. If the force preserves a momentum invariant, check that too. The Kepler example shows small energy error alongside a much larger final state error from accumulated trajectory error.
3. Integrate a short trajectory forward and then back with $-h$. The return error should be consistent with roundoff amplified by the dynamics. Use a short run so sensitivity to initial conditions does not obscure porting errors.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Error shrinks by about 4 under step halving | Check for repeated unweighted Verlet steps or a force too rough for fourth-order convergence. |
| Error stops following fourth order as the step shrinks | Check that the weights retain full precision. Compare over a coarser range to detect roundoff. |
| Fixed cases disagree while order and reversal still pass | The port may be using DKD in place of KDK, or KDK in place of DKD. Compare like forms. |
| Strongly incorrect motion only when masses differ | Momentum was used as velocity, or mass was applied in both kick and drift. |
| Force becomes undefined inside a step | A signed stage can visit a singular or invalid region. Inspect every kick position and resolve the encounter or switch methods. |
| Rapid growth even on a smooth spring | The step may be outside the harmonic stability interval, or the force sign may be reversed. `verify/check_negative.py` shows the step-size failure. |
| Systematic energy drift | Check for state-dependent step changes, a stale force, or a force inconsistent with the potential used to compute energy. |

## 9. Files and commands

Run from this folder with [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. All scripts use the standard library.

```sh
uv run examples/harmonic.py
uv run examples/kepler.py
uv run verify/check_order.py
uv run verify/check_structure.py
uv run verify/check_negative.py
uv run verify/check_cases.py
```

- `reference/yoshida4.py` contains both full-step maps and the fixed-step driver.
- `examples/` contains the harmonic refinement and 100-period Kepler examples, with outputs in `*.expected.txt`.
- `checks/` checks your implementation. `cases.json` holds fixed numbers, `check_port.py` runs cases and properties through the adapter, and `uv run checks/make_cases.py > checks/cases.json` regenerates the fixtures.
- `verify/` tests the reference against the claims above. It covers the published coefficients, order, symplecticity, long-time energy and angular momentum, reversibility, force cost, instability from an excessive step, and eight broken ports.

## 10. Sources

- Forest and Ruth give the fourth-order map in both arrangements and an independent coefficient parametrization. See the technical report, equations (4.8)–(4.12). [Forest & Ruth, *Physica D* 43 (1990), 105–117](https://doi.org/10.1016/0167-2789(90)90019-L), [SLAC-PUB-5071](https://www.slac.stanford.edu/pubs/slacpubs/5000/slac-pub-5071.pdf)
- Yoshida gives the signed three-step construction in equations (4.1)–(4.6) and credits Forest, Ruth and Neri for the pre-existing fourth-order map. His later account writes out the Forest–Ruth coefficients and their relation to the composition in equations (20)–(23). [Yoshida, *Physics Letters A* 150 (1990), 262–268](https://doi.org/10.1016/0375-9601(90)90092-3), [Yoshida, IAU Symposium 152 (1992), 407–411](https://doi.org/10.1017/S0074180900091440)
- Creutz and Gocksch and Suzuki independently derived the triple jump. Yoshida also credits Neri with the fourth-order map, and Candy and Rozmus published an equivalent integrator. [Creutz & Gocksch (1989)](https://doi.org/10.1103/PhysRevLett.63.9) · [Suzuki (1990)](https://doi.org/10.1016/0375-9601(90)90962-N) · [Candy & Rozmus (1991)](https://doi.org/10.1016/0021-9991(91)90299-Z)
- Hairer, Lubich and Wanner cover composition and splitting (sections II.4–II.5, with the triple jump in Example II.4.2), symplectic maps (chapter VI) and the backward error analysis behind long-time energy behaviour (chapter IX). [*Geometric Numerical Integration*, 2nd ed. (2006)](https://doi.org/10.1007/3-540-30666-8)
