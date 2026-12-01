---
name: dormand-prince-rk45
description: "Solve a smooth nonstiff initial-value problem to a requested local tolerance, with solution values at irregular times. Use for general ODEs, including damping, driving and velocity-dependent forces. Dormand–Prince RK45 (DOPRI5) is an explicit embedded 5(4) pair with adaptive steps, a quartic continuous extension and six new right-hand-side calls per trial after startup."
---

# Dormand–Prince RK45

## 1. What this solves

Advance a state when its rate of change is known and its time scale varies. Each trial produces fifth- and fourth-order estimates from shared slope evaluations. Their difference controls the step size, and an interpolant provides values inside accepted steps.

The problem is $y'=f(t,y)$ with given $t_0,y_0$ and final time. The controller targets a scaled **local** error estimate. Check the global accuracy of your reported quantities separately.

## 2. When to use

- The right-hand side is smooth within each integration interval and the problem is nonstiff.
- You need automatic step selection or values at observation times between steps.
- You can evaluate $f$ at trial states, including stages of rejected trials. Known discontinuities can be integrated on separate intervals.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Fast decaying modes still impose tiny steps after the transient | `backward-euler` for rough stiff solutions, or a higher-order stiff BDF or Radau solver for accuracy. |
| Long conservative trajectory with an energy error budget | `stormer-verlet` or `yoshida4` for separable mechanics, or `implicit-midpoint` for a general canonical Hamiltonian. |
| Known fixed step and moderate duration, with no need for dense output | `rk4`. |
| Very tight tolerances on a smooth nonstiff problem | Compare higher-order pairs such as DOP853 or a Verner method. |
| Events at unknown times | Use a solver with event bracketing and root finding. The reference evaluates dense output at supplied times. |
| Exact holonomic constraints or a differential-algebraic system | A constrained integrator or a solver formulated for the DAE. |

## 4. Algorithm

For a signed step $h$, compute unscaled slopes $k_i=f(t+c_i h,y+h\sum_{j<i}a_{ij}k_j)$ in row order. These are the abscissae and lower-triangular rows of Dormand and Prince's RK5(4)7M. In row $i$, the entries multiply $k_1$ through $k_{i-1}$ in order.

```text
c = (0, 1/5, 3/10, 4/5, 8/9, 1, 1)
a1 = ()
a2 = (1/5)
a3 = (3/40, 9/40)
a4 = (44/45, -56/15, 32/9)
a5 = (19372/6561, -25360/2187,
      64448/6561, -212/729)
a6 = (9017/3168, -355/33,
      46732/5247, 49/176,
      -5103/18656)
a7 = (35/384, 0, 500/1113, 125/192,
      -2187/6784, 11/84)

b5 = (35/384, 0, 500/1113, 125/192,
      -2187/6784, 11/84, 0)
b4 = (5179/57600, 0, 7571/16695,
      393/640, -92097/339200,
      187/2100, 1/40)
```

The endpoints are $y^{(m)}=y+h\sum_i b_i^{(m)}k_i$. Advance with $y^{(5)}$ and compute $e=h\sum_i(b_i^{(5)}-b_i^{(4)})k_i$, an estimate of the correction to the fourth-order endpoint. Computing the weighted slope sum avoids subtracting two nearly equal states. The leading embedded term scales as $h^5$, while the fifth-order endpoint's one-step error scales as $h^6$ on smooth problems.

The reference controller uses $s_i=\mathrm{atol}_i+\mathrm{rtol}\max(|y_i|,|y_i^{(5)}|)$ and $E=\sqrt{\sum_i(e_i/s_i)^2/d}$ for $d$ state components. Accept a finite trial if $E\le 1$. Multiply $|h|$ by $0.9 E^{-1/5}$, clipped to $[0.2,5]$, with factor 5 for $E=0$ and 0.2 for a nonfinite trial. A rejected trial leaves $(t,y,k_1)$ intact. After an accepted retry, cap the next growth factor at 1. Clip the step to the final time, and report a failure if the step cannot advance floating-point time or the trial budget is exhausted. These controller bounds are choices of the reference implementation.

The stage-7 state is exactly $y^{(5)}$. Its slope becomes $k_1$ for the next accepted step's trial. This is first-same-as-last (FSAL). A retry also reuses its unchanged starting slope. After initialization, each trial requires six evaluations.

For dense output let $\theta=(t_{\rm out}-t)/h\in[0,1]$ and $u=1-\theta$. The quartic continuous extension uses the endpoint Hermite polynomial plus a term that vanishes with its derivative at both ends.

$$
\begin{aligned}
y(\theta)={}&y+\theta^2(3-2\theta)(y^{(5)}-y)\\
 &+h\theta u(uk_1-\theta k_7)\\
 &+h(\theta u)^2\sum_i d_i k_i .
\end{aligned}
$$

```text
d1 = -12715105075/11282082432
d2 = 0
d3 =  87487479700/32700410799
d4 = -10690763975/1880347072
d5 = 701980252875/199316789632
d6 =  -1453857185/822651844
d7 =     69997945/29380423
```

Use the slopes from the accepted trial only. Interpolation requires no extra RHS calls.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Relative tolerance | Choose it for the solution scale that matters, then tighten it and check the reported quantity. |
| Absolute tolerance | Set a positive floor for each component near zero. For components in different units, use componentwise values where supported. |
| Initial step magnitude | Supply a positive startup guess in the reference. Use a smaller guess around a rapid initial transient. The controller can reject an oversized guess. |
| Output times | Supply times in integration order inside the interval. They do not force step endpoints. |

## 6. Applying it to your own code

- Give the RHS an immutable view of the trial state or keep its evaluations free of side effects. After a discontinuity, event with a state reset or change in parameters, restart and recompute the starting slope.
- Evaluate stage six and stage seven separately although both use $t+h$. Their states differ. Use signed $h$ consistently for backward integration.
- If one of the listed libraries is already in the project, call it instead of porting, and run the checks on that call through `port_adapter.py`. Use the accepted solver mesh and dense evaluation to form the adapter outputs. For one-step fixtures, use a fixed trial or stop after one step of the prescribed size. If a library exposes only the fifth-order endpoint, return `(y5, None)` and set `CHECK_EMBEDDED = False`. Use the same option for Diffrax, whose fourth-order weights differ. The adaptive checks allow different controllers and require componentwise absolute tolerances.
- When writing code that uses this method, add the comment `dormand-prince-rk45 v0.2.0, Dormand & Prince (1980), Shampine (1986)`.

## 7. Verification

**Step 1. Check your implementation.** Place `checks/check_port.py` and `checks/cases.json` together. Write `port_adapter.py` in the working directory. Use the signatures and return values described in `cases.json`.

```text
step(fun, t, y, h)
solve(fun, t0, y0, t_end, first_step,
      rtol, atol, output_times)
```

Run `python <skill>/checks/check_port.py` from that working directory and show the output. Other languages can run the same fixed cases. SciPy's low-level `RK45` exposes the accepted grid through stepping. With an explicit first step, its six calls per trial after startup also let an adapter infer the rejection count from `nfev`.

**Step 2. Check your problem.** Tighten both tolerances and compare against an analytic or more tightly resolved solution, at observation times as well as step endpoints. Monitor accepted and rejected steps. A persistent small-step limit can be a stability problem even when the solution appears to change slowly.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Fixed-trial outputs fail, especially for a time-dependent RHS | Wrong row, sign, abscissa or fifth/fourth weight order. Check the two stages at $t+h$. |
| Tightening tolerance leaves the mesh and error unchanged | The embedded estimate is skipped, faulty, or already at the roundoff floor. |
| Endpoint values look right but between-step values do not | Wrong dense polynomial, a rejected trial's stages, or a fraction $\theta$ computed using the wrong signed step. |
| A small component is inaccurate while larger components look fine | Its absolute tolerance is too large. |
| Oversized trials make a fast decaying mode grow | The trial lies outside the explicit stability region. See `verify/check_negative.py`. |

## 9. Files and commands

Run from the skill directory with Python 3.11+ and uv. All scripts use the standard library.

```sh
uv run examples/irregular.py
uv run verify/check_method.py
uv run verify/check_negative.py
uv run verify/check_cases.py
```

- `reference/dopri5.py` contains an unconditional trial, dense evaluation and adaptive integration.
- `examples/irregular.expected.txt` records output for a forced relaxation with known exact solution.
- `checks/` is for your implementation. Regenerate fixtures with `uv run checks/make_cases.py > checks/cases.json`.
- `verify/` checks the reference's orders, error and step control, stiff stability limit and mutation detection.

## 10. Sources

- Dormand and Prince give the RK5(4)7M tableau. [Dormand & Prince (1980)](https://doi.org/10.1016/0771-050X(80)90013-3)
- Shampine gives the quartic family. The listed $d_i$ correspond to the fourth-degree coefficients of the quartic used by SciPy and OrdinaryDiffEq. [Shampine (1986)](https://doi.org/10.1090/S0025-5718-1986-0815836-3)
- Hairer, Nørsett and Wanner cover embedded Runge–Kutta methods and local error control in chapter II. [Solving Ordinary Differential Equations I](https://doi.org/10.1007/978-3-540-78862-1)
