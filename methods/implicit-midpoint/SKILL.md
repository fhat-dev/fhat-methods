---
name: implicit-midpoint
description: "Advance a conservative system while preserving its canonical Hamiltonian structure, even when kinetic and potential terms cannot be split. Implicit midpoint is second order, symmetric and A-stable. It preserves quadratic invariants, such as a squared norm, when the nonlinear equation is solved accurately."
---

# Implicit midpoint

## 1. What this solves

Follow a conservative system when an explicit position-and-momentum splitting is unavailable, or when a fast oscillation limits the stability of an explicit method. Implicit midpoint advances both the time and the state using one slope evaluated halfway between the endpoints. Finding that slope costs a nonlinear solve.

For a smooth initial-value problem $y'=f(t,y)$ it gives second-order accuracy at fixed time. For canonical Hamiltonian equations it preserves the symplectic form. It also preserves quadratic first integrals of the ODE in exact arithmetic with exact stage solves.

## 2. When to use

- The ODE has a canonical Hamiltonian that couples position and momentum, or a quadratic invariant worth preserving.
- You have an analytic Jacobian, automatic differentiation or an appropriate nonlinear solve. The reference takes a dense analytic Jacobian.
- A fixed step is acceptable. A-stability avoids linear blow-up on fast oscillatory modes, whose phase can still be inaccurate if you step over them.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Smooth separable Hamiltonian with a resolved fastest mode | `stormer-verlet`, or `yoshida4` for tighter fixed-step errors. |
| Fast decaying modes should disappear over a large step | `backward-euler` for modest accuracy, or a higher-order L-stable solver. |
| Driven or dissipative ODE | `dormand-prince-rk45` for nonstiff problems or `backward-euler` for modest-accuracy stiff damping. |
| General nonstiff ODE with tolerance control or irregular output | `dormand-prince-rk45`. |
| Constraints such as fixed bond lengths in Cartesian coordinates | A constrained method such as RATTLE or a DAE solver. |
| Exact energy for a nonquadratic Hamiltonian is required | A method designed to preserve that energy, such as a suitable discrete gradient method. |

## 4. Algorithm

Given $(t,y)$ and a signed step $h$, solve for the internal state $u$ and advance to $Y$:

$$
u=y+\tfrac h2 f(t+h/2,u),\qquad
Y=y+h f(t+h/2,u).
$$

This is one-stage Gauss collocation with $a_{11}=c_1=1/2$, $b_1=1$. In exact arithmetic $u=(y+Y)/2$. The trapezoidal rule instead averages two endpoint slopes and generally produces a different map.

The reference starts Newton at $u=y$. For a trial $u$, form $r=u-y-\tfrac h2 f(t+h/2,u)$, and solve

$$
\bigl(I-\tfrac h2 J_f(t+h/2,u)\bigr)\delta=r,\qquad u\gets u-\delta.
$$

Here $J_f[i,j]=\partial f_i/\partial y_j$. The reference forms $u_{\rm next}=u-\delta$ and accepts it when $\lVert\delta\rVert_\infty\le\mathrm{tol}\,S$. The scale is $S=\max(1,\lVert y\rVert_\infty,\lVert u\rVert_\infty,\lVert u_{\rm next}\rVert_\infty)$. Stiff problems can have a rounded residual larger than the target state accuracy. Recover $Y$ as $u+(u-y)$ from the accepted stage, which avoids amplifying that residual by reevaluating the slope. A singular Newton matrix, nonfinite arithmetic, or exhaustion of the iteration budget produces a failed step. Simple fixed-point iteration is another option for a nonstiff problem if the stage map is a contraction on a region it maps into itself. With a Lipschitz constant $L$ on that region, $|h|L/2<1$ is sufficient.

Starting from $(t+h,Y)$ and using $-h$ gives the same implicit equation with the endpoints swapped. The one-stage symplectic Runge–Kutta condition is $2b_1a_{11}=b_1^2$. For a quadratic invariant $Q$, the exact identity $Q(Y)-Q(y)=\nabla Q((Y+y)/2)^\top(Y-y)$ explains its preservation, because $\nabla Q(u)^\top f(t+h/2,u)=0$.

For the linear test $y'=\lambda y$, the step multiplies $y$ by $R(z)=(1+z/2)/(1-z/2)$ with $z=h\lambda$. For $\operatorname{Re}z\le 0$, $|R(z)|\le 1$, so the method is A-stable. For $z=i\eta$, $|R|=1$ but the phase increment is $2\arctan(\eta/2)$. As negative real $z$ tends to $-\infty$, $R(z)$ tends to $-1$. A fast decaying mode can therefore alternate and persist.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Signed step $h$ | Refine at fixed final time and choose $h$ for trajectory accuracy, particularly the phases you need to resolve. Halving $h$ should reduce the global error by about four on a smooth well-resolved trajectory. |
| Newton tolerance `tol` | The reference defaults to `1e-13` for the scaled correction. Check that decreasing this tolerance leaves the time-refinement and invariant results stable. Scale variables when their magnitudes differ greatly. |
| Iteration cap `max_iter` | The reference allows 20 Newton updates. A failure calls for a smaller step, a better initial guess or a suitable globalized implicit solver. |

## 6. Applying it to your own code

- Implement the stage residual directly and use the Jacobian of the RHS at the midpoint. Keep the sign and the factor $1/2$ in the Newton matrix. The linear solve in `reference/implicit_midpoint.py` is suited to small dense examples. Use your project's linear algebra for larger systems.
- Continue from the stage root near $y$ as $h$ tends to zero. In a nonlinear problem a large step can converge to another root, so test a step refinement even when Newton converges.
- If one of the listed libraries is already in the project, call it instead of porting, and run the checks on that call through `port_adapter.py`. With OrdinaryDiffEq use `ImplicitMidpoint()` and Float64 states. For the fixed cases, pass `adaptive=false`, `dt=h`, `abstol=1e-13` and `reltol=1e-13` to `solve`.
- Add the comment `implicit-midpoint v0.2.0, Hairer, Lubich & Wanner (2006)` when writing code using this method.

## 7. Verification

**Step 1. Check your implementation.** Keep `check_port.py` and `cases.json` together. From the working directory with `port_adapter.py` run `python <skill>/checks/check_port.py` and show its output. The adapter exports `step(fun, jac, t, y, h) -> y_next` and takes a signed step on an unconditional fixed grid. Other languages can use the explicit RHS and Jacobian formulas in `cases.json`. The nonlinear cases distinguish midpoint from trapezoidal averaging, and the properties test convergence, reversal and the quadratic invariants of free rotation.

**Step 2. Check your problem.** Measure second-order convergence at a fixed physical time. Record the scaled Newton correction and any known invariant, and compare the results after tightening the solve. For torque-free rotation in body coordinates, check the kinetic energy and the squared norm of angular momentum. Both are quadratic in the state. The canonical symplecticity statement applies in canonical coordinates.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Forward then backward steps miss the starting state | Steps used different roots, the solve was too loose, or the stage weights changed. |
| Nonlinear fixture fails while linear tests pass | Check whether you averaged endpoint slopes instead of evaluating one slope at the averaged state. |
| Newton stagnates or cannot find a real stage | Check the Jacobian, reduce the step or improve the predictor. `verify/check_negative.py` gives a case with no real root. |
| A rapidly decaying component alternates with little attenuation | $h\lambda$ is far down the negative real axis and midpoint's amplification is near $-1$. |
| Stable orbit has poor timing | The step is too large to resolve the phase. |

## 9. Files and commands

Run with Python 3.11+ and uv from the skill directory. All scripts use the standard library.

```sh
uv run examples/rigid_body.py
uv run verify/check_method.py
uv run verify/check_negative.py
uv run verify/check_cases.py
```

- `reference/implicit_midpoint.py` implements one Newton-solved step and a fixed-grid iterator.
- `examples/rigid_body.expected.txt` records the trajectory endpoint and invariant checks.
- `checks/` checks a port. Regenerate fixtures with `uv run checks/make_cases.py > checks/cases.json`.
- `verify/` checks order, quadratic invariants, symmetry, symplecticity, linear stability, misuse and six broken implementations.

## 10. Sources

- Hairer, Lubich and Wanner give the midpoint rule, quadratic invariants and symplectic Runge–Kutta conditions in sections I.1, IV.2 and VI.4. [Geometric Numerical Integration, 2nd ed. (2006)](https://doi.org/10.1007/3-540-30666-8)
- Hairer and Wanner cover the stability function, Gauss collocation and Newton implementation in sections IV.3, IV.5 and IV.8. [Solving Ordinary Differential Equations II, 2nd ed. (1996)](https://doi.org/10.1007/978-3-642-05221-7)
- Cooper gives the Runge–Kutta criterion for preserving quadratic first integrals, and Sanz-Serna gives the canonical symplecticity criterion. [Cooper (1987)](https://doi.org/10.1093/imanum/7.1.1) · [Sanz-Serna (1988)](https://doi.org/10.1007/BF01954907)
