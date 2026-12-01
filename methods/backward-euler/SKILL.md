---
name: backward-euler
description: "Advance a stiff ordinary differential equation after fast transients, using large stable steps on decaying modes. Backward Euler (implicit Euler or BDF1) is first order and L-stable. Solve one implicit endpoint equation per step and choose the step size to resolve the slow quantities you need."
---

# Backward Euler

## 1. What this solves

Follow the slow part of a system such as a circuit, reaction or spatially discretized diffusion problem after its fastest transients. Backward Euler damps very fast decaying modes even if the step greatly exceeds their time scale.

For $y'=f(t,y)$, each step requires a nonlinear or linear solve. The method gives first-order global accuracy at fixed time. Use refinement to check slow variables even if every step is stable.

## 2. When to use

- Fast modes decay and their detailed transients are outside the accuracy goal.
- A fixed grid and modest trajectory accuracy suffice, or an initial robust damping step is needed. Damping can also be useful when a dissipative or driven system has fast oscillations you intend to step over.
- The project can solve the endpoint equation reliably. Large systems often need a sparse or structured Jacobian and an appropriate linear solver.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Nonstiff ODE with a verified fixed step | `rk4`, or `dormand-prince-rk45` if you need tolerance-controlled steps and dense output. |
| Undamped oscillations or conservative motion whose energy matters | `implicit-midpoint` for general canonical systems, or `stormer-verlet` for resolved separable mechanics. |
| High accuracy or automatic accuracy control on a stiff problem | A higher-order stiff solver, such as variable-order BDF or Radau IIA. |
| DAE or singular mass matrix | Use a solver for the DAE formulation. BDF1 can be used in a DAE solver. This reference takes an explicit ODE RHS. |
| Exact geometric constraints | Use a constrained method appropriate to the formulation. |

## 4. Algorithm

From time $t$ and state $y$, find the endpoint $Y$ at time $t+h$:

$$
Y=y+h f(t+h,Y).
$$

Use the new time and the new state in the same RHS evaluation. The single-stage coefficients are $a_{11}=b_1=c_1=1$. Equivalently, the slope at the endpoint is approximated by the backward difference $(Y-y)/h$.

Newton iteration in the reference starts at $Y=y$. At each iterate compute $r=Y-y-hf(t+h,Y)$ and update

$$
[I-hJ_f(t+h,Y)]\delta=r,\qquad Y\gets Y-\delta .
$$

Form $Y_{\rm next}=Y-\delta$ and return it when $\lVert\delta\rVert_\infty\le\mathrm{tol}\,S$. The scale is $S=\max(1,\lVert y\rVert_\infty,\lVert Y\rVert_\infty,\lVert Y_{\rm next}\rVert_\infty)$. For stiff systems, rounding in the residual can be larger than the error in the endpoint, so the reference tests the correction. Report a singular Newton matrix, nonfinite arithmetic, or exhaustion of the iteration budget. For a linear affine RHS $f(t,y)=A(t)y+b(t)$, directly solve $[I-hA(t+h)]Y=y+hb(t+h)$.

For $y'=\lambda y$, the amplification is $R(z)=1/(1-z)$ for $z=h\lambda$. Its magnitude is at most one in the left half-plane and tends to zero as $|z|\to\infty$ there. These are the A- and L-stability properties. For real $z<0$, $0<R(z)<1$. For $z=i\eta$, $|R|=(1+\eta^2)^{-1/2}$, which damps a mode with constant exact amplitude.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Fixed step $h$ | Set it for the time scale of the slow quantities you report. Check the slow trajectory at $h,h/2,h/4$. First-order errors should decrease by about two on each halving. |
| Newton tolerance `tol` | The reference uses `1e-13` for the scaled correction. Tune it so the solve error contributes much less than the time-discretization error. Scale components if needed. |
| Iteration cap `max_iter` | The reference allows 20 Newton updates. Reduce the step, improve the predictor or use a globalized solver if the residual stagnates. |

## 6. Applying it to your own code

- Use the RHS Jacobian $J_f$ with derivative rows indexed by output components. Retain the minus sign and full $h$ in $I-hJ_f$. For small dense systems the reference uses elimination with partial pivoting.
- Track the root that tends to $y$ as $h\to0$. A converged residual can still correspond to the wrong root at a large step. Step refinement helps diagnose this.
- If one of the listed libraries is already in the project, call it instead of porting, and run the checks on that call through `port_adapter.py`. Use 64-bit states.
- For OrdinaryDiffEq pass `adaptive=false`, `dt=h`, `abstol=1e-13` and `reltol=1e-13` to `solve`. For the fixed cases, pass `nlsolve=nl` to `ImplicitEuler`, with `nl = NLNewton(always_new=true, max_iter=30)` from `OrdinaryDiffEqNonlinearSolve`. Refreshing the Newton matrix helps the solve on the nonlinear fixtures. [OrdinaryDiffEq nonlinear solver options](https://docs.sciml.ai/OrdinaryDiffEq/stable/api/ordinarydiffeqcore/)
- For Diffrax use `ConstantStepSize()` and configure `ImplicitEuler` with `root_find_max_steps=30` and an `optimistix.Newton` root finder with `rtol=1e-13` and `atol=3e-12`. The root-finder absolute tolerance accommodates the rounded residual in the stiff fixture. Check the resulting endpoints against the $2\times 10^{-12}$ absolute fixture tolerance.
- Add the comment `backward-euler v0.2.0, Hairer & Wanner (1996)` when writing code using this method.

## 7. Verification

**Step 1. Check your implementation.** Keep `check_port.py` beside `cases.json`. From the working directory containing `port_adapter.py` run `python <skill>/checks/check_port.py` and show its output. Export `step(fun, jac, t, y, h) -> y_next`, returning the endpoint at the requested signed step. From other languages, use the RHS and Jacobian formulas with the fixed cases. The tests cover nonlinear endpoint evaluations, Newton convergence when the residual is limited by roundoff, first-order convergence and damping of a fast mode.

**Step 2. Check your problem.** Compare results at the same physical times using at least two refinements. Inspect the Newton corrections and the residual trend. A residual can plateau from rounding even when the corrections and endpoint errors are small. Distinguish solve failures from stable but inaccurate time stepping. Confirm that the modes you intend to damp are the ones that the step is too large to resolve.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| A decaying scalar mode grows or changes sign at positive $h$ | The implementation may use the old state, the wrong sign in the residual, or an unconverged solve. |
| Time-dependent forcing fixture disagrees but autonomous tests pass | The slope or Jacobian may be evaluated at the old time. |
| A physical oscillation is heavily damped | Backward Euler damps oscillatory modes even when the linear test is stable. |
| Convergence stalls on refinement | The Newton tolerance or floating-point resolution can dominate the first-order time error. |
| Newton cannot converge at a larger step | Check the Jacobian, conditioning and whether a nearby real root exists. See `verify/check_negative.py`. |

## 9. Files and commands

Run with Python 3.11+ and uv from the skill directory. All scripts use the standard library.

```sh
uv run examples/stiff_relaxation.py
uv run verify/check_method.py
uv run verify/check_negative.py
uv run verify/check_cases.py
```

- `reference/backward_euler.py` provides a Newton-solved step and a fixed-grid iterator.
- The example in `examples/` compares stiff forced relaxation with its exact solution. Its output is in the matching `*.expected.txt` file.
- `checks/` checks a port. Regenerate fixtures with `uv run checks/make_cases.py > checks/cases.json`.
- `verify/` checks first order, A- and L-stability behaviour, the stiff relaxation problem from the literature, misuse and nine deliberately broken ports.

## 10. Sources

- Hairer and Wanner give the implicit Euler formula, stability concepts and implementation of implicit Runge–Kutta methods in sections IV.1, IV.3 and IV.8. [Solving Ordinary Differential Equations II, 2nd ed. (1996)](https://doi.org/10.1007/978-3-642-05221-7)
- Euler's backward expansion is in Part I, section II, chapter VII, problem 86, §656 (Opera Omnia I.11, pp. 427–428). The archive includes the 1824 third edition. Hairer and Lubich identify the first-order endpoint formula in section 1.2 of their author preprint. The example uses their Figure 1 problem with $h=0.1$. [Euler (1768), archive record](https://scholarlycommons.pacific.edu/euler-works/342/) · [Hairer & Lubich (2015), author copy](https://www.unige.ch/~hairer/preprints/pcam-ode.pdf)
