---
name: radau-iia-5
description: "Solve a stiff ordinary differential equation with adaptive steps and evaluate it between accepted steps. Three-stage Radau IIA is a fifth-order implicit Runge–Kutta method that damps fast modes. It requires a reliable coupled stage solve, usually with a Jacobian."
---

# Fifth-order Radau IIA

## 1. What this solves

Advance a stiff ODE while resolving the evolution you care about, even when other modes decay much faster. Radau IIA uses three coupled implicit stages. Its endpoint has order five for smooth problems, and a collocation cubic provides values inside the step.

## 2. When to use

Use this for a stiff explicit ODE $y'=f(t,y)$ that needs tighter accuracy, adaptive steps, or output at irregular times. Provide a Jacobian $J_f(t,y)$ or an equivalent way of solving the stage equations. Scale tolerances for the components that matter. The reference is for small dense systems.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
|---|---|
| Smooth nonstiff ODE with an adaptive tolerance | `dormand-prince-rk45`. |
| Fixed-grid stiff decay at modest accuracy | `bdf2`, or `backward-euler` for rougher results and startup damping. |
| Long-time symplectic integration | `gauss-legendre-4` or `implicit-midpoint` for canonical nonseparable systems. |
| Algebraic equations or singular mass matrix | Use a DAE solver appropriate to the index and constraints. The reference solves explicit ODEs. |

## 4. Algorithm

Put $s=\sqrt6$, $c=((4-s)/10,(4+s)/10,1)$ and use the rows of $A$ below. The weights $b$ equal the last row of $A$.

```
[(88-7s)/360,   (296-169s)/1800, (-2+3s)/225]
[(296+169s)/1800, (88+7s)/360,   (-2-3s)/225]
[(16-s)/36,     (16+s)/36,       1/9]
```

Solve the stage-state equations $Y_i=y+h\sum_j a_{ij} f(t+c_jh,Y_j)$. Start all stage states at $y$. For the residual $r_i=Y_i-y-h\sum_j a_{ij} f(t+c_jh,Y_j)$, the Newton block $(i,j)$ is $\delta_{ij}I-h a_{ij}J_f(t+c_jh,Y_j)$. Solve for the stage corrections and subtract them. The reference accepts when the infinity norm of the correction is at most `2e-14` times the largest of 1 and the old and new stage infinity norms. The reference permits 12 updates and reports failure for a singular block matrix, nonfinite arithmetic or an exhausted iteration limit. Return $Y_3$ directly. Its equality with the Runge–Kutta output follows from $c_3=1$ and the last row of $A$ being $b$.

For dense output at fractional time $\theta$, use the cubic Lagrange interpolant through the pairs $(0,y)$ and $(c_i,Y_i)$. Interior interpolation has its own error, which can exceed the endpoint error. For $z=h\lambda$ on the scalar linear equation, the amplification factor is $R(z)=(1+2z/5+z^2/20)/(1-3z/5+3z^2/20-z^3/60)$. It is bounded by one on the closed left half-plane and tends to zero far into that half-plane, giving L-stability.

## 5. Adaptive steps and parameters

The reference tests a proposed step by taking one full step and two half steps. Call their endpoints $Y_f$ and $Y_r$. On a smooth problem in the asymptotic regime, $(Y_f-Y_r)/31$ estimates the local error of the two-half-step result. Compare its componentwise magnitude to `atol + rtol * max(abs(y), abs(Y_r))` and take the maximum ratio $e$. Accept the two half steps for $e\le 1$ and keep their two cubics. Scale the next trial by $0.9e^{-1/6}$ clipped to $[0.2,4]$, using 4 for zero error. Retry a failed Newton solve at half size. A rejected trial leaves the accepted state and dense segments intact. Clip the last step to the end time.

Select the first trial size from the fastest transient you intend to measure. Set absolute tolerance to an error scale near zero and relative tolerance to the useful fractional accuracy. Tighten both to check the measured trajectory and its dense output. The fifth-order endpoint and the local estimate can degrade in stiff nonautonomous or nonsmooth regimes.

## 6. Applying it to your code

Keep the stage ordering consistent when building the Jacobian blocks. For large systems use an established solver. Production codes such as RADAU5 or SciPy Radau use transformed stage systems, reuse linear algebra and use an embedded error estimate. The reference uses dense Newton with separate stage Jacobians and step doubling. Add the code comment `radau-iia-5 v0.1.0, Hairer & Wanner (1996)`.

## 7. Verification

Create `port_adapter.py` with `step(fun, jac, t, y, h) -> (endpoint, dense)`. A signed $h$ is supported, and the callable `dense(theta)` takes a fraction from zero to one. You can also export `solve(fun, jac, t0, y0, t_end, *, h0, rtol, atol) -> (endpoint, evaluate, accepted, rejected)`. That optional checker expects `evaluate(time)` to use physical time and counts trials, with each accepted trial containing two half steps. Run `python <skill>/checks/check_port.py` from the adapter directory and show the output. Other languages can use the formulas in `checks/cases.json`.

On your model, compare tighter tolerances at identical output times and check the resolved slow component and any transient you need. Inspect rejected steps and compare the endpoint and interior errors separately.

## 8. Failure signatures

| Symptom | Likely cause |
|---|---|
| Accurate endpoints, inaccurate interior values | The interpolation is lower order or the output lies in an unresolved initial layer. Check the interpolation nodes and refine the steps through that layer. |
| Fast mode rings or persists across large steps | Check that the last stage is used as the endpoint and that the couplings are in the displayed order. |
| Repeated rejection or Newton failure | Check Jacobian orientation, scales, stiffness and whether the RHS is smooth through the trial interval. |

## 9. Files and commands

`reference/radau_iia_5.py` provides a step and a forward adaptive solver. `uv run examples/stiff_output.py` shows irregular sampling. `uv run verify/check_cases.py` tests endpoints, dense output, damping, rejection and three incorrect ports. `uv run checks/make_cases.py` prints the fixture JSON.

## 10. Sources

- Hairer and Wanner cover Radau IIA collocation, stability, and practical solver construction. [Solving Ordinary Differential Equations II (1996)](https://doi.org/10.1007/978-3-642-05221-7)
