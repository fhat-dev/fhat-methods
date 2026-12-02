---
name: rk4
description: "Integrate a smooth nonstiff ODE on a fixed grid over a short or moderate time. Classical four-stage Runge–Kutta (RK4) gives fourth-order trajectory accuracy with four right-hand-side evaluations per step. Use when a fixed step has been validated for the observable you need."
---

# Classical Runge–Kutta (RK4)

## 1. What this solves

Advance a general ordinary differential equation $y'=f(t,y)$ from a known state on a prescribed time grid. Classical RK4 combines four slopes per step. For smooth solutions, it gives a fixed-time global error proportional to $h^4$ once the step is small enough.

It is useful when you already know the spacing required by a simulation or coupling loop. Check accuracy by refining that spacing.

## 2. When to use

- The RHS is smooth and the dynamics of interest are nonstiff.
- A fixed step suits your workflow, and you can afford four RHS calls per step.
- You care about trajectory accuracy over a short or moderate horizon. State-dependent and time-dependent forces are supported.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Step size should follow a local tolerance, or you need irregular output | `dormand-prince-rk45`. |
| Long conservative mechanical trajectory where energy drift matters | `stormer-verlet` or `yoshida4` for separable Hamiltonians. Use `implicit-midpoint` for coupled canonical position and momentum. |
| High-accuracy fixed steps on a nonseparable canonical Hamiltonian | `gauss-legendre-4` provides fourth-order accuracy and preserves the symplectic structure. |
| A fast decaying mode forces tiny steps | `backward-euler` at modest accuracy, or a higher-order stiff solver. |
| Fast conservative oscillations whose phase you do not need to resolve | Use `implicit-midpoint` for linear stability and check the accuracy of the slow motion. |
| RHS jumps at a known time | Split the time interval at the jump and restart on the next smooth segment. |
| Exact holonomic constraints | A method formulated for the constraints, such as RATTLE for mechanical systems. |

## 4. Algorithm

Starting from time $t$ and state $y$ and using signed step $h$, compute four **unscaled** slopes:

$$
\begin{aligned}
k_1&=f(t,y),\\
k_2&=f(t+h/2,y+(h/2)k_1),\\
k_3&=f(t+h/2,y+(h/2)k_2),\\
k_4&=f(t+h,y+hk_3),\\
Y&=y+\frac h6(k_1+2k_2+2k_3+k_4).
\end{aligned}
$$

Both middle slopes use the same time and different trial states. Each trial state is built from the original $y$. The fourth slope uses a predicted endpoint and cannot serve as the next step's initial slope. With a smooth solution, the one-step defect is $O(h^5)$ and the accumulated fixed-time error is $O(h^4)$.

For $y'=\lambda y$, the factor per step is $R(z)=1+z+z^2/2+z^3/6+z^4/24$ with $z=h\lambda$. Stability on the negative real axis extends from $z=0$ to approximately $-2.7853$, the nonzero root of $R(z)=1$ there. Staying inside the linear stability region only controls amplification. On the imaginary axis, a mode of frequency $\omega$ is linearly stable for $|h\omega|\le 2\sqrt{2}$. Within that interval the amplification magnitude can still fall below one and cause energy loss.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Step $h$ | Pick a grid that resolves the fastest relevant changes. Compare with $h/2$ and $h/4$ at identical times. Once fourth-order convergence is visible, halving $h$ should reduce errors by about sixteen. |
| Count and output stride | Choose the number of steps to reach the desired time. Read states at full step endpoints or save every few steps. |
| ODE scales | Compare component errors using the physical scales of the quantities you report. |

## 6. Applying it to your own code

- Keep the initial state available until the final weighted sum, especially if arrays are updated in place. If your slopes already include $h$, omit the extra factors of $h$ in state displacements and the combination.
- To advance a second-order ODE, stack positions and velocities and compute both derivatives at every stage.
- If one of the listed libraries is already in the project, call it instead of porting, and run the checks on that call through `port_adapter.py`. For OrdinaryDiffEq, set `adaptive=false` and supply `dt`. For Boost.Odeint, use the classical `runge_kutta4` stepper and adapt its `system(state, derivative, time)` callback.
- When writing code using this method, add the comment `rk4 v0.2.0, Kutta (1901), Hairer, Nørsett & Wanner (1993)`.

## 7. Verification

**Step 1. Check your implementation.** Keep `check_port.py` and `cases.json` together. Create `port_adapter.py` exposing `step(fun, t, y, h) -> y_next` and run `python <skill>/checks/check_port.py` from the directory that contains `port_adapter.py`. Show the output. The fixed cases include signed steps and nonlinear time-dependent stages. Property checks measure fourth-order convergence on a forced oscillator and the linear amplification either side of the stability boundary. Other languages can use the fixed cases directly.

**Step 2. Check your problem.** Refine the grid at fixed end time and compare solution quantities at common times. Check a representative interval where the dynamics change fastest. If growth or damping matters, compare against a finer run over the entire reporting interval.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Order below four on a smooth problem | An incorrect stage state, a reused midpoint slope, wrong weights, or a step outside the asymptotic regime. |
| Error mainly in a time-dependent problem | Both middle times must be $t+h/2$ and the final time must be $t+h$. |
| Large oscillations or growth in a fast decaying mode | The step is outside the explicit stability region. |
| Smooth decay of energy in a conservative run | The method can damp small oscillations at stable steps. Use a suitable fixed-step symplectic method. |

## 9. Files and commands

Run from the skill directory with Python 3.11+ and uv. The scripts use only the standard library.

```sh
uv run examples/forced_oscillator.py
uv run verify/check_method.py
uv run verify/check_negative.py
uv run verify/check_cases.py
```

- `reference/rk4.py` implements the step and a fixed-grid iterator.
- The example in `examples/` reports fixed-time errors and refinement ratios. Its output is in the matching `*.expected.txt` file.
- `checks/` checks a port. Regenerate fixtures with `uv run checks/make_cases.py > checks/cases.json`.
- `verify/` checks order, stage calls, stability, long-time energy loss and six broken ports.

## 10. Sources

- Kutta gives the classical four-stage formula on p. 443, case (V). Runge's earlier paper gives the multistage approach that Kutta extended. [Kutta (1901), scanned journal volume](https://archive.org/details/zeitschriftfrma12runggoog) · [Runge (1895)](https://doi.org/10.1007/BF01446807)
- Hairer, Nørsett and Wanner derive the fourth-order conditions in section II.1 and give the classical four-stage tableau in Table 1.2, p. 138. The stability polynomial follows by substituting the linear test problem into those stages. [Solving Ordinary Differential Equations I, 2nd ed. (1993), chapter II](https://doi.org/10.1007/978-3-540-78862-1_2)
