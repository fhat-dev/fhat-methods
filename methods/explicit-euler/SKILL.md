---
name: explicit-euler
description: "The simplest way to advance an ordinary differential equation y' = f(t, y) by one time step. Use for teaching, quick prototypes or a first sanity check of a model on a smooth, non-stiff problem. First order, explicit, one evaluation of f per step. Also called forward Euler. Use a structure-preserving method for long conservative trajectories and a stiff solver for stiff problems."
---

# Explicit Euler

> **Placeholder (demo).** Description only: there is no reference implementation or verification for this entry yet. It belongs to a demonstration set of textbook methods.

## What it does

Takes the slope at the start of the step and follows it: $y_{n+1} = y_n + h\, f(t_n, y_n)$. Each step costs one evaluation of $f$. The global error is proportional to $h$ (first order), so halving the step only halves the error.

## When to use

- Teaching, debugging a right-hand side, or a quick look at the qualitative behaviour of a smooth, non-stiff system.
- As a building block inside other schemes, where its simplicity matters more than accuracy.
- To retain positivity, total variation bounds, or the global range of a spatially discretized solution when first-order time accuracy suffices and the forward Euler step bound has been verified.

## When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| A little more accuracy for one extra evaluation per step, without an SSP requirement | `explicit-midpoint` (second order) |
| Third-order accuracy on a fixed grid with a verified forward Euler stability bound | `ssprk33` retains the same bound. |
| Higher accuracy at a fixed step, without an SSP requirement | `rk4` |
| Long conservative run with a separable Hamiltonian | `stormer-verlet` or `symplectic-euler` |
| Long conservative run with a nonseparable canonical Hamiltonian | `implicit-midpoint` |
| Tolerance-driven steps or output between steps on a smooth nonstiff problem, without an SSP requirement | `dormand-prince-rk45` |
| Stiff problem: the step must be tiny to stay stable | `backward-euler` or `implicit-midpoint` |

An SSP (strong stability preserving) requirement can be positivity, a total variation bound, or a global range inherited from forward Euler. If adaptive steps or off-grid output must preserve that property, use a solver whose guarantee covers the requested steps and outputs. The library's SSP methods cover fixed-grid output within a verified forward Euler step bound.

## Key facts

Order 1, explicit, not symplectic, not time-reversible, conditionally stable (for $y' = \lambda y$ it needs $|1 + h\lambda| \le 1$).

## Sources

- E. Hairer, S. P. Nørsett, G. Wanner. *Solving Ordinary Differential Equations I*, 2nd rev. ed. Springer, 1993. https://doi.org/10.1007/978-3-540-78862-1
