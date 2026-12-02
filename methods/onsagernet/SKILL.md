---
name: onsagernet
description: Learn a deterministic evolution law from time-ordered state pairs in a dissipative physical system. Retain a lower-bounded energy, a dissipative operator, conservative motion and an optional external drive. Use deterministic OnsagerNet when the state or a resolved low-dimensional representation is available.
---

# Learn a deterministic vector field with an energy balance

## 1. What this solves

Fit an autonomous ODE to observed changes of state. Splitting its velocity into dissipative, conservative and driven parts gives an energy balance that a port can check at any state. Yu et al. apply this to oscillators, Lorenz dynamics and reduced convection models.

## 2. When to use

- The input is a collection of ordered vector pairs and positive time gaps. Repeated states under the same conditions have effectively deterministic rates.
- The chosen coordinates resolve the relevant evolution. For high-dimensional data on a low-dimensional manifold, §III.C of the paper couples the ODE to an autoencoder with metric regularization. The example here starts with resolved coordinates.
- Dissipation and an optional constrained drive make sense in these units. Hold out complete trajectories or operating conditions when assessing prediction.

## 3. When not to use and what to use instead

| Observation or task | Better fit |
| --- | --- |
| Repeated increments have intrinsic stochastic spread | Fit an Itô diffusion, with a stochastic closure if extra coordinates are needed. |
| Need a uniquely normalized stationary landscape or entropy production | Use a stationary diffusion model with identifiability assumptions, such as UIDD. |
| A known ODE only needs a trajectory | Use the time-integration category. |
| The same state has different futures depending on earlier history | Add a measured or learned closure coordinate and validate at several lags. |

## 4. Algorithm

Use Eqs. (3), (9)–(12) and Architecture 1. A shared feature map provides heads for a lift, a matrix and optionally a drive. The portable reference uses one tanh feature layer. Write `hidden = tanh(A*x+b)`, `lift = B*hidden+c+skip*x`, and reshape the affine matrix-head output row by row to a square matrix. Take its lower triangle, including the diagonal, as L and its strict upper triangle as R.

1. Set V = liftᵀlift/2 + β xᵀx. Differentiate with respect to the state, including the linear skip. The gradient is J_liftᵀ lift + 2βx.
2. Assemble M = LLᵀ + αI and W = R − Rᵀ. The vector field is f = −(M+W)∇V + F. The reference supports an affine drive F. Fix it to zero for an unforced system.
3. For each pair (x,y,τ), integrate f with n Heun substeps h = τ/n. At each substep compute a = f(x), b = f(x+h a), then update x by h(a+b)/2. Reevaluate all heads at both stages.
4. Minimize the mean over pairs of ||prediction − y||²/τ². Backpropagate through the state gradient and the steps. The paper uses gradient-based training. The small CPU fit uses centered parameter differences and BFGS.

The continuous-time identity is ∇Vᵀf = −||Lᵀ∇V||² − α||∇V||² + ∇VᵀF. It establishes the sign of the unforced energy rate. Check finite-step energy errors separately.

## 5. Parameters

Use nonnegative α and β. The forced-system bounds in Theorem 1 use coercivity and additional growth conditions on the drive. Positive floors can impose artificial damping on conservative components. The oscillator example uses zero floors. Choose feature width, number of substeps and the capacity of the drive on trajectory-level holdouts. Halve the substep size to check numerical bias.

## 6. Applying it to your own code

Keep the time unit with each pair. A normalized state changes the metric in which forces and energies are expressed. The same f can admit several choices of V, M and W. Fix a physical scale or document alignment before comparing learned and physical energy. For a larger model use autodiff and batched operations with the same axis conventions. `reference/onsager.py` accepts arbitrary state size and width, and `spring.py` shows how to train selected weights from observations. Record `onsagernet v0.1.0, Yu et al. 2021` with the port.

## 7. Verification

1. Export the three functions specified in `checks/cases.json` from `port_adapter.py` in your working directory. Run `python /path/to/onsagernet/checks/check_port.py` and show the output. The fixtures exercise a nonlinear potential, matrix triangles, forcing and the multistage training loss.
2. On new trajectories check signed velocities, energy rate and rollout error at several step sizes. The reference recovers the spring coefficients from exact short pairs with stiffness 4 and damping 3 in §IV.A. Its constrained lift fixes the kinetic scale. Figure 3 reports an aligned energy error of 0.0063 for the larger learned model. The example evaluates its own unaligned error against that scale.

## 8. Failure signatures

Growing unforced energy at the field level suggests a sign error or an indefinite mobility. Good energy decay with motion rotating the wrong way suggests a transposed skew head. Rising error as sample intervals grow can signal unresolved dynamics or too few Heun substeps. A changing energy scale across equivalent fits is a reason to test the field and state the chosen gauge.

## 9. Files and commands

From the method folder run `python examples/fit_spring.py`, `python verify/check_spring.py` and `python verify/check_cases.py`. `checks/make_cases.py` prints the portable fixtures. The three learned coefficients in the example control the linear and tanh parts of the potential and the friction factor.

## 10. Sources

Yu, Tian, E and Li, *OnsagerNet*, Physical Review Fluids 6, 114402 (2021). The spring setup, energy alignment and network definitions follow §§III–IV.A. [Published paper](https://doi.org/10.1103/PhysRevFluids.6.114402) · [Open manuscript](https://arxiv.org/abs/2009.02327v3)
