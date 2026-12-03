---
name: spectral-onsagernet
description: "Learn how a real periodic spatial field moves and dissipates energy from timed field snapshots. Use Spectral OnsagerNet when transport at a fixed state is a convolution and a scalar free energy is physically meaningful. Returns a field evolution law and Fourier transport multipliers."
---

# Spectral OnsagerNet

## 1. What this solves

A sequence of temperature, concentration or strain fields can show both relaxation and wave propagation. This method learns a free energy and two spatial operators that convert its variational derivative into a field velocity. On a periodic domain, one Fourier multiplier controls damping at each spatial frequency and another controls conservative transport.

## 2. When to use

Use ordered observations of a real deterministic field on a regularly sampled periodic domain, with elapsed times, spatial units and matching grids. The reference loss uses equally spaced times within its rollout windows. At each state the spatial operators applied to the thermodynamic force must be representable by convolutions. Their kernels can depend on the current field. The preprint treats periodic scalar fields including one- and two-dimensional examples. The runnable reference covers **one spatial dimension** on either odd or even grids.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Walls, irregular meshes or position-dependent transport that mixes Fourier modes at a fixed state | Use a boundary-aware spatial discretization or learn an operator in a suitable basis. |
| Pointwise state-dependent mobility, such as ∇·(M(u)∇μ) with spatially varying M(u) | Discretize the variable-coefficient flux or learn a spatially varying operator. A periodic grid alone does not make the flux operator a convolution. |
| Coupled vector or multi-component fields | Use a coupled formulation with a multicomponent energy and block transport operators that respect the cross-component physical constraints. |
| Only a small, resolved vector of deterministic coordinates | Use deterministic OnsagerNet. |
| Variability among repeated paths is intrinsic process noise | Use a stochastic field model, or a stochastic closure on validated reduced coordinates. |
| A PDE and its coefficients are already known | Use a numerical solver for that PDE. |
| Unordered field snapshots with no clock | Obtain time-ordered transitions to identify speeds and the direction of propagation. |

## 4. Algorithm

1. Use N distinct periodic sites xⱼ=jL/N for j=0,…,N−1 and spacing h=L/N. In Fourier storage index q=0,…,N−1, use signed mode k=q for q≤⌊N/2⌋ and k=q−N otherwise. The normalized forward transform is cₖ=(1/N)Σⱼ uⱼ exp(−2πijk/N) and the inverse is uⱼ=Σₖ cₖ exp(+2πijk/N). The physical wavenumber is κₖ=2πk/L. For a real field, paired modes are complex conjugates. The zero mode and, for even N, the Nyquist mode k=N/2 are real.
2. Build a real scalar grid energy V(u)=(L/2)Σₖ(α+βκₖ²)|cₖ|²+hΣⱼF(uⱼ)+V₂(c), with both signs of each paired mode included in the spectral sum. Keep α,β>0; the authors' code passes trainable scalars through softplus. In general F is a pointwise network of u and V₂ a network of the low Fourier modes; the authors give V₂ the first few real-FFT coefficients. The checks use F(v)=a(1−cos v), eₖ=k²/(1+k²), P=Σₖeₖ|cₖ|²/2 and V₂=Lγ tanh(P). The field force is μⱼ=(1/h)∂V/∂uⱼ. In the fixtures it transforms to μ̂ₖ=(α+βκₖ²)cₖ+DFT(a sin u)ₖ+γ[1−tanh²(P)]eₖcₖ. For another differentiable real energy head, differentiate with respect to the real grid variables, divide by h and apply the same forward transform. Use κ² in the even-grid Nyquist energy term. [Preprint, Eqs. (42), (44)–(45)](https://arxiv.org/html/2605.16211v1#S5)
3. At the current state supply one real head rₖ and one imaginary head sₖ for each k=0,…,⌊N/2⌋. They can be constants, as in the port cases, or outputs of a network of the current Fourier state. For example, give an MLP the real and imaginary coefficients and split its output into these two vectors. Set mₖ=rₖ² and wₖ=sₖ on the stored nonnegative modes. Extend m evenly and w oddly to negative modes, and force w to zero at k=0 and the even-grid Nyquist; these rules keep the field real (in the authors' code the real inverse FFT imposes them implicitly). The highest stored positive mode of an odd grid still has a separate negative partner. If mean-field conservation is required, also set m₀=0. [Preprint, Eq. (43)](https://arxiv.org/html/2605.16211v1#S5)
4. The Fourier velocity is ∂ₜcₖ=−(mₖ+iwₖ)μ̂ₖ, with i²=−1. Its continuous-time energy rate is −LΣₖmₖ|μ̂ₖ|². Advance with cₖ⁺=cₖ−Δt(mₖ+iwₖ)μ̂ₖ, and apply the inverse transform for the next real grid state. Recompute the force and transport heads on each predicted state. [Preprint, Eqs. (46)–(47)](https://arxiv.org/html/2605.16211v1#S5)
5. For a trajectory with frames u⁰,…,uᵀ, start a rollout at each s=0,…,T−K. Set p₀=uˢ and apply step 4 K times to get p₁, p₂, …, one predicted frame per step. Here Δt is the frame interval; to substep, take n steps of Δt/n per predicted frame. For each a=1,…,K add the grid error Σⱼ(pₐ[j]−uˢ⁺ᵃ[j])². Sum over all valid starts and all trajectories. The checked loss uses unit weights in the physical grid sum. The authors average over grid points and divide by K, which changes the loss only by a constant factor but changes suitable learning rates. Train α, β, F, V₂ and the transport heads jointly on this loss. The gradient fixture differentiates through all earlier states. The authors’ training holds the input state to each step fixed during backpropagation while using the same recursive forward rollout. Split whole trajectories and validate on new shapes, phases and amplitudes. [Preprint, Eq. (48)](https://arxiv.org/html/2605.16211v1#S6.SS1) · [Authors’ training loop](https://github.com/MLDS-NUS/Meso-SpecOnsNet/blob/7f1d6adba67c1ef6957e3ed7767e2657810e4c02/src/models/meso_module.py#L99-L128)

## 5. Parameters

| Parameter | Choice |
| --- | --- |
| α, β and energy scale | Keep the quadratic coefficients positive. Fix a scale before interpreting learned energy or comparing mobility across fits. |
| K and Δt | Increase the rollout horizon while retaining held-out accuracy. Substep if the fastest mode is poorly resolved. Compare predictions at two time resolutions. |
| Resolved modes | Resolve wavelengths and nonlinear products on the chosen grid. Check convergence against a finer or de-aliased discretization. The fixtures specify unfiltered collocation. |
| Potential and transport heads | Use smooth bounded residuals and verify the energy gradient. Constrain real outputs and conjugate symmetry each time the transport is evaluated. |

## 6. Applying it to your own code

A real FFT stores only half the spectrum. When computing the energy or an inner product, count paired interior modes twice and the self-conjugate modes once. A full complex transform with the normalization above sums each mode once. Check the unit of L and the sign of a traveling wave. The reference uses a direct DFT to keep the dependency-free examples transparent. For large grids use an FFT and batched autodiff. In two dimensions use vector wavenumbers and the appropriate cell area.

The paper’s identifiability and time-discrete dissipation results have additional hypotheses (Theorems 4.8 and 4.10). The continuous energy-rate identity alone cannot identify every learned factor or guarantee that explicit Euler decreases energy for a chosen step.

When writing generated code add the comment `spectral-onsagernet v0.1.0, Li, Zhu and Li (2026 preprint)`.

## 7. Verification

**Step 1.** Export `energy_force`, `transport`, `rollout_loss` and `wave_loss_gradient` from `port_adapter.py` in your working directory. Follow the exact interface in `checks/cases.json`. Run `python3 /path/to/spectral-onsagernet/checks/check_port.py` and show its output. The fixed four-site wave checks the rollout loss and the derivatives of all three trainable weights through both Euler steps. Its single excited mode only constrains the products of the energy and transport multipliers. A directional-derivative test checks the factor h. A signed cosine mode detects reversing the skew operator.

**Step 2.** Test ∇V in independent directions, conjugate symmetry, the continuous energy rate, phase speed and multistep errors on new initial conditions. Inspect any even-grid Nyquist component separately. In a purely skew quadratic example with Δt=0.2, Euler increases the discrete energy by 0.01 although its instantaneous rate is zero.

The FPUT verification checks the analytic target coefficient and its sign in the moving frame. At unit sound speed, the linear lattice dispersion is 2 sin(ε/2), whose cubic term is −ε³/24. Projecting the lattice acceleration onto its fundamental mode at 24, 48 and 96 sites and extrapolating gives **0.041666666** for b in Eq. (52), where b=1/24. The separate small wave fit tests learning and held-out predictions. [Preprint, Eq. (52)](https://arxiv.org/html/2605.16211v1)

**The 1D Allen–Cahn benchmark was not reproduced.** The authors’ archived relative RMSE at step 5 is 0.00546696 with standard deviation 0.00220702, corresponding to 0.0055 ± 0.0022 in Table 1. That run used explicit Euler and detached multistep training. [Preprint, §6.1 and Table 1](https://arxiv.org/html/2605.16211v1) · [Authors’ evaluation data](https://github.com/MLDS-NUS/Meso-SpecOnsNet/blob/7f1d6adba67c1ef6957e3ed7767e2657810e4c02/figs/prediction_table/rel_rmse_first5_all_datasets.csv)

## 8. Failure signatures

| Symptom | Check |
| --- | --- |
| Wave goes the wrong way while energy is correct | Check the sign of the skew multiplier, Fourier convention and ordering of the observed frames. |
| Forces or fitted time constants change by a factor of N on refinement | Check quadrature, transform normalization and the mapping from a coordinate gradient to μ. |
| Nonreal output or grid-scale oscillation | Inspect conjugate partners, self-conjugate modes and aliasing. |
| Energy rises in simulation despite a nonpositive field-level rate | Test a smaller integration step and isolate conservative Euler growth. |

## 9. Files and commands

Run `python3 examples/fit_waves.py` from this directory to train on analytic periodic waves. `reference/spectral.py` contains the energy, transport, integrator and loss. `reference/waves.py` builds independent trajectories and a fitted parameterization, and `reference/fit.py` runs the optimizer.

Run `python3 checks/make_cases.py` to emit the portable cases. Run `python3 verify/check_cases.py`, `python3 verify/check_fields.py` and `python3 verify/check_fput.py` for the port controls, independent held-out errors and lattice coefficient.

## 10. Sources

Z. Li, A. Zhu and Q. Li, *Hypothesis-driven construction of mesoscopic dynamics*, arXiv:2605.16211 (2026). The name SpecOnsNet distinguishes this field method from Chen et al.’s stochastic closure. [Preprint](https://arxiv.org/abs/2605.16211v1) · [Authors’ software](https://github.com/MLDS-NUS/Meso-SpecOnsNet/tree/7f1d6adba67c1ef6957e3ed7767e2657810e4c02)
