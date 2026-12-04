---
name: uidd
description: "Infer a stationary energy landscape and quantify irreversible motion from timed stochastic trajectories. Use a confined Markov diffusion with a unique invariant density in specified coordinates. UIDD links the diffusion amplitude to the drift and yields a steady-state entropy production rate."
---

# Universal and Identifiable Dissipative Dynamics

## 1. What this solves

Two systems can have the same stationary histogram while one circulates around its density contours. Timed trajectories let UIDD estimate the circulation as well as the landscape. Its outputs are a dimensionless potential, diffusion, reversible and irreversible drifts, and an entropy production rate (EPR) for a specified time reversal.

## 2. When to use

Use consecutive observations with known short, positive lags. Model a time-homogeneous Markov Itô diffusion on finite-dimensional Euclidean coordinates with a smooth, unique normalizable stationary density. The reference assumes nonsingular noise, natural boundaries and ordinary reversal of the recorded path. Training paths may begin out of equilibrium. Estimating a global stationary average requires credible steady-state coverage, either observed or simulated after equilibration.

Check whether trajectories from different starting regions approach the same late-time histogram, and compare the histogram across later time windows. Check confinement in the fitted model as well. For example, a $V$ that grows at least quadratically outside a bounded region makes $\exp(-V)$ integrable on Euclidean space. Confinement of the model and agreement of finite histograms support different parts of the assumption. If the invariant law remains uncertain, record the density prerequisite as unknown, report supported finite-time predictions and leave stationary density and entropy production unresolved.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Drift changes under an imposed protocol, or unconfined motion has no invariant density | Model the protocol or the transient drift directly. |
| The requirement is to find extra coordinates that close a measured observable | Fit Stochastic OnsagerNet with microscopic trajectories and validate the augmented Markov state. |
| A hard reflecting wall determines confinement | Impose no flux at the wall and use a boundary-aware transition model there. A smooth confining potential on an open domain fits the reference assumptions. |
| Only independent stationary snapshots are available | Estimate the density from samples. Obtain timed pairs to resolve current or entropy production. |
| Odd variables such as momentum require a parity flip under physical time reversal, or the noise is singular | Specify the physical reversal and use an appropriate path-space formulation for those coordinates and noise directions. |

## 4. Algorithm

1. Choose smooth heads on a $d$-dimensional state $x$. A confining potential is $V=\beta_1\|U(x)+\beta_2\Gamma x\|^2/2+\beta_3\|x\|^2$, with a feature network $U:\mathbb{R}^d\to\mathbb{R}^m$, a trainable $m\times d$ matrix $\Gamma$ and fixed positive hyperparameters $\beta_1$, $\beta_2$, $\beta_3$. Build the noise factor $\sigma$ from a strictly lower triangular head ($d(d-1)/2$ outputs placed below the diagonal) plus a diagonal with entries $(\sqrt{s_i^2+1}+s_i)/2$, where $s$ is a second head. This gives positive diagonals. In dimensionless unit-temperature variables set $M=\sigma\sigma^\top/2$. For a head $b$ with $d-1$ outputs, set $W[i,i+1]=b[i]$ and $W[i+1,i]=-b[i]$ for $i=0,\ldots,d-2$, and zero all other entries. The portable linear example uses a quadratic $V$, constant diagonal noise and a constant band. [Paper, neural parameterization](https://arxiv.org/html/2510.24160v2#A3.SS1)

   Evaluate the diagonal in the working precision using `r = 0.5 * hypot(s, 1)` and `t = 0.5 * s`. Use `r + t` for $s\ge0$ and `0.25 / (r - t)` for $s<0$. The reciprocal branch avoids cancellation. Evaluate only the applicable branch for each entry, including under autodiff. Check covariance conditioning separately because a positive diagonal can still be too small for a reliable factorization.

2. For any matrix field $K$ use the **row divergence** $(\operatorname{div} K)[i]=\sum_j\partial K[i,j]/\partial x[j]$. Differentiate the product $M=\sigma\sigma^\top/2$. For $W$ this gives $\partial b[i]/\partial x[i+1]-\partial b[i-1]/\partial x[i-1]$, omitting the term whose band is absent at each endpoint. Then $f_{\mathrm{rev}}=-M\nabla V+\operatorname{div} M$, $f_{\mathrm{irr}}=-W\nabla V+\operatorname{div} W$ and $f=f_{\mathrm{rev}}+f_{\mathrm{irr}}$. The forward SDE is $dX=f\,dt+\sigma\,dB$ with standard Brownian components, and ordinary stationary path reversal changes the drift to $f_{\mathrm{rev}}-f_{\mathrm{irr}}$. The checks use the additive divergence signs. For constant $M$ or $W$ the corresponding divergence is zero. [Paper, Eqs. (1)–(3)](https://arxiv.org/html/2510.24160v2#S2.SS1)
3. Hold out whole trajectories for validation. For each pair $(x,y,\tau)$ with $\tau>0$, evaluate the heads and their state derivatives at $x$. The Euler–Maruyama endpoint mean is $x+\tau f$ and its covariance is $C=2\tau M=\tau\sigma\sigma^\top$. Let $r=y-x-\tau f$, factor $C=LL^\top$, and solve $Lu=r$. Jointly minimize the average of $[d\log(2\pi)+2\sum_i\log L[i,i]+u^\top u]/2$. Differentiate through the state gradient, both divergences and the covariance, and train with a stochastic gradient method such as Adam. The checks score $y$ in state units. §6 gives the conversion to the authors’ velocity-density convention. [Paper, learning algorithm](https://arxiv.org/html/2510.24160v2#A3.SS2)
4. Normalize the stationary law with $Z=\int\exp(-V(x))\,dx$ and $\rho(x)=\exp(-V(x))/Z$. Potential differences can be computed before normalization. The stationary current is $\rho f_{\mathrm{irr}}$. Solve $Mv=f_{\mathrm{irr}}$ and take $q(x)=f_{\mathrm{irr}}^\top v$. The global entropy production rate is $\int q(x)\rho(x)\,dx$. For $N$ equally weighted, well-mixed stationary samples, use $\sum_i q(x_i)/N$. If sampling with Euler–Maruyama, take steps $x\leftarrow x+\delta f(x)+\sqrt{\delta}\,\sigma(x)\xi$ with fresh independent standard normal entries in $\xi$, discard the transient and check sensitivity to $\delta$. Account for autocorrelation and report uncertainty in inverse time units. Under ordinary reversal and ellipticity this average vanishes for a reversible stationary process. [Paper, Eq. (5)](https://arxiv.org/html/2510.24160v2#S2.SS1)
5. For the linear benchmark $V=x^\top Sx/2$ with constant $M,W$ and positive definite $S$, the stationary covariance is $S^{-1}$ and the exact global EPR is $-\operatorname{tr}(M^{-1}WSW)$. Check the sign of circulation against the signed drift as well. The scalar EPR is invariant under $W\to-W$. [Paper, Eq. (7)](https://arxiv.org/html/2510.24160v2#S2.SS2)

## 5. Parameters

| Parameter | Choice |
| --- | --- |
| Potential gauge and scale | In these units the noise fixes the energy scale. Set $V$ at a reference state to zero for comparisons. State any physical temperature conversion. |
| Noise amplitude | A triangular full-rank factor permits correlated increments. Monitor its smallest singular value and sensitivity of $q$ to its conditioning. |
| Band functions | Fit smooth functions of the whole state. Each fills one fixed oriented pair of matrix entries. |
| Timestep and derivatives | Keep the actual lag on each pair. Use autodiff in a training framework. The CPU reference uses centered spatial differences with relative step $10^{-5}$ for general functions. |
| Stationary samples | Check equilibration, coverage, effective sample size and sensitivity to timestep and initialization. |

## 6. Applying it to your own code

The identifiability theorem pertains to the potential up to an additive constant, its force, and the two drift components on stationary support. Finite data can still underresolve them. Noise-factor rotations give the same mobility. Derivative propagation through $\sigma\sigma^\top$ and $W$ must stay active during fitting. Use the same dimensionless time convention for $f$ and the noise covariance.

The paper’s Eq. (1) and the executable drift **add** the row divergences. The displayed formula in the pinned project README and the dynamics class docstrings places them under an overall minus sign. At $x=2$, $V=x^2/2$ and $M=1+x^2$, the correct reversible drift is $-6$ and the stationary current vanishes. Subtracting $\operatorname{div} M$ gives $-14$ and a spurious current divided by density of $-8$. [Paper](https://arxiv.org/html/2510.24160v2#S2.SS1) · [README](https://github.com/MLDS-NUS/UIDD-jax/blob/dc50d42987a2164359ada6b155c6b99932504331/README.md#L30) · [Class docstring](https://github.com/MLDS-NUS/UIDD-jax/blob/dc50d42987a2164359ada6b155c6b99932504331/UIDD/dynamics.py#L478) · [Executable drift](https://github.com/MLDS-NUS/UIDD-jax/blob/dc50d42987a2164359ada6b155c6b99932504331/UIDD/dynamics.py#L567)

The authors’ Euler–Maruyama likelihood scores the average velocity $(y-x)/\tau$. The portable likelihood scores the endpoint $y$. The endpoint negative log likelihood equals the velocity negative log likelihood plus $d\log\tau$ per observation. This shift is independent of the model parameters for fixed data. [Authors’ likelihood](https://github.com/MLDS-NUS/UIDD-jax/blob/dc50d42987a2164359ada6b155c6b99932504331/UIDD/_losses.py#L124-L130)

When writing generated code add the comment `uidd v0.1.1, Zhu et al. (2026)`.

## 7. Verification

**Step 1.** Export the five operations specified in `checks/cases.json` from `port_adapter.py` in your working directory. Run `python3 /path/to/uidd/checks/check_port.py` and show the output. The two-dimensional `variable_drift` case supplies analytic state-dependent fields and asks the port to compute the full drift, including both row divergences. An independent analytic result checks this fixture. Other fixtures exercise a three-dimensional skew band, correlated diffusion and normalized likelihood. The fixed loss case checks gradients with respect to the potential stiffness and the noise scale, including the scale's contribution through the mobility divergence. The property checks rotate the Brownian basis and reverse the irreversible drift.

**Step 2.** Compare held-out increments and stationary histograms, check the forward and reversed currents, and vary the observation lag. Estimate a confidence interval over independent paths or sufficiently long blocks. Test a reversible control. For constant $M,W$ the divergence-sign error is invisible.

Figure 2’s exact linear EPR at $\lambda=1$ is 47.0598338 in the authors’ notebook. Integrating the local EPR against the exact Gaussian second moments using the rounded true matrices gives 47.0598274. All five $\lambda$ settings agree within $10^{-5}$ absolute. This checks Eq. (7) and the EPR normalization. **The learned EPR of 48.88 at $\lambda=1$ was not reproduced.** [Authors’ Figure 2 notebook](https://github.com/MLDS-NUS/UIDD-jax/blob/dc50d42987a2164359ada6b155c6b99932504331/examples/linear_case/linear_plot.ipynb)

The separate small fit uses symmetric synthetic innovations chosen to match the Euler–Maruyama likelihood’s first two conditional moments exactly. The correct coefficients are in its model class. It checks coefficient recovery and stationary EPR on this controlled problem. The Lyapunov equation for the inverse of the fitted precision is a structural identity of the linear UIDD model.

## 8. Failure signatures

| Symptom | Check |
| --- | --- |
| Correct analytic drift for constant coefficients but stationary current at equilibrium with variable mobility | Check the row derivative index and both divergence signs. |
| Apparent stationary density changes when an arbitrary energy offset is added | Normalize the density or compare potential differences. |
| Correct variance but reversed circulating motion | Check the upper skew-band sign and the forward-time convention. EPR alone is insensitive to reversal. |
| EPR unstable across runs | Check poorly sampled states, conditioning, equilibration, hidden coordinates and lag sensitivity. |

## 9. Files and commands

Run `python3 examples/fit_linear.py` from this directory. `reference/uidd.py` provides general state-dependent function callbacks and the likelihood, `reference/linear.py` the small fitted model, and `reference/fit.py` the optimizer.

Run `python3 checks/make_cases.py` to emit the fixtures. Run `python3 verify/check_cases.py`, `python3 verify/check_stationary.py` and `python3 verify/check_figure2.py` for the broken-port controls, independent fit and source result.

## 10. Sources

A. Zhu, B. W. Soh, G. A. Pavliotis and Q. Li, *Identifiable learning of dissipative dynamics*, Nature Communications 17, 9460 (2026). See Eqs. (1–7), Theorem 1, the algorithm in Methods and the linear benchmark. The reference uses the published name UIDD. [Paper](https://doi.org/10.1038/s41467-026-76255-3) · [Authors’ implementation and benchmark outputs](https://github.com/MLDS-NUS/UIDD-jax/tree/dc50d42987a2164359ada6b155c6b99932504331)
