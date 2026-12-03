---
name: dyngma
description: Learn how a stochastic state moves and spreads from observations separated by known time gaps. Use DynGMA when the coordinates already describe the relevant state and one Euler–Maruyama Gaussian is inaccurate at the recorded lags. Fits an Itô drift and diffusion with a finite-time mixture likelihood.
---

# DynGMA

## 1. What this solves

When measurements are far apart, the drift and diffusion can change substantially before the next measurement. DynGMA approximates what happens within the gap by composing short Gaussian transition models. Fit the drift and noise by evaluating the resulting mixture at each recorded endpoint.

## 2. When to use

Use timed pairs in coordinates that plausibly form a time-homogeneous Markov Itô diffusion. Lags may differ across pairs. The drift needs a usable state Jacobian. The likelihood assumes a nonsingular covariance in the modeled coordinates. Start with a low-dimensional state and a few mixture stages. Initial states can be away from equilibrium.

Compare a one-step likelihood and a refined approximation on whole held-out trajectories or independent transitions, using their actual lags. Look for material differences in conditional mean, covariance or density. At matched states and lags, test whether older observations still predict the residuals. Persistent history dependence calls for revisiting the coordinates or observation model.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Only unordered samples are available | Estimate a static density or obtain timed transitions before fitting an evolution law. |
| Matching the observed state still leaves systematic dependence on its history | Identify additional coordinates or fit an observation model. Stochastic OnsagerNet can learn closure when suitable microscopic trajectories are available. |
| A short-step Gaussian already works and an Onsager-structured drift is desired | Use the one-step likelihood in Stochastic OnsagerNet. |
| A stationary landscape, irreversible current or EPR is the primary result | Use UIDD for a diffusion with a supported unique invariant density and a specified reversal. |
| Constraints or degenerate noise make the endpoint law singular in these coordinates | Work in suitable reduced coordinates or use a transition model defined on the actual support. |

## 4. Algorithm

1. Write dX = fθ(X) dt + σθ(X) dW, where σθ maps independent unit Brownian motions to state increments. For each pair (x, y, τ), choose K mixture stages of equal length h=τ/K. K=⌈τ/hmax⌉ is a usable rule. Choose L inner steps per stage and set δ=h/L. A Gaussian kernel advances from a point z with mean m=z and covariance C=0.
2. At each inner step set a=m+δ fθ(m)/2, J=Jfθ(a), A=I+δJ and B=I+δJ/2. Update m←m+δ fθ(a) and C←ACAᵀ+δ(Bσθ(a))(Bσθ(a))ᵀ. The matrix factors are the update in Eq. (14). They discretize the linearized mean and covariance equations in Eq. (13).
3. Apply this kernel to x once. For each later stage, replace each incoming Gaussian (w,m,C) with cubature points. Factor C=SSᵀ with lower triangular S. Use m with weight 1/(d+1) and m±√(d+1) S eⱼ with weight 1/[2(d+1)] each, for j=1,…,d. Here d is the state dimension and S eⱼ is a **column** of S. Start the stage from each resulting point with covariance zero, propagate it with step 2, and assign its output the incoming weight times the point weight. The initial point mass needs only one kernel because all its cubature points coincide. This is Algorithm 1. [Paper, Algorithm 1 and §§3.2–4](https://arxiv.org/html/2402.14475v2)
4. For each endpoint use log pθ(y|x,τ)=logsumexpᵢ(log wᵢ+log N(y|mᵢ,Cᵢ)). Evaluate a Gaussian by solving with its Cholesky factor and summing the logarithms of the diagonal. Minimize the mean of −log pθ over pairs (Eq. 17). Gradients must include the within-stage update, the cubature centers, and every component's covariance and endpoint log density. [Paper, Eq. (17)](https://arxiv.org/html/2402.14475v2#S3.SS3)

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| K and h | Try K=1 first. Raise K when smaller stages improve held-out predictions. With a point start the unpruned mixture contains (2d+1)^(K−1) components. Keep K fixed for each pair during differentiation. |
| L | Check approximation error by refining the inner step while holding K fixed. The mean uses a midpoint evaluation even for L=1. |
| Diffusion factor σθ | Use a full-row-rank factor. The paper builds a triangular factor with a positive diagonal for state-dependent noise. Condition the covariance in the data's working units. |
| Drift parameterization | Fixed known terms can be kept in the drift. Use an analytic Jacobian or autodiff, including its effect on the covariance. |

## 6. Applying it to your own code

Keep the distinction between σ, the covariance rate σσᵀ, and the propagated covariance C. With the lower Cholesky factor, the weighted outer products of cubature displacements recover C. Taking rows instead would recover SᵀS and change a correlated covariance. The portable reference implements equal stage lengths from Algorithm 1, dense linear algebra, and an exact merge of the coincident first-stage points.

For larger models use batch linear algebra and autodiff. The portable two-weight fit uses centered differences. Keep the data split and recorded lags fixed when comparing likelihoods. Algorithm 2 in the paper uses a cheaper kernel, and Eq. (18) describes training across several observation strides. This reference implements Algorithm 1 and the pair likelihood in Eq. (17).

When you write code using this method, add the comment `dyngma v0.1.0, Zhu and Li (2024)`.

## 7. Verification

**Step 1.** Export `affine_mixture`, `benes_logpdf` and `training_loss_gradient` in `port_adapter.py`. Follow the interface in `checks/cases.json` and run `python3 /path/to/dyngma/checks/check_port.py` from the directory containing the adapter. Show its output to the user. The fixtures include correlated state-dependent noise, a surviving tail log density and a fixed two-stage likelihood with two unequal observation lags. The last case checks both weight derivatives. The analytic Brownian moment check exercises the cubature axes and weights.

**Step 2.** Check the component weights, covariance conditioning and held-out conditional predictions by lag. Inspect the fit at smaller h and δ before trusting estimates of fθ or σθ. For the paper's unit-noise Beneš density comparison, at x₀=0.5 and τ=1 the plotted DynGMA density near y=0 is about 0.18. The implementation gives 0.176908 with h=0.5 and L=2. The integrated absolute density errors at that lag are 0.05989 for DynGMA and 0.32182 for the one-step Euler baseline on [−12,12]. [Figure 2](https://arxiv.org/pdf/2402.14475v2#page=14)

The separate small fit uses exact transition quantiles from the unit-noise SDE. It compares coefficient recovery and conditional likelihood at unseen starts and lags with a one-step Euler model fitted to the same data. **The authors' neural training result in Appendix C was not reproduced.** It uses noise amplitude 0.3 and much larger training data. [Appendix C, Table 4](https://arxiv.org/pdf/2402.14475v2#page=28)

## 8. Failure signatures

| Symptom | Check |
| --- | --- |
| Correlated directions spread incorrectly while scalar cases pass | Check the columns of the lower Cholesky factor and the A C Aᵀ and Bσ factors. |
| A finite tail log density underflows | Combine normalized Gaussian log terms with log-sum-exp before projecting to density. |
| A component covariance is singular despite full-row-rank noise | Reduce the inner step δ and check the conditioning of B=I+δJ/2. |
| Likelihood rewards a noise scale close to zero | Inspect rank and conditioning of the data and the fitted covariance. Check whether observed noise, hidden state or deterministic coordinates require a different model. |
| Cost grows quickly on longer intervals | Count stages and cubature branches. Check K=1 before increasing the mixture size. |

## 9. Files and commands

From the method folder run `python3 examples/fit_benes.py`. The reference kernel and mixture are in `reference/dyngma.py`. See `reference/models.py` for the fixed models and loss and `reference/benes.py` for exact transitions and the toy fit.

Run `python3 checks/make_cases.py` for the portable fixtures. Run `python3 verify/check_cases.py` for fixture and derivative checks, `python3 verify/check_figure2.py` for known-coefficient densities, and `python3 verify/check_fit.py` for coefficient recovery.

## 10. Sources

A. Zhu and Q. Li, *DynGMA: A robust approach for learning stochastic differential equations from data*, Journal of Computational Physics 513, 113200 (2024). See Algorithm 1, Eqs. (13), (14) and (17), Figure 2 and Appendix C. [Published paper](https://doi.org/10.1016/j.jcp.2024.113200) · [Open manuscript](https://arxiv.org/abs/2402.14475v2) · [Pinned authors' implementation](https://github.com/Aiqing-Zhu/DynGMA/blob/ba7e4484fbcad6fc545a23d463bd62a4c95050b9/dynlearner/integrator/sto_int/Gauss.py)
