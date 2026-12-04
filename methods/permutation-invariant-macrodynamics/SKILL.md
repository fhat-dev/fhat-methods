---
name: permutation-invariant-macrodynamics
description: Learn extra state coordinates and forecast a chosen observable from time-stamped particle sets. Use this stochastic closure when particle indexing can change within each frame and the observable alone leaves unresolved dynamics.
---

# Learning Permutation-invariant Macroscopic Dynamics

## 1. What this solves

Two particle configurations can give the same bulk observable and have different futures. Learn extra coordinates from the distribution of particles in each frame, then fit a stochastic law for the observable and those coordinates. The coordinates are invariant to reordering particles within a frame.

## 2. When to use

Use ordered frames with known elapsed times and a chosen observable available for each frame. Each frame may contain a different number of particles. Within a frame, keep features and physical labels attached to their particles. The augmented state should plausibly behave as a small, time-homogeneous Markov diffusion on the observation timescale. The transition fit assumes a positive definite covariance and lags short enough for an Euler–Maruyama Gaussian.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Only independent frames with no time intervals | Use the set encoder for static density reconstruction. Collect timed pairs to learn the evolution. |
| Particle identity or temporal correspondences are themselves needed for prediction | Include the relevant history or persistent particle attributes in a model that uses them. |
| The observable is already a resolved stochastic state | Fit a transition law directly. Use DynGMA when the one-step Gaussian misses the shape of finite-lag increments. |
| Counts or density affect the dynamics even for the same normalized particle distribution | Include those quantities explicitly in the macroscopic state or as invariant inputs. Use held-out counts and densities to check the forecast. |
| Deterministic transport dominates and the recorded state already resolves it | Use a deterministic vector model such as OnsagerNet. The stochastic route here assumes intrinsic fluctuations. |

## 4. Algorithm

1. Split trajectories before fitting preprocessing. For a frame X=(x₁,…,xₙ), compute the retained observable q=Q(X) using a permutation-invariant extractor. Learn an additional vector h=ρ((1/n)Σᵢφ(xᵢ)). The point map φ is shared across particles and ρ acts on the pooled vector. A portable choice is φ(x)=tanh(Ax+b) and ρ(v)=Cv+d, with tanh applied elementwise. Keep units and coordinate origins consistent. With species labels, mean-pool within each species, apply the shared ρ separately to each pool, and concatenate the embeddings in a fixed species order. The published mixing implementation averages the species reconstruction losses with equal weight. This assumes each required group is present. [Paper, Eq. (1) and Appendices A.4 and B.1](https://arxiv.org/html/2605.30812v1) · [Pinned training implementation](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/train_nflow_arqs.py#L477-L518)
2. In a d-dimensional particle-feature space, define the target density q_X(y)=(1/n)Σᵢ N(y;xᵢ,ε²I), where ε>0 is the kernel standard deviation. Draw each reconstruction query by choosing i uniformly and setting y=xᵢ+εξ with independent standard normal entries in ξ. Write aᵢ=−‖y−xᵢ‖²/(2ε²). Then log q_X(y)=logsumexpᵢ(aᵢ)−log n−d log(2π)/2−d log ε. Evaluate logsumexp with a shift by the largest aᵢ. For species-specific densities, use the count within each species. [Paper, Eq. (2)](https://arxiv.org/html/2605.30812v1#S3.SS2)
3. Train φ, ρ and a conditional density p(y|h) on the reconstruction loss. Average log q_X(y)−log p(y|h) over queries within each frame, then over frames. Draw and hold each query fixed for differentiation. Because log q_X(y) is independent of these parameters, minimizing mean −log p(y|h) gives the same gradient. The CPU decoder is a conditional Gaussian. With μ=μ(h), positive standard deviations sⱼ=exp(aⱼ(h)) and independent outputs, its negative log density is Σⱼ[log(2π)/2+log sⱼ+(yⱼ−μⱼ)²/(2sⱼ²)]. This is an affine normalizing flow from independent unit normals. The published decoder uses a more expressive flow with conditional autoregressive spline layers. [Paper, Eq. (3) and Appendix B.2](https://arxiv.org/html/2605.30812v1) · [Pinned reconstruction loss](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/train_nflow_arqs.py#L488-L515)
4. Freeze the encoder after reconstruction training. Encode both ends of each observation pair as z=[q,h], with q first. Learn g(z) and a noise factor Σ(z). For a positive elapsed time τ, let A=ΣΣᵀ and r=z′−z−τg(z), evaluated using the starting state for all heads. Minimize the mean of [d_z log(2πτ)+log det A+rᵀA⁻¹r/τ]/2 across pairs, where d_z is the dimension of z. A lower triangular Σ with positive diagonal is one parameterization. If Σ=L is that factor, solve Lu=r and use log det A=2Σᵢ log L[i,i] and rᵀA⁻¹r=uᵀu. The paper also gives a deterministic variant with Σ=0 and mean squared endpoint error ‖r‖². The portable fit and selector cover the stochastic branch. [Paper, Eqs. (4)–(5) and Algorithm 1](https://arxiv.org/html/2605.30812v1)
5. For a new trajectory, encode the initial particle frame once. For each forecast step draw a fresh standard normal vector ξ and update z←z+τg(z)+√τ Σ(z)ξ. Read the q components at every step. Compare observed and simulated ensembles on the same physical observable, starting conditions and horizons. [Paper, Algorithm 2](https://arxiv.org/html/2605.30812v1)

## 5. Parameters

| Parameter | Choice |
| --- | --- |
| Kernel width ε | Use the scale of particle features. Larger ε smooths fine structure. Smaller ε asks the decoder to represent sharper modes. Inspect reconstructed densities and downstream forecasts at several widths. |
| Latent dimension | Start small. Check held-out predictions and whether past frames improve the forecasts at matched states and lags. |
| Species | Keep group order fixed and test independent reordering within every group. Handle absent groups explicitly before applying mean pooling. |
| Observation lag | Use the actual elapsed time. Check the one-step covariance and prediction error when the available lags are shortened. |

## 6. Applying it to your own code

Use a shared point map and divide by each frame or species count. As written, mean pooling and the normalized target density preserve an empirical distribution when each particle is replicated equally. They can still distinguish different distributions. A new particle count can change the physical law, so validate transfer separately. For periodic positions, choose features or a density appropriate for the geometry before using the Euclidean Gaussian formulas.

The small reference uses a scalar point cloud, q equal to the log of its population standard deviation, and a closure h=a mean(2x). Its decoder fixes the mean to h and learns a common standard deviation s. In stage I the Gaussian cross-entropy integrates exactly over the target mixture. For frame means μₖ and mₖ=mean(2x), fit a=Σₖmₖμₖ/Σₖmₖ². Then s² is the mean of (μₖ−a mₖ)² plus each frame’s population variance and ε². In stage II the affine drift fits each displacement to τ times [1,zᵀ] by weighted least squares with weights 1/τ. Estimate the constant covariance rate as the mean of rrᵀ/τ and take its lower Cholesky factor. These choices are a small parameterization of the same two objectives.

Record `permutation-invariant-macrodynamics v0.1.0, Han et al. (2026)` when applying the skill.

## 7. Verification

**Step 1.** Implement the five functions in `checks/cases.json` and export them from `port_adapter.py`. Run `python3 /path/to/permutation-invariant-macrodynamics/checks/check_port.py` from the adapter directory and show its output. The cases check distinct species pools, normalization and tail behavior, the reconstruction loss and three trainable weight derivatives, a correlated transition and its drift derivative, and the observable distribution score.

**Step 2.** Reindex each frame independently and hold the forecast innovations fixed. Check the encoded state and forecast to numerical tolerance. Then evaluate on unseen configurations and particle counts. For each time and each kernel scale s in {0.01, 0.05, 0.25, 1.25}, calculate k_s(a,b)=exp(−‖a−b‖²/(2s²)). Take the mean kernel over all predicted pairs plus the mean over all observed pairs minus twice the mean over all predicted–observed pairs. Include self-pairs in the within-ensemble terms. Average over scales and time. This is the biased squared MMD estimator, called MMD in the paper. [Paper, Appendix A.2](https://arxiv.org/html/2605.30812v1) · [Pinned evaluation metric](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/learn_sde/mmd.py)

The CPU example fits shuffled four- and six-particle observations from a synthetic process with exact training moments. A separate check forecasts nine- and eleven-particle frames and compares independent held-out observable ensembles with an observable-only fit. The mixing setup check reproduces the published counts of 529 and 437 from square lattices in boxes of size 32 × 32 and 32 × 26 at density 0.50. **The reported Table 2 score of 0.00964 at the shifted count was not reproduced.** The offline example measures a different synthetic problem. [Paper, §4.3 and Table 2](https://arxiv.org/html/2605.30812v1#S4.SS3) · [Pinned shifted-count input](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/generate_data/lmp_sim_files/sim_same_particle_number_diffN.in)

## 8. Failure signatures

| Symptom | Check |
| --- | --- |
| Reordering changes the closure | Inspect pointwise parameter sharing, species handling and pooling. |
| Forecast changes just because every particle is replicated equally | Check the per-group mean and the 1/n density factor. Check for an intentional count feature. |
| Reconstruction looks good while observable forecasts retain systematic memory | Increase or change the closure representation and check the Markov assumption with past frames. |
| The covariance is singular | Inspect the state for redundant coordinates or use a likelihood on its actual support. |
| A port disagrees with the published distribution score | Check kernel widths, self-pairs, scale/time averaging and whether a square root was applied. |

## 9. Files and commands

Run `python3 examples/fit_clouds.py` in this skill directory. The core encoding, densities and likelihood are in `reference/particle.py`. The controlled two-stage fit is in `reference/fit.py`.

Run `python3 checks/make_cases.py` to emit fixtures. Run `python3 verify/check_cases.py`, `python3 verify/check_fit.py` and `python3 verify/check_mixing_setup.py` for offline evidence.

## 10. Sources

Z. Han, M. Chen and Q. Li, *Learning Permutation-invariant Macroscopic Dynamics*, ICML 2026, PMLR 306, 39655–39671. [Proceedings](https://proceedings.mlr.press/v306/han26f.html) · [Open manuscript](https://arxiv.org/abs/2605.30812v1) · [Pinned author implementation](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/tree/754187d8486c785853cff1a9d42797731577e1db)
