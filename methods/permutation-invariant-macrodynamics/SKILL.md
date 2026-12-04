---
name: permutation-invariant-macrodynamics
description: Learn extra state coordinates and forecast a chosen observable from time-stamped particle sets. Use this stochastic closure when particle indexing can change within each frame and the observable alone leaves unresolved dynamics.
---

# Learning Permutation-invariant Macroscopic Dynamics

## 1. What this solves

Two particle configurations can give the same bulk observable and have different futures. Learn extra coordinates from the distribution of particles in each frame, then fit a stochastic law for the observable and those coordinates. The coordinates are invariant to reordering particles within a frame.

This skill and its selector entry cover the stochastic branch. The paper also develops deterministic closure and uses an ODE for the interacting-particle energy experiment. [Paper, §§3.3 and 4.2](https://arxiv.org/html/2605.30812v1#S4.SS2)

## 2. When to use

Use time-ordered frames with known elapsed times. Choose an intensive observable, such as mean energy per particle, whose magnitude does not scale with particle count. Each frame may contain a different number of particles. Within a frame, keep features and physical labels attached to their particles. The augmented state should plausibly behave as a small, time-homogeneous Markov diffusion on the observation timescale. The transition fit assumes a positive definite covariance and lags short enough for an Euler–Maruyama Gaussian. [Paper, §§3.1 and 3.3](https://arxiv.org/html/2605.30812v1#S3.SS1)

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Only independent frames with no time intervals | Use the set encoder for static density reconstruction. Collect timed pairs to learn the evolution. |
| Particle identity or temporal correspondences are themselves needed for prediction | Include the relevant history or persistent particle attributes in a model that uses them. |
| The observable is already a resolved stochastic state | Fit a transition law directly. Use DynGMA when the one-step Gaussian misses the shape of finite-lag increments. |
| Counts or density affect the dynamics even for the same normalized particle distribution | Include those quantities explicitly in the macroscopic state or as invariant inputs. Use held-out counts and densities to check the forecast. |
| The chosen observable needs closure and the augmented dynamics are deterministic | Use the paper's deterministic branch. Keep the invariant encoder and fit the drift with squared endpoint error as described in §4. |
| Small changes in the observed microstates accompany large macroscopic changes, as in the stiff regime in §5 of the paper | Collect denser measurements of the microstate distribution or include features that resolve the macroscopic changes. Check whether the resulting closure can distinguish states with different futures. [Paper, §5](https://arxiv.org/html/2605.30812v1#S5) |

## 4. Algorithm

1. Split trajectories before fitting preprocessing. For a frame $X=(x_1,\dots,x_n)$, compute the retained observable $o=Q(X)$ using a permutation-invariant extractor. Learn an additional vector $h=\rho(\tfrac{1}{n}\sum_i\phi(x_i))$. The point map $\phi$ is shared across particles and $\rho$ acts on the pooled vector. A portable choice is $\phi(x)=\tanh(Wx+b)$ and $\rho(v)=Cv+d$, with $\tanh$ applied elementwise. Keep units and coordinate origins consistent. Equation (1) states the invariance condition. Appendix B.1 specifies mean pooling. With labels, the pinned mixing code applies the same encoder separately to each species and concatenates the embeddings for the dynamics fit. Keep species order fixed and ensure each required group has points. [Paper, Eq. (1) and Appendices A.4 and B.1](https://arxiv.org/html/2605.30812v1) · [Pinned species encoder](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/train_nflow_arqs.py#L477-L499) · [Pinned state construction](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/learn_sde/learn_mixing_dynamics.py#L65-L69)
2. In a $d$-dimensional particle-feature space, define the target density $q_X(y)=\frac{1}{n}\sum_i \mathcal{N}(y; x_i, \varepsilon^2 I)$, where $\varepsilon>0$ is the kernel standard deviation. Draw each reconstruction query by choosing $i$ uniformly and setting $y=x_i+\varepsilon\xi$ with independent standard normal entries in $\xi$. Write $\ell_i=-\|y-x_i\|^2/(2\varepsilon^2)$. With $L=\operatorname{logsumexp}_i(\ell_i)$, the log density is $\log q_X(y)=L-\log n-d\log(2\pi)/2-d\log\varepsilon$. Evaluate logsumexp with a shift by the largest $\ell_i$. For species-specific densities, use the count within each species. [Paper, Eq. (2)](https://arxiv.org/html/2605.30812v1#S3.SS2)
3. Train $\phi$, $\rho$ and a conditional density $p(y\mid h)$ on the reconstruction loss. Average $\log q_X(y)-\log p(y\mid h)$ over queries within each frame, then over frames. Draw and hold each query fixed for differentiation. Because $\log q_X(y)$ is independent of these parameters, minimizing mean $-\log p(y\mid h)$ gives the same gradient. In the pinned mixing code, score each species' queries with the shared decoder conditioned on that species' embedding $h_g$ and give both species equal weight. The CPU decoder is a conditional Gaussian. With $\mu=\mu(h)$, positive standard deviations $\sigma_j=\exp(\eta_j(h))$ and independent outputs, its negative log density is $\sum_j[\log(2\pi)/2+\log\sigma_j+(y_j-\mu_j)^2/(2\sigma_j^2)]$. This is an affine normalizing flow from independent unit normals. The published decoder uses a more expressive flow with conditional autoregressive spline layers. [Paper, Eq. (3) and Appendix B.2](https://arxiv.org/html/2605.30812v1) · [Pinned reconstruction loss](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/train_nflow_arqs.py#L488-L515)
4. Freeze the encoder after reconstruction training. In the paper's joint model, encode both ends of each observation pair as $z=[o,h]$, with the observable first. Learn $g(z)$ and a noise factor $\Sigma(z)$. For a positive elapsed time $\tau$, let $A=\Sigma\Sigma^\top$ and $r=z'-z-\tau g(z)$, with $g$ and $\Sigma$ evaluated at the starting state. Minimize the mean of $[d_z\log(2\pi\tau)+\log\det A+r^\top A^{-1}r/\tau]/2$ across pairs, where $d_z$ is the dimension of $z$. A lower triangular $\Sigma$ with positive diagonal is one parameterization. If $\Sigma=L$ is that factor, solve $Lu=r$ and use $\log\det A=2\sum_i\log L_{ii}$ and $r^\top A^{-1}r=u^\top u$. For the paper's deterministic branch, set $\Sigma=0$ and minimize mean squared endpoint error $\|r\|^2$. [Paper, Eqs. (4)–(5) and Algorithm 1](https://arxiv.org/html/2605.30812v1)
5. For a new trajectory, encode the initial particle frame once. For each forecast step draw a fresh standard normal vector $\xi$ and update $z\leftarrow z+\tau g(z)+\sqrt{\tau}\,\Sigma(z)\xi$. Read the observable components at every step. Compare observed and simulated ensembles on the same physical observable, starting conditions and horizons. [Paper, Algorithm 2](https://arxiv.org/html/2605.30812v1)

## 5. Parameters

| Parameter | Choice |
| --- | --- |
| Kernel width $\varepsilon$ | Use the scale of particle features. Larger $\varepsilon$ smooths fine structure. Smaller $\varepsilon$ asks the decoder to represent sharper modes. Inspect reconstructed densities and downstream forecasts at several widths. |
| Latent dimension | Start small. Check held-out predictions and whether past frames improve the forecasts at matched states and lags. |
| Species | Keep group order fixed and test independent reordering within every group. Handle absent groups explicitly before applying mean pooling. |
| Observation lag | Use the actual elapsed time. Check the one-step covariance and prediction error when the available lags are shortened. |

## 6. Applying it to your own code

Use a shared point map and divide by each frame or species count. As written, mean pooling and the normalized target density preserve an empirical distribution when each particle is replicated equally. They can still distinguish different distributions. A new particle count can change the physical law, so validate transfer separately. For periodic positions, choose features or a density appropriate for the geometry before using the Euclidean Gaussian formulas.

The small reference uses a scalar point cloud, observable $o$ equal to the log of its population standard deviation, and closure $h=\beta\operatorname{mean}(2x)$. Its decoder fixes the mean to $h$ and learns a common standard deviation $\sigma_{\mathrm{dec}}$. In stage I the Gaussian cross-entropy integrates exactly over the target mixture. For frame means $\mu_k$ and $m_k=\operatorname{mean}(2x)$, fit $\beta=\sum_k m_k\mu_k/\sum_k m_k^2$. Then $\sigma_{\mathrm{dec}}^2$ is the frame average of $(\mu_k-\beta m_k)^2+\operatorname{var}(X_k)+\varepsilon^2$, with population variance $\operatorname{var}(X_k)$. In stage II the affine drift fits each displacement to $\tau$ times $[1,z^\top]$ by weighted least squares with weights $1/\tau$. Estimate the constant covariance rate as the mean of $rr^\top/\tau$ and take its lower Cholesky factor. These choices are a small parameterization of the same two objectives.

Record `permutation-invariant-macrodynamics v0.1.0, Han et al. (2026)` when applying the skill.

## 7. Verification

**Step 1.** Implement the five functions in `checks/cases.json` and export them from `port_adapter.py`. Run `python3 /path/to/permutation-invariant-macrodynamics/checks/check_port.py` from the adapter directory and show its output. The cases check distinct species pools, normalization and tail behavior, the reconstruction loss and three trainable weight derivatives, a correlated transition and its drift derivative, and the observable distribution score.

**Step 2.** Reindex each frame independently and hold the forecast innovations fixed. Check the encoded state and forecast to numerical tolerance. Then evaluate on unseen configurations and particle counts. For each time and each kernel scale $\lambda$ in $\{0.01, 0.05, 0.25, 1.25\}$, calculate $k_\lambda(u,v)=\exp(-\|u-v\|^2/(2\lambda^2))$. Take the mean kernel over all predicted pairs plus the mean over all observed pairs minus twice the mean over all predicted–observed pairs. Include self-pairs in the within-ensemble terms. Average over scales and forecast times. This is the biased squared MMD estimator, called MMD in the paper. Appendix A.2 averages over the $T$ forecast steps. The pinned evaluator also includes the shared initial frame. This contributes zero MMD in exact arithmetic and multiplies the forecast-only average by $T/(T+1)$. [Paper, Appendix A.2](https://arxiv.org/html/2605.30812v1) · [Pinned metric](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/learn_sde/mmd.py) · [Pinned evaluator](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/learn_sde/cmpt_mmd.py)

The CPU example fits shuffled four- and six-particle observations from a synthetic process with exact training moments. A separate check compares forecasts from nine- and eleven-particle frames with an observable-only fit. The cloud generator preserves the closure-relevant statistics by construction at each count.

The pinned mixing pipeline fits two separate SDEs to [R_AB, h_A, h_B] and [R_BA, h_B, h_A] using state-dependent diagonal diffusion and the configured step 0.01. Its evaluator concatenates the two predicted mixing ratios before scoring them. The pinned reconstruction script imports local `models.py` and `utils/` files absent from the `mixing/` directory, so running it requires resolving those imports. [Pinned dynamics script](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/learn_sde/learn_mixing_dynamics.py) · [Pinned configuration](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/learn_sde/config/mixing_dynamics.yaml) · [Pinned mixing directory](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/tree/754187d8486c785853cff1a9d42797731577e1db/mixing)

The mixing setup check reproduces the published counts of 529 and 437. The pinned LAMMPS inputs specify boxes of size 32 × 32 and 32 × 26 and a square-lattice density parameter of 0.50. Dividing the finite-box counts by their areas gives number densities of about 0.517 and 0.525, respectively. **The reported Table 2 score of 0.00964 at the shifted count remains unverified.** [Paper, §4.3 and Table 2](https://arxiv.org/html/2605.30812v1#S4.SS3) · [Pinned shifted-count input](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/blob/754187d8486c785853cff1a9d42797731577e1db/mixing/generate_data/lmp_sim_files/sim_same_particle_number_diffN.in)

## 8. Failure signatures

| Symptom | Check |
| --- | --- |
| Reordering changes the closure | Inspect pointwise parameter sharing, species handling and pooling. |
| Forecast changes just because every particle is replicated equally | Check the per-group mean and the 1/n density factor. Check for an intentional count feature. |
| Reconstruction looks good while observable forecasts retain systematic memory | Increase or change the closure representation and check the Markov assumption with past frames. |
| The covariance is singular | Inspect the state for redundant coordinates or use a likelihood on its actual support. |
| A port disagrees with the published distribution score | Check kernel widths, self-pairs, scale averaging and whether a square root was applied. Check whether the benchmark average includes the initial frame. |

## 9. Files and commands

Run `python3 examples/fit_clouds.py` in this skill directory. The core encoding, densities and likelihood are in `reference/particle.py`. The controlled two-stage fit is in `reference/fit.py`.

Run `python3 checks/make_cases.py` to emit fixtures. Run `python3 verify/check_cases.py`, `python3 verify/check_fit.py` and `python3 verify/check_mixing_setup.py` for offline evidence.

## 10. Sources

Z. Han, M. Chen and Q. Li, *Learning Permutation-invariant Macroscopic Dynamics*, ICML 2026, PMLR 306, 39655–39671. [Proceedings](https://proceedings.mlr.press/v306/han26f.html) · [Open manuscript](https://arxiv.org/abs/2605.30812v1) · [Pinned author implementation](https://github.com/MLDS-NUS/learn-permutation-invariant-macro/tree/754187d8486c785853cff1a9d42797731577e1db)
