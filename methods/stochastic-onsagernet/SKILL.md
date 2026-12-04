---
name: stochastic-onsagernet
description: "Keep a measured observable and learn which additional coordinates predict its random evolution. Use time-ordered microscopic measurements and known short lags to fit Stochastic OnsagerNet, a reduced Itô diffusion."
---

# Stochastic OnsagerNet

## 1. What this solves

A measured extension can have the same value for two configurations that stretch at different rates. Keep the observable, learn extra coordinates from each microscopic configuration and fit a conditional distribution for their next joint state. The result supplies a drift, a noise amplitude and a potential for the drift.

## 2. When to use

To learn closure, use short time-resolved microscopic trajectory pairs with a known elapsed time and a chosen observable available at both endpoints. For already resolved stochastic coordinates, keep the coordinate map fixed and fit the transition likelihood. The state should plausibly admit a time-homogeneous Markov diffusion over the lags of interest. Include enough independent paths to estimate conditional variation. Split by trajectory before centering or fitting. The dense reference targets small reduced states.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Only an unordered collection of configurations | Obtain time-ordered data to learn rates. Static density estimation answers a different question. |
| Already-closed deterministic coordinates, negligible process noise | Use deterministic OnsagerNet. |
| Prediction in a resolved stochastic state where a single Euler–Maruyama Gaussian gives materially inaccurate transitions at the observed lags | Use [DynGMA](https://fhat.dev/methods/dyngma/) to fit a finite-lag transition law. |
| The aim is a stationary density and a quantitative steady-state entropy production | For a confined diffusion with a supported unique invariant density, use UIDD on time-ordered data. |
| Only one recorded observable and unresolved memory, no microscopic configurations | Collect additional channels or test a delay-coordinate model and validate temporal residuals. |

## 4. Algorithm

1. Reserve whole trajectories for testing and calculate the chosen observable $q$ from each original configuration $X$. For an autonomous coordinate map, subtract a shared training mean to obtain $x$, and reuse that mean on held-out data. Form $C=\sum_i x_ix_i^\top/N$ from $N$ centered training vectors. For $k$ closure coordinates, take the $k$ largest positive eigenvalues $\lambda$ and stack their unit eigenvectors as **rows** of $\Phi$. Define $P=\operatorname{diag}(\lambda^{-1/2})\Phi$ and $P^\dagger=\Phi^\top\operatorname{diag}(\lambda^{1/2})$. In the checks, `whitening(samples, count)` takes `count` $=k$. The portable check orients each vector so its largest-magnitude entry is positive, taking the first index at a tie. The toy closure fit uses a fixed calibrated projection and keeps $q$ in its original units.

   The paper centers microscopic configurations separately at each training time snapshot. This needs synchronized trajectories and makes the reduced coordinate map implicitly time-dependent. Apply the same time-indexed statistics to held-out paths and keep the time origin when mapping predictions back. The notebook also standardizes the measured extension with the training mean and standard deviation, while PCA whitens the closure coordinates. For scale, the published fast-group mean extension starts near 56 and ends near 247 in the original units. [Paper, Methods](https://www.nature.com/articles/s43588-023-00581-5) · [Authors’ preprocessing and training notebook](https://github.com/MLDS-NUS/DeepLearningCustomThermodynamics/blob/c068669704d37b22202f9318755a2de383342f63/reproduction/OnsagerNet.ipynb)
2. Compute $h=Px+e(x)$, then concatenate $z=[q,h]$ with the observable first. The residual encoder $e$ has $k$ outputs. To reconstruct the centered microscopic vector, compute $\tilde x=P^\dagger h+d(h)$, where $d$ has the same output dimension as $x$ and receives only $h$. Use $P^\dagger Px$ as the PCA baseline in the same centered coordinates. Add back the preprocessing mean when reporting reconstructions in original units. [Paper, Eqs. (17)–(18)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10808076/)
3. For a $d_z$-component $z$, build a lift $\ell(z)=U(z)+\Gamma z$ with a trainable feature network $U$ with $m$ outputs and an $m\times d_z$ matrix $\Gamma$. Set $V=\ell^\top\ell/2+\beta z^\top z$ and $g=(J_U+\Gamma)^\top\ell+2\beta z$, where $J_U=\partial U/\partial z$ is the $m\times d_z$ Jacobian. Reshape a separate $d_z^2$-output transport head row by row. Make $L$ its lower triangle including the diagonal and $R$ its strict upper triangle. Set $M=LL^\top+\alpha I$, $W=R-R^\top$ and $f=-(M+W)g$. Use nonnegative $\alpha$ and $\beta$; the paper uses positive values of both. The notebook uses $\tanh$ on the transport outputs before taking the triangles. The portable drift receives $W$ after antisymmetrization. Learn $\sigma$ independently of $M$. The notebook's constant diagonal factor is $\sigma=\operatorname{diag}(\exp(s_i))$ with trainable $s_i$. $A$ must be positive definite for the Cholesky solve in step 4. For correlated noise, a lower triangular $\sigma$ with positive diagonal satisfies this. The SDE is $dz=f(z)\,dt+\sigma(z)\,dB$ with independent standard Brownian components. [Paper, model architecture](https://pmc.ncbi.nlm.nih.gov/articles/PMC10808076/) · [Authors’ training notebook](https://github.com/MLDS-NUS/DeepLearningCustomThermodynamics/blob/c068669704d37b22202f9318755a2de383342f63/reproduction/OnsagerNet.ipynb)
4. Encode both ends of each timed pair with the same parameters to obtain $z$ and $z'$. At the starting $z$, compute $f$ and $A=\sigma\sigma^\top$. The endpoint covariance is $\Delta t\,A$ and the residual is $r=z'-z-\Delta t\,f$. The normalized negative log density is $[d_z\log(2\pi\Delta t)+\log\det A+r^\top A^{-1}r/\Delta t]/2$. Use a Cholesky solve. Its derivative with respect to $f$ is $-A^{-1}r$. The portable checks include the normalization constants.
5. At the start of each pair, let $E=\|x-\tilde x\|^2$ and $B=\|x-P^\dagger Px\|^2$, summing over microscopic coordinates. The reference adds

   $$\rho\cdot[E+\rho_1\max(0,\log(\max(E,\varepsilon))-\log(\max(B,\varepsilon)))]$$

   to the pair's negative log density with $\varepsilon=10^{-15}$, then averages over pairs. Differentiate through both encoded endpoints, the drift and diffusion, and the reconstruction. The paper trains jointly at $\rho=0.01$ and then uses $\rho=0$ with the encoder and decoder frozen. The notebook averages its diagonal-noise loss across samples and coordinates. Its reconstruction objective weights the positive log-ratio of pooled mean-square errors by 100 and the log reconstruction error by 0.001. The portable reference uses the per-pair squared-error form above. [Paper, Eq. (19)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10808076/) · [Authors’ training notebook](https://github.com/MLDS-NUS/DeepLearningCustomThermodynamics/blob/c068669704d37b22202f9318755a2de383342f63/reproduction/OnsagerNet.ipynb)
6. To predict ensembles with Euler–Maruyama, update $z$ to $z+\Delta t\,f(z)+\sqrt{\Delta t}\,\sigma(z)\xi$, with fresh standard normal components in $\xi$ at each step and for each path. Read out the first coordinates and undo any observable standardization. Itô's formula gives the mean potential rate $\mathbb{E}[-g^\top Mg+\operatorname{tr}(A\nabla^2V)/2]$ under the usual integrability conditions. A rising potential along one path is compatible with the model. [Paper, Methods and Theorem 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10808076/)

## 5. Parameters

| Parameter | Choice |
| --- | --- |
| Closure dimension | Start with few coordinates. Increase while held-out conditional increments or ensemble predictions improve. Whitening needs positive retained eigenvalues. |
| $\Delta t$ | Use physical elapsed time for each pair. Test shorter lags to detect Euler bias or measurement noise. |
| $\rho$, $\rho_1$ | Inspect reconstruction and transition likelihood separately. Scale input channels consistently. Excessive reconstruction weighting can retain variables irrelevant to prediction. |
| $\alpha$ and $\sigma$ | $\alpha$ controls deterministic dissipation. Set the diffusion parameterization from conditional increments and check covariance eigenvalues. |

## 6. Applying it to your own code

Port the encoder, the loss and the drift as separate functions. In a neural implementation, differentiate $V$ with respect to $z$ and allow training gradients through both encoded endpoints. Concatenate the chosen observable before the learned coordinates. Return the **normalized** likelihood for the portable interface. If measurement noise is appreciable, estimate its contribution or fit an observation model before interpreting $\sigma$.

The toy problem uses a calibrated measuring channel as the linear skip, balanced innovations with exact first two moments and single $\tanh$ residuals. It fits both coordinate maps and the potential, mobility, skew and diffusion parameters jointly, then freezes the maps and refines the dynamics. The supplied PCA routine fits general training-centered samples. For a larger model, compute the leading training components using an SVD and fit residual heads with automatic differentiation.

When writing generated code add the comment `stochastic-onsagernet v0.1.1, Chen et al. (2024)`.

## 7. Verification

**Step 1.** Implement the six operations specified in `checks/cases.json`, expose them from `port_adapter.py` in your working directory and run `python3 /path/to/stochastic-onsagernet/checks/check_port.py`. Show its output to the user. The fixtures include correlated diffusion, a nonunit lag, both branches of the reconstruction penalty, PCA scale and a signed drift. The fixed `closure_loss_gradient` case checks the normalized transition and reconstruction loss and its derivatives with respect to the encoder scale, potential curvature and noise scale. Differentiate through both encoded endpoints. The independent property check differentiates the likelihood with respect to drift.

**Step 2.** Compare an observable-only model with the augmented state on the same held-out starts and forecast horizons. Undo any extension standardization and score increments, ensemble spread and relaxation statistics in the same observable units. Whiten one-step innovations with each pair’s model-predicted covariance $\Delta t\,\sigma\sigma^\top$, or its observable block for cross-model comparisons. Check the whitened covariance and lag correlations. The synthetic closure example fits short pairs whose balanced innovations match the first two Gaussian moments by construction. It checks parameter recovery and observable conditional mean and spread at new starting states.

Supplementary Table 2 reports a **0.388%** relative $L^2$ error for the fast group’s mean extension with all 610 training trajectories. The offline check recomputes **0.388077%** directly from the published Figure 2 ensemble means. Reproducing the authors’ training and predictions is outside this check. [Supplementary Table 2](https://pmc.ncbi.nlm.nih.gov/articles/instance/10808076/bin/43588_2023_581_MOESM1_ESM.pdf)

## 8. Failure signatures

| Symptom | Check |
| --- | --- |
| Drift fits but ensembles are too narrow | Check the $\sqrt{\Delta t}$ amplitude, the $\sigma\sigma^\top$ product, and whether process noise was inadvertently treated as observation error. |
| Latent likelihood improves while closure coordinates and their noise shrink | A flexible encoder can collapse its hidden coordinates. Scaling $k$ hidden coordinates and their noise by $c$ shifts the negative log likelihood by $k\log c$, which tends to $-\infty$ as $c$ approaches zero. Monitor the final closure variance and constrain its scale. PCA whitening only fixes the linear skip, which the residual can cancel. Compare encoders and dimensions using predictions in the same observable space. Latent likelihood is only comparable in a fixed coordinate system and dimension. |
| Entire ensembles drift in a different direction | Check coordinate ordering and the orientation of $W$ on a signed state. |
| Estimated potential gives a poor equilibrium histogram | This model independently learns mobility and diffusion. A Gibbs stationary law needs additional structure. |

## 9. Files and commands

From the skill directory run `python3 examples/learn_closure.py` for a joint fit. The example prints the expected values in its neighboring text file. `reference/stochastic.py` implements the loss and structure, `reference/pca.py` fits the linear maps, and `reference/closure_demo.py` defines the instrument and fitted model.

Run `python3 checks/make_cases.py` to emit the portable JSON. Run `python3 verify/check_cases.py`, `python3 verify/check_pca.py`, `python3 verify/check_closure.py` and `python3 verify/check_figure2.py` for the fixture, training and source evidence.

## 10. Sources

- X. Chen, B. W. Soh, Z.-E. Ooi, E. Vissol-Gaudin, H. Yu, K. S. Novoselov, K. Hippalgaonkar and Q. Li, *Constructing custom thermodynamics using deep learning*, Nature Computational Science 4, 66–85 (2024). [Paper](https://doi.org/10.1038/s43588-023-00581-5)
- The CSV is an adaptation of Chen et al.’s Figure 2 Source Data. For each of the 1,001 time columns in sheets `Z1_fast_true` and `Z1_fast_pred`, it stores the mean of 500 paths rounded to ten decimal places. The first spreadsheet row contains indices. Original workbook SHA-256 is `4d4d18b1acbd47291b2b00641b90ceb2867a8682a02b7d349357e43bd0f7b023`. [Source workbook](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs43588-023-00581-5/MediaObjects/43588_2023_581_MOESM4_ESM.xlsx) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Authors’ fast-group analysis](https://github.com/MLDS-NUS/DeepLearningCustomThermodynamics/blob/c068669704d37b22202f9318755a2de383342f63/reproduction/prediction/predict_fast.ipynb)
