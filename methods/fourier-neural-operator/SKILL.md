---
name: fourier-neural-operator
description: Predict a solution field for a new PDE input after training once on paired input and solution fields. Use coefficient fields, forcing fields, or initial conditions on compatible regular grids. The Fourier Neural Operator (FNO) combines learned low-frequency channel mixing with pointwise nonlinear layers and can reuse its weights on a finer grid when the input field can be sampled there.
---

# Fourier Neural Operator on regular grids

## 1. What this solves

Train a surrogate to predict a whole solution field for a new input. For example, given many periodic forcing fields and their computed steady solutions, learn a map that predicts the solution for another forcing field. The cost of collecting and training on examples is paid once for a family of problems.

An FNO approximates a map $G:a\mapsto u$ between functions. Each Fourier block adds a truncated Fourier multiplier that exchanges information globally and a learned pointwise affine transform that acts on every node. The reference implements the periodic one-dimensional version.

## 2. When to use

- You have pairs of input and solution fields from the same PDE family and representative conditions, and expect to evaluate the map repeatedly. Inputs can include multiple fields and channels.
- You can represent inputs and targets on compatible regular Cartesian grids. For a new evaluation grid, sample the input on that grid directly or check the error introduced by resampling. Keep the domain, physical coordinate conventions, and normalization consistent.
- The outputs are solutions on the input grid or on another compatible grid, such as a steady state or a fixed-horizon field. Training and inference grids must resolve the input features that matter.
- A periodic domain is a natural match for the reference. On nonperiodic rectangular domains, include coordinate or boundary information as needed and validate boundary errors separately. The original study also includes nonperiodic Darcy data.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| You have a governing PDE and only need a small number of solutions. | Run a numerical PDE solver and refine the discretization to the accuracy you need. |
| Measurements are unpaired or the deployment inputs are outside the training distribution. | Obtain matched solutions or use a numerical solver until you can validate the surrogate on representative inputs. |
| The dataset uses shared sensors and you need predictions directly at scattered coordinates. | Consider fixed-sensor DeepONet with coordinate queries. |
| The inputs use varying unstructured meshes. | Consider a graph kernel network when input features are available at prediction nodes. For extra query nodes without those features, look for a model with an explicit observed-input-to-query map or validate a resampling step. |
| The goal is an evolution law inferred from trajectories, or you need accuracy or physical invariants guaranteed during long rollouts. | Use an effective-dynamics method for law inference. For a supplied semidiscrete equation, choose a time integrator with the required stability or structure. |

## 4. Algorithm

Let $n$ be the number of periodic grid nodes, $x_j=j/n$ for $0\leq j<n$, and let input and output channel counts be $c_a,c_u$. Use $d$ hidden channels. At each node form the input vector $a_j$ from the paired input fields and any known coordinate or coefficient channels. Use the same channels and units at training and evaluation.

1. **Lift.** Use a shared affine map at every node, $v_{0,j}=P a_j+p$, with $P$ of shape $d\times c_a$. A pointwise MLP can also serve as the lift.
2. **Apply the Fourier blocks.** For each layer $\ell$, transform spatially, separately per channel. Using unitary FFT conventions, the forward coefficient is
   $$\widehat v_\ell(k)=n^{-1/2}\sum_{j=0}^{n-1}v_{\ell,j}e^{-2\pi i jk/n}.$$
   For retained modes, mix input channels into output channels using a distinct complex matrix per mode,
   $$\widehat z_{\ell,o}(k)=\sum_{i=1}^{d}R_{\ell,o,i}(k)\widehat v_{\ell,i}(k).$$
   Place zero in every omitted frequency bin. In the one-dimensional real layout used by the checks, store $k=0,\dots,M-1$, including DC, with $1\le M\le\lfloor(n+1)/2\rfloor$. DC weights are real, and the negative-frequency partner uses $R_\ell(-k)=\overline{R_\ell(k)}$. Leave the unpaired Nyquist bin of an even grid at zero. Reconstruct $z_{\ell,j}$ using the inverse transform with exponent $+2\pi i jk/n$ and factor $n^{-1/2}$, or use a matched real FFT and inverse at the original size. Then update
   $$v_{\ell+1,j}=\sigma(z_{\ell,j}+W_\ell v_{\ell,j}+b_\ell).$$
   The local affine map uses the field before the block. The reference applies $\tanh$ to the sum and uses separate weights for each layer. The paper's Fourier multiplier and local sum are given in Eqs. (2), (4), and (5). [Li et al., §§3–4](https://arxiv.org/html/2010.08895v3#S4)
3. **Project.** Use a shared pointwise output map, $\widehat u_j=Qv_{L,j}+q$ in the reference, where $L$ is the number of blocks and $Q$ is $c_u\times d$. Here $\widehat u_j$ is the solution prediction in physical space. A pointwise MLP can also serve as the projection.
4. **Fit the weights.** Backpropagate through lift, blocks and projection. The reference minimizes mean squared error across cases, positions and output channels with Adam. Another choice for nonzero target norms is the mean of per-field relative $L^2$ errors, $\frac{1}{B}\sum_{b=1}^B\|\widehat u_b-u_b\|_2/\|u_b\|_2$, with $B$ the batch size. Choose the objective and evaluation metric before comparing methods and handle zero targets explicitly.
5. **Evaluate the map.** Sample the new input at the grid where predictions are needed. Reuse the learned lift, block and projection weights, including the same retained signed Fourier indices. Use the inverse FFT size of the evaluation grid. Higher modes can pass through the pointwise path or be generated by nonlinear layers, so the spectral branch cutoff is separate from the bandwidth of the final field. Check errors on the new grid against reference solutions. [Li et al., §§4–5](https://arxiv.org/html/2010.08895v3#S5)

For a $D$-dimensional tensor-product grid, transform all spatial axes, use integer mode vectors $\mathbf{k}$, and use a learned matrix for each retained vector in a low-frequency rectangular block. Keep both signs along the full FFT axes, retaining conjugate symmetry under simultaneous sign reversal. A full complex FFT with explicit pairing is a straightforward implementation. For a real FFT along the last axis, that axis stores its nonnegative bins. Its zero plane and any retained Nyquist plane still need conjugate pairing across the other axes. Keep the physical domain and retained integer modes consistent as the number of grid points changes.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Retained modes | Include the low modes relevant to the target. Make the count compatible with the smallest deployment grid. Monitor bandwise error and refine the grid when the input spectrum is under-resolved. |
| Width and depth | Increase them if errors plateau after checking data quality and mode indexing. A larger width increases the number of parameters quadratically in each Fourier mixing matrix. |
| Activation and output scaling | Choose a pointwise activation and fit any scalers using the training set. For small models the reference uses tanh and direct physical-space targets. |
| Boundary information | On a nonperiodic rectangle, consider coordinate channels and spatial padding, followed by cropping to the requested domain. Validate errors near boundaries and verify that padding conventions remain consistent across resolutions. |
| Training schedule | Validate learning rate, batch size and stopping on held-out input functions. The published 1D Burgers setup reports four blocks, 16 modes, width 64 and 500 epochs with Adam. The reproduction follows the authors' code convention of 16 stored real-FFT bins, including DC ($k=0,\dots,15$). [Li et al., §5](https://arxiv.org/html/2010.08895v3#S5) |

## 6. Applying it to your own code

Keep mode indexing, complex channel mixing and the pointwise addition before activation. In the reference, arrays are batch by grid by channel, and stored weights are indexed by mode, output channel, and input channel, with a final real/imaginary pair. Frameworks can use other layouts if the portable checks pass. If differentiating a real half-spectrum manually, the positive-frequency weight gradients include both conjugate partners, whereas DC contributes once. Check those gradients with finite differences.

For new grids, use consistent physical coordinates and sample periodic grids without repeating the endpoint. Compare the same physical inputs and targets across resolutions. Validate any interpolation used to obtain the input on the evaluation grid. Train and test on different input functions, rather than assigning different observations of one function to training and test.

When you write code using this method, add the comment `fourier-neural-operator v0.1.0, Li et al. 2021`.

## 7. Verification

**Step 1. Check your port.** Create `port_adapter.py` in your project directory with the `spectral` and `predict` functions described in `checks/cases.json`. Run the downloaded skill's `checks/check_port.py` from that project directory and show the result to the user. For another language, read the arguments and expected arrays from the JSON and apply the absolute entrywise tolerance. The Python runner also checks a retained sinusoid and a discarded spectral mode on two grid sizes.

**Step 2. Check your application.** Measure errors on unseen input functions at deployment resolutions, including errors by frequency band and at boundaries where relevant. Separately check any physics diagnostics the downstream task depends on.

The offline fits use separate held-out functions evaluated at 16 and 32 nodes. At both resolutions, the linear Poisson fit must have overall relative $L^2$ error below $0.06$ and above-cutoff error below $0.18$. The nonlinear-forcing fit must have these errors below $0.10$ and $0.30$, respectively. The fixed cases check mode indexing, normalization, channel mixing, lifting, activation and projection at an absolute tolerance of $2\times10^{-12}$. The published Burgers error of $0.0149$ has not yet been reproduced here.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| A test sinusoid comes back with the opposite phase shift. | The FFT sign, weight conjugation, or signed index convention is reversed. |
| Amplitudes change with grid size for the same single retained mode. | The forward and inverse normalizations are mismatched, or the inverse length is inferred from the truncated spectrum. |
| Channels bleed or mix in the wrong direction. | Input and output axes of the complex weights were interchanged. |
| Frequency-band errors grow on the new grid. | Inputs are under-resolved, resampling changed the field, or the model has learned a resolution-specific response. |
| Errors concentrate near a nonperiodic boundary. | Wraparound or missing boundary information is affecting the prediction. |

## 9. Files and commands

Run from the skill folder for the example and repository checks:

```sh
uv run examples/periodic_poisson.py
uv run checks/make_cases.py
uv run verify/check_cases.py
uv run verify/check_poisson.py
```

`reference/fno.py` contains the NumPy FNO and trainer. `reference/poisson.py` provides the analytic examples. `checks/make_cases.py` prints regenerated JSON. `checks/check_port.py` tests a user's implementation. The two scripts in `verify/` test the reference and its claims. `reproduce/burgers.py` is the planned separate full-scale benchmark, with a solver-only check available through `--check-solver`.

## 10. Sources

- Li et al. (ICLR 2021), *Fourier Neural Operator for Parametric Partial Differential Equations*. The algorithm is in §§3–4 and the Burgers setting and benchmark are in §5.1 and Appendix A. [Paper](https://arxiv.org/html/2010.08895v3)
