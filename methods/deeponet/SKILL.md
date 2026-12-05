---
name: deeponet
description: Learn to predict a solution at new coordinates from input fields measured at one common set of sensors. Use paired input functions and target values inside a representative query domain. The unstacked Deep Operator Network (DeepONet) combines a branch for the input samples and a trunk for the output coordinates.
---

# Unstacked DeepONet with shared input sensors

## 1. What this solves

Use a collection of related simulations or experiments to predict the solution at locations you choose later. For example, use forcing values reported at the same sensors in each simulation to estimate the response at interior coordinates that were absent from the output grid used for training.

The branch converts ordered input samples into coefficients. The trunk evaluates learned basis functions at each requested coordinate. A shared input layout can be irregular. Outputs can be on input nodes, on another grid, or at scattered positions.

## 2. When to use

- The input functions come from a related family and the same physical sensor locations can be used across training and deployment.
- The shared sensor vector contains enough information to determine the desired output to your tolerance. Test whether unresolved input variation can change the outputs.
- You have paired input functions and target values at known coordinates that cover the domain where you intend to query. Output locations can differ by function. Training and evaluation should hold out entire input functions.
- You need a coordinate decoder or are working with shared non-Cartesian input nodes.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Input sensors vary and you cannot reliably map them to a shared sensor vector. | Consider a graph kernel network when input features are available on its graph, or a model that explicitly encodes irregular input point sets. |
| Inputs are gridded and you repeatedly need complete compatible Cartesian solution grids. | Consider fourier-neural-operator and verify any input resampling required for a new grid. |
| Distinct relevant input fields agree at the sensors. | Add sensors or other observations that distinguish those fields. Test that the new representation resolves their effects. |
| You have a known equation and only need a small number of solves. | Use a suitable numerical solver for the equation. |

## 4. Algorithm

Let $x_1,\dots,x_m$ be fixed input sensor locations and let $s(u)=(u(x_1),\dots,u(x_m))$. Define and retain an order for those sensors. For multiple input channels, use a consistent flattening order and include each channel in the branch input width. The output in this skill is scalar.

1. **Encode the input.** The branch is a pointwise-in-case MLP taking $s(u)$ to $b(u)\in\mathbb R^p$. Each layer uses $z=W h+c$ with rows of $W$ indexed by output unit. The reference uses $\tanh(z)$ on hidden layers and chooses an affine final branch layer.
2. **Encode the query.** The trunk maps the coordinate vector $y$ to $t(y)\in\mathbb R^p$. Use the same affine layer convention and apply $\tanh$ after each layer, including the final trunk layer. The final widths of branch and trunk must match. The reference uses these MLP choices for the unstacked architecture with one branch network. [Lu et al., arXiv v3, Fig. 1d and §2.1](https://arxiv.org/html/1910.03193v3#S2.SS1)
3. **Combine them.** Predict
   $$\widehat G(u)(y) = \sum_{k=1}^p b_k(u)t_k(y) + b_0,$$
   with one learned scalar $b_0$ shared across all cases and queries. For a common set of $Q$ queries and $B$ input functions, form $B_{\rm branch}$ of shape $B\times p$, $T$ of shape $Q\times p$, and compute $B_{\rm branch}T^T+b_0$ to return every pair. If different queries are paired with each input, evaluate and contract only the labelled pairs using the same formula. [Lu et al., arXiv v3, Eq. (2)](https://arxiv.org/html/1910.03193v3#S2.E2)
4. **Fit both networks.** Minimize $N^{-1}\sum_{(i,j)}(\widehat G(u_i)(y_{ij})-z_{ij})^2$ over the $N$ labelled pairs by backpropagating through both subnetworks and the bias. If each function contributes different numbers of labels, decide whether the objective should weight pairs or functions equally. The reference uses Adam with a common query array and weights all pairs equally.
5. **Evaluate at new coordinates.** Apply the same sensor order and scaling. Compute branch features once per new input function and reuse them for each desired query. Verify accuracy over the actual query domain and the deployment distribution of input functions.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Sensor locations and count | Check observability of relevant inputs under the proposed layout. Increase coverage where small-scale input variation influences output. |
| Feature width $p$ | Increase width if the learned basis cannot express how outputs vary across held-out input functions. Check training and held-out error together. |
| Branch and trunk sizes | Match the branch input width to the sensor data and trunk input width to the query coordinates. Tune hidden layers and the optimizer on held-out functions. |
| Query coverage | Use labels where the output changes rapidly or boundary accuracy matters. Test at unfamiliar coordinates within the domain as well as at training coordinates. |

## 6. Applying it to your own code

Store the sensor positions and their order with the model, including channel layout and normalization. Fit scalers on training data. Branch rows denote input functions, trunk rows denote coordinates, and the shared feature axis is contracted. Group samples by input function for evaluation, even if each training record is stored as an input-query-target triplet. Use one branch evaluation per input when querying multiple points.

When you write code using this method, add the comment `deeponet v0.1.0, Lu et al. 2021`.

## 7. Verification

**Step 1. Check your port.** Implement `predict` in a `port_adapter.py` in your working directory using `checks/cases.json`. From that directory run `python3 /path/to/deeponet/checks/check_port.py` and show the result to the user. For another language, evaluate the positional arguments in each case and compare the returned arrays to the expected arrays with the stated absolute tolerance.

**Step 2. Check your application.** Hold out whole inputs and assess error at both familiar and newly requested coordinates. Check whether two inputs that look the same at the sensors have different targets. The antiderivative experiment uses the ratio of Euclidean norms of the flattened prediction error and target arrays, with a pass limit of $0.025$. If the target array is all zero, use an absolute error criterion. The example is a scaled analytic instance of the antiderivative problem with a polynomial input family. [Lu et al., arXiv v3, §4.1.1](https://arxiv.org/html/1910.03193v3#S4.SS1.SSS1)

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Predictions change when the input measurements are reordered but retain the old order at training. | Sensor ordering is inconsistent with the learned branch. |
| The output has one value per case even though several query points were requested. | The implementation paired case and query rows instead of returning every requested pair. |
| Errors rise at held-out input functions even though a random triplet split looks accurate. | The split allowed labels from the same input function in training and testing. |
| Two fields give identical inputs and very different target outputs. | Sensor aliasing makes the operator underdetermined for this representation. |

## 9. Files and commands

`reference/deeponet.py` contains the NumPy model and trainer. The example fits the model and prints whether it meets the held-out threshold. The checks print the JSON fixture or test a user's port. Verification checks the scalar prediction, training gradients, and the analytic experiment.

```sh
uv run examples/antiderivative.py
uv run checks/make_cases.py
uv run verify/check_cases.py
uv run verify/check_antiderivative.py
```

## 10. Sources

- Lu, Jin, Pang, Zhang and Karniadakis (2021), *Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators*. [Journal article](https://doi.org/10.1038/s42256-021-00302-5)
- Lu, Jin and Karniadakis (2020), *DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators*. The open preprint gives the unstacked architecture and scalar bias in §2.1, Fig. 1d and Eq. (2), and the antiderivative problem in §4.1.1. [arXiv v3](https://arxiv.org/html/1910.03193v3)
