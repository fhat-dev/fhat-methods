---
name: richardson-extrapolation
description: "Estimate discretization error and improve a computed value by combining results at finer resolutions. Use Richardson extrapolation for the same observable on two grids when the leading order is known, or three grids at a common refinement ratio to estimate that order. The error must shrink predictably as a power of the spacing."
---

# Richardson extrapolation

## 1. What this solves

You have values from simulations, quadrature or another numerical calculation at different resolutions. Richardson extrapolation estimates how far the fine result is from the continuum limit and gives an improved value by cancelling the leading discretization error.

This skill takes scalar approximations to the same quantity $A$, with a leading error model $A(h)=A+Ch^p+O(h^q)$, $q>p>0$. The spacing $h$ represents the parameter you actually refine. The method estimates the discretization error under this model.

## 2. When to use

- The model, observable, initial or boundary data, and reporting time or location are the same on each grid.
- The computations are in a range where the leading power dominates. Refinement differences are resolved above roundoff, iteration tolerances, interpolation error and sampling noise.
- You have at least two resolutions with a known leading order, or at least three with a common refinement ratio to estimate it. A fourth level can test whether the fitted order is stable.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Only one result is available | An embedded or problem-specific a posteriori estimator, if the solver provides one. |
| Differences oscillate, grow, or change erratically | Inspect the discretization, refine into an asymptotic regime if feasible, or report the observed resolution sensitivity. |
| Singularities, shocks or other nonsmooth solutions change the error expansion | Measure the order where the differences settle. Fractional powers or terms such as $h^p\log h$ can invalidate extrapolation with the nominal order. |
| Comparing adaptive runs by tightening the solver tolerance | Check convergence against a tighter reference. Use comparable fixed grids if you want a spacing-based extrapolation. |
| Long-time trajectories of a chaotic system separate under refinement | Compare observables with demonstrated convergence, such as statistics with sampling uncertainty estimated separately. |
| Roundoff, iterative errors or sampling dominate | Resolve these error sources or choose coarser grids where the differences are measurable. |
| You need local step control within a nonstiff ODE run | `dormand-prince-rk45`. |
| You need a map of local error or a statistical interval | Use a spatial estimator or a statistical uncertainty method suited to the data. |

## 4. Algorithm

**Known order.** Let $A_c=A(h_c)$, $A_f=A(h_f)$ and $r=h_c/h_f>1$. In the leading model, $A_c-A_f\approx C h_f^p(r^p-1)$. Solve for the error of the fine value and subtract it:

$$
\widehat e_f=\frac{A_c-A_f}{r^p-1},\qquad
A_{\rm ext}=A_f-\widehat e_f.
$$

The sign convention is **computed minus exact**. The correction applied to $A_f$ is $-\widehat e_f$. If the fine result is too high, the estimated signed error is positive and the correction lowers it. For a fixed $r$, the extrapolated error is $O(h_f^q)$ when the known leading term is cancelled. The formula gives an asymptotic estimate of the fine grid's error and supplies no guaranteed upper bound. This skill cancels one leading power. Estimating the remaining error or cancelling another power requires more information about the expansion and additional refinement.

**Unknown order.** For three levels $h_c>h_m>h_f$ with $h_c/h_m=h_m/h_f=r$, put $d_0=A_c-A_m$ and $d_1=A_m-A_f$. In the pure leading model their ratio is $r^p$, so use

$$
p_{\rm obs}=\frac{\log(|d_0|/|d_1|)}{\log r}.
$$

Require both gaps to have the same sign and $0<|d_1|<|d_0|$. Three observations fit the leading model without any spare data to test it. Use the next finer triplet to check $p_{\rm obs}$ when practical. If a known theoretical order disagrees materially, investigate before extrapolating. When the order is unknown and stable under refinement, use it with the two finest values.

### Worked example

At spacings $h,h/2,h/4$, values of $2.048,2.012,2.003$ give $d_0/d_1=4$ and $p_{\rm obs}=2$. The signed fine error is $(2.012-2.003)/(4-1)=+0.003$. Subtract it from $2.003$ to obtain $2.000$.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Refinement ratio $r$ | Use the actual coarse-to-fine spacing ratio. Two is convenient. A ratio close to one amplifies noise. The two-grid formula accepts any $r>1$ and the three-grid order estimate uses a common ratio. |
| Leading exponent $p$ | Use a known order corroborated by refinement if available. A spacing sequence can give a fractional observed order. |
| Resolution range | Choose levels where successive differences are well resolved and the order agrees across triplets. Keep unrelated tolerances tight enough to expose the studied discretization error. |

## 6. Applying it to your own code

- Label each estimate with its physical spacing. Compare the same scalar observable, using the same final time, physical coordinate or integral domain. For vector outputs with a known order, apply the formula componentwise. An observed order of one component need not describe the others.
- Pass values from coarse to fine. For ratios close to one, `expm1(p*log(r))` can reduce cancellation in the denominator. The gaps between the computed values may still be poorly resolved. Report both the extrapolated result and the estimated signed error of the original fine result.
- For whole-trajectory refinement, use the global order for the quantity at a common time. A single local-error order or an adaptive tolerance setting is a different quantity.
- Add the comment `richardson-extrapolation v0.2.0, Richardson (1911), Richardson & Gaunt (1927)` when writing code using this method.

## 7. Verification

**Step 1. Check your implementation.** Keep `checks/check_port.py` beside `checks/cases.json`. Expose `extrapolate(coarse, fine, ratio, order) -> (improved, signed_error)` and `observed_order(coarse, middle, fine, ratio) -> p` in `port_adapter.py`. Run `python <skill>/checks/check_port.py` from the working directory containing `port_adapter.py` and show the output. The fixed cases cover both signs, fractional orders, ratios other than two, and invalid triplets. Other languages can read the explicit inputs and expected outputs in `cases.json`.

**Step 2. Check your problem.** Tabulate the raw results, successive differences and observed order across grid levels. Compare a finer run against the extrapolated estimate if the decision depends on its accuracy. With a known exact value on a calibration problem, check that the signed estimate approaches the actual fine error and that the extrapolated error decreases faster. For smooth trapezoid quadrature, the leading error is quadratic and the next term is quartic, so one cancellation raises order from two to four.

For spatial grid studies, the fine-grid Grid Convergence Index reports
$\mathrm{GCI}_f = F_s|\widehat e_f|/|A_f|$ as a fraction, or 100 times that value as a percentage. Use $F_s=1.25$ for a study with at least three grids and checked asymptotic behaviour, or $F_s=3$ for a two-grid study with a justified order. If the fine value is close to zero, report the scaled error $F_s|\widehat e_f|$ in the original units. The safety factor widens an estimate and does not establish a bound.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Extrapolated result moves against the numerical trend | Coarse and fine values may have been swapped, or the correction sign reversed. |
| Successive gaps have opposite signs or fail to decrease | The one-power model is inadequate on these grids. |
| Successive values are equal to working precision | The observed order is indeterminate. The spacing may be too small to see a difference. |
| Large change in the fitted order between adjacent triplets | A higher-order term, an unresolved feature or noise may be controlling the gaps. |
| Fine value changes after tightening the linear or nonlinear solver tolerance | Remove that solver error before interpreting the grid difference. |

## 9. Files and commands

Run with Python 3.11+ and uv from the skill directory. All scripts use the standard library.

```sh
uv run examples/trapezoid.py
uv run verify/check_method.py
uv run verify/check_negative.py
uv run verify/check_cases.py
```

- `reference/richardson.py` implements the two-grid correction and the three-grid order estimate.
- `examples/trapezoid.expected.txt` records the observed order and signed error for an integral with a known exact value.
- `checks/` checks your implementation. Regenerate fixtures with `uv run checks/make_cases.py > checks/cases.json`.
- `verify/` tests power cancellation, measured order, signed error, a pre-asymptotic failure and nine broken ports.

## 10. Sources

- Richardson introduced the deferred approach for finite-difference results. Richardson and Gaunt give the later detailed treatment. [Richardson (1911)](https://doi.org/10.1098/rsta.1911.0009) · [Richardson & Gaunt (1927)](https://doi.org/10.1098/rsta.1927.0008)
- Hairer, Nørsett and Wanner give the global error expansion for smooth one-step methods in section II.8, Theorem 8.1 (p. 217). Section II.4, Theorem 4.1 (pp. 164–165), covers local step doubling. The formulas above follow by eliminating $C$ and taking the ratio of gaps in the fixed-grid leading-power model. [Solving Ordinary Differential Equations I, 2nd ed. (1993), chapter II](https://doi.org/10.1007/978-3-540-78862-1_2)
- Roache introduces the Grid Convergence Index for reporting a grid refinement study. [Roache (1994)](https://doi.org/10.1115/1.2910291)
