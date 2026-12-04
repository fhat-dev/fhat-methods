---
name: nmfk-xrd-phase-mapping
description: "Extract recurring phase patterns and their intensity contributions from related powder XRD measurements. Use NMFk when many composition, spatial, temperature, or process-series patterns share a small set of additive components; repeated NMF and equal-size clustering assess component stability, and cross-correlation identifies small peak-shifted copies."
---

# NMFk XRD phase mapping

## 1. What this solves

This method decomposes a collection of related nonnegative XRD intensity patterns into a small number of recurring basis patterns and their sample-by-sample contributions. It is useful for high-throughput composition or spatial libraries where phases recur across many measurements and the component patterns are not known in advance.

NMFk extends nonnegative matrix factorization (NMF) by repeating the factorization from different initial guesses, clustering the recovered basis vectors to measure their stability, and comparing that stability with reconstruction error to choose a plausible number of components. A second cross-correlation step detects basis patterns that differ mainly by a small peak shift and therefore may represent the same crystal structure with a changed lattice parameter.

## 2. When to use

- You have many related XRD patterns sampled on the same 2θ or q grid.
- Intensities are nonnegative after preprocessing.
- The data are reasonably modeled as additive mixtures of a small number of recurring basis patterns.
- You want to discover recurring patterns before assigning phase names. If you have reference patterns, use them to identify the extracted bases afterward.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Only one or a few unrelated patterns are available | A validated reference-library/full-pattern search-match workflow if references exist; otherwise indexing or structure solution. |
| Patterns are not on a common grid | Regrid them first with a validated interpolation procedure. |
| Negative values from background subtraction dominate | Revisit preprocessing; NMF requires nonnegative data. |
| Systematic shifts or broadening need to be modeled during decomposition | Use a shift-aware factorization or a model that represents the relevant broadening explicitly. |
| You need a named crystal structure for each basis | Match or refine the extracted basis patterns against crystallographic references after NMFk. |
| Physical constraints such as the Gibbs phase rule must be enforced during decomposition | Use a constrained phase-mapping method; the Stanev et al. NMFk workflow does not enforce those constraints directly. |

## 4. Algorithm

Let N related XRD patterns, each sampled at M common angle or q bins, be rows of an N × M nonnegative matrix X. Transpose to V = Xᵀ so each measured pattern is one column. For a trial component count k, find nonnegative matrices W and H such that

V ≈ WH,

where W has shape M × k and its columns are basis diffraction patterns, while H has shape k × N and gives their contributions to each measured pattern.

Stanev et al. describe their NMF protocol as based on SigProfiler. Their workflow used KL-divergence multiplicative updates or block coordinate descent for a Frobenius objective. The small reference implementation in this skill instead uses the Frobenius Lee–Seung multiplicative updates as a **portable specification convention**, not as an attribution to the Stanev implementation:

minimize ½‖V − WH‖²_F,

H ← H ⊙ (WᵀV) / (WᵀWH + ε),

W ← W ⊙ (VHᵀ) / (WHHᵀ + ε).

Here ⊙ and the division are elementwise. The H update is completed before the W update. The reference uses ε = 10⁻¹⁵ and initializes each entry of W and H as 0.1 plus an independent uniform draw on [0, 1). At initialization and after each full update, divide every positive-sum column W[:,j] by its sum and multiply row H[j,:] by that sum. This fixes the W/H scaling and preserves WH.

For one trial k:

1. Run NMF P times from different positive initial guesses. Stanev et al. give P = 100 as an example; use fewer only for a quick diagnostic.
2. Collect the k normalized basis columns from every run.
3. Cluster them into exactly k clusters, with the constraint that each NMF run contributes exactly one basis vector to every cluster. This equal-size constraint is essential: each run contains one estimate of each latent component.
4. The paper uses cosine distance to compare patterns during its custom clustering. The portable implementation also uses cosine distance when computing the silhouette score; that silhouette-distance choice is a convention of this skill.
5. For each basis, compute a as its mean distance to the other bases in its cluster and b as the smallest mean distance to any other cluster. Its silhouette is (b − a) / max(a, b), or zero if both distances vanish. Average over all bases. Values near one indicate reproducible components. The reference uses 1 as a placeholder for k = 1, where there is no other cluster for comparison.
6. Compute the relative reconstruction error for each run,
   R = ‖V − WH‖_F / ‖V‖_F,
   and summarize it, for example by the median.
7. Repeat for plausible k values. Choose a k where reconstruction error is acceptably low or has reached a plateau and silhouette remains high. The XRD paper describes this as a joint criterion rather than prescribing one universal numerical threshold; inspect both curves instead of inventing a single score.
8. Use the cluster centroids as robust basis-pattern estimates. Refit nonnegative abundances to those bases if production-quality H values are required.

The portable reference starts one cluster per basis in the first run. For each later run, compute the centroid of each existing cluster as the elementwise mean. Find the one-to-one assignment of the new bases to those centroids that minimizes their summed cosine distance, 1 − (u · v) / (‖u‖₂‖v‖₂). The reference uses distance 1 if either vector is zero and takes the first minimum in lexicographic order of basis indices. Append the assigned bases before processing the next run. A linear assignment solver can compute the same minimum at larger k. The portable cases and reference code specify the output layout and numerical conventions.

### Peak-shift recognition

NMFk uses fixed bases during factorization, so a shifting phase can appear as several recovered bases. To flag shifted copies afterward, compute correlations for each pair of bases a and b over the allowed integer shifts. In the portable convention, a positive shift s compares a[i] with b[i+s], so positive s means the peaks of b lie at higher grid indices than those of a.

For each allowed shift, center both overlapping slices by their own means. Compute their Pearson correlation as the dot product of the centered slices divided by the product of their Euclidean norms, using zero for a constant slice. Retain the highest correlation, breaking ties by the smallest absolute shift and then the smaller signed shift. Stanev et al. classify two bases as shifted versions of the same structure only when the maximizing shift is physically small and the correlation is high. For high-quality data they use a Pearson threshold of 0.97; for noisier data they discuss relaxing it toward 0.90 together with a requirement that the two patterns have the same number of peaks above the noise level. For Cu Kα data they describe about 1° in 2θ as a representative upper scale for the small shifts associated with lattice changes.

Do not merge patterns solely because correlation is high: the allowed shift must be physically consistent with the expected lattice variation, and large shifts can indicate a different structure.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| Candidate k range | Cover plausible component counts but keep k well below the number of patterns unless there is a strong reason otherwise. |
| Number of NMF runs P | Stanev et al. use many restarts and give P = 100 as an example. Increase P until silhouette and centroids are stable. |
| NMF iterations | Run until reconstruction error changes negligibly or use a fixed budget verified to converge on the dataset. |
| Rank choice | Inspect reconstruction error together with silhouette. Underfitting has high error; overfitting tends to reduce cluster stability. |
| Maximum shift | Convert the physically plausible lattice change to bins on the actual 2θ or q grid. |
| Correlation threshold | 0.97 for clean patterns is the paper's stated value; noisier data may need a lower threshold plus a peak-count check. |

## 6. Applying it to your own code

- Put all patterns on one common grid and preserve the same bin ordering for every sample.
- Remove obvious backgrounds only if the procedure does not create substantial negative intensity. Clip tiny numerical negatives caused only by rounding, not real baseline errors.
- Scale patterns consistently so the entries of H retain their interpretation as intensity contributions. Quantitative phase fractions require a separate calibrated workflow.
- Run several k values and keep both the reconstruction-error and silhouette curves with the result.
- Inspect basis patterns and H maps for isolated noise components, implausible discontinuities, and violations of known phase behavior.
- The paper does not make the final crystallographic assignment automatic: match extracted bases to reference structures separately.
- When you write code using this method, add the comment `nmfk-xrd-phase-mapping v0.1.0, Stanev et al. 2018`.

## 7. Verification

**Step 1: check your implementation against this skill.** Put a `port_adapter.py` in your working directory exposing `multiplicative_step(V, W, H)`, `relative_reconstruction_error(V, W, H)`, `equal_size_cluster(run_bases)`, `silhouette_score(clusters)`, and `best_shift_correlation(a, b, max_shift)`. V is bins × patterns, W is bins × components, H is components × patterns, and matrices/vectors are nested real lists. `run_bases` is runs × components × bins. Run `python <skill>/checks/check_port.py` and show the output. The fixed cases test the Lee–Seung convention, exact reconstruction error, one-per-run clustering constraint, cosine-silhouette value, and shift-sign convention.

**Step 2: check the method on your own problem.** Plot reconstruction error and silhouette against k. Re-run the selected k with more restarts and confirm that the same basis patterns recur. Reconstruct representative measured patterns and inspect residuals. For every merged shifted-basis pair, report the maximizing shift in physical units and its Pearson correlation. Check whether the resulting abundance map respects known chemistry and phase continuity; the method itself does not enforce the Gibbs phase rule or connectivity.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Reconstruction error stays large for all k | Background, missing components, nonlinear shifts/broadening, or insufficient k range. |
| Error is small but silhouette collapses as k grows | Overfitting: extra components are not reproducible across initializations. |
| A cluster receives two bases from one restart and none from another | The equal-size clustering constraint was not enforced. |
| One basis is broad low-amplitude noise | Background/noise is being modeled as a component. |
| Similar bases differ by a small systematic translation | Same structure may be represented multiple times because of lattice-driven peak shifts; apply the correlation step. |
| High correlation occurs only at a large shift | Do not merge automatically; the patterns may represent different structures. |
| Abundance maps violate obvious phase continuity or chemistry | NMF found a mathematically good but physically implausible local solution or the additive model is inadequate. |

## 9. Files and commands

Run from the method directory with Python 3.11+.

- `python examples/shift_detection.py` demonstrates the shift-sign convention and high-correlation detection.
- `python checks/check_port.py` checks component-level behavior in a user's `port_adapter.py`.
- `python verify/check_method.py` verifies repeated NMF on a fixed synthetic mixture, equal-size clustering, silhouette stability, and the peak-shift detector.
- `python verify/check_cases.py` confirms the stored portable cases regenerate from the reference and catch several broken implementations.
- `reference/nmfk.py` contains the standalone pure-Python reference implementation.

The reference is intentionally small and CPU-only. It is for specification and verification, not for large production XRD libraries.

## 10. Sources

- Stanev et al. define the XRD workflow: repeated NMF, equal-size clustering, stability plus reconstruction error for component-count selection, and cross-correlation for peak-shifted bases. They identify SigProfiler MATLAB source as the basis of their NMF protocol. https://doi.org/10.1038/s41524-018-0099-2
- Lee and Seung give multiplicative-update algorithms for NMF; this skill uses their Frobenius update as a portable convention rather than claiming it was the update used in the Stanev XRD implementation. https://proceedings.neurips.cc/paper/2000/hash/f9d1152547c0bde01830b7e8bd60024c-Abstract.html
- SigProfiler MATLAB source linked by Stanev et al.: https://www.mathworks.com/matlabcentral/fileexchange/38724-sigprofiler
