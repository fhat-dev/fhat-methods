---
name: hanawalt-xrd-search-match
description: "Identify known crystalline phases from a powder XRD peak list by matching strong d-spacings against a reference library, then confirming candidates with additional lines. Use this Hanawalt-style search-match method when peak positions are calibrated, a suitable reference database is available, and transparent phase-by-phase identification is preferred."
---

# Hanawalt XRD search-match

## 1. What this solves

This method identifies a known crystalline phase by comparing the strongest peaks of an experimental powder X-ray diffraction pattern with reference peak lists. It is a qualitative identification method: the output is a ranked set of candidate phases, not a refined structure or quantitative phase fraction.

The historical Hanawalt search uses the strongest lines to enter a structured reference index, then confirms a candidate against more of its diffraction lines. Modern computer implementations retain the same search-match logic while using numerical windows and figures of merit.

## 2. When to use

- The unknown has been reduced to a peak list of d-spacings and relative intensities.
- Peak positions are calibrated well enough that a physically justified match window can be assigned.
- A reference library is expected to contain the phase or phases present.
- You need a transparent, low-cost first-pass phase identification.
- For a mixture, you can identify one phase, account for its lines, and repeat on the residual peaks.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| No reference phase is expected to contain the answer | Powder indexing and structure solution, or another discovery method. |
| Hundreds of related patterns must be decomposed without candidate phases | nmfk-xrd-phase-mapping. |
| Severe peak overlap makes a reliable peak list impossible | Whole-pattern fitting or Rietveld-style refinement with plausible structures. |
| Preferred orientation changes the strongest intensities drastically | Use line permutations, chemistry filters, a less intensity-sensitive search, or full-pattern matching. |
| You need quantitative phase fractions | Quantitative whole-pattern refinement or a validated quantitative phase-analysis method. |
| Large uncorrected zero shift or wavelength mismatch is present | Calibrate or convert the pattern before search-match. |

## 4. Algorithm

Represent each pattern as pairs (d, I), with d in the same length unit for experiment and references and I a nonnegative relative intensity. Sort each reference pattern by decreasing intensity.

**Search stage.** The original Hanawalt index is driven by the strongest lines. Use the three strongest reference lines as the portable search gate. A candidate survives only if every one of those lines has an experimental peak inside its allowed d-spacing window. Historical printed indices used permutations of strong lines to reduce sensitivity to preferred orientation; a computerized implementation can likewise try alternative strong-line orderings when intensities are unreliable.

**Match stage.** Confirm the surviving candidate using up to its eight strongest reference lines. For each reference line i, find the nearest experimental d-spacing and let delta_i be the absolute difference. With a scalar match window w in the same d units, the portable reference score is

GOM = 1000 * sum_i [max(0, 1 - delta_i / w)]^2.

An exact eight-line match scores 8000. This is the unweighted goodness-of-match form described for computer-aided Hanawalt search/indexing by Faber, Weth and Jenkins. A line outside the window contributes zero. The three-line search gate is applied before the GOM is reported.

For real instruments, a constant angular uncertainty should not blindly be treated as a constant d uncertainty. From Bragg's law, a small angular uncertainty gives approximately

|Delta d| = d * |cot(theta)| * |Delta theta|,

with theta and Delta theta in radians. If the instrument uncertainty varies strongly across the pattern, use per-line windows in production software. The portable cases use one scalar d window so implementations in different languages have an unambiguous interface.

**Ranking.** Compute GOM for every reference entry and sort by decreasing score. Treat the score as a ranking aid, not a posterior probability. Check the full observed pattern, chemistry, and unmatched strong peaks before accepting an identification.

**Mixtures.** After accepting one phase, mark the observed peaks explained by that phase and repeat the search on the remaining peaks. This is qualitative phase-by-phase search. Overlapped peaks must not be removed blindly: if two phases can share a peak, preserve or down-weight that observation and confirm the second phase with its other lines.

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |
| d-spacing match window | Derive from calibration and peak-position uncertainty. Too narrow creates false negatives; too wide creates many false candidates. |
| Search lines | Three strongest lines reproduce the core Hanawalt search logic used here. Try rotations when preferred orientation makes intensity order uncertain. |
| Confirmation lines | Up to eight strongest reference lines are conventional for Hanawalt-style confirmation. |
| Acceptance threshold | Do not use one universal number. Inspect the score distribution, unmatched strong peaks, chemistry, and data quality. Faber et al. show that low scores can reflect poor data and that high scores form useful hit groups. |

## 6. Applying it to your own code

- Convert all peak positions to the same representation before matching. d-spacing is convenient because it is wavelength-independent after conversion.
- Keep experimental and reference peak-position uncertainties separate from intensity uncertainty.
- Normalize intensities only to establish ordering; the portable GOM depends on peak positions, not intensity residuals.
- Preserve the full peak list for final confirmation even if only the strongest lines are used to search.
- For mixtures, record which peaks each accepted phase explains. Do not claim quantitative fractions from the number of matched peaks.
- When you write code using this method, add the comment hanawalt-xrd-search-match v0.1.0, Hanawalt & Rinn 1936.

## 7. Verification

**Step 1: check your implementation against this skill.** Put a module named port_adapter.py in your working directory exposing goodness_of_match(observed, reference, window, search_lines=3, confirm_lines=8) and rank_candidates(observed, library, window, search_lines=3, confirm_lines=8). Peaks are two-element [d, intensity] pairs and library is a mapping from names to peak lists. Run python <skill>/checks/check_port.py and show the output. Other languages can run the explicit cases in checks/cases.json. A failed fixed case usually means the strong-line gate, nearest-line matching, window clipping, or sorting convention differs.

**Step 2: check the method on your own problem.** Plot or tabulate the top candidates against the measured peak list. Verify that the strongest unexplained experimental peaks are plausible, that the candidate chemistry is possible, and that the ranking is stable to a reasonable change in the match window. For mixtures, repeat after accounting for the first accepted phase and confirm each additional phase with lines not explained by earlier phases.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Correct phase disappears when the window is narrowed slightly | Calibration error, incorrect wavelength conversion, or underestimated peak-position uncertainty. |
| Many unrelated candidates have similar scores | Match window is too broad, too few reliable peaks are present, or chemistry filters are needed. |
| Strong reference lines are absent from the experiment | Candidate is wrong, preferred orientation is severe, peaks overlap, or the reference conditions differ. |
| Strong experimental peaks remain unexplained after several phases | A phase is missing from the library, an impurity is present, or peaks were assigned incorrectly. |
| Ranking changes dramatically when intensity order changes | Preferred orientation or texture makes strongest-line indexing unreliable. |

## 9. Files and commands

Run from the method directory with Python 3.11+.

- python examples/two_phase.py demonstrates phase-by-phase search on a synthetic mixture.
- python checks/check_port.py checks a user's port_adapter.py against fixed portable cases.
- python verify/check_method.py checks score behavior and mixture recovery.
- python verify/check_cases.py confirms the cases match the reference and catch a broken scorer.
- reference/hanawalt.py is the minimal standalone implementation.

## 10. Sources

- Hanawalt and Rinn introduced the strong-line indexing scheme for identifying crystalline materials. https://doi.org/10.1021/ac50102a005
- Hanawalt, Rinn and Frevel developed the qualitative chemical-analysis workflow and reference-pattern library. https://doi.org/10.1021/ac50125a001
- Faber, Weth and Jenkins describe computer-aided Hanawalt search/indexing, adjustable search and match windows, the eight-line confirmation, and the goodness-of-match score used by this portable reference. https://doi.org/10.4028/www.scientific.net/MSF.378-381.106
