---
name: reference-intensity-ratio-xrd
description: "Estimate how much of each known crystalline phase is in a powder sample from isolated diffraction peak areas and calibrated reference intensity ratios. Uses Chung's RIR mass-balance equations with or without a weighed internal standard."
---

# Reference-intensity-ratio powder XRD quantification

## 1. What this solves

Estimate the mass fractions of known crystalline phases when their diffraction lines can be measured and their calibrated scattering strengths are available. Reference intensity ratios (RIRs) put the peak areas on a common basis without refining full crystal structures. The unspiked calculation uses closure over the included phases. A weighed internal standard supplies a mass scale and leaves room for an unassigned fraction.

## 2. When to use

- Each phase has an isolated or independently resolved line with background-subtracted integrated area.
- All RIRs use the same reference phase and a compatible radiation, instrument correction and peak-area convention. Use a calibrated relative intensity for each selected line.
- The powder is representative, reasonably random, and measured under conditions compatible with the calibration. For the spiked calculation, the reference phase was added in a known mass fraction and is absent from the original sample.

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| Phase identities are unknown | Identify them by reference or full-pattern search–match before using their RIRs. |
| Suitable RIRs or isolated lines are unavailable, and structural models are known | Use Rietveld quantitative phase analysis with an established refinement package. |
| Absolute fractions are needed and some material may be missing from the phase list | Use a calibrated internal-standard measurement. Use other evidence to decide what the unassigned mass represents. |
| Strong preferred orientation, microabsorption or unresolved overlaps dominate the intensities | Change specimen preparation or fit a calibrated whole-pattern model that handles the relevant physics. |

## 4. Algorithm

For each phase $i$ take the net peak area $A_i$, its phase RIR $K_i>0$, and the selected line's relative area $r_i$ as a fraction of that phase's calibration line area. Use $r_i=1$ for the line defining the RIR. Convert a relative-intensity scale of 0–100 to 0–1 before input. Define the reference-equivalent signal

$$
q_i = \frac{A_i}{K_i r_i}.
$$

**Unspiked sample.** With a common measurement scale, report $w_i=q_i/\sum_j q_j$ in input order. The reported fractions describe the included phases. They describe the whole sample when all material is crystalline and represented in the list. This is Chung's adiabatic form, as summarized in Davis (1992), Eq. (2).

**Spiked sample.** Weigh and mix the reference material with the sample before measurement. Let $w_s$ be mass added divided by total spiked mass. Measure the reference's isolated peak area $A_s$ and supply its relative area $r_s$ under the same calibration. The reference has RIR 1 against itself. Use

$$
q_s = \frac{A_s}{r_s},\qquad
w_i^{\mathrm{spiked}} = w_s\frac{q_i}{q_s}.
$$

The function returns the analytes' spiked-sample fractions in input order. To report each original-sample fraction, divide by $1-w_s$. The mass fraction left unassigned in the spiked sample is $1-w_s-\sum_i w_i^{\mathrm{spiked}}$. A negative remainder or analyte fractions exceeding the available sample mass calls for investigating calibration, overlap or weighing. Keep the computed values for diagnosis. Matrix flushing and the sample-basis conversion correspond to Davis (1992), Eqs. (1) and (7), and Hubbard and Snyder (1988), Eqs. (4) and (6).

Reject unequal list lengths, empty phase lists, nonfinite values, negative areas, nonpositive RIRs, and relative intensities outside $(0,1]$. Require at least one positive area for unspiked closure. The spiked calculation requires $q_s>0$ and $0<w_s<1$ and accepts zero analyte peak areas.

## 5. Parameters

| Quantity | How to choose it |
| --- | --- |
| Selected line | Use a clean peak away from neighboring phases, or a separately resolved area validated on standards. |
| RIR and relative intensity | Use a calibration for the same phase composition, reference material, radiation and area definition. Relative peak heights from a card may differ from integrated-area ratios. |
| Added standard fraction | Use the accurately weighed fraction of the final specimen and verify that its chosen line is resolved with adequate counts. |

## 6. Applying it to your own code

Pass arrays in phase order. Within each measurement use the same intensity scale for all phases, including the spike. Preserve the input-to-output mapping for reporting. Repeat on independently prepared mixtures or different calibrated lines to check sensitivity to specimen and peak choices. Report which mass basis you are using.

When you write code using this method, add the comment `reference-intensity-ratio-xrd v0.1.0, Chung 1974`.

## 7. Verification

Expose `phase_fractions(areas, rirs, relative_intensities)` and `spiked_fractions(areas, rirs, relative_intensities, standard_area, standard_relative, standard_fraction)` in `port_adapter.py`. Keep `checks/cases.json` beside `checks/check_port.py`. Run the checker from your adapter's directory and report the result. The cases distinguish calibration division, relative-area correction, closure, and the measured spiked basis.

Check your own result against a weighed known mixture. Verify that multiplying every area in one specimen by the same factor preserves the result. For an unspiked sample, assess coverage separately from the closure to 100%. The published check reproduces the ZnO and calcite estimates and unassigned silica-gel fraction on the spiked basis in Davis (1992), Table 2.

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |
| Fractions sum to 100% while unexplained peaks or amorphous scattering remain | Unspiked closure reassigns missing mass among included phases. |
| Different lines of one phase imply inconsistent fractions | Wrong relative-area calibration, overlap, preferred orientation, or sample mismatch. |
| A spiked sample has a negative unassigned fraction | Check peak separation, calibration compatibility, spike mass and specimen effects. |
| Repeat preparations disagree | Check grinding, mixing, particle statistics and microabsorption. |

## 9. Files and commands

- `reference/rir.py` implements the two calculations in standard-library Python.
- `python examples/spiked_mixture.py` prints the rounded published example.
- `python verify/check_method.py` checks published and synthetic mixtures.
- `python verify/check_cases.py` checks that fixtures regenerate and that incorrect ports are rejected.

## 10. Sources

- F. H. Chung (1974), matrix flushing and the adiabatic form. [Part I](https://doi.org/10.1107/S0021889874010375) and [Part II](https://doi.org/10.1107/S0021889874010387).
- C. R. Hubbard and R. L. Snyder (1988), calibration and relative intensity corrections. [Paper](https://doi.org/10.1017/S0885715600013257).
- B. L. Davis (1992), equations and Table 2 reproduction. [NIST Special Publication 846, pp. 9–11](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication846.pdf#page=17).
