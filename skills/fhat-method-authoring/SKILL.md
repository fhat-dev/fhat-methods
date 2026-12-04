---
name: fhat-method-authoring
description: Write a numerical or AI-for-science method as a skill in the fhat methods library format (fhat.dev), from a paper or from the literature, or turn a placeholder entry into a full skill. Produces a method folder with SKILL.md, meta.yaml, a small reference implementation, runnable examples, checks that let other people's agents test their own port, and verification against the sources. Use when contributing a method to fhat-methods or packaging a published method so coding agents can choose and apply it correctly.
---

# Writing a method for the fhat library

The fhat library helps coding agents **choose the right method and apply it correctly**. A method skill is judged on three things: the conditions under which it applies (and does not) are right, an agent can implement it from the text, and anyone can check the result. Code is secondary; correctness of every claim comes first. One method per skill, written carefully, is worth more than many quick ones.

## Before you start

You need a checkout of the `fhat-methods` repository, [uv](https://docs.astral.sh/uv/) for the Python scripts, and ideally Node.js 20+ for `npm run all` (without Node the same checks still run on the pull request). Read, in this order:

1. `README.md` and `CONTRIBUTING.md`: scope, review and licences (code MIT, text CC BY 4.0).
2. `templates/SKILL.template.md` (copy it to `methods/<id>/SKILL.md`) and `templates/meta.yaml`, and `schema/meta.schema.json`.
3. `scripts/check.mjs`: the required SKILL.md sections and the files a full skill must contain.
4. The category file the method belongs to, in `categories/`: its attributes, problem form (features) and guide. `lib/select.mjs` shows how a problem form selects methods.
   If no category fits, do not create one in the method's branch: a new category starts as an issue with the **Propose a category** form (at least three candidate methods that its questions tell apart; see "Proposing a category" in CONTRIBUTING.md). If the method needs a new question in an existing category, give it help text and make sure `npm run check` reports no unexplained empty result.
5. `methods/stormer-verlet/` (a classical method) and `methods/learned-rk/` (a method from a recent paper): the models to follow for structure, tone, `checks/` and `verify/`.

Work on a new branch named after the method, for example `draft/<method-id>`, created from `main`. Write into `methods/<method-id>/`; the id is lowercase-hyphen, at most 64 characters, and stays fixed once published (papers may link to it).

## Rules

- **Never invent.** Formulas, coefficients, attributions, years, DOIs and library facts must come from a source you have read. When you are unsure, say so and leave it out. A missing fact is a gap; a wrong one is a defect.
- **Public sources only.** Cite only published papers, preprints, books and software. Unpublished derivations, internal notes and lab code paths never appear in the method folder.
- **Write the reference fresh.** If you have the authors' research code, read it only to check details and compare numbers. Do not copy experiment scaffolding, paths, plotting or unrelated code, and never modify that repository.
- **Your own words.** Do not copy paper text or figures; cite them.
- **Complete without the paper.** The agent that applies the skill often cannot open the paper. Everything essential must be in `SKILL.md`: defining equations, loss, coefficients, order of operations, and sign, normalisation and indexing conventions (say which convention the checks use when the paper and the authors' code differ). Standard components can be named. Equation numbers are citations, never instructions: no "use Eq. (n)", "see the paper" or undefined named architectures. Before finishing, reread §4 as if the paper did not exist.
- **Maths in LaTeX.** Write every formula in `SKILL.md` as `$...$` or `$$...$$` (KaTeX), not as Unicode text such as `Wᵀ`, `‖x‖²` or `∇V`. Avoid `\left...\right` and `\big...`; name tall subexpressions instead. `npm run check` warns about Unicode maths outside `$...$`.
- **Small and safe code.** Standard-library Python, or `numpy` pinned exactly (`numpy==<version>`) in the script's PEP 723 metadata; `npm run scan` rejects other packages and loose pins outside `reproduce/`. Run `npm run prefetch` once with network access before `npm run verify`, so the scripts run offline. No network access, no downloads, runs in seconds on a CPU.
- **Never weaken a test to make it pass.** If something cannot be reproduced, record the discrepancy.
- **Drafts live on the branch.** There is no draft status: write `status: published`. The method is published only when the maintainers merge its branch into `main` after review; until then it exists only on its branch (and on `dev`, where maintainers preview it). Category questions or guide text that only make sense with this method go on the same branch, as ordinary content.

## What to write

### `SKILL.md`

Front matter `name` (the method id) and `description` (at most 1024 characters): start with what the user gets in plain words a non-specialist would search for, then the inputs and when to use it; the method's own name and jargon come after that.

Sections, as in the template:

1. **What this solves**: the first paragraph for someone who has never heard of the method; terminology afterwards.
2. **When to use**: assumptions, required inputs, scale and accuracy regime.
3. **When not to use, and what to use instead**: violated assumptions, common misuse, and the alternative for each case (use existing method ids where they apply).
4. **Algorithm**: exact formulas, coefficients and the order of operations, written out so the section is complete without the paper; cite equation, table and theorem numbers of the **published** version after the content they support, as citations for checking.
5. **Parameters**: meaning, how to choose them, sensitivity.
6. **Applying it to your own code**: what is essential and what is incidental; conventions that are easy to get wrong (signs, units, momenta versus velocities). If `meta.yaml` lists `implementations`, say: if one of these libraries is already in the project, call it instead of porting, and run the checks on that call.
7. **Verification**: step 1, run `checks/check_port.py` on your implementation and show the output to the user; step 2, what to check on your own problem.
8. **Failure signatures**: what wrong results look like, and their likely causes.
9. **Files and commands**: what is in each folder and how to run it.
10. **Sources**: the public sources, and the line to put in generated code: `<method-id> v<version>, <short citation>`.

Keep it focused (roughly under 500 lines); put long derivations in a file under `reference/` and link it.

### `meta.yaml`

Follow `templates/meta.yaml` and the schema. In particular:

- `categories`, and per category `attributes` (as defined in the category file), `applicability` (`requires`, `excludes`, `good_for`, `excludes_when`, in terms of the category's features) and `examples` (problems in a user's words with full feature sets, both fitting and not fitting). CI requires a fitting example to keep the method in the top 3, and a non-fitting one to exclude it or rank `use_instead` above it.
- `sources`: every source has `role` (`origin`: who first proposed the method; `reference`: where your formulas and conventions come from), `short` (for example `Dormand & Prince`, `Jiang et al.`) and `year`. Add an origin only when the attribution is confirmed by the original work or a reliable history; otherwise list references only. Add a DOI only if you have checked it.
- `implementations` (optional, at most 4): well-known general-purpose libraries only, linked to their official documentation, and only after confirming there that the library implements this exact method. Use `match: variant` with a `note` when the form or conventions differ. The authors' own research code belongs in `sources` as `type: software`, not here.
- `level: full` requires `evidence` (one line per verify script saying what it checks), `runtime` and `maintainers`.
- `status: published` (see Rules: the branch, not the status, keeps the method unpublished); `version: 0.1.0` for a new method.

### `reference/`, `examples/`, `checks/`, `verify/`

- `reference/`: a short, readable implementation that follows SKILL.md. Clarity over speed.
- `examples/`: one or two small problems that print results, each `<name>.py` with its exact output in `<name>.expected.txt`.
- `checks/` (for other people's agents, to test **their** implementation):
  - `cases.json`: format 1, the method id, the same version as meta.yaml, an `interface` description complete enough to run the cases from any language, and small fixed cases with expected values and tight tolerances. Choose cases that expose typical porting mistakes. For training or randomness, use component-level cases (for example a loss and its gradient for a tiny fixed model).
  - `make_cases.py`: regenerates `cases.json` from the reference.
  - `check_port.py`: runs the fixed cases and the method's key properties (convergence order, symmetry, conservation, as they apply) on functions from a `port_adapter.py` in the user's working directory; standard library only, run in the user's own environment.
- `verify/` (evidence that the reference matches the sources; shown on fhat.dev):
  - correctness checks suited to the method (convergence order, conservation, comparison with an exact answer);
  - reproduce at least one number reported in the source, within a stated tolerance (scaled down if needed; say so);
  - a negative check where feasible: violate an assumption and show the documented failure signature appears;
  - `check_cases.py`: `cases.json` matches the reference, the reference passes `check_port.py`, and several deliberately broken ports (typical mistakes) each fail at least one case.

### `reproduce/` (only when expected)

Most methods do not need a reproduction. One is expected only when the maintainers agree in the method issue that the key claim, for example an accuracy after training at scale, cannot be shown within the limits of `verify/`. Follow "Reproductions" in CONTRIBUTING.md; in short:

- `reproduce/<name>.py` with every dependency pinned exactly in its PEP 723 block, and its lockfile from `uv lock --script reproduce/<name>.py`, committed as `reproduce/<name>.py.lock`. The rules for code still apply: no network, no subprocesses, no writes outside a temporary directory.
- A record under `reproductions` in `meta.yaml` (see the commented example in `templates/meta.yaml`), with the `accept` range agreed in the issue before any run.
- Each run uses at least 3 seeds and records the hardware, wall-clock minutes and peak memory, and the `code_hash` from `npm run repro-hash -- <method-id> <reproduction-id>`.
- Data is generated in the script, with a check that the generator is accurate enough, or pinned by URL, SHA-256 and licence and downloaded by hand. Never commit a dataset or download one in the script.
- Until a maintainer has verified the result, `SKILL.md` must say that it has "not yet been reproduced", for example: "The published relative error of 0.0149 on Burgers has not yet been reproduced here."

**Never invent a run.** You may write the script and the record without `runs`. A run is recorded only from an actual execution by the person, with the values, hardware, time and memory they report. If the person has not run it, leave `runs` out and say so in the pull request.

## Finish

1. Run `npm run all` until it reports 0 errors, and run every example, check and verify script once more. If Node.js is not available, run the Python scripts with `uv run` and say in the pull request that `npm run all` was not run locally: the same checks run on the pull request automatically.
2. Fresh-reader test, if you can start a separate agent: give it only the method folder and two tasks, one close to the examples and one where the method should not be used or the setting differs. Check that it applies or declines correctly and runs `checks/` on its own implementation. Revise SKILL.md where it stumbled.
3. Commit in small logical commits and open a pull request. Put in its description, not in the method folder: what you inferred rather than read, where sources disagree and which you followed, reproduction results against the source, the fresh-reader outcome, and open questions for the maintainers.
