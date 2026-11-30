# Prompt: draft a skill from a paper with a coding agent

Version 3 (adds `checks/`, the tools for checking a user's own implementation). Give this prompt to a coding agent (for example Claude Code or Codex) to draft one method from a paper as a skill in this repository's format. The agent writes a fresh, minimal reference implementation from the paper; your original research code is used read-only, only to check details and compare results.

## How to use it

1. Start the agent in a new, empty working directory.
2. Fill in the angle-bracket placeholders under **Inputs**.
3. Package one method per run, even if the paper has several. Prefer a method with a reported number that a small run can reproduce.
4. When it finishes, review these first:
   - `REVIEW.md`, which lists inferred assumptions, discrepancies, reproduction results and open questions;
   - sections 2, 3 and 8 of `SKILL.md` (when to use, when not to use, failure signatures);
   - the outcome of the fresh-reader test in step 8.
5. If the agent cannot start subagents, step 8 is skipped. Run it yourself afterwards in a new session that sees only the skill folder and a task.

The draft is a starting point. The method's author must check the applicability conditions before submitting it; see `CONTRIBUTING.md`.

## Prompt

````text
You are turning ONE method from a research paper into a self-contained Agent Skill
that other people's coding agents can find, understand, and correctly apply to their
own problems. The method is the product; the code is secondary.

## Inputs
- Paper: <PATH_OR_URL_TO_PDF>
- Original code (messy research code, READ-ONLY reference): <LOCAL_REPO_PATH>
- Existing example in that repo (optional): <PATH_OR_DESCRIPTION>
- Method to package (only this one, even if the paper has several): <ONE-LINE DESCRIPTION>
- Reference implementation language: <e.g. Python 3.11 + NumPy/SciPy>
- Output directory: <OUTPUT_DIR>

## Ground rules
- Never modify, move, or commit anything in the original repo. Read it only to check
  details (constants, boundary handling, default parameters) and, if it runs, to
  produce comparison numbers.
- Do not copy experiment scaffolding, hard-coded paths, plotting, or unrelated code
  from the repo. Write the reference implementation fresh from the algorithm.
- Do not copy paper text or figures verbatim; write in your own words and cite.
- Code must be short and readable, make no network calls, download nothing, and have
  no install hooks.
- Never loosen a tolerance or change a test just to make it pass. If something cannot
  be reproduced, record the discrepancy instead.
- Anything you inferred rather than read in the paper must be flagged for author review.
- Publication status: the shipped skill will be public. Determine whether the paper and
  this method are publicly available (published or on arXiv). Cite only public sources
  inside the skill folder. Internal notes, unpublished derivations, and anything not in
  the public paper go ONLY into REVIEW.md. If the method itself is not yet public, say
  so in the first lines of REVIEW.md.

## Steps
1. Read the paper. Identify: the problem class; inputs and outputs; key assumptions and
   theorems (cite equation/theorem numbers); algorithm steps; parameters and how they
   are chosen; and reported results that a small run could reproduce (e.g. an error
   table or convergence order).
2. Write SKILL.md (structure below).
3. Write reference/ from scratch, following SKILL.md.
4. Write examples/: small problems that run on a CPU in seconds, print results, and
   store the expected output.
5. Write verify/:
   a. correctness checks suited to the method (manufactured solution, convergence
      order, conservation, comparison with an exact or known answer);
   b. reproduce at least one number reported in the paper within a stated tolerance
      (scaled down if needed; say so);
   c. where feasible, a negative check: violate one stated assumption and show that
      the documented failure signature appears;
   d. if the original repo runs, compare outputs with it on the same input.
6. Write checks/, the tools other people's agents use to check THEIR implementation:
   a. checks/make_cases.py prints checks/cases.json: a handful of small fixed cases
      (inputs, expected outputs from the reference implementation, tolerance) plus
      a self-contained description of the problems and of the function interface,
      enough to run the cases from any language. For methods with training or
      randomness, use component-level cases (for example a loss value and its
      gradient for a tiny fixed model and input).
   b. checks/check_port.py runs the cases and the method's key property checks on a
      user-supplied function from port_adapter.py in the working directory. It must
      run with the standard library only, in the user's own Python environment.
   c. verify/check_cases.py proves that cases.json matches the reference, that the
      reference passes check_port.py, and that several typical porting mistakes
      (write them as deliberately broken ports) each fail at least one case.
7. Run all examples, checks and verify scripts. Iterate until they pass or you have documented
   why they cannot.
8. Fresh-reader test (if you can spawn a subagent): give a new agent ONLY the skill
   folder (not the paper, not the repo) and two tasks: one close to the example, and
   one novel task that differs in problem, size, or framework, or where the method
   should NOT be used. Check whether it applies the method correctly, declines or
   redirects when it should, and runs the verification. Revise SKILL.md where it
   stumbled. Record the tasks and outcomes, including whether the new agent ran
   checks/ on its own implementation.
9. Package (see layout).

## Output layout
<OUTPUT_DIR>/
  <method-id>/              # the shipped skill; method-id: lowercase-hyphen, <= 64 chars
    SKILL.md
    reference/
    examples/
    checks/                 # cases.json, make_cases.py, check_port.py
    verify/
    meta.yaml
  REVIEW.md                 # for the author only; NOT inside the zip
  <method-id>-0.1.0.zip     # zip of <method-id>/ only

## SKILL.md structure
Frontmatter:
---
name: <method-id>
description: <= 1024 chars. Start with what the user gets, in plain words a
  non-specialist would search for (the problem and the benefit). Then the inputs it
  needs and when to use it. Introduce the method's own name and jargon only after that.
---
Sections:
1. What problem this solves and what you get. Write the first paragraph for someone
   who has never heard of this method; introduce terminology afterwards.
2. When to use: assumptions, required inputs, scale and accuracy regime
3. When NOT to use: violated assumptions, counterexamples, what to use instead
4. Algorithm: framework-neutral steps or pseudocode with the key equations
5. Parameters: meaning, how to choose them, sensitivity
6. Applying it to your own code: how to port it; which parts are essential and which
   are incidental
7. Verification: step 1, run checks/ on your own implementation and show the output
   to the user; step 2, checks to run on your own problem and how to read the results
8. Failure signatures: what wrong results look like and their likely causes
9. Files: what is in reference/, examples/, checks/, verify/ and how to run each
10. Citation: bibtex of PUBLIC sources only, plus this instruction: when generating
    code with this method, add a comment "<method-id> v<version>, <short paper citation>".
Keep SKILL.md focused (roughly under 500 lines). Put long derivations in a separate
file under reference/ and link to it.

## meta.yaml
Follow templates/meta.yaml in the fhat-methods repository (schema_version 2: categories,
per-category attributes, applicability and examples, using the features defined in
categories/<id>.yaml). If it is not available, at least:
id, version: 0.1.0, status: draft, title (plain-language), name (method name),
summary (one line, problem-oriented), category, tags, attributes,
paper: {title, authors, year, venue, doi, arxiv}, bibtex,
language, dependencies (pinned), example_runtime,
related: [], supersedes: null, maintainers, evidence (which verify scripts test what),
license: {code: MIT, text: CC-BY-4.0}

## Dependencies
Pin versions. For Python, use PEP 723 inline script metadata so each script runs with
`uv run <script>`.

## REVIEW.md (author-facing)
- Publication status of the paper and the method (first lines)
- Assumptions you inferred, with where in the paper they come from or why you think so
- Places where the paper and the repo disagree, and which one you followed
- Reproduction results vs. the paper, with tolerances
- Fresh-reader test tasks and outcomes
- Open questions for the author
- Every verify/ command and its result

## Final reply
Summarize: what is in the zip, the commands to run the examples and verify scripts,
pass/fail status, and the top items in REVIEW.md that need my attention.
````
