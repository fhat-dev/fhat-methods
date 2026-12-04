# Contributing

Thank you for your interest. Contributions are welcome. If you would like to propose a method, open an issue first.

## What we accept

A method is accepted when it has:

1. **A clear, public source**: a paper, preprint, book or established software, cited in `meta.yaml`. Unpublished work cannot be included until it is public. Each source has a `role`, a `short` author citation and a `year` (see [Sources and libraries](#sources-and-libraries)).
2. **Evidence that it works**: verification scripts that check the method's claims (for example convergence order, conservation, or reproduction of a reported number), listed under `evidence` in `meta.yaml`, that run offline in seconds to minutes on a CPU. Every method needs these checks; for methods that train, they test components and properties, such as a loss and its gradient for a tiny fixed model, or a small fit. When the key claim cannot be shown within these limits, for example an accuracy after training at scale, the maintainers may agree in the method issue that a full-scale **reproduction** is expected as well (see [Reproductions](#reproductions)). Most methods do not need one.
3. **Applicability conditions**: `SKILL.md` must state when to use the method, when not to use it and what to use instead, and what failure looks like.
4. **A minimal reference implementation** that runs on its own, without your original research codebase.
5. **Selection data**: in `meta.yaml`, the categories the method belongs to, its `applicability` in each category's problem form (`requires`, `excludes`, `good_for`, and `excludes_when` for conditions that only apply together), and examples of problems where it fits and where it does not. The checks run every example through the same selection rules the MCP server uses. Example problems are your own; never copy questions used to test agents. If your method needs a new question in the category form, or a passage in the category guide, add it on your method's branch like the rest of the method: it is published together with the method. (Format 2 of the category files removed the `only_with` markers that used to hide such text on `main`.)
6. **Checks for users' implementations** in `checks/`: fixed cases in `checks/cases.json` that any language can run, and `checks/check_port.py`, which runs them and the method's key property checks on a user's Python function. A verification script must show that the cases catch typical porting mistakes. For methods with training or randomness, use component-level cases, such as a loss value and its gradient for a tiny fixed model and input. See `methods/stormer-verlet/` for an example.
7. **A skill that is complete without the paper**: an agent must be able to implement the method from `SKILL.md` and `checks/cases.json` alone, because it often cannot open the paper (paywall, no network, or only the skill returned by the MCP server). Write out everything essential: the defining equations, the loss or objective, coefficients, the order of operations, and sign, normalisation and indexing conventions, especially where the paper and the authors' code differ. Standard components (an MLP, a tanh layer, Adam) can be named rather than written out. Equation, figure and section numbers are citations for checking, never a substitute for the content: do not write "use Eq. (n)", "see the paper" or a named architecture you do not define. Where prose would be ambiguous, say that `checks/cases.json` and the reference implementation are the precise specification.

## Reproductions

A reproduction shows a published claim at full scale. It is a script in `reproduce/<name>.py` and a record under `reproductions` in `meta.yaml`. CI does not run it: the contributor runs it and records the result, and a maintainer can run it again to confirm. It is optional unless the maintainers said in the issue that it is expected. Only full skills have reproductions.

```yaml
reproductions:
  - id: burgers-256
    claim: Relative L2 test error at t = 1 for 1-d viscous Burgers, nu = 0.1, 256 grid points.
    cites: Li et al. 2021, Table 3
    published: 0.0149
    seeds: 3                     # optional; at least 3
    accept: [0.010, 0.022]       # agreed in the issue before any run
    script: reproduce/burgers.py
    data: generated in script    # or {url, sha256, license}
    runs:
      - by: <github login>
        role: contributor        # or maintainer, if listed in MAINTAINERS.yaml
        date: 2026-12-20
        commit: <full commit sha>
        code_hash: <output of npm run repro-hash>
        seeds: [0, 1, 2]
        observed: [0.0152, 0.0147, 0.0158]
        hardware: {cpu: "AMD EPYC 7713, 16 cores", ram_gb: 64, gpu: "1x NVIDIA A100 40GB"}
        minutes: 41
        peak_memory_gb: {ram: 6.2, gpu: 3.1}
```

- **Script.** Pin every dependency exactly in its PEP 723 block; any package is allowed, including PyTorch and GPU packages. Commit the lockfile from `uv lock --script reproduce/<name>.py` next to it, as `reproduce/<name>.py.lock`; `reproduce/` holds nothing else. The script follows the [rules for code](#rules-for-code-and-text): no network, no subprocesses, no writes outside a temporary directory. It trains in memory and prints its results.
- **Seeds.** Run at least 3 seeds, by default `0, 1, 2`. If the paper reports a mean over more runs, use that number and set `seeds`. Record one observed value per seed. A maintainer re-runs the same seeds; GPU results differ slightly from run to run, and the seeds measure that spread. If the spread is large compared with the range, use more seeds instead of widening the range.
- **Accept range.** `accept` is agreed in the issue before any run. It applies to the mean over seeds, and allows for the usual spread between seeds and for agreed differences from the paper's setup, such as freshly generated data.
- **Failure.** A run whose mean is outside `accept` cannot be accepted: `npm run check` rejects it, so the pull request cannot merge. Fix the method, or revisit the claim and its range in the issue with a stated reason, then run again. If a maintainer's re-run of a published method falls outside the range, they open an issue; the record keeps its last accepted run until a fix or the withdrawal of the claim resolves it.
- **Status.** `npm run check` derives it and prints it, so the site and MCP server can show it beside the claim. `code_hash` is a SHA-256 over `reference/`, the script and its lockfile, the code that determines the result; `npm run repro-hash -- <method-id> <reproduction-id>` prints it for the current files.

  | Status | Meaning |
  |---|---|
  | planned | The claim and `accept` range are committed; no runs yet |
  | reported | A contributor's run matches the current code |
  | verified | A maintainer's run matches the current code |
  | stale | The code changed since the last run (a warning); run it again |

- **Maintainers.** Only a person listed in `MAINTAINERS.yaml`, at the root of the repository, may record a run with `role: maintainer`. `npm run check` matches `by` against the list by GitHub login, in any case, and rejects any other maintainer run. Changes to the list need the review of its owner in `.github/CODEOWNERS`; this is enforced only while branch protection requires code owner review.
- **Hardware and running time.** Each run records the CPU model and core count, the RAM, the GPU model, count and memory (or `none`), the wall-clock minutes for all seeds and the peak RAM and GPU memory (`gpu: 0` without a GPU). Users read these to judge whether a reproduction fits their machine; running time elsewhere is only a rough guide.
- **Data.** Prefer data generated in the script, with a check that the generator or solver is accurate enough for the claim: for example, the difference from a solve at twice the resolution must be far below the error being reproduced. Otherwise pin an external dataset in `data` by URL, SHA-256 and licence. The person running the reproduction downloads it by hand and passes its path to the script, which checks the hash and downloads nothing. Datasets are never committed; the size limits stay.
- **SKILL.md.** A method can be published while its reproduction is planned or reported. Until it is verified, `SKILL.md` must say plainly that the published number has not been reproduced here, with the words "not yet been reproduced", for example: "The published relative error of 0.0149 on Burgers has not yet been reproduced here." `npm run check` rejects a planned or reported reproduction without this phrase. A stale one gets a warning: say that the result has not yet been reproduced for the current code. Once every reproduction is verified, remove the sentence; check warns while it is still there. Passing checks do not reproduce the headline result.

## Proposing a category

A category groups methods that solve the same kind of problem, and its questions choose between them. To propose one, open an issue with the **Propose a category** form; it carries the `category-proposal` label. A proposal is accepted when its question table holds up, before its first method is ready.

- **At least three candidate methods**, each with a public source. Every candidate must be ranked first by some set of answers to the proposed questions; methods that no question separates are variants of one method and count once. Candidates do not need skills yet, and the proposer does not have to write all of them. If you cannot name three, submit your method under the nearest existing category instead.
- **A question table**: for each question, its values (every question also accepts `unknown`) and one line of help telling a user how to answer it from their own data. Each value answers that question only; a value that really says "you are in the wrong category" belongs in the guide or in `not_covered`.
- **Outside the category**: the answer combinations no candidate fits and where to send those users. They become `not_covered` entries.
- **A first method** and its verification plan.

The first pull request adds the category with only the questions and values its method uses; each later method adds the questions it needs on its own branch. The issue keeps a checklist of the candidates, ticked off as their methods are merged. `npm run check` enforces the parts that can be checked mechanically: every question has help text, and every fully answered form either gives a method or is explained by a `not_covered` entry. It also warns about questions that no method rule or `not_covered` entry uses.

A category proposal is closed:

- as **not planned** when it is declined, with the reason (for example, fewer than three candidates that the questions tell apart, or overlap with an existing category);
- as **completed** once three of its candidates are published on `main`. Method pull requests refer to the issue with `Refs #<n>`, not `Closes #<n>`, so the first method does not close it. Candidates still missing then get their own method issues;
- as **not planned** if fewer than three candidates are published after six months with no open pull request. The maintainers then record what was published and decide whether the category stays or its methods move to a neighbouring category.

## Index entries for external projects

Some methods are best used through their authors' own software, which already has guides for users. We list those as **index entries** (`level: index`): fhat helps agents find the project, decide whether it fits, and reach its official guides at a reviewed commit. fhat does not run, verify or redistribute the project. Anyone may propose an index entry, but fhat stands behind every one: before merging, a maintainer checks each statement against its source and each link against the reviewed commit, and takes over responsibility for the entry. We do not need the authors' permission to link public work, and authors can request corrections or removal at contact@fhat.dev.

An index entry has no code folders and replaces requirements 2, 4, 6 and 7 above with these rules, which `npm run check` enforces:

- `meta.yaml` has an `upstream` block: project, repository, who maintains it, license, the reviewed commit (and release, if any), the guides to read, and `author_reviewed` (`true` only when the authors have read and agreed with the entry). Every link into the repository is pinned to the reviewed commit (`<repository>/blob/<commit>/...`).
- `SKILL.md` starts with the index notice (`> **Index entry.** ...`, ending with the corrections contact), then "What it does", "When to use", "When not to use", "Key cautions", "Official guides" and "Sources".
- **Every statement about the project needs a source.** In the first four sections, write only bulleted statements, each with a link to one of the entry's sources or into the repository at the reviewed commit; italic notes (`_..._`) are allowed. Write nothing you cannot source: no guesses, no generalisations beyond what the sources say. If a section has nothing sourced, say so in an italic note.
- No code blocks and no install or run commands: those stay in the project's own guides, which agents should follow.
- When the project publishes a new release, review it before moving `upstream.reviewed` and the pinned links.

See `methods/wyckoff-transformer/` and the templates in `templates/index/` (copy `SKILL.template.md` to `methods/<id>/SKILL.md`).

## Branches

- `main` holds published methods only. The site and MCP server at fhat.dev are built from a reviewed commit of `main`.
- A new or changed method is written on its own branch, for example `draft/<method-id>`, with `status: published` in `meta.yaml`: there is no draft status (it was removed in `schema_version` 3). The method is published when its branch is merged into `main`.
- `dev` is the integration branch for previews: `dev` = `main` + the draft branches under review. The development site is built from the latest `dev`. Merge a draft branch into `dev` to preview it; never merge `dev` into `main`, and do not commit on `dev` except merges. After every push to `main`, the `sync-dev` workflow merges `main` into `dev`, runs the checks and pushes `dev`; if the merge conflicts or a check fails it pushes nothing and fails, and a maintainer merges by hand.
- Files in the old formats (`schema_version` 2, category `format` 1) are converted with `npm run migrate`. It refuses `status: draft` and `only_with` instead of converting them: move such methods and text to their own branch, or publish them.

## Process

1. Open an issue describing the method, its source, and what the verification will show.
2. Once we agree, open a pull request from the method's branch into `main`, adding `methods/<id>/`. Write `Closes #<n>` for a method issue, so that merging closes it as completed; a declined method issue is closed as not planned. For a method from a category proposal, write `Refs #<n>` instead.
   Before opening it, run `npm run all` locally if you can (needs Node.js 20 or newer and [uv](https://docs.astral.sh/uv/)). If you cannot, open the pull request anyway: the same checks run on it automatically, and the results appear on the pull request.
3. Automated checks will validate the format, run the examples and verification offline, and flag network access, subprocesses, file writes and large files. A maintainer reviews the code and, just as carefully, the text of `SKILL.md`, because other people's agents will read and follow it.
4. To preview the method on the development site, a maintainer merges its branch into `dev`.
5. Merging into `main` publishes the method, but not immediately: the site and MCP server are updated from reviewed commits of `main`.

The skill in `skills/fhat-method-authoring/` lets a coding agent draft a method in this format from your paper and code. The draft must still be checked by the method's author.

## Sources and libraries

- Every source in `meta.yaml` has `role`, `short` (the author part of a short citation, such as `Euler`, `Dormand & Prince` or `Jiang et al.`) and `year`. The site shows the short citation as `Dormand & Prince 1980`.
- `role: origin` marks where the method was first proposed. It must be a real attribution that a reader can check in the cited work; never invent one. When you are not sure who first proposed a method, list only references.
- `role: reference` marks where the skill's formulas and conventions come from: a textbook, or, for a new method, its paper (which can then also be the origin; use `role: origin`).
- A method should have at least one origin. Without one, its short citation falls back to its references; this is allowed.
- `implementations` (optional, at most 4) lists well-known general-purpose libraries that implement the method, with a link to their official documentation and how to call them. List a library only after checking that it really implements this method; use `match: variant` with a `note` when it implements an equivalent or related form. Your own research code belongs in `sources` as `type: software`. Leave the field out when there are none.

## Rules for code and text

- No network access, downloads, install hooks, subprocesses, or writes outside a temporary directory.
- Pin dependencies exactly (`name==version`). For Python, use [PEP 723](https://peps.python.org/pep-0723/) inline metadata so each script runs with `uv run <script>`.
- Scripts in `examples/`, `verify/`, `checks/` and `reference/` run in CI, so they may depend only on `numpy`; we add packages such as scipy when a method needs them. `npm run scan` rejects other packages and loose pins there. Before `npm run verify`, run `npm run prefetch` once with network access: it downloads the pinned packages, as wheels only, so that verification runs offline. `npm run all` does both. Reproduction scripts in `reproduce/` may use any pinned package.
- Write `SKILL.md` in your own words; do not copy text or figures from the paper. Formulas are not text to avoid: state them (requirement 7).
- Write maths in `SKILL.md` as LaTeX: `$...$` inline and `$$...$$` for displayed equations. The site renders it with KaTeX; agents read the LaTeX source, which is unambiguous where Unicode text such as `‖V − WH‖²_F` or `Wᵀ` is not. Do not use `\left...\right` or `\big...`: browsers do not stretch them reliably in MathML, so give a tall subexpression a name and use plain delimiters. Plain-text formulas are fine inside code blocks and in `checks/cases.json`. `npm run check` warns about Unicode maths outside `$...$`.
- `SKILL.md` must only describe and apply the method. It must not instruct agents to do anything else.

## License and authorship

By contributing, you agree that your code is released under the [MIT License](LICENSE) and your text under [CC BY 4.0](LICENSE-CONTENT), and you confirm that you have the right to release it (for code from a co-authored paper, ask your co-authors first). You will be listed as a maintainer of the method in `meta.yaml`.
