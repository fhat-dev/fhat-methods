<p align="center">
  <a href="https://fhat.dev">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/fhat-logo-dark.svg">
      <img src=".github/assets/fhat-logo.svg" alt="fhat" height="72">
    </picture>
  </a>
</p>

<p align="center"><strong>Numerical and AI-for-science methods, written for agents.</strong></p>

<p align="center">
  <a href="https://fhat.dev">Website</a> ·
  <a href="https://fhat.dev/methods/">Browse methods</a> ·
  <a href="https://fhat.dev/connect/">Connect your agent</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

<p align="center">
  <a href="https://github.com/fhat-dev/fhat-methods/actions/workflows/check.yml"><img src="https://github.com/fhat-dev/fhat-methods/actions/workflows/check.yml/badge.svg" alt="checks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue" alt="Code: MIT"></a>
  <a href="LICENSE-CONTENT"><img src="https://img.shields.io/badge/text-CC%20BY%204.0-blue" alt="Text: CC BY 4.0"></a>
  <a href="https://glama.ai/mcp/connectors/dev.fhat/methods"><img src="https://glama.ai/mcp/connectors/dev.fhat/methods/badges/score.svg" alt="fhat methods MCP connector on Glama"></a>
</p>

Many good methods are ideas you apply inside your own solver or model, not libraries you call. Coding agents are now asked to do exactly that, but they tend to reach for whatever method they remember best, port it with subtle mistakes, and rarely check the result.

fhat is a curated library of such methods, classical and recent, each written as an [Agent Skill](https://agentskills.io). A skill tells the agent what the method solves, when it applies and when it does not (and what to use instead), how to port it into your code, and how to prove the port is correct. Methods are reviewed before they are published, and the key claims of each full skill are backed by verification scripts that run in this repository.

## What's in a method

Each method lives in `methods/<id>/`:

| Part | What it is |
| --- | --- |
| `SKILL.md` | The method for an agent to read: the problem, when to use it and when not to, the algorithm, how to port it, how to verify the result, and what failure looks like. |
| `meta.yaml` | Category, properties (order, stability, cost), applicability conditions for method selection, sources and evidence. |
| `reference/`, `examples/` | A minimal reference implementation that runs on its own, and small worked examples. |
| `checks/` | Checks for *your* implementation after porting: fixed test cases usable from any language, and a script that runs them on a Python port. |
| `verify/` | The evidence: scripts that reproduce the claims in `SKILL.md`, such as convergence order or numbers reported in the paper. |

Most entries are full skills. Two lighter kinds also appear: **index entries** point to an external project's own guides at a reviewed commit (we do not verify those projects), and **placeholders** describe a method without code yet.

## Categories

- **Time integration**: advancing differential equations in time, from the simplest explicit step to structure-preserving, adaptive and learned methods (including [MEAL](methods/processed-dkd-meal/), [Jiang et al. 2026](https://arxiv.org/abs/2612.01280)).
- **Error estimation**: checking how accurate a computed result is, and improving it.
- **Crystal structure generation**: proposing new periodic crystal structures with generative models.

More methods and categories are on the way. See the full list at [fhat.dev/methods](https://fhat.dev/methods/).

## Use a method

**With an agent, through MCP.** The fhat MCP server lets your agent choose a method for your problem: it asks the questions that change the answer, ranks the methods that fit with reasons, says which ones are ruled out and why, and then fetches the skill.

```sh
claude mcp add --transport http fhat https://fhat.dev/mcp    # Claude Code
codex mcp add fhat --url https://fhat.dev/mcp                # Codex
```

Other clients: see [fhat.dev/connect](https://fhat.dev/connect/). No setup at all: ask your agent to *"Read https://fhat.dev/llms.txt and use the fhat method that fits my problem."*

**As a local skill.** Copy a folder from `methods/` into your agent's skills directory, for example `~/.claude/skills/` (Claude Code) or `~/.agents/skills/` (Codex).

**By hand.** Every `SKILL.md` is plain Markdown, written to be read by people too.

## Citing

If you use a method in published work, cite the sources listed in its `meta.yaml` (they are also shown on its page at fhat.dev). To cite the library itself, use [CITATION.cff](CITATION.cff) or GitHub's "Cite this repository" button.

## Contributing

We welcome new methods, corrections and improvements. A method must be public (a paper, preprint, book or established software) and come with evidence that it works. Start with an issue describing the method; [CONTRIBUTING.md](CONTRIBUTING.md) explains the format and review. The [`fhat-method-authoring`](skills/fhat-method-authoring/) skill helps an agent draft a method from your paper and code.

To run all checks locally (Node.js 20+ and [uv](https://docs.astral.sh/uv/)):

```sh
npm ci
npm run all   # format checks, safety scan, self-tests, and every method's verification
```

To report a security problem, see [SECURITY.md](SECURITY.md).

## License

Code is released under the [MIT License](LICENSE); text and documentation under [CC BY 4.0](LICENSE-CONTENT).
