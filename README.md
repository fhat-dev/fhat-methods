# fhat methods

Numerical and machine-learning research methods, packaged as [Agent Skills](https://agentskills.io) that coding agents can find, understand and apply to your own problems.

Each method is a folder with:

- `SKILL.md`: what problem it solves, when to use it, when **not** to use it and what to use instead, the algorithm, how to port it into your code, how to verify the result, and what failure looks like;
- `meta.yaml`: structured metadata (category, attributes such as order or stability, sources, evidence);
- for complete skills, a minimal reference implementation, small examples, `checks/` to check **your own** implementation after porting, and `verify/`, the evidence that the claims in `SKILL.md` hold.
- for **index entries** (`level: index`), no code: a short, sourced `SKILL.md` that points to an external project's official guides at a reviewed commit. fhat does not verify those projects.

The browsable site and an MCP server for agents are at [fhat.dev](https://fhat.dev).

> **Status: demo.** The methods currently in this repository are textbook time integrators and Richardson extrapolation, used to test the format, the site and the MCP server. Most are placeholders without a reference implementation. Research methods will be added once their papers are public.

## Use a method

- **With an agent, through MCP:** see [fhat.dev](https://fhat.dev) for the connection command.
- **Locally, as a skill:** copy a folder from `methods/` into your agent's skills directory, for example `~/.claude/skills/` for Claude Code or `~/.agents/skills/` for Codex.
- **By hand:** read the method's `SKILL.md`.

When you use a method in published work, cite the sources listed in its `meta.yaml`.

## Layout

```
methods/<id>/    one method per folder
categories/      one file per category: attribute definitions, the problem form agents fill in,
                 a selection guide, and the problems no method covers yet
lib/             selection rules and attribute helpers, shared with the fhat.dev MCP server
schema/          JSON Schema for meta.yaml
templates/       blank SKILL.md and meta.yaml
skills/          fhat-method-authoring: a skill for writing a method in this format
prompts/         pointer to that skill for agents without skill support
scripts/         checks run on every pull request
tests/           self-tests of the checks
```

## Checks

Requires Node.js 20 or newer and [uv](https://docs.astral.sh/uv/).

```sh
npm ci
npm run check    # categories, meta.yaml, SKILL.md, cross references, and every example run through the selection rules
npm run scan     # network, processes, file writes, large or binary files, instruction-override phrases
npm test         # self-tests of the checks and the selection rules
npm run verify   # run every full skill's examples and verification offline
```

## Branches

`main` holds published methods only. A method that is not ready yet lives on its own branch and is published by merging that branch into `main`; `dev` (= `main` + the branches under review) feeds the development site. See [CONTRIBUTING.md](CONTRIBUTING.md#branches).

## Contributing

Contributions are currently by invitation; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

- Code: [MIT](LICENSE).
- Text, documentation and examples' descriptions: [CC BY 4.0](LICENSE-CONTENT).
