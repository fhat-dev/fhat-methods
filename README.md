# fhat methods

Research methods in numerical analysis and machine learning, written so that a coding agent can pick the right one for your problem and apply it correctly in your own code.

Browse them at **[fhat.dev](https://fhat.dev)**.

## What a method contains

Each method in `methods/<id>/` is an [Agent Skill](https://agentskills.io):

- **`SKILL.md`**: the problem it solves, when to use it and when not to (and what to use instead), the algorithm, how to port it, and how to tell when it has failed.
- **`meta.yaml`**: category, properties (order, stability, cost), applicability conditions and sources.
- **Reference code and evidence** (full skills): a small reference implementation, examples, `checks/` to test *your* port, and `verify/`, scripts showing the claims in `SKILL.md` hold.

Most entries are full skills. Two other kinds appear: index entries (`level: index`) point to an external project's own guides and are not verified by us, and placeholders (`level: stub`) are short descriptions without code yet.

## Methods

| Method | Category | Source |
| --- | --- | --- |
| [Processed-leapfrog MEAL](methods/processed-dkd-meal/) | time integration | [Jiang et al. 2026](https://arxiv.org/abs/2612.01280) |
| [Family-trained explicit Runge–Kutta](methods/learned-rk/) | time integration | [Guo et al. 2022](https://arxiv.org/abs/2105.01303) |
| [Wyckoff Transformer](methods/wyckoff-transformer/) (index) | crystal structure generation | [Kazeev et al. 2025](https://arxiv.org/abs/2503.02407) |
| [Richardson extrapolation](methods/richardson-extrapolation/) | error estimation | Richardson 1911 |
| Classical integrators: [Störmer–Verlet](methods/stormer-verlet/), [Yoshida 4](methods/yoshida4/), [implicit midpoint](methods/implicit-midpoint/), [RK4](methods/rk4/), [Dormand–Prince RK45](methods/dormand-prince-rk45/), [backward Euler](methods/backward-euler/), and more | time integration | textbook |

## Use a method

- **With an agent (MCP):** connect your agent to the fhat MCP server; see [fhat.dev/connect](https://fhat.dev/connect/). It helps the agent choose a method by asking about your problem.
- **As a local skill:** copy a folder from `methods/` into your agent's skills directory (for example `~/.claude/skills/` or `~/.agents/skills/`).
- **By hand:** read the method's `SKILL.md`.

If you use a method in published work, please cite the sources listed in its `meta.yaml`.

## Contributing

Methods must be public (a paper, preprint, book or established software) and come with evidence that they work. See [CONTRIBUTING.md](CONTRIBUTING.md) for the format and review process, and [`skills/fhat-method-authoring`](skills/fhat-method-authoring/) for a skill that helps an agent write one.

To run the checks locally (Node.js 20+ and [uv](https://docs.astral.sh/uv/)):

```sh
npm ci
npm run all   # format checks, safety scan, self-tests, and every method's verification
```

## License

Code is [MIT](LICENSE). Text and documentation are [CC BY 4.0](LICENSE-CONTENT).
