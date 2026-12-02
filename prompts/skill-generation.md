# Prompt: draft a method skill with a coding agent

Replaced by the skill [`skills/fhat-method-authoring/`](../skills/fhat-method-authoring/SKILL.md), which follows the current format (sources with `role`, `short` and `year`; `implementations`; `checks/`; a new method on its own branch).

- Agents that support skills: install that folder as a skill (for example copy it to `~/.claude/skills/` for Claude Code) and ask the agent to write the method.
- Other agents: give them the skill's `SKILL.md` as the prompt, together with the paper and the method to package.
