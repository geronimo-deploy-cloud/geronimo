# CLAUDE.md

Read [AGENTS.md](./AGENTS.md) first for the workload types, non-negotiable rules, 5-step verification loop, CLI commands, and MCP tools.

## Agent Skills

Load the matching skill before starting a workflow:

- `skills/deploy-http-model/SKILL.md` — HTTP inference service (`http`)
- `skills/deploy-batch-job/SKILL.md` — Scheduled batch job (`batch`)
- `skills/deploy-mcp-server/SKILL.md` — Streamable HTTP MCP server (`mcp`)
- `skills/deploy-model-spa/SKILL.md` — Static Vite SPA (`spa`)
- `skills/debug-deployment/SKILL.md` — Bounded MCP triage and HITL rollback

## Repo Commands

```bash
uv run pytest tests/ -v
uv run mypy src/geronimo
uv run geronimo --version
```
