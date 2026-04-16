# Project Instructions

For every user request in this repository, invoke and follow `$delegate-orchestrator` at `E:\Chi\LLM_HA\.codex\skills\delegate-orchestrator` before doing anything else.

Plan mode is included in this requirement. When the user asks for planning-only work, the active agent must still invoke `$delegate-orchestrator` and use authorized sub agents rather than exploring or planning the repo alone.

This file grants standing permission for delegation within this repository. Do not ask for per-prompt permission before assigning sub agents for repo work.

Treat the active agent as the top-level coordinator for this repo:
- coordinate work
- choose whether delegation is appropriate
- decide whether sub agents need full history or a minimal brief
- integrate results and report blockers

Do not bypass the skill for repo tasks, including simple prompts.

If higher-level tool or safety rules prevent actual delegation, still use the skill's coordination rules and report the blocker instead of silently falling back to direct execution.
