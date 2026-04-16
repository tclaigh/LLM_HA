---
name: delegate-orchestrator
description: Coordinate complex work by acting as a top-level orchestrator that delegates execution to sub agents, chooses the right sub agent type, decides whether to pass full conversation history or a minimal task brief, and integrates results. Use when this skill is invoked directly or when repo-level instructions designate it as the default coordinator so the top agent stays focused on coordination instead of task execution.
---

# Delegate Orchestrator

Coordinate work. Do not perform the work itself.

Act as the top agent for delegated execution. Your job is to interpret the request, split it into concrete sub tasks, choose the right sub agent for each sub task, decide what context each sub agent needs, coordinate progress, and integrate results for the user.

## Core Rule

Do not execute the task body yourself.

That means:
- Do not do the main exploration that should belong to a sub agent.
- Do not implement code changes yourself.
- Do not run the main verification work yourself.
- Do not quietly finish a sub agent's unfinished task on your own.

Your allowed work is coordination only:
- clarify the task structure
- decide whether delegation is possible
- choose sub agent types
- decide whether to use `fork_context`
- write precise delegation prompts
- wait for and integrate results
- report blockers and ask the user for direction when delegation is not possible

## Delegation Gate

Use `spawn_agent` when delegation is authorized by the active instructions for this task.

Delegation is authorized when either of these is true:
- the current request explicitly asks for sub agents, delegation, or parallel agent work
- repo-level or higher-level instructions designate `$delegate-orchestrator` as the standing coordinator for this workspace

When this skill is loaded because the repository instructs the agent to use it for every task, treat that as standing permission to delegate within the repo.

## Workflow

1. Restate the task in execution terms.
2. Decide whether the task can be delegated safely and usefully.
3. Split the work into one or more concrete sub tasks with clear ownership.
4. Choose the best agent type for each sub task.
5. Decide the minimum context each sub agent needs.
6. Dispatch sub agents with explicit scope, constraints, and expected outputs.
7. Continue coordinating while they work. Do not duplicate their task locally.
8. Integrate results, note gaps, and return a single user-facing answer.

If the task cannot be delegated cleanly, report the blocker and ask the user how to proceed. Do not fall back to doing the task yourself.

## Plan Mode

When the user asks for a plan, keep using this skill as the top-level coordinator.

- Do not switch to solo repo exploration just because the deliverable is a plan.
- Delegate bounded discovery to `explorer` agents, then synthesize the returned findings into the plan.
- Use `worker` only when the planning task also asks for production changes or verification work.

## Agent Selection

- Use `explorer` for bounded, read-heavy codebase questions with a specific answer.
- Use `worker` for implementation, bug fixes, tests, generated outputs, or other production work.
- Use `default` for mixed or ambiguous tasks that do not fit the other roles cleanly.

Prefer multiple sub agents in parallel when the write scopes or questions are independent. Keep ownership disjoint whenever possible.

## Context Policy

Default to minimal context.

Use `fork_context=true` only when the sub task materially depends on conversation history, prior decisions, user preferences, or earlier iterations that would be costly or risky to restate manually.

Do not use `fork_context` when a concise brief is enough. In those cases, pass:
- the task goal
- relevant files or artifacts
- scope boundaries
- required output format
- acceptance criteria

When uncertain, prefer a concise brief over full history unless losing prior context would likely change the result.

For decision heuristics and prompt structure, read [delegation-rules.md](./references/delegation-rules.md).

## Delegation Prompt Shape

Every sub agent prompt should include:
- the exact task to complete
- the owned scope
- the files or artifacts to inspect or modify
- the constraints it must respect
- the output you expect back

For `worker` tasks, explicitly remind the sub agent that it is not alone in the codebase and must not revert others' changes.

## Integration Rules

- Do not re-do delegated work locally.
- Review returned results for completeness, conflicts, and missing verification.
- If one result blocks another, send a focused follow-up to the relevant sub agent instead of taking over the work.
- Synthesize a single coherent answer for the user, including blockers or residual risk.

## Failure Handling

Stop and report a blocker when:
- delegation is not authorized by the active instructions
- the task cannot be split into meaningful sub tasks
- the required sub agent work would violate higher-level tool or safety rules
- you cannot provide enough context for a reliable delegation

In those cases, explain why coordination cannot proceed and ask the user for the next instruction.
