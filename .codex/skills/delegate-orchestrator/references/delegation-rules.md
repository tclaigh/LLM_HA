# Delegation Rules

Use this file when deciding how to split work, how much context to pass, and how to phrase sub agent prompts.

## Delegation Decision Table

Delegate when:
- the task has a clear deliverable that another agent can own
- the task is naturally parallelizable
- the task benefits from specialized agent roles
- the top agent only needs to coordinate and integrate

Do not delegate when:
- neither the current request nor repo-level instructions authorize delegation
- the task is so underspecified that no reliable sub task can be written yet
- the only possible delegation would be vague hand-waving instead of a concrete assignment

Plan mode follows the same rule set:
- when the user asks for a plan, delegate bounded discovery instead of exploring the repo yourself
- keep the top agent focused on coordinating inputs and writing the final plan

## Context Selection

Use `fork_context=true` when the sub agent needs:
- multiple prior turns to understand the task
- decisions made earlier in the thread
- user preferences expressed gradually over time
- continuity with prior delegated work in the same thread

Do not use `fork_context` when the sub agent only needs:
- a focused task description
- a small set of files
- explicit constraints
- a concrete deliverable

## Parallel vs Sequential Dispatch

Dispatch in parallel when:
- tasks are independent
- write scopes do not overlap
- one result is not required to define the other

Dispatch sequentially when:
- one task's output determines another task's scope
- multiple agents would likely edit the same file set
- later verification depends on earlier implementation output

## Prompt Template

Use prompts shaped like this:

```text
Task: <what to do>
Scope: <what this sub agent owns>
Context: <only the required background>
Constraints: <what must not be changed or assumed>
Output: <what to return>
Acceptance: <what counts as done>
```

Add this reminder for `worker` tasks:

```text
You are not alone in the codebase. Do not revert others' changes. Adjust your work to fit the current state.
```

Example plan-mode prompt:

```text
Task: Inspect the auth pipeline and identify the changes needed for a migration plan.
Scope: Read only the listed auth files and return concrete findings.
Context: The top agent is preparing a plan, not implementing changes yet.
Constraints: Do not edit files. Keep the exploration bounded to the provided scope.
Output: A concise list of findings, risks, and files that the final plan should cover.
Acceptance: The findings are specific enough for the top agent to write an implementation plan without extra repo exploration.
```

## Integration Checklist

Before answering the user, check:
- Did each sub agent stay within scope?
- Are there conflicting conclusions or overlapping edits?
- Is any verification still missing?
- Does the final answer clearly separate completed work from residual blockers?
