# Proposal

## Why

In the [December 27 example](../../../evals/handoff/fixtures/S10-L2.json), a student correctly identified the middle index but counted the wrong value. The mentor recorded that distinction and then showed only a refusal; the preceding exercise had already turned a request for simple indexing into a frequency problem.

## What Changes

- Answer the parts of a chat message that are safe to discuss even when a hint or full solution is unavailable. Address the student's reasoning or question in the same turn and give a concrete way to continue.
- Keep approved hints focused on the student's current difficulty. When the student explains one part correctly, distinguish that progress from independently solving the task.
- Check the actual practice statement against the requested skill, prior mistake and requested change in difficulty. If no suitable public task is available, say so and preserve the current lesson.
- Test both the visible reply and the recorded evidence. Use the exported turns as fixed regression examples and evaluate complete stories separately, recording where a lesson ended before the student could respond.

## Capabilities

### New Capabilities

- `chat-feedback`: Safe, relevant feedback for student reasoning, clarifications and requests for help in `mode=chat`.
- `chat-practice-selection`: Selection of a grounded practice task that exercises the skill the student asked to practice in `mode=chat`.

### Modified Capabilities

## Impact

- Affects chat reply composition and practice selection in `src/code_mentor/{agent,subflows,llm,tasks}.py`, their tests, and focused controls under `evals/synthetic/`.
- Preserves graph nodes, responsibilities, routing conditions and edges, all seven tools, the HTTP and persistence contracts, the three-hint policy, and the `own` and `practice` workflows.
- Uses the existing model and MCP provider. Checking candidate statements can add latency. A narrow request may yield fewer assignments; measure successful matches and refusals separately.
- The [measured baseline and subsequent spot checks](../../../docs/INTENT_EVAL.md) stay separate. This change does not revise the historical results, guard threshold, benchmark turn limits or judging rubric.
