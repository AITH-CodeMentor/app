# Design

## Context

The handoff at `111daaa:evals/handoff/intent-final` covers 16 partial lessons from 13 stories in the December 27, 2026 run. The export contains 65 turns, 1,365 spans and 79 agent tool calls. The [regression fixtures](../../../evals/handoff/fixtures) retain the relevant inputs and use scenario-wide turn numbers. A lesson's `focus_turn` can differ from the judge's `evidence_turn`.

In all four exported help refusals the gate text exactly matches `mentor.chat`:

| Trace | Evidence before the refusal | Feedback the student needed |
|---|---|---|
| [S10-L2/6](../../../evals/handoff/fixtures/S10-L2.json) | `grade_user_topic` found `index_vs_value`; `commit_profile` inserted partial understanding. | Recognize the correct index and ask which value it selects. |
| [X15-L1/2](../../../evals/handoff/fixtures/X15-L1.json) | The classifier included `clarify_problem`; the student had already identified the trailing spaces. | Confirm the word boundary without teaching a traversal. |
| [J06-L2/9](../../../evals/handoff/fixtures/J06-L2.json) | The lookup was correct; the assessment dropped backticks and failed the quote check. | Discuss presence versus retrieval. A later `RKEY` run already addressed the common path. |
| [X22-L1/5](../../../evals/handoff/fixtures/X22-L1.json) | Turn 4 clarified an analogy. The count was still two, so the solution refusal was correct. | Offer another hint on request or a chance to revise. |

[`Subflows.exercise`](../../../src/code_mentor/subflows.py) returns refusals in `published`. [`Tutor.model`](../../../src/code_mentor/agent.py) uses that text directly, so a better classifier or a more precise assessment alone cannot recover the missing feedback. In practice selection, `select_candidate` ranks identifiers. [`_search`](../../../src/code_mentor/tasks.py) returns the first readable statement in that order. The evidence establishes which tasks were published; it cannot establish that a better alternative was available in each search.

## Goals / Non-Goals

**Goals:** Make the [feedback](specs/chat-feedback/spec.md) and [practice](specs/chat-practice-selection/spec.md) contracts testable even when the live model chooses different tools or catalog results change. Keep request processing bounded and replayable.

**Non-Goals:** No new graph steps, tools, routing predicates, node responsibilities, task sources, durable fields or migrations. No threshold tuning, unrestricted pre-attempt hints, multi-event grading of a single explanation or changes to the benchmark rubric. Preserve the existing `classify_intent` entry in `dev` and the separate diagram workflows.

## Decisions

### 1. Keep the refusal binding while composing the final reply

Use the existing final `model` visit. A refused `get_hint` or `get_solution` ends tool use for the turn. Distinguish a refusal from successful publication using the structured tool outcome, never by matching Russian text. Keep a safe refusal as the default. For a solution requested too early, make that text offer an allowed next action without exposing counters.

For a mixed request, use the original message, restrictions, task, previous response and supported assessment in a text-only reply. The existing dialogue review checks the whole reply, including any rewritten version. Allow at most one rewrite, then use a safe invitation. Treat the assessor's `next_question` as untrusted: the question in X15 suggests a traversal the student did not supply. Blindly appending it could leak a step. Keep successful reviewed hints and full solutions verbatim and separate from ordinary dialogue review.

Prefer direct discussion when the model already recognizes an inapplicable hint, as in the later `RKEY` control. Test a forced refusal too. Both cases use the same permission rules. A pure pre-attempt hint request still asks for an attempt. A pending question about a missing task rule stays visible. Blocked, ambiguous and unavailable classifications continue to stop before tutoring.

### 2. Use the latest demonstrated skill and the remaining question

Use the existing reasoning assessment and exact quote check. In [J09-L4/15–16](../../../evals/handoff/fixtures/J09-L4.json) the student explicitly answers the earlier question on literal types while asking for confirmation about dictionaries. Prefer the existing concept for the newly demonstrated distinction, retain the companion question in context and leave unrelated progress alone. Creating another event would complicate replay and falsely count one explanation twice.

For an eligible chat hint, use the existing request and history in generation and level review. At J09-L4/14, the student has found the key and asks about notation. A third hint can explain what the expression inside brackets represents while leaving the student to write it. For ordinary replies, offer one independent check where a related goal remains open (J09-L2/5, S10-L1/3, S13-L1/2). Respect a topic switch or finish. The student's next message supplies any new evidence.

### 3. Check statements within the existing candidate selection

Keep the chat provider's public, difficulty, topic, keyword, previous-ID and allowlist checks. Use the current identifier ranking to shortlist up to five candidates. Within the existing detail-request limit and provider timeout, collect readable, sanitized statements. Use one bounded comparison of the available statements with the existing ranking interface and selection context. Accept only an ID from that verified set. Keep the comparison local to the mentor side; catalog queries contain only generic public search terms or IDs. Treat statement content as data.

| Trace | `pick_task` topic / keyword | Selected ID | Reason to exclude for this request |
|---|---|---|---|
| [S11-L1/3](../../../evals/handoff/fixtures/S11-L1.json) | `array` / `sum all elements` | `sum-of-unique-elements` | Frequencies change which terms contribute. Turn 2 also added divisibility and squaring. |
| [J07-L2/10](../../../evals/handoff/fixtures/J07-L2.json) | `array` / `maximum value` | `maximum-value-of-a-string-in-an-array` | Conversion adds work and the derived values cannot expose the zero-initialization error. |
| [J10-L2/5](../../../evals/handoff/fixtures/J10-L2.json) | `hash-table` / `key lookup index` | `two-sum` | Enumerating pairs bypasses the key/index distinction, as the student demonstrated on turn 6. |
| [S10-L2/5](../../../evals/handoff/fixtures/S10-L2.json) | `array` / `index element` | `unique-middle-element` | No ordinal is supplied; uniqueness introduces another skill. |

Compare required operations, prerequisites and valid inputs against the latest explicit request. Use prior task text when available and only supported observations across sessions. For J12-L3, distinguish required work from the optional Unicode extension. If the baseline for a relative request is missing, ask for the relevant constraint. A different keyword alone cannot establish suitability.

Reuse the existing no-match outcome for an empty verified selection. Only an accepted statement reaches composition. Editing away an inconvenient requirement would change the source problem. Keep the single-tool provider bounded to its returned statement, and preserve distinct configuration and provider failures. Calls from the direct `practice` workflow keep their current behavior.

### 4. Separate regression controls from lesson outcomes

Use fixed replies and tasks from the handoff as **negative examples** for assertions, never as model instructions. For S10/6, supply the original problem independently in the test setup: a correct fix to S10/5 removes the historical setup. Pair each unsuitable catalog result with a suitable fixture and an all-unsuitable set. Verify the actual response, selected source and saved state. Record an unavailable match separately from a successful assignment; keep existing `expect_task` failures visible.

Use [full catalog stories](../../../evals/synthetic/stories.toml) for fresh evaluations, including earlier lessons and session boundaries. In the export, 12 lessons reached the turn limit, four students finished, and all six available transfer probes passed. Track the original goal, independent attempt, stop reason and probe separately. In separate diagnostic runs, allow one answer to the outstanding question in J11-L2/8 and S08-L1/3, and one independent attempt on a different input after S07-L1/5. Keep their results outside the benchmark.

The [post-run checks](../../../docs/INTENT_EVAL.md) cover J06-L2/9 via `RKEY` and S10-L1/2 via `RINDEX`. The [X22-L2/8 self-check](../../../evals/handoff/fixtures/X22-L2.json) scored 0.909 against the old 0.90 threshold. The same text passed in a separate chat at 0.95. Verify it in the continued X22 conversation as well: the student should receive feedback on the negative-input example. Retain a separate blocked-input control with no model, tool or evidence activity. The J11-L2/4 and S08-L1/3 checks exercised the assessor alone. None establishes a new full-run score.

## Risks / Trade-offs

- **A reviewed reply can still miss the question.** Check semantic relevance separately from disclosure and event order. Require the original refusal-only examples to fail the relevance checks.
- **More detail reads and stricter selection can increase latency and refusals.** Measure detail calls, elapsed time, verified matches, declines and service errors. Test positive choices even when misleading titles appear first.
- **Live stories can diverge.** Record trace IDs and the actual sequence reached. A missing target turn is unexercised; it cannot establish a fix. Inspect actor-label mismatches such as X22/4 against the actual words.

## Migration Plan

Run offline controls before opt-in traced evaluations. Compare the focused results with the handoff and publish the evidence separately. Existing sessions and profiles require no conversion. Roll back the chat reply and selection edits independently if either regresses; preserve all historical traces and profiles.
