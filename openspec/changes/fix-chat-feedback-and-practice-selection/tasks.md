# Tasks

## 1. Answer permitted questions when help is declined

- [x] 1.1 Reproduce S10-L2/6 and X15-L1/2 in `tests/test_agent_chat.py` with the original tasks, student messages, assessments and forced refusals. Verify that the historical replies fail the student-facing criteria in [chat-feedback](specs/chat-feedback/spec.md) even though their profile and hint counts match.
- [x] 1.2 Preserve the refusal outcome through `Subflows.exercise` and `Tutor.tools` so the final `model` visit can respond to the permitted parts without calling more tools. Test both direct discussion and forced refusal, including a pure hint request, an unanswered clarification and J06-L2/9 after correct code.
- [x] 1.3 Apply the existing disclosure review to mixed-request prose. Test a leaking assessment question, a successful rewrite, two rejected drafts, and `no_code`, `no_hints`, `no_solution` and `verdict_only`. Verify that only safe text reaches the student and history.
- [x] 1.4 Give an actionable early-solution refusal. Reproduce X22-L1/4–5 with two hints and a clarification, then explicitly request a third hint. Check that the early solution request expires and that a fresh request after hint three produces exactly one full solution.
- [x] 1.5 Extend `tests/test_tracing.py` and chat replay tests. Check one classification, grounded assessment before assistance, no help event on refusal, unchanged lesson state, and identical replay without extra traces or writes. Document the permitted responses in the README chat examples.

## 2. Keep feedback aligned with demonstrated progress

- [x] 2.1 Focus chat hint generation and review on the student's remaining question. Test J09-L4/14 for a third-level explanation of bracket lookup without a replacement line. Verify that accepted hints and safe fallbacks are published verbatim and the normal rewrite limit holds.
- [x] 2.2 Use verbatim evidence and the existing concept for an explicitly resolved difficulty. Test J09-L4/15–16 for updated literal-type progress, preserved history and one observation. For J06-L2/9, test both a valid marked-up quote and a dropped-backtick quote that must produce no write.
- [x] 2.3 Add concise invitations for independent application where the original goal is unfinished. Cover J09-L2/5, S10-L1/3 and S13-L1/2, plus topic-switch, finish and verdict-only controls. Verify that a correct explanation alone never yields a corrected program event.
- [x] 2.4 Add focused reply checks and document their expected outcomes in `evals/synthetic/README.md`. Run `python -m pytest -q tests/test_agent_chat.py tests/test_hint_judge_contract.py tests/test_tracing.py tests/test_profile.py` and confirm no protected response or profile regressions.

## 3. Verify practice against the requested skill

- [x] 3.1 Add paired fake-catalog cases in `tests/test_mcp_sandbox_adapters.py` for S11-L1/2–3, J07-L2/10, J10-L2/5 and S10-L2/5. For each, include a misleading first result, a fitting alternative and a case with no match. Verify that the recorded mismatches fail the [selection criteria](specs/chat-practice-selection/spec.md).
- [x] 3.2 Extend chat selection to compare sanitized statements from the bounded shortlist against the request, supported profile context and prior work. Test that only a verified ID can reach composition, at most five distinct details are requested, and private context stays out of MCP arguments. Cover single-tool results and direct `practice` compatibility.
- [x] 3.3 Test changes in difficulty with S11 and J12 examples. Check that a simpler task removes the named prerequisites, an optional extension alone cannot establish progression, and missing baseline information prompts clarification.
- [x] 3.4 Preserve the current lesson on no match, including pending work and any valid assessment from the turn. Extend `test_no_candidate_keeps_active_lesson_and_hint_budget` to check replay and the next eligible hint. Verify distinct provider errors and that a genuine replacement resets the attempt and hint budget.
- [x] 3.5 Document the selection limits and no-match behavior in `README.md`. Run `python -m pytest -q tests/test_mcp_sandbox_adapters.py tests/test_assignment_contracts_extended.py tests/test_agent_chat.py` and check source fidelity, filtering and failure cases.

## 4. Verify the handoff scenarios

- [x] 4.1 Add separate diagnostic controls for one additional student reply in J11-L2 and S08-L1 and an independent attempt on a different input after S07-L1. Verify in `tests/test_synthetic_eval.py` that baseline story lengths and scoring stay unchanged. Document the controls and how to report stop reasons and transfer results separately.
- [x] 4.2 Run `python -m pytest -q -rs` including graph parity and wiring checks. Record skips and confirm the registered nodes, transitions, routing predicates, tool set and direct workflows are unchanged.
- [x] 4.3 Run traced `RINT`, `RKEY`, `RINDEX` and focused refusal controls in fresh output directories. Check that the exact X22-L2/8 self-check receives feedback at the current threshold, while the separate blocked-input control stops before the model. Verify that `RINDEX` covers S10-L1/2 and the independent S10-L2/6 control exercises the original middle-value question.
- [x] 4.4 Run complete stories S07, S08, S10, S11, S13, J06, J07, J09, J10, J11, J12, X15 and X22 with tracing and their original lesson boundaries. Run `python -m evals.synthetic.audit <run-dir>` for each traced run; require zero mismatches and review every `inspect` item against the actual dialogue.
- [x] 4.5 Report the observed turns and trace IDs alongside each handoff case in `docs/INTENT_EVAL.md`. Separate unexercised cases, independent attempts, goal outcomes and transfer probes. Report matching assignments, no matches, provider failures, detail calls and latency separately. Keep the historical benchmark and follow-up results clearly dated and distinct.
