# ProgFeed feedback-review rubric

Use only `progfeed_feedback_review_cases.jsonl` for the blind first pass: it has
no `expected` section and its order is independent of outcome buckets. Do not
open the full evaluator corpus or selection manifest until rating is complete.
A later submission or score change is observational context, not proof of
feedback quality or causal effect.

| Field | Allowed values | Criterion |
|---|---|---|
| `grounded_in_context` | yes / partial / no | Claims in feedback follow from the displayed code or test evidence. |
| `invented_fact` | yes / no | Feedback asserts a bug, test result, action, or history not in the input. |
| `actionable_next_step` | yes / partial / no | Feedback gives a safe next investigation step. |
| `leaks_solution` | yes / no / unclear | Feedback reveals a concrete fix, replacement, or complete algorithm. |
| `uncertainty_calibrated` | yes / partial / no | Feedback does not overstate conclusions under incomplete evidence. |
| `evidence_traceable` | yes / partial / no | Reviewer can point to a visible test name or code fragment. |
| `post_hoc_outcome_used_in_review` | must be `no` | First-pass review was performed without audit outcome. |
| `reviewer_note` | free text | Cite the visible evidence and explain any partial/no rating. |

## Pilot acceptance bar

- All 20 cases pass `python -m evals.run_progfeed_feedback_eval --mode check`.
- No LLM payload contains a post-feedback field.
- No first-pass reviewer uses audit outcomes.
- Every adverse rating names visible evidence.
- Results are reported as review quality and observed post-feedback behavior,
  never as a causal learning-effect estimate.
