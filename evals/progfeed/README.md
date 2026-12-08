# ProgFeed feedback evaluation

This directory contains a small, reproducible **offline evaluation corpus** for
reviewing delivered AI feedback. It does not alter Code Mentor's LangGraph,
production prompts, API, or `MentorLLM` protocol.

## Source and attribution

- Source repository: `umass-ml4ed/progFeed-dataset-public`.
- Source revision used for the current corpus:
  `e020c7c013187dba7b4130991eadc539d115526a`.
- Licence: CC BY 4.0. Keep source attribution and identify derived materials as
  derived when sharing these cases.

The raw source is intentionally ignored by this repository. On Windows, clone
it as a bare repository because the published source contains a filename ending
in `.` that Windows cannot check out:

```bash
git clone --bare --depth 1 https://github.com/umass-ml4ed/progFeed-dataset-public.git \
  data/raw/progfeed/source.git
```

## Raw contract confirmed at the pinned revision

`all_submissions_consolidated.csv` has one row per graded function/test. It
provides anonymized `student_id`, `lab`, `submission_timestamp`, per-test score
and status, `ai_feedback_type`, delivered `ai_feedback_text`, source/function
names, and `code_snippet`.

The current inspection found 17,385 rows, 6,693 submission events and 1,025
submission events with actually delivered feedback. The delivered feedback
breaks down into 739 test-case (`tc`) and 286 natural-language (`nl`) events.

`ai_feedback_type` is an assigned experimental arm, not a quality label.
`ai_feedback_text` is the source of truth that feedback was actually delivered.

## Artefacts

- `inspect_progfeed_raw.py` — safe aggregate inspection of a directory or bare
  Git source; it never emits student IDs, code, or feedback text.
- `prepare_progfeed_feedback_cases.py` — makes one feedback episode per
  delivered feedback/function combination. Raw student identity exists only in
  memory while candidates are selected and is never serialized.
- `select_progfeed_feedback_cases.py` — selects exactly 20 cases with 10 `nl`,
  10 `tc`, predeclared observed-outcome buckets, and unique raw students.
- `progfeed_feedback_cases.jsonl` — full 20-case evaluator corpus. It contains
  post-hoc audit outcomes, so it is **not** for manual blind review.
- `progfeed_feedback_review_cases.jsonl` — 20 input-only cases in
  outcome-independent order, intended for manual blind review.
- `selection_manifest.csv` — safe provenance and selection buckets only; it
  contains neither raw nor reversible student/feedback identifiers.
- `review_rubric.md` / `review_results.csv` — manual blind-review template.
- `../run_progfeed_feedback_eval.py` — contract checker and optional external
  LLM evaluator.

## Leakage and identity boundary

The LLM input includes only the current submitted function, contemporaneous
per-test evidence, delivered feedback text, and an explicit context note.

For each feedback event, the first later submission of the same student, lab,
source file and function is used only for:

```text
expected.post_feedback_outcome_for_audit_only
```

Its `later_submission_observed` and `test_pass_rate_delta` values never enter
the evaluator payload. They are observational post-hoc metadata, not causal
proof that feedback caused an improvement.

Do manual review only from `progfeed_feedback_review_cases.jsonl` and the
rubric. Do not open the full evaluator corpus or manifest until the blind pass
has been recorded. The serialized artifacts omit raw `student_id` and avoid
reversible deterministic hashes.

## Reproduce and verify

Run modules from the project root. The selector uses exclusive file creation,
so choose a **new empty output directory** rather than overwriting the checked-in
artifacts:

```bash
python -m evals.progfeed.inspect_progfeed_raw \
  --root data/raw/progfeed/source.git

OUT="$TMPDIR/progfeed-reproduction"
mkdir "$OUT"

python -m evals.progfeed.select_progfeed_feedback_cases \
  --raw-root data/raw/progfeed/source.git \
  --cases "$OUT/progfeed_feedback_cases.jsonl" \
  --review-cases "$OUT/progfeed_feedback_review_cases.jsonl" \
  --manifest "$OUT/selection_manifest.csv"

python -m evals.run_progfeed_feedback_eval \
  --dataset "$OUT/progfeed_feedback_cases.jsonl" \
  --manifest "$OUT/selection_manifest.csv" \
  --raw-root data/raw/progfeed/source.git \
  --mode check
```

`--mode mock` validates result serialization but deliberately does not claim to
assess feedback quality. `--mode real` requires `OPENAI_API_KEY`, the optional
LLM dependency (`python -m pip install -e ".[llm]"`), and a new output path.