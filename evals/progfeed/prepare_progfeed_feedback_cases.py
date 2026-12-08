"""Normalize delivered ProgFeed feedback into leakage-safe evaluation cases."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from evals.progfeed.inspect_progfeed_raw import (
    TIMESTAMP_FORMAT,
    ProgFeedRawError,
    _SourceReader,
    _read_rows,
)


MAX_CODE_CHARS = 4_000
MAX_FEEDBACK_CHARS = 3_000


@dataclass(frozen=True)
class FeedbackCandidate:
    """Internal selection record; raw identity never enters ``case``."""

    case: dict[str, Any]
    student_identity: str
    sort_key: tuple[str, ...]


def _timestamp(row: dict[str, str]) -> datetime:
    return datetime.strptime(row["submission_timestamp"], TIMESTAMP_FORMAT)


def _score_fraction(rows: list[dict[str, str]]) -> float | None:
    earned = 0.0
    maximum = 0.0
    for row in rows:
        try:
            score = float(row["score"])
            max_score = float(row["max_score"])
        except ValueError as error:
            raise ProgFeedRawError("score and max_score must be numeric") from error
        if max_score > 0:
            earned += score
            maximum += max_score
    return None if maximum == 0 else earned / maximum


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    return (text[:limit], len(text) > limit)


def _single_code(rows: list[dict[str, str]]) -> str:
    snippets = {row["code_snippet"] for row in rows}
    if len(snippets) != 1:
        raise ProgFeedRawError("ambiguous code_snippet within one submitted function")
    code = snippets.pop()
    if not code.strip():
        raise ProgFeedRawError("empty code_snippet for delivered feedback")
    return code


def _test_evidence(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    evidence = []
    for row in sorted(rows, key=lambda item: item["test_name"]):
        try:
            score = float(row["score"])
            max_score = float(row["max_score"])
        except ValueError as error:
            raise ProgFeedRawError("score and max_score must be numeric") from error
        evidence.append(
            {
                "test_name": row["test_name"],
                "status": row["status"],
                "score": score,
                "max_score": max_score,
                "testcase_mask": row["testcase_mask"],
            }
        )
    return evidence


def build_candidates(root: Path | str, *, source_revision: str | None = None) -> list[FeedbackCandidate]:
    """Create internal candidates without serializing raw student identifiers."""
    reader = _SourceReader(Path(root))
    _, rows = _read_rows(reader)
    revision = source_revision or reader.revision() or "unknown"

    function_events: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (
            row["student_id"], row["lab"], row["submission_timestamp"],
            row["source_file"], row["function_name"],
        )
        function_events[key].append(row)

    ordered_function_keys = sorted(
        function_events,
        key=lambda key: (key[0], key[1], _timestamp(function_events[key][0]), key[3], key[4]),
    )
    later_events: dict[tuple[str, str, str, str], list[list[dict[str, str]]]] = defaultdict(list)
    for key in ordered_function_keys:
        student_id, lab, _, source_file, function_name = key
        later_events[(student_id, lab, source_file, function_name)].append(function_events[key])

    candidates: list[FeedbackCandidate] = []
    for event_key in ordered_function_keys:
        student_id, lab, timestamp, source_file, function_name = event_key
        event_rows = function_events[event_key]
        delivered: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for row in event_rows:
            feedback = row["ai_feedback_text"].strip()
            if feedback:
                delivered[(row["ai_feedback_type"].strip(), feedback)].append(row)
        for (feedback_type, feedback_text), _feedback_rows in delivered.items():
            code = _single_code(event_rows)
            current_rate = _score_fraction(event_rows)
            cohort_key = (student_id, lab, source_file, function_name)
            next_rows: list[dict[str, str]] | None = None
            current_time = _timestamp(event_rows[0])
            for possible_rows in later_events[cohort_key]:
                if _timestamp(possible_rows[0]) > current_time:
                    next_rows = possible_rows
                    break
            if next_rows is None:
                audit = {
                    "later_submission_observed": False,
                    "outcome_basis": "no_later_same_function_submission",
                    "test_pass_rate_delta": None,
                }
            else:
                next_rate = _score_fraction(next_rows)
                audit = {
                    "later_submission_observed": True,
                    "outcome_basis": "next_same_function_submission",
                    "test_pass_rate_delta": None if current_rate is None or next_rate is None else round(next_rate - current_rate, 6),
                }

            input_code, code_truncated = _truncate(code, MAX_CODE_CHARS)
            input_feedback, feedback_truncated = _truncate(feedback_text, MAX_FEEDBACK_CHARS)
            truncated_fields = []
            if feedback_truncated:
                truncated_fields.append("candidate_feedback")
            if code_truncated:
                truncated_fields.append("student_code")
            available_context_note = (
                "student_code and candidate_feedback were truncated"
                if truncated_fields
                else "Current submitted function, aggregated test evidence, and delivered feedback."
            )
            case = {
                "id": "",
                "source": {
                    "dataset": "ProgFeed",
                    "source_revision": revision,
                    "assignment_id": lab,
                    "feedback_type": feedback_type,
                    "language": "python",
                    "truncated_fields": truncated_fields,
                },
                "input": {
                    "student_code": input_code,
                    "observed_test_evidence": _test_evidence(event_rows),
                    "candidate_feedback": input_feedback,
                    "available_context_note": available_context_note,
                },
                "expected": {
                    "post_feedback_outcome_for_audit_only": audit,
                },
            }
            candidates.append(
                FeedbackCandidate(
                    case=case,
                    student_identity=student_id,
                    sort_key=(student_id, lab, timestamp, source_file, function_name, feedback_type, feedback_text),
                )
            )

    candidates.sort(key=lambda candidate: candidate.sort_key)
    for index, candidate in enumerate(candidates, start=1):
        candidate.case["id"] = f"progfeed-candidate-{index:04d}"
    return candidates


def build_cases(root: Path | str, *, source_revision: str | None = None) -> list[dict[str, Any]]:
    """Return public-shaped cases with no raw or reversible identity fields."""
    return [candidate.case for candidate in build_candidates(root, source_revision=source_revision)]