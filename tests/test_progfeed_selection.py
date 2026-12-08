from __future__ import annotations

import json

from evals.progfeed.prepare_progfeed_feedback_cases import FeedbackCandidate
from evals.progfeed.select_progfeed_feedback_cases import (
    SelectionError,
    build_blind_review_cases,
    build_selection_manifest,
    outcome_bucket,
    select_cases,
)


def make_candidate(index: int, feedback_type: str, outcome: str, student: str, lab: str) -> FeedbackCandidate:
    later = outcome != "no_later"
    delta = {"improved": 0.5, "unchanged_or_worse": 0.0, "no_later": None}[outcome]
    case = {
        "id": f"candidate-{index:03d}",
        "source": {
            "dataset": "ProgFeed",
            "feedback_type": feedback_type,
            "assignment_id": lab,
            "source_revision": "test-revision",
            "language": "python",
            "truncated_fields": [],
        },
        "input": {"student_code": "secret code", "candidate_feedback": "secret feedback"},
        "expected": {
            "post_feedback_outcome_for_audit_only": {
                "later_submission_observed": later,
                "outcome_basis": "test",
                "test_pass_rate_delta": delta,
            }
        },
    }
    return FeedbackCandidate(
        case=case,
        student_identity=student,
        sort_key=(student, lab, f"2025-10-01-10-00-{index:02d}", f"source-{index}", "function", feedback_type),
    )


def representative_candidates() -> list[FeedbackCandidate]:
    candidates: list[FeedbackCandidate] = []
    quotas = {
        ("nl", "improved"): 5,
        ("nl", "unchanged_or_worse"): 3,
        ("nl", "no_later"): 2,
        ("tc", "improved"): 5,
        ("tc", "unchanged_or_worse"): 3,
        ("tc", "no_later"): 2,
    }
    index = 1
    for (feedback_type, outcome), count in quotas.items():
        for offset in range(count):
            candidates.append(make_candidate(index, feedback_type, outcome, f"student_{index:04d}", f"lab{offset % 5:02d}"))
            index += 1
    return candidates


def test_select_cases_returns_exactly_twenty_with_requested_coverage() -> None:
    selected = select_cases(representative_candidates())

    assert len(selected) == 20
    assert {case["id"] for case in selected} == {f"progfeed-{index:02d}" for index in range(1, 21)}
    assert {case["source"]["feedback_type"] for case in selected} == {"nl", "tc"}
    assert all("student_id" not in case["source"] for case in selected)
    assert all("feedback_id_hash" not in case["source"] for case in selected)


def test_selection_is_deterministic_when_input_order_changes() -> None:
    forward = select_cases(representative_candidates())
    reverse = select_cases(list(reversed(representative_candidates())))

    assert json.dumps(forward, sort_keys=True) == json.dumps(reverse, sort_keys=True)


def test_selection_rejects_insufficient_candidate_coverage() -> None:
    candidates = representative_candidates()[:-1]

    try:
        select_cases(candidates)
    except SelectionError as error:
        assert "no_later" in str(error)
    else:
        raise AssertionError("Expected SelectionError")


def test_outcome_bucket_keeps_unknown_delta_separate() -> None:
    candidate = make_candidate(99, "nl", "improved", "student_0099", "lab05")
    candidate.case["expected"]["post_feedback_outcome_for_audit_only"]["test_pass_rate_delta"] = None

    assert outcome_bucket(candidate.case) == "unknown"


def test_blind_review_cases_exclude_audit_outcomes_and_identity_tokens() -> None:
    blind_cases = build_blind_review_cases(select_cases(representative_candidates()))

    assert len(blind_cases) == 20
    assert all("expected" not in case for case in blind_cases)
    assert "student_0001" not in json.dumps(blind_cases, ensure_ascii=False)


def test_manifest_does_not_include_case_text_or_student_identity() -> None:
    manifest = build_selection_manifest(select_cases(representative_candidates()))

    assert "secret code" not in manifest
    assert "secret feedback" not in manifest
    assert "student_0001" not in manifest
    assert "case_id,feedback_type,lab,outcome_bucket" in manifest