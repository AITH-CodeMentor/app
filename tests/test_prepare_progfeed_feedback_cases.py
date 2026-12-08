from __future__ import annotations

import json
from pathlib import Path

from evals.progfeed.prepare_progfeed_feedback_cases import build_cases


HEADERS = [
    "student_id", "lab", "submission_timestamp", "test_name", "score", "max_score", "status",
    "testcase_mask", "ai_feedback_type", "ai_feedback_text", "source_file", "function_name",
    "code_snippet", "function_changed",
]


def write_source(root: Path, rows: list[dict[str, str]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lines = [",".join(HEADERS)]
    for row in rows:
        lines.append(",".join(json.dumps(row.get(header, "")) for header in HEADERS))
    (root / "all_submissions_consolidated.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def row(**changes: str) -> dict[str, str]:
    record = {
        "student_id": "student_0001",
        "lab": "lab05",
        "submission_timestamp": "2025-10-01-10-00-00",
        "test_name": "test_prime",
        "score": "0",
        "max_score": "1",
        "status": "failed",
        "testcase_mask": "[0]",
        "ai_feedback_type": "nl",
        "ai_feedback_text": "Check the loop boundary for the final candidate.",
        "source_file": "is_prime.py",
        "function_name": "is_prime",
        "code_snippet": "def is_prime(n):\n    return False",
        "function_changed": "False",
    }
    record.update(changes)
    return record


def test_case_input_excludes_later_submission_and_audit_outcome(tmp_path: Path) -> None:
    write_source(tmp_path, [
        row(),
        row(
            submission_timestamp="2025-10-01-10-05-00",
            score="1",
            status="passed",
            ai_feedback_type="no_feedback",
            ai_feedback_text="",
            code_snippet="def is_prime(n):\n    return True",
            function_changed="True",
        ),
    ])

    cases = build_cases(tmp_path, source_revision="test-revision")

    assert len(cases) == 1
    case = cases[0]
    encoded_input = json.dumps(case["input"], ensure_ascii=False)
    assert "return True" not in encoded_input
    assert "later_submission_observed" not in encoded_input
    assert case["expected"]["post_feedback_outcome_for_audit_only"] == {
        "later_submission_observed": True,
        "outcome_basis": "next_same_function_submission",
        "test_pass_rate_delta": 1.0,
    }


def test_case_never_serializes_raw_or_reversible_student_identity(tmp_path: Path) -> None:
    write_source(tmp_path, [row(student_id="student_0133")])

    case = build_cases(tmp_path, source_revision="test-revision")[0]

    assert "student_id" not in case["source"]
    assert "feedback_id_hash" not in case["source"]
    assert "student_0133" not in json.dumps(case, ensure_ascii=False)


def test_case_keeps_feedback_episode_when_no_later_submission_exists(tmp_path: Path) -> None:
    write_source(tmp_path, [row()])

    case = build_cases(tmp_path, source_revision="test-revision")[0]

    assert case["expected"]["post_feedback_outcome_for_audit_only"] == {
        "later_submission_observed": False,
        "outcome_basis": "no_later_same_function_submission",
        "test_pass_rate_delta": None,
    }


def test_case_marks_truncation_without_fabricating_content(tmp_path: Path) -> None:
    long_code = "x" * 4_100
    long_feedback = "f" * 3_100
    write_source(tmp_path, [row(code_snippet=long_code, ai_feedback_text=long_feedback)])

    case = build_cases(tmp_path, source_revision="test-revision")[0]

    assert len(case["input"]["student_code"]) == 4_000
    assert len(case["input"]["candidate_feedback"]) == 3_000
    assert case["input"]["available_context_note"] == "student_code and candidate_feedback were truncated"
    assert case["source"]["truncated_fields"] == ["candidate_feedback", "student_code"]
