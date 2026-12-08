from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from evals.progfeed.inspect_progfeed_raw import ProgFeedRawError, inspect_source


REQUIRED_HEADERS = [
    "student_id",
    "lab",
    "submission_timestamp",
    "test_name",
    "score",
    "max_score",
    "status",
    "testcase_mask",
    "ai_feedback_type",
    "ai_feedback_text",
    "source_file",
    "function_name",
    "code_snippet",
    "function_changed",
]


def write_consolidated_csv(root: Path, *, headers=REQUIRED_HEADERS, rows=None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rows = rows or [
        [
            "student_0001",
            "lab05",
            "2025-10-01-10-00-00",
            "test_prime",
            "0",
            "1",
            "failed",
            "[0]",
            "nl",
            "The loop stops before the final candidate.",
            "is_prime.py",
            "is_prime",
            "def is_prime(n):\n    return False",
            "False",
        ]
    ]
    text = ",".join(headers) + "\n" + "\n".join(",".join(f'\"{value}\"' for value in row) for row in rows
    ) + "\n"
    (root / "all_submissions_consolidated.csv").write_text(text, encoding="utf-8")


def test_inspect_source_reports_safe_aggregates(tmp_path: Path) -> None:
    write_consolidated_csv(tmp_path)

    summary = inspect_source(tmp_path)

    assert summary.source_kind == "directory"
    assert summary.row_count == 1
    assert summary.submission_count == 1
    assert summary.delivered_feedback_count == 1
    assert summary.delivered_feedback_by_type == {"nl": 1}
    assert summary.has_parseable_submission_timestamps is True
    serialized = str(asdict(summary))
    assert "student_0001" not in serialized
    assert "return False" not in serialized
    assert "loop stops" not in serialized.lower()


def test_inspect_source_rejects_missing_csv(tmp_path: Path) -> None:
    with pytest.raises(ProgFeedRawError, match="all_submissions_consolidated.csv"):
        inspect_source(tmp_path)


def test_inspect_source_rejects_missing_required_headers(tmp_path: Path) -> None:
    headers = [header for header in REQUIRED_HEADERS if header != "code_snippet"]
    write_consolidated_csv(tmp_path, headers=headers)

    with pytest.raises(ProgFeedRawError, match="code_snippet"):
        inspect_source(tmp_path)


def test_inspect_source_rejects_unparseable_submission_timestamp(tmp_path: Path) -> None:
    rows = [
        [
            "student_0001", "lab05", "not-a-date", "test_prime", "0", "1", "failed", "[0]",
            "nl", "Try again.", "is_prime.py", "is_prime", "def is_prime(n): return False", "False",
        ]
    ]
    write_consolidated_csv(tmp_path, rows=rows)

    with pytest.raises(ProgFeedRawError, match="submission_timestamp"):
        inspect_source(tmp_path)
