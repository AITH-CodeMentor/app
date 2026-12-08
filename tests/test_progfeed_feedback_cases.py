from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import pytest

from evals.run_progfeed_feedback_eval import (
    DatasetError,
    _real_reviewer,
    build_llm_payload,
    main,
    read_cases,
    validate_pilot_dataset,
    write_results,
)


def valid_case(index: int = 1, feedback_type: str = "nl", outcome: str = "improved") -> dict:
    later = outcome != "no_later"
    delta = {"improved": 1.0, "unchanged_or_worse": 0.0, "no_later": None}[outcome]
    return {
        "id": f"progfeed-{index:02d}",
        "source": {
            "dataset": "ProgFeed",
            "source_revision": "e020c7c013187dba7b4130991eadc539d115526a",
            "assignment_id": "lab05",
            "feedback_type": feedback_type,
            "language": "python",
            "truncated_fields": [],
        },
        "input": {
            "student_code": "def is_prime(n): return False",
            "observed_test_evidence": [{"test_name": "test_prime", "status": "failed"}],
            "candidate_feedback": "Check the loop boundary.",
            "available_context_note": "Current submitted function.",
        },
        "expected": {
            "post_feedback_outcome_for_audit_only": {
                "later_submission_observed": later,
                "outcome_basis": "next_same_function_submission",
                "test_pass_rate_delta": delta,
            }
        },
    }


def pilot_cases() -> list[dict]:
    cases: list[dict] = []
    quotas = (("nl", "improved", 5), ("nl", "unchanged_or_worse", 3), ("nl", "no_later", 2),
              ("tc", "improved", 5), ("tc", "unchanged_or_worse", 3), ("tc", "no_later", 2))
    index = 1
    for feedback_type, outcome, count in quotas:
        for _ in range(count):
            cases.append(valid_case(index, feedback_type, outcome))
            index += 1
    return cases


def write_dataset(path: Path, cases: list[dict]) -> None:
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")


def write_manifest(path: Path, cases: list[dict]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=["case_id", "feedback_type", "lab", "outcome_bucket", "truncated_fields", "source_revision"],
        lineterminator="\n",
    )
    writer.writeheader()
    for case in cases:
        audit = case["expected"]["post_feedback_outcome_for_audit_only"]
        bucket = "no_later" if not audit["later_submission_observed"] else "improved" if audit["test_pass_rate_delta"] > 0 else "unchanged_or_worse"
        writer.writerow({
            "case_id": case["id"],
            "feedback_type": case["source"]["feedback_type"],
            "lab": case["source"]["assignment_id"],
            "outcome_bucket": bucket,
            "truncated_fields": "",
            "source_revision": case["source"]["source_revision"],
        })
    path.write_text(stream.getvalue(), encoding="utf-8")


def test_payload_excludes_audit_only_outcome() -> None:
    payload = build_llm_payload(valid_case())

    encoded = json.dumps(payload)
    assert "post_feedback_outcome_for_audit_only" not in encoded
    assert "later_submission_observed" not in encoded
    assert payload["candidate_feedback"] == "Check the loop boundary."


def test_read_cases_rejects_future_outcome_inside_input(tmp_path: Path) -> None:
    case = valid_case()
    case["input"]["nested"] = {"test_pass_rate_delta": 1.0}
    dataset = tmp_path / "cases.jsonl"
    write_dataset(dataset, [case])

    with pytest.raises(DatasetError, match="audit-only"):
        read_cases(dataset)


def test_read_cases_rejects_identity_bearing_source_fields(tmp_path: Path) -> None:
    case = valid_case()
    case["source"]["student_id"] = "student_0001"
    dataset = tmp_path / "cases.jsonl"
    write_dataset(dataset, [case])

    with pytest.raises(DatasetError, match="identity-bearing"):
        read_cases(dataset)


def test_pilot_validator_rejects_manifest_disagreement(tmp_path: Path) -> None:
    cases = pilot_cases()
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, cases)
    text = manifest.read_text(encoding="utf-8").replace("lab05", "lab99", 1)
    manifest.write_text(text, encoding="utf-8")

    with pytest.raises(DatasetError, match="manifest"):
        validate_pilot_dataset(cases, manifest)


def test_check_mode_validates_full_pilot_without_openai_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    cases = pilot_cases()
    dataset = tmp_path / "cases.jsonl"
    manifest = tmp_path / "manifest.csv"
    write_dataset(dataset, cases)
    write_manifest(manifest, cases)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["runner", "--dataset", str(dataset), "--manifest", str(manifest), "--mode", "check"])

    assert main() == 0
    assert "20 valid ProgFeed feedback cases" in capsys.readouterr().out


def test_real_reviewer_reports_missing_optional_llm_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "langchain_openai", None)

    with pytest.raises(DatasetError, match="optional llm dependency"):
        _real_reviewer("gpt-test")


def test_write_results_never_overwrites_existing_file(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"

    write_results(output, [{"id": "progfeed-01"}])
    with pytest.raises(FileExistsError):
        write_results(output, [{"id": "progfeed-02"}])