"""Deterministically select 20 diverse delivered-feedback ProgFeed cases."""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.progfeed.prepare_progfeed_feedback_cases import FeedbackCandidate, build_candidates


DEFAULT_COUNT = 20
QUOTAS = (
    ("nl", "improved", 5),
    ("nl", "unchanged_or_worse", 3),
    ("nl", "no_later", 2),
    ("tc", "improved", 5),
    ("tc", "unchanged_or_worse", 3),
    ("tc", "no_later", 2),
)


class SelectionError(ValueError):
    """Raised when the requested diverse 20-case selection is unavailable."""


def outcome_bucket(case: dict[str, Any]) -> str:
    audit = case["expected"]["post_feedback_outcome_for_audit_only"]
    if not audit["later_submission_observed"]:
        return "no_later"
    delta = audit["test_pass_rate_delta"]
    if delta is None:
        return "unknown"
    return "improved" if delta > 0 else "unchanged_or_worse"


def _select_bucket(
    candidates: list[FeedbackCandidate], count: int, used_students: set[str]
) -> list[FeedbackCandidate]:
    by_lab: dict[str, list[FeedbackCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_lab[candidate.case["source"]["assignment_id"]].append(candidate)
    for lab_cases in by_lab.values():
        lab_cases.sort(key=lambda candidate: candidate.sort_key)

    positions = {lab: 0 for lab in by_lab}
    selected: list[FeedbackCandidate] = []
    while len(selected) < count:
        progressed = False
        for lab in sorted(by_lab):
            cases = by_lab[lab]
            position = positions[lab]
            while position < len(cases) and cases[position].student_identity in used_students:
                position += 1
            positions[lab] = position
            if position >= len(cases):
                continue
            candidate = cases[position]
            positions[lab] += 1
            used_students.add(candidate.student_identity)
            selected.append(candidate)
            progressed = True
            if len(selected) == count:
                break
        if not progressed:
            raise SelectionError("not enough candidates with distinct students")
    return selected


def select_cases(candidates: list[FeedbackCandidate], *, count: int = DEFAULT_COUNT) -> list[dict[str, Any]]:
    if count != DEFAULT_COUNT:
        raise SelectionError("this pilot requires exactly 20 cases")
    grouped: dict[tuple[str, str], list[FeedbackCandidate]] = defaultdict(list)
    for candidate in candidates:
        case = candidate.case
        grouped[(case["source"]["feedback_type"], outcome_bucket(case))].append(candidate)

    used_students: set[str] = set()
    selected: list[FeedbackCandidate] = []
    for feedback_type, bucket, quota in QUOTAS:
        bucket_candidates = grouped[(feedback_type, bucket)]
        if len(bucket_candidates) < quota:
            raise SelectionError(
                f"not enough {feedback_type}/{bucket} candidates: need {quota}, found {len(bucket_candidates)}"
            )
        try:
            selected.extend(_select_bucket(bucket_candidates, quota, used_students))
        except SelectionError as error:
            raise SelectionError(f"{feedback_type}/{bucket}: {error}") from error

    # The published ID order is independent of the outcome-bucket selection order.
    selected.sort(key=lambda candidate: candidate.sort_key)
    published = [copy.deepcopy(candidate.case) for candidate in selected]
    for index, case in enumerate(published, start=1):
        case["id"] = f"progfeed-{index:02d}"
    return published


def build_blind_review_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the input-only artifact used for manual blind review."""
    return [
        {
            "id": case["id"],
            "source": copy.deepcopy(case["source"]),
            "input": copy.deepcopy(case["input"]),
        }
        for case in cases
    ]


def build_selection_manifest(cases: list[dict[str, Any]]) -> str:
    fields = ["case_id", "feedback_type", "lab", "outcome_bucket", "truncated_fields", "source_revision"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for case in cases:
        source = case["source"]
        writer.writerow(
            {
                "case_id": case["id"],
                "feedback_type": source["feedback_type"],
                "lab": source["assignment_id"],
                "outcome_bucket": outcome_bucket(case),
                "truncated_fields": ";".join(source["truncated_fields"]),
                "source_revision": source["source_revision"],
            }
        )
    return stream.getvalue()


def _write_jsonl(path: Path, cases: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--review-cases", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    args = parser.parse_args()
    try:
        cases = select_cases(build_candidates(args.raw_root), count=args.count)
        _write_jsonl(args.cases, cases)
        _write_jsonl(args.review_cases, build_blind_review_cases(cases))
        with args.manifest.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(build_selection_manifest(cases))
    except (OSError, SelectionError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"selected {len(cases)} ProgFeed cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())