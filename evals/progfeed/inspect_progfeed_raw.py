"""Inspect a local ProgFeed source without exposing student records."""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


CONSOLIDATED_CSV = "all_submissions_consolidated.csv"
TIMESTAMP_FORMAT = "%Y-%m-%d-%H-%M-%S"
REQUIRED_HEADERS = {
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
}


class ProgFeedRawError(ValueError):
    """Raised when a ProgFeed source is incomplete or violates its contract."""


@dataclass(frozen=True)
class ProgFeedSummary:
    source_kind: str
    source_revision: str | None
    row_count: int
    submission_count: int
    delivered_feedback_count: int
    delivered_feedback_by_type: dict[str, int]
    labs_with_delivered_feedback: dict[str, int]
    has_parseable_submission_timestamps: bool
    header_count: int


class _SourceReader:
    def __init__(self, root: Path):
        self.root = root
        self.is_bare_repository = (root / "HEAD").is_file() and (root / "objects").is_dir()
        if self.is_bare_repository:
            self.kind = "bare_git_repository"
        elif root.is_dir():
            self.kind = "directory"
        else:
            raise ProgFeedRawError(f"ProgFeed source does not exist: {root}")

    def read_text(self, relative_path: str) -> str:
        if not self.is_bare_repository:
            path = self.root / relative_path
            if not path.is_file():
                raise ProgFeedRawError(f"missing required file: {relative_path}")
            return path.read_text(encoding="utf-8-sig")
        result = subprocess.run(
            ["git", "-C", str(self.root), "show", f"HEAD:{relative_path}"],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise ProgFeedRawError(f"missing required file: {relative_path}")
        return result.stdout

    def revision(self) -> str | None:
        if not (self.is_bare_repository or (self.root / ".git").exists()):
            return None
        result = subprocess.run(
            ["git", "-C", str(self.root), "rev-parse", "HEAD"],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None


def _read_rows(reader: _SourceReader) -> tuple[list[str], list[dict[str, str]]]:
    source = reader.read_text(CONSOLIDATED_CSV)
    csv_reader = csv.DictReader(io.StringIO(source))
    headers = list(csv_reader.fieldnames or [])
    missing = sorted(REQUIRED_HEADERS - set(headers))
    if missing:
        raise ProgFeedRawError("missing required headers: " + ", ".join(missing))
    rows = [{key: value or "" for key, value in row.items()} for row in csv_reader]
    if not rows:
        raise ProgFeedRawError(f"{CONSOLIDATED_CSV} has no data rows")
    return headers, rows


def inspect_source(root: Path | str) -> ProgFeedSummary:
    """Return safe aggregate metadata for a regular or bare Git ProgFeed source."""
    reader = _SourceReader(Path(root))
    headers, rows = _read_rows(reader)
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        timestamp = row["submission_timestamp"].strip()
        try:
            datetime.strptime(timestamp, TIMESTAMP_FORMAT)
        except ValueError as error:
            raise ProgFeedRawError(
                f"invalid submission_timestamp; expected {TIMESTAMP_FORMAT}"
            ) from error
        groups[(row["student_id"], row["lab"], timestamp)].append(row)

    delivered_by_type: Counter[str] = Counter()
    delivered_by_lab: Counter[str] = Counter()
    for (_, lab, _), event_rows in groups.items():
        delivered_rows = [row for row in event_rows if row["ai_feedback_text"].strip()]
        if not delivered_rows:
            continue
        types = {row["ai_feedback_type"].strip() for row in delivered_rows}
        feedback_type = next(iter(types)) if len(types) == 1 else "mixed"
        delivered_by_type[feedback_type] += 1
        delivered_by_lab[lab] += 1

    return ProgFeedSummary(
        source_kind=reader.kind,
        source_revision=reader.revision(),
        row_count=len(rows),
        submission_count=len(groups),
        delivered_feedback_count=sum(delivered_by_type.values()),
        delivered_feedback_by_type=dict(sorted(delivered_by_type.items())),
        labs_with_delivered_feedback=dict(sorted(delivered_by_lab.items())),
        has_parseable_submission_timestamps=True,
        header_count=len(headers),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="ProgFeed directory or bare Git repository")
    parser.add_argument("--output", type=Path, help="Optional JSON summary; must not already exist")
    args = parser.parse_args()
    try:
        summary = inspect_source(args.root)
        encoded = json.dumps(asdict(summary), ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(encoded)
        else:
            print(encoded, end="")
    except (OSError, ProgFeedRawError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
