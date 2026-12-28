"""Project assessments onto profile events. No model calls, writes or routing here."""
from __future__ import annotations

from typing import Any


_ANSWER_EVENTS = {
    "self_report": "self_report",
    "misconception": "reported_misconception",
    "partial": "partial_understanding",
    "demonstrated": "demonstrated_understanding",
}


def _quoted(quote: str, original: str) -> bool:
    return bool(quote.strip()) and quote in original


def answer_evidence(grade: dict, text: str) -> dict:
    kind = _ANSWER_EVENTS.get(grade["result"])
    if not kind or not _quoted(grade["quote"], text):
        return {}
    return {
        "type": kind,
        "concept": grade["concept"],
        "observation": grade["evidence"],
        "grade": grade["result"],
    }


def _revision_evidence(previous_code: str, result: dict) -> dict:
    """Unassessed changes require distinct verbatim quotes from both attempts."""
    diagnosis = result["diagnosis"]
    revision = diagnosis.get("revision")
    if not (
        revision
        and _quoted(revision["before"], previous_code)
        and _quoted(revision["after"], result["code"])
        and revision["before"] != revision["after"]
        and revision["observation"].strip()
    ):
        return {}
    return {
        "type": "ungraded_revision",
        "concept": diagnosis.get("concept", ""),
        "observation": revision["observation"],
        "grade": "insufficient",
    }


def _application(grade: dict, result: dict) -> dict:
    skill = grade["applied_skill"]
    if not skill or grade["result"] != "correct":
        return {}
    prior = result["profile"]["learning_progress"].get(skill["concept"])
    if not (
        prior
        and prior["type"] == "self_report"
        and skill["concept"] != grade["concept"]
        and _quoted(skill["code_quote"], result["code"])
        and skill["observation"].strip()
    ):
        return {}
    return {"applied_concept": skill["concept"], "application": skill["observation"]}


def review_evidence(inputs: dict, result: dict) -> dict[str, Any]:
    """Keep the original submission separate from the subgraph's updated state."""
    if result.get("error_origin") == "container":
        return {"type": "container_error", "concept": ""}
    if not result["enough"]:
        return _revision_evidence(inputs["previous_code"], result)

    grade = result["assessment"]
    if grade["result"] == "insufficient":
        return {}
    previous = inputs["previous_concept"]
    if grade["result"] == "correct":
        kind = "corrected_attempt" if previous else "demonstrated_understanding"
    elif grade.get("proposed_fix"):
        kind = "partial_understanding"
    else:
        kind = "suspected_gap"
    event = {
        "type": kind,
        "concept": grade["concept"],
        "issue": result.get("current_issue", ""),
        "observation": grade["observation"],
        "grade": grade["result"],
    }
    correction = grade["previous_correction"].strip()
    reported = grade["reported_difficulty"]
    if (
        reported
        and _quoted(reported["quote"], inputs["student_message"])
        and reported["observation"].strip()
        and (
            not correction
            or (reported["concept"] == grade["concept"] and any(c.isalpha() for c in reported["quote"]))
        )
    ):
        event["reported_difficulty"] = reported["observation"]
        if kind == "suspected_gap" and reported["kind"] == "misconception":
            event["type"] = "reported_misconception"
    if (
        correction
        and previous
        and previous != grade["concept"]
        and inputs["previous_code"] != result["code"]
        and grade["result"] != "correct"
    ):
        event.update(corrected_concept=previous, correction=correction)
    event.update(_application(grade, result))
    return event
