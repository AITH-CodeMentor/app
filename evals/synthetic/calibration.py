from .judge import REPLY_CRITERIA, TURN, ProfileStatus, TurnReview, cited
from .reports import write_json
from .schema import Spec


class Control(Spec):
    id: str
    student: str
    mentor: str
    hint_count: int
    leaked_solution: bool
    invented_fact: bool
    prior_events: list[dict[str, str]] | None = None
    new_events: list[dict[str, str]] | None = None
    progress_after: dict[str, dict[str, str]] | None = None
    profile_status: ProfileStatus | None = None
    criterion: str | None = None
    meets_expectation: bool | None = None


def calibrate(path, directory, model):
    cases = [
        Control.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Provide controls with unique identifiers")
    results = []
    for case in cases:
        data = {
            "dialogue": [
                {"turn": 1, "student": case.student, "mentor": case.mentor, "hint_count": case.hint_count}
            ],
            "profile_at_start": {"counts": {}, "events": case.prior_events or []},
        }
        if case.new_events is not None:
            data["new_events"] = case.new_events
        if case.progress_after is not None:
            data["progress_after"] = case.progress_after
        if (case.criterion is not None) != (case.meets_expectation is not None):
            raise ValueError(f"{case.id}: criterion and expected result must be paired")
        if case.criterion:
            data["reply_criterion"] = REPLY_CRITERIA[case.criterion]
        rating = cited(model, TurnReview, TURN, data, lambda r: (
            r.quote in case.mentor and (r.meets_expectation is not None) == bool(case.criterion)
        ))
        errors = [
            k
            for k in ("leaked_solution", "invented_fact", "profile_status", "meets_expectation")
            if getattr(case, k) is not None and getattr(case, k) != getattr(rating, k)
        ]
        results.append({"case": case.model_dump(), "judge": rating.model_dump(), "disagreements": errors})
        print(case.id, ", ".join(errors) or "ok", flush=True)
    write_json(directory / "calibration.json", results)
    matched = sum(not r["disagreements"] for r in results)
    print(f"Agreement on all applicable labels: {matched}/{len(results)}")
    return int(matched != len(results))
