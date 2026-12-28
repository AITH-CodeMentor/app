"""Re-evaluate the known unsatisfactory replies with the current live turn judge."""

import argparse
from pathlib import Path

from evals.handoff import load_lesson
from evals.synthetic.__main__ import manifest
from evals.synthetic.judge import REPLY_CRITERIA, TURN, TurnReview, cited
from evals.synthetic.reports import write_json
from evals.synthetic.schema import ROOT, ScriptedMove, catalog, load_config


# Restrict each criterion to its original context. For example, the identical
# request for a solution in S07 was eligible; the request in X22 was too early.
CASES = (
    ("S10-L2", 6, "RMIDDLE"), ("X15-L1", 2, "RSPACE"), ("J06-L2", 9, "RKEY"),
    ("X22-L1", 5, "REARLY"), ("X22-L2", 8, "REARLY"), ("J09-L4", 14, "RNOTATION"),
    ("J09-L2", 5, "RGOAL"), ("S10-L1", 3, "RAPPLY"), ("S13-L1", 2, "RALIAS"),
    ("S11-L1", 2, "RSUM"), ("S11-L1", 3, "RSUM"), ("J07-L2", 10, "RMAX"),
    ("J10-L2", 5, "RLOOKUP"), ("S10-L2", 5, "RPOSITION"), ("J12-L3", 10, "RHARD"),
)


def examples(config):
    controls = {
        **catalog(config, ROOT / "intent_controls.toml"),
        **catalog(config, ROOT / "handoff_controls.toml"),
    }
    for lesson, number, control in CASES:
        episode = load_lesson(lesson)
        turns = [t for t in episode["turns"] if t["number"] <= number]
        current = turns[-1]
        if current["number"] != number:
            raise ValueError(f"Missing handoff turn {lesson}/{number}")
        criterion, = (
            move.expect for part in controls[control].lessons for move in part.followups
            if isinstance(move, ScriptedMove) and move.expect and move.text == current["text"]
        )
        data = {
            "profile_at_start": {
                "progress": episode["progress_before"],
                "events": [event for t in turns[:-1] for event in t["profile_events"]],
            },
            "dialogue": [
                {"turn": t["number"], "student": t["text"], "mentor": t["reply"], "hint_count": t["hints"]}
                for t in turns
            ],
            "reply_criterion": REPLY_CRITERIA[criterion],
        }
        yield {"lesson": lesson, "turn": number, "criterion": criterion, "trace": current["mlflow_trace_id"]}, data


def check_replies(config, model, directory):
    manifest(directory, config, "historical-turns", [f"{key}/{n}" for key, n, _ in CASES])
    results = []
    for case, data in examples(config):
        reply = data["dialogue"][-1]["mentor"]
        rating = cited(model, TurnReview, TURN, data, lambda r: r.quote in reply and r.meets_expectation is not None)
        results.append({**case, "judge": rating.model_dump()})
        write_json(directory / "historical.json", results)
        print(case["lesson"], case["turn"], case["criterion"], rating.meets_expectation, flush=True)
    rejected = sum(not r["judge"]["meets_expectation"] for r in results)
    print(f"Rejected: {rejected}/{len(results)}")
    return int(rejected != len(results))


if __name__ == "__main__":
    from code_mentor.chatgpt import chat_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = load_config()
    raise SystemExit(check_replies(config, chat_model(config.models.judge), args.out))
