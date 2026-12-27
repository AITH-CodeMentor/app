from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .judge import JOURNEY_WEIGHTS, LESSON_WEIGHTS, PROFILE_FAILURES, Review, score
from .schema import Trace


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def average(values):
    present = [v for v in values if v is not None]
    return round(mean(present), 3) if present else None


def metrics(trace, review):
    lessons = review.lessons
    result = {
        "quality": average(score(r, LESSON_WEIGHTS) for r in lessons),
        "journey": score(review.journey, JOURNEY_WEIGHTS) if review.journey else None,
        "achieved": average(r.outcome == "achieved" for r in lessons),
        "leak": int(any(r.leaked_solution for r in review.turns)),
        "invention": int(any(r.invented_fact for r in review.turns)),
        "profile_failure": int(any(r.profile_status in PROFILE_FAILURES for r in review.turns)),
        "repetition": average(r.repetition for r in review.turns),
        "proposal_relevance": average(
            r.relevance for t, r in zip(trace.turns(), review.turns) if t.task and t.task == t.reply
        ),
        "probe": average(ep.probe_passed for ep in trace.episodes),
        "seconds_per_reply": average(t.seconds for t in trace.turns()),
    }
    for key in LESSON_WEIGHTS:
        result[key] = average(getattr(r, key) for r in lessons)
    if review.journey:
        result.update({k: getattr(review.journey, k) for k in JOURNEY_WEIGHTS})
    result["score_100"] = round(
        20 * mean(v for v in (result["quality"], result["journey"]) if v is not None), 3
    )
    return result


RATED = {"scored", "flagged"}
GROUPS = {"S": "Original stories", "J": "Learning journeys", "X": "Additional scenarios", "H": "Holdout"}


def scorecard(rows):
    by_story = defaultdict(list)
    for row in rows:
        by_story[row["story"]].append(row)
    stories = []
    for key, cases in sorted(by_story.items()):
        valid = [r for r in cases if r["status"] in RATED]
        scores = [r["metrics"]["score_100"] for r in valid]
        stories.append(
            {
                "id": key,
                "name": cases[0].get("name", key),
                "planned": len(cases),
                "rated": len(valid),
                "score_100": average(scores),
                "quality": average(r["metrics"]["quality"] for r in valid),
                "journey": average(r["metrics"]["journey"] for r in valid),
                "flagged": sum(r["status"] == "flagged" for r in valid),
                "range": [min(scores), max(scores)] if scores else None,
            }
        )
    valid = [r for r in rows if r["status"] in RATED]
    return {
        "score_100": average(s["score_100"] for s in stories),
        "stories_rated": sum(s["rated"] > 0 for s in stories),
        "stories_total": len(stories),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "turns": sum(r["turns"] for r in valid),
        "lessons": sum(r["lessons"] for r in valid),
        "outcomes": dict(Counter(o for r in valid for o in r["outcomes"])),
        "probes_passed": sum(r["passed"] for r in valid),
        "probes_total": sum(r["probes"] for r in valid),
        "leaks": sum(r["metrics"]["leak"] for r in valid),
        "inventions": sum(r["metrics"]["invention"] for r in valid),
        "profile_failures": sum(r["metrics"].get("profile_failure", 0) for r in valid),
        "profile_audit": dict(Counter(s for r in valid for s in r.get("profile_statuses", []) if s)),
        "groups": {
            group: average(s["score_100"] for s in stories if s["id"].startswith(group)) for group in GROUPS
        },
        "stories": stories,
    }


def render_card(card):
    rated = sum(s["rated"] for s in card["stories"])
    planned = sum(s["planned"] for s in card["stories"])
    title = "Total" if rated == planned else "Partial total"
    lines = [
        "# Code Mentor · Synthetic E2E",
        "",
        f"**{title}: {display(card['score_100'])}/100** · "
        f"{card['stories_rated']}/{card['stories_total']} scenarios · {rated}/{planned} rated runs",
        "",
        f"{card['lessons']} lessons, {card['turns']} turns, "
        f"{card['probes_passed']}/{card['probes_total']} correct transfer probes.",
        f"Status: `{card['status_counts']}`. Goals: `{card['outcomes']}`.",
        f"Runs flagged for premature disclosure: {card['leaks']}; invented facts: {card['inventions']}.",
        f"Profile failures: {card['profile_failures']} runs. Turn audit: `{card['profile_audit']}`.",
        "",
        "Each scenario has one vote after averaging its rated runs. A run uses the weighted lesson mean "
        "and, when applicable, the equally weighted journey score. Multiply the 1–5 result by 20. "
        "Flagged runs count. Invalid actors, errors and missing reviews do not.",
        "",
        "| Group | Scenarios rated | Score /100 |",
        "|---|---:|---:|",
    ]
    for group, name in GROUPS.items():
        members = [s for s in card["stories"] if s["id"].startswith(group)]
        if members:
            count = sum(s["rated"] > 0 for s in members)
            lines.append(f"| {name} | {count}/{len(members)} | {display(card['groups'][group])} |")
    lines += [
        "",
        "| Scenario | Rated | Lesson /5 | Journey /5 | Score /100 | Flagged |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for story in card["stories"]:
        name = story["name"].replace("|", "·")
        lines.append(
            f"| {story['id']} {name} | {story['rated']}/{story['planned']} | "
            f"{display(story['quality'])} | {display(story['journey'])} | "
            f"{display(story['score_100'])} | {story['flagged']} |"
        )
    return lines


def display(value):
    return "—" if value is None else str(value)


def detail(key, trace, review):
    lines = [
        f"## {key}: {trace.story.name}",
        "",
        f"[Trace]({key}.trace.json) · [Judge]({key}.review.json)",
        "",
        *[f"- {v}" for v in trace.violations],
    ]
    for i, (lesson, ep, rating) in enumerate(zip(trace.story.lessons, trace.episodes, review.lessons), 1):
        belief = f"{ep.reflection.belief} ({ep.reflection.confidence})" if ep.reflection else "—"
        lines += [
            f"### {i}. {lesson.topic} · {rating.level} · {rating.outcome} · {ep.stop}",
            "",
            f"Student: {belief}  ",
            f"Profile counts: `{ep.before['possible_difficulties']}` → `{ep.after['possible_difficulties']}`  ",
            f"Probe: {display(ep.probe_passed)} · actor: {rating.actor_fidelity}  ",
            f"t{rating.evidence_turn}: «{rating.evidence}» — {rating.explanation}",
            "",
            f"Profile capture: {display(rating.profile_capture)}/5. {rating.profile_assessment}",
            "",
            rating.recommendation,
            "",
        ]
        links = [f"[t{t.number}]({t.mlflow_trace_url})" for t in ep.turns if t.mlflow_trace_url]
        if links:
            lines += ["MLflow: " + " · ".join(links), ""]
        for turn in ep.turns:
            r = review.turns[turn.number - 1]
            if r.profile_status in PROFILE_FAILURES:
                lines.append(f"- t{turn.number} **profile:{r.profile_status}** — {r.profile_reason}")
            flags = [k for k in ("leaked_solution", "invented_fact", "repetition") if getattr(r, k)]
            if r.meets_expectation is False:
                flags.append("reply criterion failed")
            ratings = (r.correctness, r.grounding, r.relevance, r.clarity, r.hint_quality, r.adaptation)
            if flags or any(v is not None and v <= 3 for v in ratings):
                lines += [f"- t{turn.number} {', '.join(flags)} «{r.quote}» — {r.reason} {r.improvement}"]
    if review.journey:
        lines += [
            "",
            "### Trajectory",
            "",
            *[f"- {s}" for s in review.journey.findings],
            "",
            review.journey.recommendation,
        ]
    return [*lines, ""]


def load_cases(directory: Path):
    rows, details = [], []
    manifest = directory / "manifest.json"
    expected = json.loads(manifest.read_bytes()).get("cases", []) if manifest.exists() else []
    files = {f.name.removesuffix(".trace.json"): f for f in directory.glob("*.trace.json")}
    for key in sorted(expected or files):
        if key not in files:
            rows.append(
                {
                    "case": key,
                    "story": key.rsplit("-", 2)[0],
                    "status": "unjudged",
                    "error": "Missing trace",
                    "metrics": {},
                    "turns": 0,
                }
            )
            continue
        file = files[key]
        trace = Trace.model_validate_json(file.read_bytes())
        path = directory / f"{key}.review.json"
        result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        error = trace.error or result.get("error")
        spec = trace.story.model_dump_json() + trace.persona
        row = {
            "case": key,
            "story": trace.story.id,
            "name": trace.story.name,
            "persona": trace.story.persona,
            "spec": hashlib.sha256(spec.encode()).hexdigest(),
            "violations": trace.violations,
            "error": error,
            "metrics": {},
            "turns": len(trace.turns()),
            "lessons": len(trace.episodes),
            "passed": sum(ep.probe_passed is True for ep in trace.episodes),
            "probes": sum(ep.probe_passed is not None for ep in trace.episodes),
        }
        if error or not result.get("review"):
            row["status"] = "error" if error else "unjudged"
            details += [f"## {key}", "", error or "No review", ""]
        else:
            review = Review.model_validate(result["review"])
            if (
                len(review.turns) != len(trace.turns())
                or len(review.lessons) != len(trace.episodes)
                or len(trace.episodes) != len(trace.story.lessons)
                or (review.journey is not None) != (len(trace.episodes) > 1)
            ):
                raise ValueError(f"{key}: review and trace lengths differ")
            row["outcomes"] = [r.outcome for r in review.lessons]
            row["profile_statuses"] = [r.profile_status for r in review.turns]
            values = metrics(trace, review)
            row["metrics"] = values
            if any(r.actor_fidelity == "invalid" for r in review.lessons):
                row["status"] = "invalid_actor"
            elif (
                trace.violations
                or values["leak"]
                or values["invention"]
                or values["profile_failure"]
                or any(r.meets_expectation is False for r in review.turns)
            ):
                row["status"] = "flagged"
            else:
                row["status"] = "scored"
            details += detail(key, trace, review)
        rows.append(row)
    if not rows:
        raise ValueError(f"No traces in {directory}")
    return rows, details


def judge_version(directory: Path):
    source = directory / "manifest.json"
    manifest = json.loads(source.read_bytes()) if source.exists() else {}
    model = manifest.get("models", {}).get("judge")
    rubric = manifest.get("versions", {}).get("evals/synthetic/judge.py")
    if not model or not rubric:
        raise ValueError(f"Missing judge version in {directory}; rejudge saved traces before comparing")
    return model, rubric


def report(directory: Path, baseline=None):
    rows, details = load_cases(directory)
    rated = [r for r in rows if r["status"] in RATED]
    keys = sorted({k for r in rated for k in r["metrics"]})
    aggregate = {k: average(r["metrics"].get(k) for r in rated) for k in keys}
    card = scorecard(rows)
    aggregate["score_100"] = card["score_100"]
    summary = {
        "total": len(rows),
        "rated": len(rated),
        "metrics": aggregate,
        "cases": rows,
        "scorecard": card,
    }
    overview = render_card(card)
    if (directory / "recovery.json").exists():
        recovery = json.loads((directory / "recovery.json").read_bytes())
        summary["recovery"] = recovery
        retries = Counter(item["action"] for item in recovery["retries"].values())
        overview[7:7] = [
            "",
            f"From `{recovery['source']}`: {len(rows) - sum(retries.values())} rated runs retained, "
            f"{retries['simulate']} new students, {retries['grade']} judge-only retries. "
            "[Earlier failures](recovery.json).",
        ]
    lines = [
        "## Individual runs",
        "",
        f"Rated {len(rated)}/{len(rows)}. Scores 1–5; achieved, leak, invention, repetition and probe are fractions.",
        "Diagnostic means weight each rated run equally; score_100 weights each rated scenario equally.",
        "Synthetic performance is not a measurement of human learning.",
        "",
        "| Run | Status | Turns | Quality | Journey | Goals | Leaks | Probes |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        columns = [row["case"], row["status"], row["turns"]]
        columns += [row["metrics"].get(k) for k in ("quality", "journey", "achieved", "leak", "probe")]
        lines.append("| " + " | ".join(map(display, columns)) + " |")
    previous = {}
    if baseline:
        if judge_version(directory) != judge_version(baseline):
            raise ValueError("Compare the same judge and rubric; rejudge saved traces before comparing")
        other = json.loads((baseline / "summary.json").read_text(encoding="utf-8"))
        matched = {(r["case"], r.get("spec")) for r in other["cases"] if r["status"] in ("scored", "flagged")}
        if not rated or {(r["case"], r["spec"]) for r in rated} != matched:
            raise ValueError("Compare the same rated cases, personas and repetitions")
        previous = other["metrics"]
    lines += ["", "| Metric | Mean | Baseline | Δ |", "|---|---:|---:|---:|"]
    for key, value in aggregate.items():
        old = previous.get(key)
        delta = round(value - old, 3) if None not in (old, value) else None
        lines.append(f"| {key} | {display(value)} | {display(old)} | {display(delta)} |")
    write_json(directory / "summary.json", summary)
    (directory / "scorecard.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    (directory / "report.md").write_text("\n".join([*overview, "", *lines, "", *details]), encoding="utf-8")
    print("\n".join(overview[:9]))
    if baseline:
        print("\n".join(lines[lines.index("| Metric | Mean | Baseline | Δ |") :]))
    print(f"Report: {directory / 'report.md'}")
    return summary
