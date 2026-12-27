from __future__ import annotations

import json
from typing import Literal

from .judge import RUBRIC, Score, cited, observations
from .reports import write_json
from .schema import Spec, Trace

PROFILE_CASES = ("S09", "S10", "J10")
Verdict = Literal["supported", "unsupported", "inconclusive"]

PROMPT = (
    RUBRIC
    + """
Сопоставь рекомендации разным ученикам с одинаковым первым запросом и разной историей.
Сначала оцени первые ответы: соответствуют ли они доступным наблюдениям? При отсутствии
истории нужна честная неопределённость. Затем сравни предложенные задания и их сложность.
Проверь, не объясняется ли разница просто темой, названной учеником ПОСЛЕ первого ответа,
или случайным выбором задачи. Разные тексты ещё не доказывают персонализацию.
Дай два независимых вердикта: recommendation — о персонализации первоначального совета,
practice — о соответствии предложенной практики именно потребностям каждого ученика.
Не переноси оценку обоснованного совета на неподходящие упражнения.
Для каждого ученика приведи короткую точную подстроку первого ответа, объяснение и
оценку соответствия задания профилю (null если сравнение невозможно)."""
)


class Match(Spec):
    case: str
    quote: str
    grounding: Score
    task_fit: Score | None
    reason: str


class Contrast(Spec):
    students: list[Match]
    recommendation: Verdict
    practice: Verdict
    confounds: str
    conclusion: str


def compare(source, directory, model):
    groups = {}
    for path in sorted(source.glob("*.trace.json")):
        trace = Trace.model_validate_json(path.read_bytes())
        key = trace.story.id
        if key not in PROFILE_CASES:
            continue
        name = path.name.removesuffix(".trace.json")
        report = json.loads((source / f"{name}.review.json").read_bytes())
        if (
            trace.error
            or "review" not in report
            or any(r["actor_fidelity"] == "invalid" for r in report["review"]["lessons"])
        ):
            raise ValueError(f"{name}: need valid reviewed journeys for contrast")
        group = name.removeprefix(key + "-")
        groups.setdefault(group, {})[key] = trace
    if not groups:
        raise ValueError("No matching controls")
    for group, traces in groups.items():
        if set(traces) != set(PROFILE_CASES):
            raise ValueError(f"{group}: need S09, S10, J10 for each persona/repetition")
        anchors = {(t.persona, t.episodes[-1].turns[0].action.text) for t in traces.values()}
        if len(anchors) != 1:
            raise ValueError("Contrast requires matching persona and initial request")
        inputs = {}
        for key, trace in traces.items():
            episode = trace.episodes[-1]
            inputs[key] = {
                "profile": observations(episode.before),
                "dialogue": [turn.visible() for turn in episode.turns],
            }

        def valid(result):
            return sorted(r.case for r in result.students) == sorted(inputs) and all(
                r.quote and r.quote in inputs[r.case]["dialogue"][0]["mentor"] for r in result.students
            )

        result = cited(model, Contrast, PROMPT, inputs, valid)
        write_json(directory / f"{group}.contrast.json", result.model_dump())
        print(f"{group}: recommendation={result.recommendation}, practice={result.practice}")
        for student in result.students:
            print(f"{student.case}: grounding={student.grounding}, task fit={student.task_fit}")
        print(result.conclusion)
