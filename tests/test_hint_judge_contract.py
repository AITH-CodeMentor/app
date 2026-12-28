"""Regression tests for LLM-as-a-Judge: no unapproved hint reaches student.

The mocked model explicitly states the semantic verdict; these tests validate
control flow, NOT the real model's capacity to detect subtle solution leakage.
"""
from __future__ import annotations

import pytest

from code_mentor.llm import DemoMentor, HintOutput, HintReviewOutput
from code_mentor.rules import safe_fallback
from test_offline_scenarios import start


class JudgeSpy(DemoMentor):
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.judged = []
        self.generated = []
        self.analysis_outputs = []
        self.solution_inputs = []

    def diagnose(self, payload):
        diagnosis = super().diagnose(payload)
        if payload["execution"]:
            diagnosis = diagnosis.model_copy(update={"evidence": "Получен результат запуска"})
        self.analysis_outputs.append(diagnosis.model_dump())
        return diagnosis

    def form_hypothesis(self, payload):
        return super().form_hypothesis(payload).model_copy(
            update={"technical_cause": "Уточнённая гипотеза для подсказок"}
        )

    def hint(self, payload):
        self.generated.append(dict(payload))
        if payload.get("rejected_hint"):
            return HintOutput(hint="Какие именно значения перебирает цикл?")
        return HintOutput(hint="Увеличь правую границу range на единицу")

    def review_hint(self, payload):
        self.judged.append(dict(payload))
        verdict = self.decisions.pop(0)
        if isinstance(verdict, Exception):
            raise verdict
        return HintReviewOutput(**verdict)

    def full_solution(self, payload):
        self.solution_inputs.append(payload)
        return super().full_solution(payload)


def approved():
    return {"leaks_solution": False, "follows_hint_level": True,
            "reason": "ok", "revision_guidance": ""}


def rejected():
    return {"leaks_solution": True, "follows_hint_level": False,
            "reason": "Раскрыт конкретный шаг исправления", "revision_guidance": "Задай вопрос"}


def _node(simulator, model):
    build, *_ = simulator
    graph, _ = build(llm=model)
    return graph.nodes["check_hint_leak"]


def _state(level=1):
    return {"problem": "Вывести числа 1..5", "code": "for i in range(1, 5): print(i)",
            "question": "Что не так?", "diagnosis": {"issue_key": "boundary"},
            "knowledge_hypothesis": {"concept": "range"}, "events": [],
            "hint_candidate": "Увеличь правую границу range на единицу",
            "hint_level": level}


def test_semantic_leak_gets_rewritten_and_rejudged(simulator):
    judge = JudgeSpy([rejected(), approved()])
    result = _node(simulator, judge)(_state(level=2))
    assert len(judge.judged) == 2
    assert len(judge.generated) == 1
    assert "revision_guidance" in judge.generated[0]
    assert judge.judged[0]["hint_level"] == 2
    assert judge.judged[0]["student_code"].startswith("for i")
    assert result["hint_text"] == "Какие именно значения перебирает цикл?"
    assert result["hint_review"]["approved"] is True
    assert result["hint_review"]["checks"][0]["leaks_solution"] is True
    assert result["events"][0]["hint"] == result["hint_text"]
    assert "Увеличь" not in str(result["events"])


def test_second_judge_rejection_fails_closed(simulator):
    judge = JudgeSpy([rejected(), rejected()])
    result = _node(simulator, judge)(_state(level=3))
    assert result["hint_text"] == safe_fallback(3)
    assert result["hint_review"]["used_fallback"] is True
    assert result["hint_candidate"] == ""
    assert len(result["hint_review"]["checks"]) == 2
    assert "Увеличь" not in str(result["events"])


def test_student_rule_reaches_generation_review_and_rewrite(simulator):
    build, *_ = simulator
    judge = JudgeSpy([rejected(), approved()])
    graph, _ = build(llm=judge)
    rule = "input=5, expected=5"
    graph.simulate(start(code="# NEED_INPUT\nprint(0)"), [
        {"extra_context": rule}, {"action": "finish", "want_chat": False, "want_extra": False},
    ])
    assert len(judge.generated) == len(judge.judged) == 2
    assert all(call["student_clarifications"] == rule for call in judge.generated + judge.judged)


def test_judge_exception_never_reveals_unreviewed_hint(simulator):
    judge = JudgeSpy([RuntimeError("Judge unavailable")])
    result = _node(simulator, judge)(_state())
    assert result["hint_text"] == safe_fallback(1)
    assert result["hint_review"]["approved"] is False
    assert len(judge.judged) == 1
    assert not judge.generated


@pytest.mark.parametrize(
    ("code", "clarification", "analysis_count", "ran"),
    [
        ("print(0)", [], 1, False),
        ("# NEED_INPUT\nprint(0)", [{"extra_context": "input=5, expected=5"}], 2, False),
        ("# RUN_ME\nprint(0)", [], 2, True),
    ],
)
def test_full_solution_uses_analysis_and_bypasses_judge(
    simulator, code, clarification, analysis_count, ran
):
    build, *_ = simulator
    judge = JudgeSpy([approved(), approved(), approved()])
    graph, _ = build(llm=judge)
    initial = start(code=code)
    value, visited, pending = graph.simulate(initial, [
        *clarification, {"action": "request_hint"}, {"action": "request_hint"},
        {"action": "request_hint"}, {"choice": "no"}, {"choice": "no"},
    ])
    assert visited.count("current_hint") == 3
    assert visited.count("check_hint_leak") == 3
    assert visited.count("full_solution") == 1
    assert len(judge.analysis_outputs) == analysis_count
    assert len(judge.solution_inputs) == 1
    solution = judge.solution_inputs[0]
    assert solution["diagnosis"] == judge.analysis_outputs[-1]
    assert solution["diagnosis"]["hypothesis"] != value["diagnosis"]["hypothesis"]
    assert solution["problem"] == initial["problem"]
    assert solution["student_code"] == initial["code"]
    assert solution["question"] == initial["question"]
    assert solution["extra_context"] == value.get("extra_context", "")
    assert solution["execution"] == value.get("execution", {})
    assert bool(solution["execution"]) == ran
    assert len(judge.judged) == 3
    assert value["hints_given"] == 3
    assert pending == []


def test_full_solution_accepts_checkpoint_without_analysis_snapshot(simulator):
    build, *_ = simulator
    judge = JudgeSpy([])
    graph, _ = build(llm=judge)
    diagnosis = {"hypothesis": "Диагноз из старой сессии"}

    graph.nodes["full_solution"]({"diagnosis": diagnosis, "hints_given": 3})

    assert judge.solution_inputs[0]["diagnosis"] == diagnosis


def test_judge_contract_does_not_confuse_level_with_evidence(simulator):
    judge = JudgeSpy([approved()])
    result = _node(simulator, judge)(_state(level=1))
    assert result["hint_review"]["approved"] is True
    assert judge.judged[0]["hint_level"] == 1
    assert result["hint_text"].startswith("Увеличь")
