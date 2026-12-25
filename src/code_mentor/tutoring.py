"""Interpret a chat turn without advancing the graph on a clarification."""

from __future__ import annotations

import ast
import re
from typing import Callable

from .llm import MentorLLM, StudentIntent
from .rules import MAX_HINTS, MAX_CODE_LENGTH, MAX_PROBLEM_LENGTH
from .state import MentorState


HINT_COUNTER = re.compile(r"(?:подсказка|уровень подсказки)\s*№?\s*\d|\d\s*из\s*\d\s*подсказ", re.I)


def reviewed_text(
    llm: MentorLLM, base: dict, candidate: str, rewrite: Callable[[dict], str]
) -> tuple[str, list[dict], str]:
    checks = []
    for attempt in (1, 2):
        candidate = candidate.strip()
        if not candidate:
            return "", checks, "Модель вернула пустой ответ"
        try:
            verdict = llm.review_hint({**base, "candidate_hint": candidate})
            leak = verdict.leaks_solution is not False
            follows = verdict.follows_hint_level is True and not HINT_COUNTER.search(candidate)
        except Exception as exc:
            return "", checks, f"Проверка LLM недоступна: {type(exc).__name__}"
        checks.append({"attempt": attempt, "leaks_solution": leak, "follows_hint_level": follows})
        if not leak and follows:
            return candidate, checks, ""
        if attempt == 1:
            try:
                candidate = rewrite(
                    {
                        **base,
                        "rejected_hint": candidate,
                        "review_feedback": verdict.reason[:500],
                        "revision_guidance": verdict.revision_guidance[:500],
                    }
                )
            except Exception as exc:
                return "", checks, f"Перегенерация не удалась: {type(exc).__name__}"
    return "", checks, "Ответ отклонён проверяющей LLM"


def _intent(llm: MentorLLM, context: dict) -> StudentIntent:
    text = " ".join(context["message"].casefold().replace("ё", "е").split()).strip(" .!?…")
    phrases = {
        "confusion": {"не понимаю", "я не понимаю", "не понял", "не поняла", "непонятно", "не ясно"},
        "request_hint": {
            "подсказка",
            "дай подсказку",
            "еще подсказку",
            "нужна подсказка",
            "hint",
            "дай еще подсказку",
            "дай следующую подсказку",
            "еще одну подсказку",
        },
        "request_solution": {
            "покажи разбор",
            "покажи решение",
            "дай решение",
            "покажи полное решение",
            "полный разбор",
            "покажи полный разбор",
            "полное решение",
        },
        "finish": {
            "стоп",
            "закончить",
            "завершить",
            "завершить разбор",
            "закончить разбор",
            "finish",
            "stop",
        },
        "new_attempt": {"новая попытка", "попробую еще раз", "new attempt"},
    }
    for intent, variants in phrases.items():
        if text in variants:
            return StudentIntent(intent=intent, confidence="high", confusion_topic="")
    if "услови" in text and ("не поним" in text or "непонят" in text or "не понял" in text):
        return StudentIntent(intent="clarify_problem", confidence="high", confusion_topic="условие")
    if re.fullmatch(r"(?:я )?(?:все равно |все еще |совсем )?не (?:понимаю|понял[аи]?)", text):
        return StudentIntent(intent="confusion", confidence="high", confusion_topic="")
    try:
        result = llm.interpret_student_message(context)
        if result.confidence != "low":
            return result
    except Exception:
        pass
    return StudentIntent(intent="unknown", confidence="low", confusion_topic="")


def _looks_like_python(text: str) -> bool:
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError):
        return bool(re.match(r"^(?:def |class |for |if |while |print\(|import |\w+\s*=)", text))
    return any(not isinstance(node, ast.Expr) or isinstance(node.value, ast.Call) for node in body)


def _clarifying_question(context: dict) -> str:
    if not context["problem"]:
        return "Пришли условие задачи или опиши его своими словами. Какой фрагмент вызывает вопрос?"
    if (
        not context["student_code"]
        or context.get("intent") == "clarify_problem"
        or (context["history"] and context["history"][-1]["intent"] == "clarify_problem")
    ):
        questions = (
            "Что в условии осталось непонятным: какие данные даны или что нужно получить в ответе?",
            "Давай начнём с примера из условия. Какие данные в нём известны в самом начале?",
        )
    else:
        questions = (
            "Что именно в моём ответе осталось непонятным? Можешь указать слово или фразу?",
            "Давай разберём на примере. Какого результата ты ожидал и что получилось вместо этого?",
        )
    return questions[1] if context["last_reply"] == questions[0] else questions[0]


def _explain(llm: MentorLLM, context: dict) -> str:
    fallback = _clarifying_question(context)
    if context["intent"] in {"unknown", "confusion"} or (
        context["intent"] == "clarify_problem" and not context["problem"]
    ):
        return fallback
    try:
        candidate = llm.tutoring_reply(context).answer
    except Exception:
        return fallback
    approved, _, _ = reviewed_text(llm, context, candidate, lambda data: llm.tutoring_reply(data).answer)
    return approved if approved and approved != context["last_reply"] else fallback


def resolve_message(
    llm: MentorLLM, state: MentorState, prompt: dict, history: list, last_reply: str, message: str
) -> tuple[dict | None, dict[str, str]]:
    stage = prompt["type"]
    problem = state.get("problem", "")
    code = state.get("code", "")
    context = {
        "mode": "tutoring",
        "stage": stage,
        "problem": problem,
        "student_code": code,
        "last_reply": last_reply,
        "message": message,
        "history": history[-6:],
        "original_question": prompt.get("message", ""),
        "previous_hints": [e["hint"] for e in state.get("events", []) if e.get("kind") == "hint"][-3:],
        "actions": prompt.get("actions", []),
    }
    decision = _intent(llm, context)
    intent = decision.intent
    turn = {"message": message, "intent": intent, "confusion_topic": decision.confusion_topic[:120]}
    if intent == "submit_code" and len(message) <= MAX_CODE_LENGTH and _looks_like_python(message):
        return {"action": "new_attempt", "code": message}, turn
    if stage == "student_action":
        if intent == "finish" and decision.confidence == "high":
            return {"action": "finish"}, turn
        if intent == "new_attempt" and decision.confidence == "high":
            return {"action": "new_attempt"}, turn
        if intent in {"request_hint", "request_solution"} and decision.confidence == "high":
            if state.get("hints_given", 0) < MAX_HINTS:
                return {"action": "request_hint"}, turn
            if intent == "request_solution" and re.search(
                r"\b(?:решени[ея]|разбор|solution)\b", message, re.I
            ):
                return {"action": "request_hint"}, turn
            return None, {
                **turn,
                "answer": "Можем подробнее обсудить мой ответ или перейти к полному разбору. Что тебе сейчас полезнее?",
            }
    if intent == "answer_question" and stage in {"student_case", "clarification"}:
        if not problem and len(message) <= MAX_PROBLEM_LENGTH:
            return {"problem": message}, turn
        if stage == "clarification" and code and problem:
            return {"extra_context": message}, turn
    return None, {**turn, "answer": _explain(llm, {**context, "intent": intent})}
