"""Interpret a chat turn without advancing the graph on a clarification."""

from __future__ import annotations

import ast
import keyword
import re
from typing import Callable

from .llm import MentorLLM, StudentIntent
from .rules import MAX_HINTS, MAX_CODE_LENGTH, MAX_PROBLEM_LENGTH
from .state import MentorState


HINT_COUNTER = re.compile(r"(?:подсказка|уровень подсказки)\s*№?\s*\d|\d\s*из\s*\d\s*подсказ", re.I)
DEFINITION = re.compile(r"\bчто (?:такое|значит|означает|называется)\s+(.+)", re.I)
TERM_FIRST = re.compile(r"(.+?)\s*[-–—,:]\s*(?:это что|что это(?: такое)?|что (?:значит|означает))$", re.I)
BIG_O = re.compile(r"\b[OО]\s*\([^()\n]{1,60}\)", re.I)
CONCEPT_REFERENCES = {
    "время выполнения": (
        "Время выполнения — это время от начала до конца работы программы. "
        "Для конкретного запуска его можно измерить в секундах. Когда в условии пишут O(…), "
        "речь о том, как растёт число операций при увеличении размера входных данных."
    ),
    "временная сложность": (
        "Временная сложность описывает, как меняется число операций при росте размера входных данных. "
        "Например, при линейном росте вдвое больше данных означает примерно вдвое больше работы."
    ),
    "O(log n)": (
        "Здесь n — размер входных данных. O(log n) означает, что число операций растёт не быстрее "
        "логарифма n с точностью до постоянного множителя. Например, 2³ = 8, а 2⁴ = 16: "
        "данных вдвое больше, а логарифм по основанию 2 вырос всего на единицу — с 3 до 4. "
        "Это оценка роста, а не время в секундах."
    ),
    "рекурсия": (
        "Рекурсия — это когда функция вызывает саму себя, прямо или через другие функции. "
        "Представь матрёшку: внутри каждой куклы находится такая же, но меньше. "
        "Самая маленькая уже не открывается — это пример условия остановки."
    ),
    "словарь": (
        "Словарь в Python хранит пары «ключ — значение». Например, в телефонной книге "
        "именем можно обозначить ключ, а номером телефона — соответствующее ему значение."
    ),
    "стек": (
        "Стек — это структура данных, в которой последним добавленный элемент извлекают первым. "
        "Представь стопку тарелок: последняя положенная тарелка оказывается сверху."
    ),
    "массив": (
        "Массив — упорядоченная последовательность элементов, к каждому из которых можно обратиться "
        "по его номеру, или индексу. В Python для таких задач часто используют списки."
    ),
    "индекс": (
        "Индекс — номер позиции элемента в последовательности. В Python отсчёт начинается с нуля: "
        "у первой буквы слова «кот» индекс 0, у второй — 1."
    ),
}


def _definition_topic(message: str) -> str:
    text = " ".join(message.split()).strip(" .!?…")
    if BIG_O.fullmatch(text):
        return text
    match = DEFINITION.search(text) or TERM_FIRST.fullmatch(text)
    if not match:
        return ""
    topic = match[1].strip(' «»"`')
    notation = BIG_O.search(topic)
    if notation:
        return notation[0]
    if len(topic) > 120 or topic.casefold() in {"это", "твой ответ", "твоя подсказка"}:
        return ""
    return topic


def _concept_reference(topic: str) -> str:
    key = topic.casefold().strip().removesuffix(" в python")
    if re.fullmatch(r"[oо]\s*\(\s*log\s*n\s*\)", key):
        key = "O(log n)"
    return CONCEPT_REFERENCES.get(key, "")


def _repeated_answer(candidate: str, context: dict) -> bool:
    def normalize(text: str) -> str:
        return " ".join(text.casefold().split()).rstrip(".!?…")

    previous = [context["last_reply"], *(turn["answer"] for turn in context["history"])]
    return normalize(candidate) in {normalize(text) for text in previous}


def _incomplete_definition(candidate: str, context: dict) -> bool:
    if candidate.endswith("?") and not re.search(r"[.!]\s", candidate):
        return True
    examples = set(re.findall(r"\b\d+\b", context["reference"]))
    return not examples.issubset(re.findall(r"\b\d+\b", candidate))


def _introduces_syntax_keyword(candidate: str, context: dict) -> bool:
    if context.get("hint_level") != 1 or context.get("diagnosis", {}).get("issue_key") != "syntax_error":
        return False
    words = set(re.findall(r"\w+", candidate))
    words.difference_update(re.findall(r"\w+", context["student_code"]))
    return any(keyword.iskeyword(word) for word in words)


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
            new_keyword = _introduces_syntax_keyword(candidate, base)
            follows = verdict.follows_hint_level is True and not HINT_COUNTER.search(candidate) and not new_keyword
        except Exception as exc:
            return "", checks, f"Проверка LLM недоступна: {type(exc).__name__}"
        checks.append({"attempt": attempt, "leaks_solution": leak, "follows_hint_level": follows})
        dialogue = base.get("mode") == "tutoring"
        if leak:
            reason = "solution_leak"
        elif new_keyword:
            reason = "syntax_keyword"
        elif not follows:
            reason = "review_rejected"
        elif dialogue and _repeated_answer(candidate, base):
            reason = "repeated_answer"
        elif base.get("intent") == "ask_concept" and _incomplete_definition(candidate, base):
            reason = "missing_definition"
        else:
            return candidate, checks, ""
        if attempt == 1:
            try:
                candidate = rewrite(
                    {
                        **base,
                        "rejected_hint": candidate,
                        "review_feedback": verdict.reason[:500],
                        "revision_guidance": {
                            "syntax_keyword": "Укажи место синтаксической ошибки без ключевого слова Python.",
                            "repeated_answer": "Объясни другими словами на новом примере.",
                            "missing_definition": "Дай определение и сохрани числовой пример из справки.",
                        }.get(reason, verdict.revision_guidance[:500]),
                    }
                )
            except Exception as exc:
                return "", checks, f"Перегенерация не удалась: {type(exc).__name__}"
    return "", checks, reason


def _intent(llm: MentorLLM, context: dict) -> StudentIntent:
    topic = _definition_topic(context["message"])
    if topic:
        return StudentIntent(intent="ask_concept", confidence="high", confusion_topic=topic)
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


def _fallback_reply(context: dict) -> str:
    if context.get("intent") == "ask_concept":
        if context["reference"] and not _repeated_answer(context["reference"], context):
            return context["reference"]
        return "Не удалось проверить объяснение термина. Можешь привести фразу, в которой он встретился?"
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
    if context["last_reply"] == questions[0]:
        return questions[1]
    if context["last_reply"] == questions[1]:
        return (
            "Попробуем иначе. Расскажи своими словами, как ты сейчас понимаешь задачу, и разберём это вместе."
        )
    return questions[0]


def _explain(llm: MentorLLM, context: dict) -> dict[str, str]:
    fallback = _fallback_reply(context)
    if context["intent"] == "unknown":
        return {"answer": fallback, "fallback_reason": "intent_unknown"}
    if context["intent"] == "confusion" or (
        context["intent"] == "clarify_problem" and not context["problem"]
    ):
        return {"answer": fallback}
    try:
        candidate = llm.tutoring_reply(context).answer
    except Exception as exc:
        return {"answer": fallback, "fallback_reason": f"generation_error:{type(exc).__name__}"}
    approved, _, reason = reviewed_text(llm, context, candidate, lambda data: llm.tutoring_reply(data).answer)
    if approved:
        return {"answer": approved}
    return {"answer": fallback, "fallback_reason": reason}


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
    if intent == "ask_concept":
        context["reference"] = _concept_reference(turn["confusion_topic"])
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
    return None, {**turn, **_explain(llm, {**context, **turn})}
