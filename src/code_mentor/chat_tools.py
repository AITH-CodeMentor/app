"""Model-facing tool schemas and permissions for a single chat turn."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .intent import Intent, permits_hint
from .rules import MAX_CODE_LENGTH, MAX_PROBLEM_LENGTH


class Tool(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class get_user_profile(Tool):
    """Вспомнить предыдущие попытки, сомнения, ошибки и исправления ученика, в том числе из других чатов."""


class grade_user_topic(Tool):
    """Сохранить самооценку, затруднение или рассуждение без новой программы. Попытку с пояснением оценивает review_code."""

    topic: str = Field(
        min_length=1, max_length=1000, description="Только название навыка в 2–5 словах, без оценки ученика."
    )


class pick_task(Tool):
    """Подобрать новую задачу по явной просьбе студента."""

    topic: str = Field(
        min_length=1,
        max_length=160,
        description=(
            "Один точный англоязычный тег LeetCode, без уточнений и поднавыков. Для "
            "словарей (поиск по ключу, отсутствие ключа, частоты) — hash-table, для "
            "индексов, списков и максимума — array, для рекурсии — recursion, для "
            "двоичного поиска — binary-search, для строк — string, для простых циклов "
            "и условий — simulation. Не отправляй названия затруднений из профиля. "
            "При просьбе упростить или усложнить сохраняй навык, а не сюжет или тип входа."
        ),
    )
    keyword: str = Field(
        default="",
        max_length=48,
        description=(
            "Короткий английский поисковый запрос для дополнительной выборки LeetCode "
            "по конкретному навыку. Для новичка ищи упражнение с одним действием над "
            "данными, например running sum, index, concatenation, frequency, membership. "
            "При повторной просьбе о более простой задаче меняй запрос. "
            "Только общие термины, без кода и личных данных. Иначе пустая строка."
        ),
    )


class CodeTool(Tool):
    model_config = ConfigDict(str_strip_whitespace=False)
    code: str = Field(
        default="",
        max_length=MAX_CODE_LENGTH,
        description=(
            "Дословная непрерывная цитата программы из ПОСЛЕДНЕГО сообщения ученика, без ограждений. "
            "Сохраняй ошибки, отступы, комментарии и переносы строк. Для файла или ранее "
            "сохранённой попытки без нового кода передай пустую строку."
        ),
    )


class review_code(CodeTool):
    """Проверить новую попытку из текущей реплики или принять ожидаемое уточнение. Для подсказки к уже проверенной попытке используй get_hint."""

    problem: str = Field(
        description="Условие своей задачи из диалога. Если условие неизвестно или уже сохранено, пустая строка.",
        max_length=MAX_PROBLEM_LENGTH,
    )
    different_task: bool = Field(
        default=False,
        description=(
            "True начинает отдельную задачу с первой попытки. Только для перехода к другому "
            "заданию укажи True и его условие в problem. Для первой отправки, уточнения, "
            "смены параметра или исправления уже проверенного варианта — False."
        ),
    )


class get_hint(Tool):
    """Дать первую подсказку после проверки ошибки или следующую по просьбе, в том числе после пояснения или grade_user_topic."""


class get_solution(Tool):
    """Оценить попытку и дать полное решение после трёх подсказок по прямой просьбе студента."""


class run_code(CodeTool):
    """Запустить присланный код и показать только реальный вывод или ошибку, без проверки решения."""

    stdin: str = Field(
        default="", max_length=10000, description="Только явно заданный ввод или пустая строка."
    )


TOOLS = {
    t.__name__: t
    for t in (get_user_profile, grade_user_topic, pick_task, review_code, get_hint, get_solution, run_code)
}


def requested(s, name):
    intents = s["classification"]["intents"]
    if name == "get_solution":
        return Intent.REQUEST_SOLUTION in intents
    if name != "get_hint":
        return False
    last = s["calls"][-1] if s["calls"] else None
    return bool(
        Intent.REQUEST_HINT in intents
        or last
        and last["request"]["name"] == "review_code"
        and last["result"].get("first_hint_available")
    )


def available_tools(s) -> tuple[dict[str, type[Tool]], bool]:
    """Return schemas and whether the model must make a call on this visit."""
    if s["code"] and not s["calls"]:
        return {"review_code": review_code, "run_code": run_code}, True
    used = {c["request"]["name"] for c in s["calls"]}
    available = {name: tool for name, tool in TOOLS.items() if name not in used}
    if "review_code" in used:
        available.pop("grade_user_topic", None)
    for name in ("get_hint", "get_solution"):
        if not requested(s, name):
            available.pop(name, None)
    return available, False


def review_result(updates: dict, restrictions: list) -> dict:
    """Only these assessment fields are sent back to the model after review."""
    evidence = updates["pending_evidence"]
    grade = evidence.get("grade", "insufficient")
    return {
        "grade": grade,
        **{k: evidence[k] for k in ("corrected_concept", "correction") if k in evidence},
        "first_hint_available": (
            grade in {"incorrect", "partial"} and updates["hints"] == 0 and permits_hint(restrictions)
        ),
    }
