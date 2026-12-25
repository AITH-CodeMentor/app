"""Pure Python decisions. No LLM, no execution of student code."""
from __future__ import annotations

import ast
import hashlib
from typing import Any

MAX_CODE_LENGTH = 20_000
MAX_PROBLEM_LENGTH = 15_000
MAX_HINTS = 3


def code_hash(code: str) -> str:
    return hashlib.sha256(code.encode('utf-8')).hexdigest()


def initial_missing(problem: str, code: str) -> str:
    if not problem.strip():
        return "Пришли условие задачи."
    if not code.strip():
        return "Что вызывает трудности? Можем обсудить условие или идею. Если уже есть код, присылай."
    if len(problem) > MAX_PROBLEM_LENGTH:
        return f"Условие слишком длинное (лимит {MAX_PROBLEM_LENGTH} символов)."
    if len(code) > MAX_CODE_LENGTH:
        return f"Код слишком длинный (лимит {MAX_CODE_LENGTH} символов)."
    return ""


def syntax_error(code: str) -> str:
    try:
        ast.parse(code)
        return ""
    except SyntaxError as exc:
        return f"{exc.msg} (строка {exc.lineno}, позиция {exc.offset})"


def merge_fields(state: dict[str, Any], submission: dict[str, Any]) -> dict[str, Any]:
    """Only user-owned fields may change; never overwrite system counters or profile."""
    allowed = {"problem", "code", "question", "extra_context", "tests"}
    result: dict[str, Any] = {}
    for key, value in submission.items():
        if key not in allowed:
            continue
        if key == "tests":
            if not isinstance(value, list) or len(value) > 10:
                continue
            cleaned = []
            for pair in value:
                if (isinstance(pair, dict) and isinstance(pair.get("input"), str)
                    and isinstance(pair.get("expected"), str)
                    and len(pair["input"]) <= 10_000 and len(pair["expected"]) <= 10_000):
                    cleaned.append({"input": pair["input"], "expected": pair["expected"]})
            result[key] = cleaned
        elif isinstance(value, str):
            result[key] = value[:MAX_PROBLEM_LENGTH if key == "problem" else MAX_CODE_LENGTH]
    if "extra_context" in result:
        before = str(state.get("extra_context", ""))
        result["extra_context"] = (before + "\n" + result["extra_context"]).strip()[:10_000]
    return result


def need_execution(state: dict[str, Any]) -> bool:
    """LLM suggests running code; Python prevents identical repeated runs."""
    diagnosis = state.get("diagnosis", {})
    if not diagnosis.get("needs_execution", False):
        return False
    run = state.get("execution", {})
    return run.get("code_hash") != code_hash(state.get("code", ""))


def safe_fallback(level: int) -> str:
    return {
        1: "Проверь, какой участок кода отвечает за результат, указанный в условии.",
        2: "Попробуй мысленно выполнить программу на маленьком входном примере и сравни шаги с условием.",
        3: "Проверь промежуточные значения переменных и сопоставь фактическое поведение с ожидаемым.",
    }[max(1, min(3, level))]
