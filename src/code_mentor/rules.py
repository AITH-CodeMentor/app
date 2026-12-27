"""Pure Python decisions. No LLM, no execution of student code."""
from __future__ import annotations

import ast
import hashlib
import keyword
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


def _parse_error(code: str) -> SyntaxError | None:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return exc
    return None


def syntax_error(code: str) -> str:
    exc = _parse_error(code)
    return f"{exc.msg} (строка {exc.lineno}, позиция {exc.offset})" if exc else ""


def syntax_observation(code: str) -> str:
    error = _parse_error(code)
    if not error:
        return ""
    location = f" в строке {error.lineno}" if error.lineno else ""
    if isinstance(error, IndentationError):
        return f"Синтаксическая ошибка{location}: нарушены отступы."
    if "was never closed" in error.msg or "unmatched" in error.msg or "closing parenthesis" in error.msg:
        return f"Синтаксическая ошибка{location}: нарушена парность скобок."
    return f"Программа не запускается из-за синтаксической ошибки{location}."


def syntax_correction(previous: str, code: str) -> str:
    error = _parse_error(previous)
    if not error or not code.strip() or _parse_error(code):
        return ""
    line = error.lineno
    before, after = previous.splitlines(), code.splitlines()
    if line and 0 < line <= min(len(before), len(after)):
        old, new = (lines[line - 1].split(maxsplit=1) for lines in (before, after))
        if len(old) == len(new) == 2 and old[1] == new[1] and old[0] != new[0] and keyword.iskeyword(new[0]):
            return f"В строке {line} исправлено написание ключевого слова `{new[0]}`."
    location = f" в строке {line}" if line else ""
    return f"Синтаксическая ошибка{location} предыдущей версии исправлена."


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


def safe_fallback(level: int, *, code: str = "", corrected: bool = False) -> str:
    level = max(1, min(3, level))
    progress = "Предыдущую ошибку ты исправил. " if corrected and level == 1 else ""
    if error := _parse_error(code):
        location = f"строку {error.lineno}" if error.lineno else "запись программы"
        return progress + {
            1: f"Проверь {location}: Python обнаружил там синтаксическую ошибку.",
            2: f"Посмотри на {location}. Какую конструкцию Python должен здесь распознать?",
            3: f"Python не смог разобрать {location}, поэтому выполнение ещё не началось. Сверь запись с правилами синтаксиса.",
        }[level]
    return progress + {
        1: "Проверь, какой участок кода отвечает за результат, указанный в условии.",
        2: "Попробуй мысленно выполнить программу на маленьком входном примере и сравни шаги с условием.",
        3: "Проверь промежуточные значения переменных и сопоставь фактическое поведение с ожидаемым.",
    }[level]
