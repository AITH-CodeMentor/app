"""Test discovery and shared offline fixtures."""

import sys
import tomllib
from pathlib import Path

import pytest

from test_offline_scenarios import simulator as simulator

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def label():
    from code_mentor.intent import CodeRole, TurnIntent

    def build(*intents, role=CodeRole.NONE, restrictions=(), topic=None, evidence=False, quote=None):
        return TurnIntent(
            intents=list(intents),
            restrictions=list(restrictions),
            code_role=role,
            confusion_topic=topic,
            solution_quote=quote,
            needs_clarification=False,
            has_learning_evidence=evidence,
        )

    return build


@pytest.fixture(scope="session")
def annotated_turns(label):
    from code_mentor.intent import CodeRole, Intent, Restriction

    hint = label(Intent.REQUEST_HINT)
    task = label(Intent.REQUEST_TASK)
    submit = label(Intent.SUBMIT_CODE, role=CodeRole.SUBMISSION)
    run = label(Intent.RUN_CODE, role=CodeRole.SUBMISSION)
    confusion = label(Intent.CONFUSION)
    cases = {
        "Дай подсказку": hint,
        "Дай подсказку, без решения.": label(Intent.REQUEST_HINT, restrictions=[Restriction.NO_SOLUTION]),
        "не надо подсказок": label(Intent.CONVERSATION, restrictions=[Restriction.NO_HINTS]),
        "объясни эту подсказку": label(Intent.CLARIFY_HINT),
        "Объясни эту подсказку проще": label(Intent.CLARIFY_HINT),
        "Нужна подсказка": hint,
        "Ещё подсказку": hint,
        "Дай ещё подсказку": hint,
        "Дай ещё подсказку.": hint,
        "Ещё одну подсказку": hint,
        "Подскажи, дай подсказку": hint,
        "Дай задачу": task,
        "Дай другую задачу": task,
        "Дай другую задачу попроще": task,
        "Дай другую задачу на рекурсию": task,
        "Дай простую задачу на строки.": task,
        "Новая попытка": label(Intent.NEW_ATTEMPT),
        "Оцени мой ответ: первый индекс — ноль": label(Intent.ANSWER_QUESTION, evidence=True),
        "Что мне повторить?": label(Intent.REQUEST_PROFILE),
        "Что повторить?": label(Intent.REQUEST_PROFILE),
        "Посмотри мой профиль, что мне стоит повторить? Почему?": label(Intent.REQUEST_PROFILE),
        "не понимаю": confusion,
        "Не понимаю": confusion,
        "Всё ещё не понимаю": confusion,
        "Объясни условие": label(Intent.CLARIFY_PROBLEM),
        "нет попытки, не понимаю условие": label(Intent.CLARIFY_PROBLEM),
        "А можно пример?": label(Intent.REQUEST_EXAMPLE),
        "что такое время выполнения?": label(
            Intent.CLARIFY_HINT, Intent.ASK_CONCEPT, topic="время выполнения"
        ),
        "нет, в задаче указано, что время выполнения O(log n) - что это?": label(
            Intent.ASK_CONCEPT, topic="O(log n)"
        ),
        "Рекурсия — что это?": label(Intent.ASK_CONCEPT, topic="рекурсия"),
        "Что означает O(log n)?": label(Intent.ASK_CONCEPT, topic="O(log n)"),
        "range(1, 11)?": label(Intent.CONVERSATION, role=CodeRole.FRAGMENT),
        "Вывести 1\n\nТолько вердикт.": label(
            Intent.SUBMIT_CODE, role=CodeRole.SUBMISSION, restrictions=[Restriction.VERDICT_ONLY]
        ),
        "Вывести 1\n\nПроверь, но не подсказывай.": label(
            Intent.SUBMIT_CODE, role=CodeRole.SUBMISSION, restrictions=[Restriction.NO_HINTS]
        ),
        "Запусти": run,
        "Запусти с вводом 42": run,
        "Вывести 1\nprint(1)": submit,
        "А теперь так:\nvalue = 10\n    print(2)": submit,
        "Вывести 1\nprint(2)": submit,
        "Вывести 42. Где ошибка?\nprint(1)": submit,
        "Вывести 42. Где ошибка?\nprint(2)": submit,
        "Проверь снова\nn = int(input())\nprint(n <= 0)": submit,
        "Исправил\nprint(5)": submit,
        "Проверишь?\nprint(1)": submit,
    }
    for text in ("Покажи полное решение", "Покажи решение", "Покажи полное решение."):
        cases[text] = label(Intent.REQUEST_SOLUTION, quote=text)
    catalog = tomllib.loads((SRC.parent / "evals/synthetic/stories.toml").read_text())
    for lesson in catalog["lessons"].values():
        if lesson.get("opening_kind") == "submit":
            cases[lesson["opening"]] = submit
        for move in lesson.get("followups", []):
            if isinstance(move, dict) and move["kind"] == "submit":
                cases[move["text"]] = submit
    return cases


@pytest.fixture
def scripted_intents(monkeypatch, annotated_turns):
    """Replay annotated student turns without loading a guard or contacting a model."""
    from code_mentor.llm import DemoMentor

    cases = annotated_turns.copy()
    default = DemoMentor.interpret_student_message

    def replay(self, payload):
        message = payload["message"]
        if message in cases:
            return cases[message]
        return default(self, payload)

    monkeypatch.setattr(DemoMentor, "interpret_student_message", replay)
    return cases
