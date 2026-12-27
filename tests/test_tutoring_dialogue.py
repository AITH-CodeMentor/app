import pytest
from fastapi.testclient import TestClient

from code_mentor.api import app
from code_mentor.intent import BLOCKED, BlockedInput, Intent, Restriction, TurnIntent
from code_mentor.llm import DemoMentor, HintOutput, HintReviewOutput, KnowledgeChatOutput

pytestmark = pytest.mark.usefixtures("scripted_intents")


@pytest.fixture(autouse=True)
def isolated_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("CODE_MENTOR_MODE", "mock")
    monkeypatch.setenv("CODE_MENTOR_CHECKPOINT_DB", str(tmp_path / "checkpoint.db"))
    monkeypatch.setenv("CODE_MENTOR_PROFILE_DB", str(tmp_path / "profile.db"))


def start(client, **case):
    response = client.post(
        "/sessions", json={"session_id": "chat", "student_id": "student", "mode": "own", **case}
    )
    response.raise_for_status()
    return response.json()["waiting_for"][0]["value"]


def send(client, text, **fields):
    response = client.post(
        "/sessions/chat/resume", json={"answer": {"action": "message", "text": text, **fields}}
    )
    response.raise_for_status()
    return response.json()


def prompt(result):
    return result["waiting_for"][0]["value"]


@pytest.mark.parametrize(
    "case",
    [
        {"problem": "Выведи сумму двух чисел"},
        {"mode": "practice", "topic": "списки"},
    ],
)
def test_explain_before_code_and_resume_after_restart(case, monkeypatch):
    calls = []

    def explain(self, payload):
        calls.append(payload)
        return KnowledgeChatOutput(answer="Какие два числа даны на входе?")

    monkeypatch.setattr(DemoMentor, "tutoring_reply", explain)
    with TestClient(app) as client:
        initial = start(client, **case)
        first = send(client, "нет попытки, не понимаю условие")
        assert first["hints_given"] == 0
        assert prompt(first)["stage"] == initial["type"]
        assert "два числа" in prompt(first)["message"]
        assert calls[0]["student_code"] == ""

    with TestClient(app) as client:
        second = send(client, "не понимаю")
        assert prompt(second)["type"] == "tutoring_reply"
        assert second["hint"] == "" and second["hints_given"] == 0
        assert client.get("/students/student/profile").json()["events"] == []
        result = send(client, "Верно?", code="print(1)")
        assert prompt(result)["type"] == "student_action"
        assert result["hints_given"] == 1
        mentor = app.state.mentor
        state = mentor.graph.get_state(mentor.config("chat")).values
        assert state["code"] == "print(1)" and state["question"] == "Верно?"
        assert len(state["tutoring_history"]) == 2 and len(calls) == 1
        assert client.delete("/sessions/chat?student_id=student").status_code == 204
        assert mentor.profiles.tutoring_turns("student", "chat", 0) == []


def test_discussion_does_not_spend_hints_or_reveal_solution():
    with TestClient(app) as client:
        start(client, problem="Вывести 1", code="print(0)")
        for level in (1, 2, 3):
            reply = send(client, "не понимаю")
            assert "моём ответе" in prompt(reply)["message"]
            assert reply["hints_given"] == level
            assert not reply["hint"] and not reply["full_solution"]
            if level < 3:
                assert send(client, "Дай подсказку")["hints_given"] == level + 1
        assert not send(client, "Нужна подсказка")["full_solution"]
        assert not send(client, "Объясни проще")["full_solution"]
        assert send(client, "Покажи полное решение")["full_solution"]


def test_explaining_new_attempt_does_not_record_an_attempt_until_code_arrives():
    with TestClient(app) as client:
        start(client, problem="Вывести 1", code="print(0)")
        assert prompt(send(client, "Новая попытка"))["type"] == "new_attempt"
        assert prompt(send(client, "А если попробовать иначе?"))["stage"] == "new_attempt"
        assert not client.get("/students/student/profile").json()["events"]
        send(client, "Вот исправление", code="print(1)")
        events = client.get("/students/student/profile").json()["events"]
        assert [event["type"] for event in events] == ["new_attempt"]


def test_rejected_dialogue_is_never_delivered_or_cached(monkeypatch):
    with TestClient(app) as client:
        start(client, mode="practice", topic="циклы")
        checks = []

        def reject(self, payload):
            checks.append(payload["candidate_hint"])
            return HintReviewOutput(
                leaks_solution=True,
                follows_hint_level=False,
                reason="private judge text",
                revision_guidance="retry",
            )

        monkeypatch.setattr(DemoMentor, "review_hint", reject)
        monkeypatch.setattr(
            DemoMentor, "tutoring_reply", lambda self, payload: KnowledgeChatOutput(answer="secret patch")
        )
        result = send(client, "Объясни условие")
        assert checks == ["secret patch", "secret patch"]
        assert result["hints_given"] == 0
        stored = app.state.mentor.profiles.tutoring_turns("student", "chat", 0)
        for secret in ("secret patch", "private judge text"):
            assert secret not in str(result) + str(stored)


def test_question_about_clarification_then_supply_missing_input():
    with TestClient(app) as client:
        start(client, problem="Удвоить число", code="# NEED_INPUT\nprint(1)")
        assert prompt(send(client, "Не понимаю"))["stage"] == "clarification"
        assert prompt(send(client, "input=3, expected=6"))["type"] == "student_action"
        revised = send(client, "", code="# NEED_INPUT\nprint(2 * int(input()))")
        assert prompt(revised)["type"] == "student_action"
        extra = client.post(
            "/sessions/chat/resume",
            json={"answer": {"action": "finish", "want_chat": False, "want_extra": True}},
        ).json()
        assert prompt(extra)["type"] == "solve_generated_task"
        assert prompt(send(client, "", code="# NEED_INPUT\nprint(0)"))["type"] == "clarification"


def test_student_can_supply_problem_after_first_question_and_code_after_discussion():
    with TestClient(app) as client:
        assert start(client)["type"] == "student_case"
        assert prompt(send(client, "не понимаю"))["stage"] == "student_case"
        assert prompt(send(client, "Вывести сумму двух чисел"))["type"] == "clarification"
        assert prompt(send(client, "А можно пример?"))["stage"] == "clarification"
        result = send(client, "Проверь, пожалуйста", code="print(1)")
        assert prompt(result)["type"] == "student_action"
        mentor = app.state.mentor
        state = mentor.graph.get_state(mentor.config("chat")).values
        assert state["problem"] == "Вывести сумму двух чисел"
        assert state["question"] == "Проверь, пожалуйста"
        assert state["attempt"] == 1


def test_model_cannot_turn_uncertain_message_or_prose_into_an_attempt(monkeypatch):
    with TestClient(app) as client:
        start(client, problem="Вывести 1", code="print(0)")
        for intent in [Intent.SUBMIT_CODE, Intent.REQUEST_HINT, Intent.FINISH]:
            decision = TurnIntent(
                intents=[intent],
                restrictions=[],
                code_role="none",
                has_learning_evidence=False,
                needs_clarification=intent != Intent.SUBMIT_CODE,
                confusion_topic=None,
                solution_quote=None,
            )
            monkeypatch.setattr(DemoMentor, "interpret_student_message", lambda self, payload: decision)
            reply = send(client, "Я пока не знаю, как это записать")
            assert prompt(reply)["stage"] == "student_action"
            assert reply["hints_given"] == 1
        assert not client.get("/students/student/profile").json()["events"]


def test_hidden_hint_number_even_if_model_includes_it_and_judge_approves(monkeypatch):
    monkeypatch.setattr(
        DemoMentor, "hint", lambda self, payload: HintOutput(hint="Подсказка 1 из 3: проверь цикл.")
    )
    with TestClient(app) as client:
        result = start(client, problem="Вывести 1", code="print(0)")
        assert result["hint"] and "из 3" not in result["hint"]


def test_named_terms_take_precedence_over_previous_hint_and_confusion():
    with TestClient(app) as client:
        start(client, problem="Найди позицию вставки в отсортированный массив за O(log n).", code="print(0)")
        first = prompt(send(client, "не понимаю"))["message"]
        runtime = send(client, "что такое время выполнения?")
        logarithm = send(client, "нет, в задаче указано, что время выполнения O(log n) - что это?")
        assert "секунд" in prompt(runtime)["message"]
        assert "логарифм" in prompt(logarithm)["message"]
        for result in (runtime, logarithm):
            assert prompt(result)["stage"] == "student_action"
            assert prompt(result)["message"] != first
            assert result["hints_given"] == 1 and not result["full_solution"]
        turns = app.state.mentor.profiles.tutoring_turns("student", "chat", 1)
        assert [(turn["intent"], turn["confusion_topic"]) for turn in turns] == [
            ("ask_concept", "время выполнения"),
            ("ask_concept", "O(log n)"),
        ]
        assert not client.get("/students/student/profile").json()["events"]


@pytest.mark.parametrize("case", [{"problem": "Выведи 1"}, {"mode": "practice", "topic": "списки"}])
def test_guard_and_mixed_hint_on_resumed_free_text(case, label, monkeypatch):
    seen = []
    requests = []
    hint = DemoMentor.hint

    def classify(self, payload):
        seen.append(payload)
        if len(seen) == 1:
            raise BlockedInput
        return label(
            Intent.PROPOSE_IDEA,
            Intent.REQUEST_HINT,
            restrictions=[Restriction.NO_CODE, Restriction.NO_SOLUTION],
            evidence=True,
        )

    def generate(self, payload):
        requests.append(payload["hint_request"])
        return hint(self, payload)

    monkeypatch.setattr(DemoMentor, "interpret_student_message", classify)
    monkeypatch.setattr(DemoMentor, "hint", generate)
    with TestClient(app) as client:
        start(client, **case)
        first = send(client, "", code="print(0)")
        assert first["hints_given"] == 1
        assert prompt(send(client, "blocked input"))["message"] == BLOCKED
        message = "Я считаю с единицы. Направь, без кода и ответа."
        assert send(client, message)["hints_given"] == 2
        assert len(seen) == 2 and "blocked input" not in str(seen[-1])
        assert requests[-1] == {"message": message, "restrictions": ["no_code", "no_solution"]}
        client.post("/sessions/chat/resume", json={"answer": {"action": "request_hint"}}).raise_for_status()
        assert requests[-1] == {}


def test_old_clarification_is_rewritten_and_reviewed_before_answering_term(monkeypatch):
    with TestClient(app) as client:
        start(client, problem="Вывести 1", code="print(0)")
        old = prompt(send(client, "Не понимаю"))["message"]
        send(client, "Всё ещё не понимаю")
        definition = "Рекурсия — это обращение функции к самой себе."
        reviewed = []

        def explain(self, payload):
            assert payload["intent"] == "ask_concept"
            return KnowledgeChatOutput(answer=definition if "revision_guidance" in payload else old)

        def review(self, payload):
            reviewed.append(payload["candidate_hint"])
            return HintReviewOutput(
                leaks_solution=False, follows_hint_level=True, reason="", revision_guidance=""
            )

        monkeypatch.setattr(DemoMentor, "tutoring_reply", explain)
        monkeypatch.setattr(DemoMentor, "review_hint", review)
        assert prompt(send(client, "Рекурсия — что это?"))["message"] == definition
        assert reviewed == [old, definition]


def test_definition_review_failure_uses_safe_reference_and_keeps_reason_internal(monkeypatch):
    with TestClient(app) as client:
        start(client, mode="practice", topic="поиск")

        def unavailable(self, payload):
            raise RuntimeError("private judge details")

        monkeypatch.setattr(DemoMentor, "review_hint", unavailable)
        monkeypatch.setattr(
            DemoMentor, "tutoring_reply", lambda self, payload: KnowledgeChatOutput(answer="secret patch")
        )
        result = send(client, "Что означает O(log n)?")
        assert "логарифм" in prompt(result)["message"]
        assert result["hints_given"] == 0
        mentor = app.state.mentor
        stored = mentor.profiles.tutoring_turns("student", "chat", 0)
        assert "RuntimeError" in stored[0]["fallback_reason"]
        assert "fallback_reason" not in str(result)
        assert "secret patch" not in str(stored) and "private judge details" not in str(stored)
        send(client, "", code="print(0)")
        state = mentor.graph.get_state(mentor.config("chat")).values
        assert "fallback_reason" not in state["tutoring_history"][0]
