import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from code_mentor.agent import Disclosure
from code_mentor.api import app
from code_mentor.intent import CodeRole, Intent, Restriction
from code_mentor.llm import (
    AppliedSkill,
    Assessment,
    DemoMentor,
    HintOutput,
    HintReviewOutput,
    ReportedDifficulty,
    RevisionDiagnosisOutput,
)
from code_mentor.profile import StudentProfileStore
from code_mentor.rules import safe_fallback
from code_mentor.service import MentorService

pytestmark = pytest.mark.usefixtures("scripted_intents")


@pytest.fixture(autouse=True)
def temporary_sessions(monkeypatch, tmp_path):
    monkeypatch.setenv("CODE_MENTOR_MODE", "mock")
    monkeypatch.setenv("CODE_MENTOR_CHECKPOINT_DB", str(tmp_path / "checkpoint.db"))
    monkeypatch.setenv("CODE_MENTOR_PROFILE_DB", str(tmp_path / "profile.db"))


def start(c, **kwargs):
    response = c.post("/sessions", json={"session_id": "chat", "student_id": "me", "mode": "chat", **kwargs})
    response.raise_for_status()
    return response.json()


def send(c, text, **kwargs):
    response = c.post("/sessions/chat/resume", json={"answer": {"action": "message", "text": text, **kwargs}})
    response.raise_for_status()
    return response.json()


def answer(data):
    return data["waiting_for"][0]["value"]["message"]


def test_restart_retry_and_delete():
    with TestClient(app) as c:
        start(c, topic="арифметика")
        send(c, "не понимаю")
        first = send(c, "", code="print(1)")
        assert first["hints_given"] == 1
        second = send(c, "Дай подсказку", turn_id="second")
        assert second["hints_given"] == 2
    with TestClient(app) as c:
        assert second == send(c, "Дай подсказку", turn_id="second")
        assert send(c, "не надо подсказок")["hints_given"] == 2
        assert send(c, "объясни эту подсказку")["hints_given"] == 2
        assert send(c, "Покажи полное решение")["hints_given"] == 2
        assert send(c, "Ещё подсказку")["hints_given"] == 3
        assert "MOCK" not in answer(send(c, "Дай подсказку"))
        assert "MOCK" not in answer(send(c, "Почему моё решение неверно?"))
        assert "MOCK" in answer(send(c, "Покажи полное решение"))
        assert send(c, "Дай другую задачу")["hints_given"] == 0
        service = app.state.mentor
        threads = service.tutor.state("chat")["workflow_ids"]
        assert len(threads) == 2
        assert c.delete("/sessions/chat?student_id=other").status_code == 404
        assert c.delete("/sessions/chat?student_id=me").status_code == 204
        assert not service.tutor.state("chat")
        assert all(not service.graph.get_state(service.config(t)).values for t in threads)
        assert not c.get("/students/me/profile").json()["events"]


def test_missing_problem_clarification_and_repeated_code():
    with TestClient(app) as c:
        code = "# NEED_INPUT\nprint(1)"
        assert "условие" in answer(start(c, code=code))
        assert "input=" in answer(send(c, "Удвоить число"))
        assert not c.get("/students/me/profile").json()["events"]
        assert send(c, "input=3")["hints_given"] == 1
        before = c.get("/students/me/profile").json()["events"]
        assert send(c, "проверь снова", code=code)["hints_given"] == 1
        assert c.get("/students/me/profile").json()["events"] == before


@pytest.mark.parametrize("quote", ["age >= 18", "age < 18", ""])
def test_proposal_in_clarification_is_not_a_new_submission(tmp_path, quote):
    original = "age = int(input())\nprint(age > 18)"
    revised = original.replace("> 18", ">= 18")

    class ProposalMentor(DemoMentor):
        def diagnose(self, payload):
            diag = super().diagnose(payload)
            if not payload["extra_context"]:
                return diag.model_copy(
                    update={"data_sufficient": False, "clarification_question": "С какого возраста?"}
                )
            if payload["code"] == revised:
                return diag.model_copy(update={"issue_key": "no_issue"})
            return diag

        def assess_attempt(self, payload):
            result = super().assess_attempt(payload)
            if payload["code"] == original:
                result.proposed_fix_quote = quote
            return result

    service = MentorService(ProposalMentor(), StudentProfileStore(tmp_path / "profile.db"))
    service.start("chat", "me", "chat", problem="Проверить возраст", code=original)
    service.resume("chat", {"action": "message", "text": "С 18 включительно. Предлагаю `age >= 18`."})
    state = service.tutor.state("chat")
    assert state["submission"] == original and state["lesson"]["attempt"] == 1
    review = service.profile("me")["events"][0]
    expected = (
        ("partial_understanding", "partial") if quote == "age >= 18" else ("suspected_gap", "incorrect")
    )
    assert (review["type"], review["payload"]["grade"]) == expected
    assert "proposed_fix_quote" not in review["payload"]
    service.resume("chat", {"action": "message", "code": revised})
    assert service.tutor.state("chat")["lesson"]["attempt"] == 2
    assert service.profile("me")["learning_progress"][review["concept"]]["type"] == "corrected_attempt"


@pytest.mark.parametrize("old_quote", ["age > 18", "age < 18"])
def test_revision_before_clarification_is_not_a_verdict(tmp_path, old_quote):
    original = "print(age > 18)"
    revised = "print(age >= 18)"

    class WaitingForRule(DemoMentor):
        def diagnose(self, payload):
            revision = None
            if payload["code"] == revised:
                assert payload["previous_code"] == original
                revision = {
                    "before": old_quote,
                    "after": "age >= 18",
                    "observation": "Теперь условие включает возраст 18 лет.",
                }
            return RevisionDiagnosisOutput(
                data_sufficient=False,
                clarification_question="С какого возраста разрешён вход?",
                needs_execution=False,
                hypothesis="",
                concept="age_threshold",
                issue_key="",
                evidence="",
                revision=revision,
            )

    service = MentorService(WaitingForRule(), StudentProfileStore(tmp_path / "profile.db"))
    service.start("chat", "me", "chat", problem="Проверить возраст", code=original)
    assert not service.profile("me")["events"]
    reply = service.resume("chat", {"action": "message", "code": revised})
    assert "С какого возраста" in answer(reply) and not reply["hints_given"]
    profile = service.profile("me")
    assert not profile["possible_difficulties"] and not profile["learning_progress"]
    if old_quote not in original:
        assert not profile["events"]
        return
    (event,) = profile["events"]
    assert event["type"] == "ungraded_revision"
    assert event["payload"]["grade"] == "insufficient"
    assert "включает возраст 18 лет" in event["payload"]["observation"]
    assert "age >" not in str(profile)


def test_explicit_problem_and_code_are_forwarded_verbatim():
    with TestClient(app) as c:
        reply = start(c, problem="Вывести число 42.", question="Что не так?", code="print(42")
        assert reply["hints_given"] == 1
        mentor = app.state.mentor
        chat = mentor.tutor.state("chat")
        case = chat["lesson"]
        assert case["session_id"] == chat["workflow_ids"][0]
        assert not mentor.graph.get_state(mentor.config(case["session_id"])).values
        assert case["problem"] == "Вывести число 42."
        assert case["question"] == "Что не так?"
        assert case["code"] == "print(42"


def test_revising_after_last_hint_requires_explicit_solution_request():
    with TestClient(app) as c:
        start(c, question="Вывести 1", code="print(0)")
        send(c, "Дай подсказку")
        send(c, "Ещё подсказку")
        for code in ("print(2)", "print(3)"):
            result = send(c, "проверь", code=code)
            assert result["hints_given"] == 3 and "MOCK" not in answer(result)
            state = app.state.mentor.tutor.state("chat")
            assert state["submission"] == code
        assert "MOCK" in answer(send(c, "Покажи полное решение"))
        assert app.state.mentor.tutor.state("chat")["stage"] == "finished"
        assert send(c, "Вывести 2", code="print(4)")["hints_given"] == 1


def test_compaction_preserves_task_and_hint_budget():
    with TestClient(app) as c:
        start(c, topic="числа")
        tutor = app.state.mentor.tutor
        tutor.budget = 1
        send(c, "", code="print(1)")
        send(c, "поясни")
        send(c, "напиши как для школьника")
        state = tutor.state("chat")
        assert state["summary"] and len(state["history"]) < 4
        assert state["hints"] == 1 and "числа" in state["task"]
        assert send(c, "Ещё подсказку")["hints_given"] == 2


class ScriptedModel:
    def interpret_student_message(self, payload):
        return DemoMentor().interpret_student_message(payload)

    def __init__(self, *steps):
        self.steps = iter(steps)
        self.inputs = []
        self.offered = []
        self.model = self.judge_model = self

    def bind_tools(self, tools, **options):
        self.offered.append({tool.__name__ for tool in tools})
        return self

    def invoke(self, messages):
        self.inputs.append(messages)
        return next(self.steps)

    def with_structured_output(self, schema, **options):
        assert schema is Disclosure
        return RunnableLambda(lambda _: Disclosure(reveals_solution_or_next_step=False))


def tool_call(name, **args):
    return AIMessage("", tool_calls=[{"id": name, "name": name, "args": args}])


def test_hint_on_new_topic_cannot_give_away_the_operator_in_an_example(scripted_intents, label):
    question = "Подскажи, как проверить наличие ключа без получения значения?"
    scripted_intents[question] = label(Intent.REQUEST_HINT, Intent.ASK_CONCEPT)
    leaked = "Например, `'Лена' in ages` вернёт True."
    safe = "Что должна вернуть проверка, если такого ключа нет?"
    judge = Mock(side_effect=[Disclosure(reveals_solution_or_next_step=value) for value in (True, False)])
    model = ScriptedModel(AIMessage(leaked), AIMessage(safe))
    model.judge_model = Mock()
    model.judge_model.with_structured_output.return_value.invoke = judge
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        tutor.llm = model
        result = start(c, text=question)
        assert answer(result) == safe and result["hints_given"] == 0
        assert tutor.state("chat")["history"] == [{"student": question, "mentor": safe}]
        assert not c.get("/students/me/profile").json()["events"]
    checks = [json.loads(call.args[0][-1][1]) for call in judge.call_args_list]
    assert [check["answer"] for check in checks] == [leaked, safe]
    assert all(check["request_hint"] and check["question"] == question for check in checks)


def test_raw_chat_distinguishes_a_quoted_example_from_a_submission_and_keeps_history(scripted_intents, label):
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        code = "for i in range(3):\nprint(i)"
        question = f"Что означает range в примере?\n```python\n{code}\n```"
        message = f"  Вывести 0, 1, 2.\n{code}\nПочему ошибка?\n"
        scripted_intents[question] = label(Intent.ASK_CONCEPT, role=CodeRole.EXAMPLE, topic="range")
        scripted_intents[message] = label(Intent.SUBMIT_CODE, role=CodeRole.SUBMISSION)
        tutor.llm = ScriptedModel(
            AIMessage("Это последовательность чисел."),
            tool_call("review_code", problem="Вывести 0, 1, 2.", code=code),
            tool_call("get_hint"),
        )
        assert not start(c, text=question)["hints_given"]
        assert not tutor.state("chat")["calls"]
        assert tutor.llm.inputs[0][-1].text == question
        reviewed = send(c, message, turn_id="paste")
        assert reviewed["hints_given"] == 1
        assert tutor.llm.inputs[1][-1].text == message
        state = tutor.state("chat")
        assert state["submission"] == code
        assert state["lesson"]["problem"] == "Вывести 0, 1, 2."
        assert [h["student"] for h in state["history"]] == [question, message]
        assert send(c, message, turn_id="paste") == reviewed
        assert (
            c.post(
                "/sessions/chat/resume",
                json={"answer": {"action": "message", "text": message.strip(), "turn_id": "paste"}},
            ).status_code
            == 400
        )


def test_raw_code_before_problem_is_kept_for_clarification():
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        code = "print(int(input()) > 0)"
        tutor.llm = ScriptedModel(
            tool_call("review_code", code=code, problem=""),
            tool_call("review_code", code="", problem="True для неотрицательных чисел."),
            tool_call("get_hint"),
        )
        assert "условие" in answer(start(c, text=f"Почему не принимают?\n{code}"))
        assert tutor.state("chat")["pending_code"] == code
        assert not c.get("/students/me/profile").json()["events"]
        assert send(c, "True для неотрицательных чисел.")["hints_given"] == 1
        assert tutor.state("chat")["submission"] == code
        assert not tutor.state("chat")["pending_code"]


@pytest.mark.parametrize("old_attempt", ["# NEED_INPUT\nprint(0)", "print(0)"])
def test_review_binds_a_different_student_task_to_its_own_attempt(old_attempt):
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        start(c, problem="Вывести 1.", code=old_attempt)
        previous = tutor.state("chat")
        problem = "Сложить покупки."
        program = "print(2 + 3)"
        tutor.llm = ScriptedModel(
            tool_call("review_code", problem=problem, code=program, different_task=True),
            tool_call("get_hint"),
            tool_call("review_code", problem="Найти сумму покупок.", code="print(3 + 2)"),
            AIMessage("Давай проверим результат."),
        )
        message = f"Вернёмся к другой задаче. {problem}\n{program}"
        switched = send(c, message, turn_id="switch")
        assert switched == send(c, message, turn_id="switch")
        state = tutor.state("chat")
        assert state["task"] == problem and state["submission"] == program
        assert state["lesson"]["attempt"] == 1 and state["hints"] == 1
        assert state["workflow_ids"] == [*previous["workflow_ids"], state["lesson"]["session_id"]]
        assert state["lesson"]["session_id"] != previous["lesson"]["session_id"]
        send(c, "Попробую иначе:\nprint(3 + 2)")
        revised = tutor.state("chat")
        assert revised["task"] == problem and revised["lesson"]["attempt"] == 2
        assert revised["workflow_ids"] == state["workflow_ids"]
        assert c.delete("/sessions/chat?student_id=me").status_code == 204
        assert not c.get("/students/me/profile").json()["events"]


def test_change_of_task_cannot_reuse_a_saved_submission():
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        start(c, problem="Вывести 1.", code="print(0)")
        before = tutor.state("chat")
        tutor.llm = ScriptedModel(
            tool_call("review_code", problem="Вывести 2.", code="", different_task=True)
        )
        assert "вместе с кодом" in answer(send(c, "Другая задача: вывести 2."))
        assert tutor.state("chat")["lesson"] == before["lesson"]


def test_stale_review_on_a_hint_request_returns_control_to_the_model():
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        code = "print(*range(1, 5))"
        tutor.llm = ScriptedModel(
            tool_call("review_code", code=code, problem="Вывести числа от 1 до 5."),
            tool_call("get_hint"),
            tool_call("get_solution"),
            tool_call("review_code", code=code, problem="Вывести числа от 1 до 5."),
            tool_call("get_hint"),
        )
        assert start(c, text=f"Вывести числа от 1 до 5.\n{code}")["hints_given"] == 1
        assert send(c, "Покажи полное решение.")["hints_given"] == 1
        assert send(c, "Дай ещё подсказку.")["hints_given"] == 2
        assert tutor.state("chat")["lesson"]["attempt"] == 1
        assert [e["type"] for e in c.get("/students/me/profile").json()["events"]] == [
            "suspected_gap",
            "hint_received",
            "hint_received",
        ]


def test_repeated_goal_after_review_does_not_request_the_program_again():
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        start(c, problem="Вывести числа от 1 до 10.", code="print(*range(1, 10))")
        previous = tutor.state("chat")
        explanation = "Верхняя граница не включается."
        tutor.llm = ScriptedModel(
            tool_call("review_code", code="", problem=previous["task"]),
            AIMessage(explanation),
        )
        response = send(c, "Я просто хочу вывести все числа от 1 до 10")
        assert answer(response) == explanation
        assert tutor.state("chat")["lesson"] == previous["lesson"]
        assert response["hints_given"] == previous["hints"]


@pytest.mark.parametrize("tool", ["run_code", "review_code"])
@pytest.mark.parametrize("selected", ["print(99)", "print(2)", "print(1)", "value = 1"])
def test_invalid_quote_cannot_fix_indentation_reuse_old_code_or_invent_it(tool, selected):
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        start(c, text="Вывести 1\nprint(1)")
        before = tutor.state("chat")
        args = {"problem": "Вывести 1"} if tool == "review_code" else {}
        tutor.llm = ScriptedModel(tool_call(tool, code=selected, **args))
        reply = send(c, "А теперь так:\nvalue = 10\n    print(2)")
        assert "точно выделить" in answer(reply)
        after = tutor.state("chat")
        assert after["lesson"] == before["lesson"]
        assert not after["calls"]
        assert after["hints"] == before["hints"]


def test_run_uses_the_selected_student_version_and_separate_attachment_verbatim(tmp_path):
    class Runner:
        def __init__(self):
            self.received = []

        def run(self, code, tests):
            self.received.append((code, tests))
            return {"status": "success", "stdout": "42\n"}

    runner = Runner()
    service = MentorService(DemoMentor(), StudentProfileStore(tmp_path / "profile.db"), runner)
    selected = "if True:\n\tprint(input())"
    message = f"Раньше было `print(1)`. Запусти с вводом 42:\n```python\n{selected}\n```"
    file = "# test\r\nprint(42)\r\n"
    service.tutor.llm = ScriptedModel(
        tool_call("run_code", code=selected, stdin="42"),
        tool_call("run_code", code=""),
    )
    assert answer(service.start("chat", "me", "chat", text=message)) == "42\n"
    request = {"action": "message", "text": "Запусти файл", "attachment": file, "turn_id": "file"}
    reply = service.resume("chat", request)
    assert reply == service.resume("chat", request)
    assert runner.received == [(selected, [{"input": "42"}]), (file, [{"input": ""}])]
    assert not service.profile("me")["events"]
    with pytest.raises(ValueError, match="идентификатором"):
        service.resume("chat", {**request, "attachment": file.strip()})


def test_model_can_decline_first_hint_or_request_one_as_a_separate_call():
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        tutor.llm = ScriptedModel(
            tool_call("review_code", problem=""),
            AIMessage("В решении есть ошибка."),
            tool_call("review_code", problem=""),
            tool_call("get_hint"),
        )
        response = start(c, problem="Вывести 1", code="print(0)", question="Только вердикт.")
        assert response["hints_given"] == 0
        assert [x["request"]["name"] for x in tutor.state("chat")["calls"]] == ["review_code"]
        second = send(c, "Почему не работает?", code="print(2)")
        assert second["hints_given"] == 1
        assert [x["request"]["name"] for x in tutor.state("chat")["calls"]] == ["review_code", "get_hint"]
        assert isinstance(tutor.llm.inputs[-1][-1], ToolMessage)
        assert tutor.llm.inputs[-1][-1].tool_call_id == "review_code"


def test_student_refusal_overrides_model_request_for_first_hint():
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        tutor.llm = ScriptedModel(tool_call("review_code", problem=""), tool_call("get_hint"))
        response = start(c, problem="Вывести 1", code="print(0)", question="Проверь, но не подсказывай.")
        assert response["hints_given"] == 0
        assert "get_hint" not in tutor.llm.offered[-1]
        assert not tutor.state("chat")["calls"][0]["result"]["first_hint_available"]
        assert [e["type"] for e in c.get("/students/me/profile").json()["events"]] == ["suspected_gap"]


def test_mixed_evidence_and_help_share_one_classification(label):
    with TestClient(app) as c:
        start(c, problem="Вывести второй элемент", code="print(xs[2])")
        tutor = app.state.mentor.tutor
        tutor.llm = ScriptedModel(
            tool_call("grade_user_topic", topic="индексы"),
            tool_call("get_hint"),
            tool_call("get_solution"),
        )
        decision = label(
            Intent.PROPOSE_IDEA, Intent.REQUEST_HINT, restrictions=[Restriction.NO_SOLUTION], evidence=True
        )
        tutor.llm.interpret_student_message = Mock(side_effect=[decision, label(Intent.CONFUSION)])
        text = "Мне кажется, первый индекс равен единице. Направь меня, не решая за меня."
        tutor.flows.llm.assess_answer = Mock(
            return_value=Assessment(
                result="misconception",
                concept="indices",
                quote="первый индекс равен единице",
                evidence="Считает индексы с единицы",
                next_question="С какого индекса начинаем?",
            )
        )
        result = send(c, text, turn_id="mixed")
        assert result["hints_given"] == 2 and send(c, text, turn_id="mixed") == result
        tutor.llm.interpret_student_message.assert_called_once()
        assert [e["type"] for e in app.state.mentor.profile("me")["events"]][-2:] == [
            "reported_misconception",
            "hint_received",
        ]
        assert all("get_hint" in tools and "get_solution" not in tools for tools in tutor.llm.offered)
        assert send(c, "не понимаю")["hints_given"] == 2
        assert not tutor.state("chat")["calls"]
        assert not {"get_hint", "get_solution"}.intersection(tutor.llm.offered[-1])


def test_review_does_not_get_regraded_as_prose_and_old_solution_request_expires():
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        tutor.llm = ScriptedModel(
            tool_call("review_code", problem=""),
            tool_call("get_hint"),
            tool_call("get_solution"),
            tool_call("get_hint"),
            tool_call("get_hint"),
        )
        start(c, problem="Вывести 1", code="print(0)")
        assert "grade_user_topic" not in tutor.llm.offered[-1]
        assert "get_hint" in tutor.llm.offered[-1]
        assert send(c, "Покажи полное решение.")["hints_given"] == 1
        assert "get_solution" in tutor.llm.offered[-1]
        for expected in [2, 3]:
            assert send(c, "Дай ещё подсказку.")["hints_given"] == expected
            assert "get_solution" not in tutor.llm.offered[-1]
            assert "grade_user_topic" in tutor.llm.offered[-1]


def test_submitted_code_cannot_be_answered_with_a_guessed_result():
    with TestClient(app) as c:
        app.state.mentor.tutor.llm = ScriptedModel(AIMessage("42"))
        reply = start(c, code="print(6 * 7)", question="Только вывод.")
        assert "Не удалось" in answer(reply) and "42" not in answer(reply)
        assert not c.get("/students/me/profile").json()["events"]


def test_execution_does_not_replace_code_awaiting_clarification():
    with TestClient(app) as c:
        original = "# NEED_INPUT\nprint(2)"
        start(c, problem="Удвоить число", code=original)
        send(c, "Запусти", code="print(99)")
        send(c, "input=1")
        state = app.state.mentor.tutor.state("chat")
        assert state["submission"] == original and state["stage"] == "student_action"


@pytest.mark.parametrize("error", [False, True])
def test_run_code_only_executes_student_input_and_preserves_lesson(tmp_path, error):
    class Runner:
        calls = 0

        def run(self, code, tests):
            self.calls += 1
            assert code == "print(input())" and tests == [{"input": "42"}]
            if error:
                return {"status": "program_error", "stderr": "ValueError\n"}
            return {"status": "success", "cases": [{"stdout": "  42\n", "stderr": ""}]}

    runner = Runner()
    service = MentorService(DemoMentor(), StudentProfileStore(tmp_path / "profile.db"), runner)
    service.start("chat", "me", "chat", problem="Вывести 1", code="print(0)")
    lesson = service.tutor.state("chat")["lesson"]
    before = service.profile("me")
    service.tutor.llm = ScriptedModel(tool_call("run_code", stdin="42"))
    request = {"action": "message", "code": "print(input())", "text": "Запусти с вводом 42", "turn_id": "run"}
    reply = service.resume("chat", request)
    assert answer(reply) == ("ValueError\n" if error else "  42\n")
    assert reply == service.resume("chat", request) and runner.calls == 1
    assert service.profile("me") == before
    assert service.tutor.state("chat")["lesson"] == lesson


def test_grounded_free_dialogue_commit_survives_retry_and_is_deleted_with_owner(monkeypatch):
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        start(c, question="Что такое range?")
        student = "Я думал, что обе границы входят."
        assessment = Assessment(
            result="misconception",
            concept="range_bounds",
            quote="обе границы входят",
            evidence="Считал обе границы включительными.",
            next_question="Проверим на примере?",
        )
        monkeypatch.setattr(tutor.flows.llm, "assess_answer", lambda _: assessment)
        tutor.llm = ScriptedModel(
            tool_call("grade_user_topic", topic="range"),
            AIMessage("Верхняя граница не входит."),
            tool_call("grade_user_topic", topic="range"),
            AIMessage("Приведём другой пример."),
        )
        original = tutor.flows.profiles.record

        def interrupted(**kwargs):
            original(**kwargs)
            raise RuntimeError("interrupted after SQLite commit")

        monkeypatch.setattr(tutor.flows.profiles, "record", interrupted)
        body = {"answer": {"action": "message", "text": student, "turn_id": "one"}}
        assert c.post("/sessions/chat/resume", json=body).status_code == 400
        monkeypatch.setattr(tutor.flows.profiles, "record", original)
        send(c, student, turn_id="one")
        assert tutor.state("chat")["profile_commit"]["status"] == "duplicate"
        send(c, "Проще, пожалуйста.")
        profile = c.get("/students/me/profile").json()
        assert len(profile["events"]) == 1
        assert profile["learning_progress"]["range_bounds"]["type"] == "reported_misconception"
        assert profile["possible_difficulties"] == {"range_bounds": 1}
        assert c.delete("/sessions/chat?student_id=me").status_code == 204
        assert not c.get("/students/me/profile").json()["events"]


def test_reported_background_is_preserved_without_replacing_observed_performance(monkeypatch):
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        topic = "Работа со списками: " + "индексация и длина списка, " * 7
        tutor.llm = ScriptedModel(
            tool_call("grade_user_topic", topic=topic),
            AIMessage("Давай проверим на примере."),
            tool_call("grade_user_topic", topic="Индексация"),
            AIMessage("Верно."),
            tool_call("grade_user_topic", topic="Индексация"),
            AIMessage("Попробуем ещё?"),
        )
        observations = iter(
            [
                ("self_report", "я ещё не изучал", "Говорит, что не изучал индексы."),
                ("demonstrated", "первый индекс — 0", "Верно определил индекс первого элемента."),
                ("self_report", "уже умею", "Говорит, что умеет обращаться к элементу по индексу."),
            ]
        )

        def assess(payload):
            grade, quote, evidence = next(observations)
            return Assessment(
                result=grade, concept="list_index", quote=quote, evidence=evidence, next_question="Проверим?"
            )

        monkeypatch.setattr(tutor.flows.llm, "assess_answer", assess)
        start(c, question="Индексы я ещё не изучал.")
        initial = c.get("/students/me/profile").json()
        assert initial["learning_progress"]["list_index"]["type"] == "self_report"
        send(c, "У списка первый индекс — 0.")
        send(c, "Теперь уже умею обращаться к элементу по индексу.")
        profile = c.get("/students/me/profile").json()
        assert profile["possible_difficulties"] == {}
        assert profile["learning_progress"]["list_index"] == {
            "type": "demonstrated_understanding",
            "observation": "Верно определил индекс первого элемента.",
            "self_report": "Говорит, что умеет обращаться к элементу по индексу.",
        }


@pytest.mark.parametrize("quote", ["for n in nums", "не было в попытке"])
def test_review_distinguishes_self_report_from_later_use_of_a_second_skill(tmp_path, quote):
    class Mentor(DemoMentor):
        def assess_attempt(self, payload):
            assert payload["progress"]["list_iteration"]["type"] == "self_report"
            return (
                super()
                .assess_attempt(payload)
                .model_copy(
                    update={
                        "result": "correct",
                        "concept": "parity",
                        "observation": "Верно определил чётность чисел.",
                        "applied_skill": AppliedSkill(
                            concept="list_iteration",
                            code_quote=quote,
                            observation="Перебрал элементы списка.",
                        ),
                    }
                )
            )

    store = StudentProfileStore(tmp_path / "profile.db")
    store.record(
        event_id="background",
        student_id="me",
        session_id="earlier",
        event_type="self_report",
        concept="list_iteration",
        payload={"observation": "Говорит, что знает циклы."},
    )
    service = MentorService(Mentor(), store)
    code = "nums = [1, 2]\nfor n in nums: print(n % 2 == 0)"
    service.start("chat", "me", "chat", problem="Проверить чётность каждого элемента.", code=code)
    profile = service.profile("me")
    progress = profile["learning_progress"]
    assert not profile["possible_difficulties"] and len(profile["events"]) == 2
    assert progress["parity"]["type"] == "demonstrated_understanding"
    skill = progress["list_iteration"]
    assert skill["self_report"] == "Говорит, что знает циклы."
    if quote in code:
        assert skill["type"] == "demonstrated_understanding"
        assert skill["observation"] == "Перебрал элементы списка."
        assert quote not in str(profile)
        recall = service.start("next", "me", "chat", question="Что повторить?")
        assert skill["observation"] in answer(recall)
    else:
        assert skill["type"] == "self_report"
    service.delete_session("chat", "me")
    assert service.profile("me")["learning_progress"]["list_iteration"]["type"] == "self_report"


def test_corrected_code_records_progress_and_cannot_consume_hint(tmp_path):
    class Corrected(DemoMentor):
        def diagnose(self, payload):
            diag = super().diagnose(payload)
            if payload["code"] == "print(1)":
                return diag.model_copy(update={"issue_key": "no_issue", "concept": "different_name"})
            return diag

    service = MentorService(Corrected(), StudentProfileStore(tmp_path / "profile.db"))
    service.start("chat", "me", "chat", problem="Вывести 1", code="print(0)")
    reply = service.resume("chat", {"action": "message", "code": "print(1)"})
    assert "верное" in answer(reply) and not reply["hints_given"]
    assert not service.resume("chat", {"action": "message", "text": "Дай подсказку"})["hints_given"]
    profile = service.profile("me")
    assert profile["learning_progress"]["python_basics"]["type"] == "corrected_attempt"
    assert service.tutor.state("chat")["lesson"]["diagnosis"]["concept"] == "python_basics"
    assert profile["possible_difficulties"] == {"python_basics": 1}
    assert [e["type"] for e in profile["events"]] == ["suspected_gap", "hint_received", "corrected_attempt"]


def test_fixing_one_skill_while_breaking_another_updates_both_across_chats(tmp_path):
    class MixedReview(DemoMentor):
        def diagnose(self, payload):
            diag = super().diagnose(payload)
            concept = "assignment" if "=+" in payload["code"] else "range_bounds"
            return diag.model_copy(update={"issue_key": concept, "concept": concept})

        def assess_attempt(self, payload):
            grade = super().assess_attempt(payload)
            if grade.concept == "range_bounds":
                return grade.model_copy(update={"observation": "Пропущена пятёрка."})
            assert payload["hints_received"] == 1
            assert "range(1, 5)" in payload["previous_code"]
            return grade.model_copy(
                update={
                    "previous_correction": "Пятёрка теперь входит.",
                    "observation": "Накопление заменено присваиванием.",
                }
            )

    store = StudentProfileStore(tmp_path / "profile.db")
    service = MentorService(MixedReview(), store)
    service.start("chat", "me", "chat", problem="Сумма от 1 до 5", code="s=0\nfor i in range(1, 5): s += i")
    service.resume("chat", {"action": "message", "code": "s=0\nfor i in range(1, 6): s =+ i"})
    after = service.profile("me")
    assert after["possible_difficulties"] == {"range_bounds": 1, "assignment": 1}
    assert after["learning_progress"]["range_bounds"] == {
        "type": "corrected_attempt",
        "observation": "Пятёрка теперь входит.",
        "last_correction": "Пятёрка теперь входит.",
        "last_difficulty": "Пропущена пятёрка.",
    }
    assert after["learning_progress"]["assignment"]["type"] == "suspected_gap"
    recall = service.start("next", "me", "chat", question="Что мне повторить?")
    assert "теперь входит" in answer(recall) and "присваиванием" in answer(recall)
    assert service.profile("me") == after


def test_revision_keeps_the_students_variant_separate_from_the_original_goal(
    tmp_path, scripted_intents, label
):
    task = "Вывести сумму от 1 до 5 включительно."
    variant = "А если расширить границу до 6, почему теперь ответ 5?"
    followup = "Остаётся 6. Исправляю на накопление."
    program = "s = 0\nfor i in range(1, 7):\n    s =+ i\nprint(s)"

    class VariantMentor(DemoMentor):
        def verify_context(self, payload):
            assert payload["problem"] == task
            assert payload["previous_question"] == variant
            assert payload["previous_code"] == program

        def diagnose(self, payload):
            diag = super().diagnose(payload)
            if payload["question"] == followup:
                self.verify_context(payload)
                return diag.model_copy(update={"issue_key": "no_issue", "concept": "assignment"})
            return diag.model_copy(update={"issue_key": "assignment", "concept": "assignment"})

        def form_hypothesis(self, payload):
            if payload["question"] == followup:
                self.verify_context(payload)
            return super().form_hypothesis(payload)

        def assess_attempt(self, payload):
            if payload["question"] == followup:
                self.verify_context(payload)
            return super().assess_attempt(payload)

    service = MentorService(VariantMentor(), StudentProfileStore(tmp_path / "profile.db"))
    service.start("chat", "me", "chat", problem=task, code=program.replace("1, 7", "1, 6"))
    fixed = program.replace("=+", "+=")
    for text, code in ((variant, program), (followup, fixed)):
        message = f"{text}\n```python\n{code}\n```"
        scripted_intents[message] = label(Intent.SUBMIT_CODE, role=CodeRole.SUBMISSION)
        reply = service.resume("chat", {"action": "message", "text": message})
    assert "верное" in answer(reply) and not reply["hints_given"]
    assert service.profile("me")["learning_progress"]["assignment"]["type"] == "corrected_attempt"


@pytest.mark.parametrize("where", ["problem", "question", "absent"])
def test_correct_submission_can_also_contain_a_grounded_doubt(tmp_path, where):
    quote = "сомневаюсь насчёт нуля"

    class CorrectButUnsure(DemoMentor):
        def assess_attempt(self, payload):
            assert (quote in payload["question"]) == (where != "absent")
            return (
                super()
                .assess_attempt(payload)
                .model_copy(
                    update={
                        "result": "correct",
                        "observation": "Применил проверку чётности.",
                        "reported_difficulty": ReportedDifficulty(
                            kind="uncertainty", quote=quote, observation="Не уверен в чётности нуля."
                        ),
                    }
                )
            )

    service = MentorService(CorrectButUnsure(), StudentProfileStore(tmp_path / "profile.db"))
    fields = {"problem": "Проверить чётность.", "question": ""}
    if where != "absent":
        fields[where] += " Я сомневаюсь насчёт нуля. Проверь?"
    reply = service.start("chat", "me", "chat", code="print(0 % 2 == 0)", **fields)
    assert not reply["hints_given"]
    profile = service.profile("me")
    skill = profile["learning_progress"]["python_basics"]
    assert skill["type"] == "demonstrated_understanding"
    if where != "absent":
        assert skill["last_difficulty"] == "Не уверен в чётности нуля."
        assert profile["possible_difficulties"] == {"python_basics": 1}
    else:
        assert "last_difficulty" not in skill and not profile["possible_difficulties"]


def test_solution_grades_before_disclosure_and_reads_recent_evidence(tmp_path):
    class Mentor(DemoMentor):
        assessments = []

        def assess_attempt(self, payload):
            self.assessments.append(payload)
            return super().assess_attempt(payload)

        def full_solution(self, payload):
            assert len(self.assessments) == 2
            assert self.assessments[-1]["hints_received"] == 3
            assert payload["assessment"]["result"] == "incorrect"
            assert [e["type"] for e in payload["profile"]["events"]] == [
                "suspected_gap",
                *["hint_received"] * 3,
            ]
            return super().full_solution(payload)

    service = MentorService(Mentor(), StudentProfileStore(tmp_path / "profile.db"))
    service.start("chat", "me", "chat", problem="Вывести 1", code="print(0)")
    for text in ["Покажи решение", "Дай подсказку", "Ещё подсказку", "Покажи решение"]:
        result = service.resume("chat", {"action": "message", "text": text})
    assert "MOCK" in answer(result)
    assert service.profile("me")["events"][-1]["type"] == "solution_received"
    assert service.profile("me")["learning_progress"]["python_basics"]["type"] == "suspected_gap"


def test_plain_language_keeps_problem_and_history_and_does_not_spend_hints():
    with TestClient(app) as c:
        start(c, topic="числа")
        model = ScriptedModel(AIMessage("Тебе даны два числа."), AIMessage("Представь две коробки с мячами."))
        app.state.mentor.tutor.llm = model
        send(c, "не понимаю условие, напиши понятнее")
        last = send(c, "напиши как для школьника, я не понимаю, слишком сложнло")
        assert "мячами" in answer(last)
        assert last["hints_given"] == 0
        assert last["generated_task"] in model.inputs[-1][1].text
        assert model.inputs[-1][-2].text == "Тебе даны два числа."
        assert not c.get("/students/me/profile").json()["events"]


def test_profile_tool_bound_to_owner_and_wrong_arguments_fail_closed():
    with TestClient(app) as c:
        tutor = app.state.mentor.tutor
        tutor.llm = ScriptedModel(
            AIMessage("", tool_calls=[{"id": "p", "name": "get_user_profile", "args": {}}]),
            AIMessage("Нужен пример твоей работы."),
            AIMessage(
                "", tool_calls=[{"id": "x", "name": "get_user_profile", "args": {"student_id": "other"}}]
            ),
        )
        assert "пример" in answer(start(c, question="Что повторить?"))
        assert isinstance(tutor.llm.inputs[1][-1], ToolMessage)
        assert tutor.llm.inputs[1][-1].tool_call_id == "p"
        assert "get_user_profile" not in tutor.llm.offered[1]
        assert "Уточни" in answer(send(c, "А про другого?"))
        assert "get_user_profile" in tutor.llm.offered[2]


def test_refuse_empty_and_forged_action():
    with TestClient(app) as c:
        start(c, topic="числа")
        for data in (
            {"action": "finish"},
            {"action": "message", "text": "   "},
            {"action": "message", "text": 4},
            {"action": "message", "code": "x" * 20001},
        ):
            assert c.post("/sessions/chat/resume", json={"answer": data}).status_code == 400
        assert len(app.state.mentor.tutor.state("chat")["history"]) == 1


def test_chat_dispatch_and_replay_across_all_seven_subgraphs(monkeypatch):
    with TestClient(app) as c:
        flows = app.state.mentor.tutor.flows
        invoke = flows.invoke
        calls = []

        def observe(name, data):
            calls.append(name)
            return invoke(name, data)

        monkeypatch.setattr(flows, "invoke", observe)
        start(c, question="Что такое индекс?")
        assert not calls
        send(c, "Оцени мой ответ: первый индекс — ноль")
        send(c, "Что мне повторить?")
        send(c, "Дай задачу")
        assert calls == ["grade_user_topic", "get_user_profile", "pick_task"]
        assert send(c, "Дай подсказку")["hints_given"] == 0
        assert send(c, "", code="# NEED_INPUT\nprint(2)")["hints_given"] == 0
        assert calls[-2:] == ["get_hint", "review_code"]
        assert "input=" in answer(send(c, "Дай подсказку"))
        first = send(c, "input=1", turn_id="clarify")
        assert first["hints_given"] == 1
        assert calls[-2:] == ["review_code", "get_hint"]
        calls.clear()
        assert first == send(c, "input=1", turn_id="clarify")
        assert not calls
        assert "MOCK" not in answer(send(c, "Покажи полное решение"))
        assert send(c, "Дай подсказку")["hints_given"] == 2
        assert send(c, "Дай ещё подсказку")["hints_given"] == 3
        assert "MOCK" in answer(send(c, "Покажи полное решение"))
        assert calls == ["get_solution", "get_hint", "get_hint", "get_solution"]
        events = c.get("/students/me/profile").json()["events"]
        assert [e["type"] for e in events] == ["suspected_gap", *["hint_received"] * 3, "solution_received"]
        assert events[-1]["payload"]["grade"] == "incorrect"
        assert "недоступна" in answer(send(c, "Запусти", code="print(1)"))
        assert calls[-1] == "run_code"
        assert c.get("/students/me/profile").json()["events"] == events


@pytest.mark.parametrize(
    ("program", "line"),
    [("or i in range(3):\n    print(i)", 1), ("x = 3\nprint(x", 2), ("if True:\nprint(1)", 2)],
)
def test_syntax_is_one_category_even_when_model_names_a_specific_mistake(tmp_path, program, line):
    class SpecificDiagnosis(DemoMentor):
        def form_hypothesis(self, payload):
            return (
                super()
                .form_hypothesis(payload)
                .model_copy(update={"issue_key": "missing_character", "concept": "loop_keyword"})
            )

        def review_hint(self, payload):
            raise RuntimeError("judge unavailable")

        def assess_attempt(self, payload):
            grade = super().assess_attempt(payload)
            return grade.model_copy(update={"result": "correct", "observation": "EXACT_FIX"})

    service = MentorService(SpecificDiagnosis(), StudentProfileStore(tmp_path / "profile.db"))
    reply = service.start("chat", "me", "chat", problem="Вывести число", code=program)
    assert f"строку {line}" in answer(reply) and "исправил" not in answer(reply)
    profile = service.profile("me")
    assert profile["possible_difficulties"] == {"python_syntax": 1}
    assert profile["events"][0]["payload"]["grade"] == "incorrect"
    assert "EXACT_FIX" not in str(profile)
    assert f"строке {line}" in profile["learning_progress"]["python_syntax"]["observation"]
    assert [e["concept"] for e in profile["events"]] == ["python_syntax", "python_syntax"]
    assert all(e["payload"]["issue"] == "syntax_error" for e in profile["events"])


@pytest.mark.parametrize("reject", ["none", "judge", "keyword", "verdict_only"])
def test_typo_after_correction_keeps_progress_through_hint_and_confirmation(tmp_path, reject):
    original = "for i in range(1, 10):\n    print(i)"
    typo = "or i in range(1, 11):\n    print(i)"
    fixed = "f" + typo
    correction = "Граница исправлена, десятка входит."
    feedback = "Граница теперь верна. Проверь синтаксис в начале первой строки."
    generated, judged = [], []

    class Revision(DemoMentor):
        def diagnose(self, payload):
            if payload["code"] == fixed:
                assert payload["question"] == "Теперь так?"
            diag = super().diagnose(payload)
            issue = "no_issue" if payload["code"] == fixed else "exclusive_end"
            return diag.model_copy(update={"issue_key": issue, "concept": "range_bounds"})

        def assess_attempt(self, payload):
            grade = super().assess_attempt(payload)
            if payload["code"] == typo:
                assert payload["question"] == "11? Вот так?"
                doubt = ReportedDifficulty(
                    kind="uncertainty",
                    quote="11?",
                    observation="Ученик сомневается в верхней границе.",
                    concept="range_bounds",
                )
                return grade.model_copy(
                    update={"previous_correction": correction, "reported_difficulty": doubt}
                )
            return grade

        def hint(self, payload):
            generated.append(payload["confirmed_correction"])
            if reject == "keyword" and len(generated) == 1:
                return HintOutput(hint="Граница верна, проверь начало заголовка цикла `for`.")
            return HintOutput(hint="REJECTED" if reject == "judge" else feedback)

        def review_hint(self, payload):
            judged.append(payload["confirmed_correction"])
            return super().review_hint(payload).model_copy(update={"leaks_solution": reject == "judge"})

    service = MentorService(Revision(), StudentProfileStore(tmp_path / "profile.db"))
    tutor = service.tutor
    tutor.llm = ScriptedModel(
        tool_call("review_code", code=original, problem="Вывести 1–10"),
        AIMessage("В решении есть ошибка."),
        tool_call("review_code", code=typo, problem=""),
        AIMessage("Да, граница верна.") if reject == "verdict_only" else tool_call("get_hint"),
        AIMessage("Да, десятка входит."),
        tool_call("review_code", code=fixed, problem=""),
        AIMessage("Верно!"),
    )
    service.start("chat", "me", "chat", text=f"Вывести 1–10. Только вердикт.\n{original}")
    reply = service.resume("chat", {"action": "message", "text": f"11? Вот так? ```{typo}```"})
    calls = tutor.state("chat")["calls"]
    review = calls[0]
    assert review["result"]["corrected_concept"] == "range_bounds"
    assert review["result"]["correction"] == correction
    before = service.profile("me")
    assert "строке 1" in before["learning_progress"]["python_syntax"]["last_difficulty"]
    if reject == "verdict_only":
        assert len(calls) == 1 and not generated and not judged and not reply["hints_given"]
        assert "исправил" in answer(reply) and "строке 1" in answer(reply)
        assert before["events"][-1]["concept"] == "python_syntax"
    else:
        assert generated == judged == [correction] * (1 if reject == "none" else 2)
        assert answer(reply) == calls[1]["result"] and reply["hints_given"] == 1
        if reject == "judge":
            assert "исправил" in answer(reply) and "строку 1" in answer(reply)
            assert "REJECTED" not in str(tutor.state("chat"))
        else:
            assert answer(reply) == feedback
    bindings = len(tutor.llm.offered)
    confirmed = service.resume("chat", {"action": "message", "text": "range(1, 11)?"})
    assert len(tutor.llm.offered) == bindings
    assert correction in tutor.llm.inputs[-1][1].text
    assert not any("i in range" in message.text for message in tutor.llm.inputs[-1])
    assert service.profile("me") == before
    assert confirmed["hints_given"] == reply["hints_given"] and not tutor.state("chat")["calls"]
    final = service.resume("chat", {"action": "message", "text": f"Теперь так?\n```python\n{fixed}\n```"})
    assert answer(final) == "Верно!" and final["hints_given"] == 0
    assert not tutor.state("chat")["lesson"]["confirmed_correction"]
    syntax = service.profile("me")["learning_progress"]["python_syntax"]
    assert syntax["type"] == "corrected_attempt"
    assert "строке 1" in syntax["last_correction"] and "`for`" in syntax["last_correction"]


def test_rejected_hint_and_judge_notes_never_reach_chat_or_evidence(tmp_path):
    class RejectingMentor(DemoMentor):
        def hint(self, payload):
            return HintOutput(hint="REJECTED_CANDIDATE")

        def review_hint(self, payload):
            return HintReviewOutput(
                leaks_solution=True,
                follows_hint_level=False,
                reason="PRIVATE_FEEDBACK",
                revision_guidance="PRIVATE_FEEDBACK",
            )

    service = MentorService(RejectingMentor(), StudentProfileStore(tmp_path / "profile.db"))
    first = service.start("chat", "me", "chat", problem="Вывести 1", code="print(0)")
    assert answer(first) == safe_fallback(1)
    second = service.resume("chat", {"action": "message", "text": "Дай подсказку"})
    assert answer(second) == safe_fallback(2)
    state = service.tutor.state("chat")
    assert len(state["lesson"]["hint_review"]["checks"]) == 2
    for data in (first, second, state, service.profile("me")):
        assert "REJECTED_CANDIDATE" not in str(data)
        assert "PRIVATE_FEEDBACK" not in str(data)


@pytest.mark.parametrize("status", ["success", "runtime_error", "container_error"])
def test_review_executes_once_and_container_failure_exits_before_hint(tmp_path, status):
    class Runner:
        calls = 0

        def run(self, code, tests):
            self.calls += 1
            assert self.calls == 1
            return {"status": status, "error": "private execution detail"}

    runner = Runner()
    service = MentorService(DemoMentor(), StudentProfileStore(tmp_path / "profile.db"), runner)
    response = service.start("chat", "me", "chat", problem="Вывести 1", code="# RUN_ME\nprint(0)")
    assert runner.calls == 1
    assert "private execution detail" not in str(response)
    state = service.tutor.state("chat")
    if status == "container_error":
        assert state["stage"] == "finished" and response["hints_given"] == 0
        assert [e["type"] for e in service.profile("me")["events"]] == ["container_error"]
    else:
        assert state["stage"] == "student_action" and response["hints_given"] == 1
        assert ("Ошибка выполнения" in state["lesson"]["extra_context"]) == (status == "runtime_error")


def test_no_candidate_keeps_active_lesson_and_hint_budget(monkeypatch):
    with TestClient(app) as c:
        start(c, problem="Вывести 1", code="print(0)")
        tutor = app.state.mentor.tutor
        lesson = tutor.state("chat")["lesson"]

        def unavailable(**kwargs):
            raise ValueError("No matching task")

        monkeypatch.setattr(tutor.flows.tasks, "select_task", unavailable)
        assert "не нашлось" in answer(send(c, "Дай другую задачу"))
        assert tutor.state("chat")["lesson"] == lesson
        assert send(c, "Дай подсказку")["hints_given"] == 2


def test_pre_migration_chat_requires_fresh_session():
    with TestClient(app) as c:
        service = app.state.mentor
        config = service.config("mentor:chat:chat")
        service.tutor.graph.update_state(config, {"student_id": "me", "hints": 2}, as_node="model")
        response = c.post(
            "/sessions/chat/resume", json={"answer": {"action": "message", "text": "Продолжим"}}
        )
        assert response.status_code == 400
        assert "новый чат" in response.json()["detail"]
        assert c.delete("/sessions/chat?student_id=me").status_code == 204
        assert start(c, topic="списки")["hints_given"] == 0


def test_retry_interrupted_hint_after_restart_does_not_spend_twice(monkeypatch):
    with TestClient(app) as c:
        start(c, problem="Вывести 1", code="print(0)")
        tutor = app.state.mentor.tutor
        prompt = {"action": "message", "text": "Дай подсказку", "turn_id": "interrupted"}

        def unavailable(payload):
            raise RuntimeError("Модель недоступна")

        monkeypatch.setattr(tutor.llm, "hint", unavailable)
        failed = c.post("/sessions/chat/resume", json={"answer": prompt})
        assert failed.status_code == 400
        assert tutor.state("chat")["lesson"]["hints_given"] == 1
        assert len(c.get("/students/me/profile").json()["events"]) == 2
    with TestClient(app) as c:
        classify = Mock(side_effect=AssertionError("checkpointed turn classified again"))
        monkeypatch.setattr(app.state.mentor.tutor.llm, "interpret_student_message", classify)
        result = c.post("/sessions/chat/resume", json={"answer": prompt})
        result.raise_for_status()
        assert result.json()["hints_given"] == 2
        classify.assert_not_called()
        assert c.post("/sessions/chat/resume", json={"answer": prompt}).json() == result.json()
        events = c.get("/students/me/profile").json()["events"]
        assert [e["type"] for e in events] == ["suspected_gap", "hint_received", "hint_received"]
        assert [e["payload"]["hint_level"] for e in events[1:]] == [1, 2]
