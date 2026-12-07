"""End-to-end routes; run after pip install -e '.[all]'."""
from __future__ import annotations

import pytest
pytest.importorskip("langgraph")

from code_mentor.llm import DemoMentor
from code_mentor.profile import StudentProfileStore
from code_mentor.service import MentorService
from code_mentor.tasks import DemoTaskProvider


class SuccessRunner:
    def run(self, code, tests):
        return {"status": "success", "cases": [{"stdout": "ok"}]}


class ProgramErrorRunner:
    def run(self, code, tests):
        return {"status": "program_error", "stderr": "ZeroDivisionError: division by zero"}


class InfraErrorRunner:
    def run(self, code, tests):
        return {"status": "container_error", "error": "Docker unavailable"}


def service(tmp_path, runner=None):
    return MentorService(DemoMentor(), StudentProfileStore(str(tmp_path / "p.sqlite")), runner,
                         task_provider=DemoTaskProvider())


def test_clarification_returns_to_enough_data(tmp_path):
    s = service(tmp_path)
    r = s.start("c1", "u1", mode="own", problem="", code="print(1)")
    assert r["status"] == "waiting" and r["waiting_for"][0]["value"]["type"] == "clarification"
    r = s.resume("c1", {"problem": "Напиши программу, выводящую 1"})
    assert r["waiting_for"][0]["value"]["type"] == "student_action"
    assert r["hint_level"] == 1


def test_three_hints_then_full_solution_then_end(tmp_path):
    s = service(tmp_path)
    r = s.start("c2", "u2", mode="own", problem="Вывести числа", code="print(1)")
    assert r["hint_level"] == 1
    r = s.resume("c2", {"action": "request_hint"})
    assert r["hint_level"] == 2
    r = s.resume("c2", {"action": "request_hint"})
    assert r["hint_level"] == 3
    r = s.resume("c2", {"action": "request_hint"})
    assert r["waiting_for"][0]["value"]["type"] == "free_dialogue_choice"
    assert "MOCK" in r["full_solution"]
    r = s.resume("c2", {"choice": "no"})
    assert r["waiting_for"][0]["value"]["type"] == "extra_task_choice"
    r = s.resume("c2", {"choice": "no"})
    assert r["status"] == "ended"


def test_new_attempt_loads_profile(tmp_path):
    s = service(tmp_path)
    s.start("c3", "u3", mode="own", problem="Вывести 1", code="print(0)")
    r = s.resume("c3", {"action": "new_attempt", "code": "print(1)"})
    assert r["status"] == "waiting"
    assert r["waiting_for"][0]["value"]["type"] == "student_action"
    assert s.profile("u3")["events"]


def test_additional_task_returns_to_student_input(tmp_path):
    s = service(tmp_path)
    s.start("c4", "u4", mode="own", problem="Вывести 1", code="print(0)")
    r = s.resume("c4", {"action": "finish", "want_chat": False, "want_extra": True})
    assert r["waiting_for"][0]["value"]["type"] == "solve_generated_task"
    assert "прочитай два целых числа и выведи их сумму" in r["generated_task"]
    assert r["waiting_for"][0]["value"]["problem"] == r["generated_task"]
    r = s.resume("c4", {"code": "a=int(input()); b=int(input());print(a+b)"})
    assert r["waiting_for"][0]["value"]["type"] == "student_action"


def test_container_error_audited_and_terminal(tmp_path):
    s = service(tmp_path, InfraErrorRunner())
    r = s.start("c5", "u5", mode="own", problem="Найти ошибку", code="# RUN_ME\nprint(1)")
    assert r["status"] == "ended"
    assert r["final_status"] == "error_exit"
    assert s.profile("u5")["events"][0]["type"] == "container_error"


def test_successful_execution_returns_to_analysis(tmp_path):
    s = service(tmp_path, SuccessRunner())
    r = s.start("c6", "u6", mode="own", problem="Проверить запуск", code="# RUN_ME\nprint(1)")
    assert r["status"] == "waiting"
    assert r["waiting_for"][0]["value"]["type"] == "student_action"


def test_runtime_error_enriches_context_and_returns_to_gate(tmp_path):
    s = service(tmp_path, ProgramErrorRunner())
    r = s.start("c7", "u7", mode="own", problem="Проверить запуск", code="# RUN_ME\nprint(1)")
    assert r["status"] == "waiting"
    state = s.graph.get_state(s.config("c7")).values
    assert "Ошибка выполнения:" in state["extra_context"]


def test_knowledge_chat_with_replay_and_end(tmp_path):
    s = service(tmp_path)
    s.start('c8', 'u8', mode="own", problem='Выведи 1', code='print(0)')
    r = s.resume('c8', {'action': 'finish', 'want_chat': True})
    assert r['waiting_for'][0]['value']['type'] == 'knowledge_dialogue'
    r = s.resume('c8', {'action': 'message', 'text': 'Какие темы я не понимаю?'})
    assert r['waiting_for'][0]['value']['type'] == 'knowledge_dialogue'
    assert '[DEMO]' in r['waiting_for'][0]['value']['message']
    r = s.resume('c8', {'action': 'message', 'text': 'А циклы?'})
    assert '[DEMO]' in r['waiting_for'][0]['value']['message']
    r = s.resume('c8', {'action': 'done'})
    assert r['waiting_for'][0]['value']['type'] == 'extra_task_choice'
    assert len(s.profile('u8')['recent_chat']) == 2
    r = s.resume('c8', {'choice':'no'})
    assert r['status'] == 'ended'
