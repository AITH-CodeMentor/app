"""More complete route and persistence assertions for the unchanged flowchart."""
from __future__ import annotations

import pytest
from code_mentor.llm import DemoMentor, DiagnosisOutput
from code_mentor.profile import StudentProfileStore
from code_mentor.rules import merge_fields, safe_fallback, syntax_error
from test_offline_scenarios import simulator, start


def test_clarification_updates_only_allowed_fields(simulator):
    build, *_ = simulator
    g, store = build()
    state = start(problem="")
    values, nodes, pending = g.simulate(state, [
        {"problem": "Вывести 1", "student_id": "attacker",
         "hints_given": 99, "profile": {"possible_difficulties": {"all": 99}}},
        {"action": "finish", "want_chat": False, "want_extra": False},
    ])
    assert values["student_id"] == "u1"
    assert values["hints_given"] == 1
    assert nodes.count("clarify_student") == 1
    assert "attacker" not in str(store.read("u1"))
    assert pending == []


def test_llm_can_request_clarification_even_with_code_and_problem(simulator):
    build, *_ = simulator
    g, _ = build()
    values, nodes, pending = g.simulate(start(code="# NEED_INPUT\nprint(0)"), [
        {"extra_context": "input=5, expected=5"},
        {"action": "finish", "want_chat": False, "want_extra": False},
    ])
    assert nodes.count("clarify_student") == 1
    assert nodes.count("enough_data") >= 2
    assert "input=5" in values["extra_context"]
    assert pending == []


def test_syntax_error_bypasses_llm_diagnose(simulator):
    build, *_ = simulator
    class FailIfDiagnosed(DemoMentor):
        def diagnose(self, payload):
            pytest.fail("AST syntax error should not call llm.diagnose")
    g, _ = build(llm=FailIfDiagnosed())
    values, nodes, pending = g.simulate(start(code="for in :"), [
        {"action": "finish", "want_chat": False, "want_extra": False},
    ])
    assert "Ошибка синтаксиса" in values["diagnosis"]["hypothesis"] or "Ошибка синтаксиса" in values["knowledge_hypothesis"]["technical_cause"]
    assert "isolated_run" not in nodes
    assert pending == []


def test_container_failure_has_audit_but_no_student_hint(simulator):
    build, _, _, ContainerError = simulator
    g, store = build(runner=ContainerError())
    values, nodes, pending = g.simulate(start(code="# RUN_ME\nprint(1)"), [])
    assert nodes[-3:] == ["save_audit", "error_exit",] or nodes[-2:] == ["save_audit", "error_exit"]
    assert values["final_status"] == "error_exit"
    assert "current_hint" not in nodes
    assert "student_actions" not in nodes
    assert len([e for e in store.read("u1")["events"] if e["type"] == "container_error"]) == 1
    assert pending == []


def test_new_attempt_resets_current_diagnosis(simulator):
    build, *_ = simulator
    g, _ = build()
    values, nodes, pending = g.simulate(start(), [
        {"action": "new_attempt", "code": "print(2)"},
        {"action": "finish", "want_chat": False, "want_extra": False},
    ])
    assert values["attempt"] == 2
    assert nodes.count("load_profile") == 2
    assert nodes.count("analyze_solution") == 2
    assert values["code"] == "print(2)"
    assert pending == []


def test_hypothesis_is_unconfirmed_in_persistent_profile(simulator):
    build, *_ = simulator
    g, store = build()
    _, _, pending = g.simulate(start(), [
        {"action": "finish", "want_chat": False, "want_extra": False},
    ])
    events = store.read("u1")["events"]
    assert events and all(e["payload"].get("hypothesis_status", "unconfirmed") == "unconfirmed" for e in events)
    assert pending == []


def test_two_students_are_isolated_in_profile_database(tmp_path):
    store = StudentProfileStore(str(tmp_path / "students.sqlite"))
    store.record(event_id="e1", student_id="u1", session_id="s1", event_type="request_hint", concept="loops")
    store.record(event_id="e2", student_id="u2", session_id="s2", event_type="new_attempt", concept="lists")
    assert set(store.read("u1")["possible_difficulties"]) == {"loops"}
    assert set(store.read("u2")["possible_difficulties"]) == {"lists"}
    assert len(store.read("u1")["events"]) == 1
    assert len(store.read("u2")["events"]) == 1


def test_duplicate_event_and_chat_persistence_are_idempotent(tmp_path):
    store = StudentProfileStore(str(tmp_path / "idempotent.sqlite"))
    for _ in range(3):
        store.record(event_id="event", student_id="u", session_id="s", event_type="request_hint", concept="loops")
        store.save_chat_turn(student_id="u", session_id="s", turn=0,
                             question="Что повторить?", answer="Циклы")
    assert len(store.read("u")["events"]) == 1
    assert len(store.read("u")["recent_chat"]) == 1
    assert store.get_chat_turn("s", 0) == {"question": "Что повторить?", "answer": "Циклы"}


def test_malicious_input_cannot_overwrite_internal_state():
    merged = merge_fields({}, {"problem": "Сумма", "code": "print(2)",
                                "student_id": "foreign", "profile": {"mastered": ["everything"]},
                                "hint_level": 500, "execution": {"status": "success"}})
    assert merged == {"problem": "Сумма", "code": "print(2)"}


def test_syntax_check_never_executes_program(tmp_path):
    marker = tmp_path / "should_not_exist"
    code = f"open({str(marker)!r}, 'w').write('unsafe')"
    assert syntax_error(code) == ""
    assert not marker.exists()


def test_statically_safe_fallbacks_do_not_include_program_code():
    for level in (1, 2, 3):
        hint = safe_fallback(level)
        assert hint and "```" not in hint
        assert "print(" not in hint
