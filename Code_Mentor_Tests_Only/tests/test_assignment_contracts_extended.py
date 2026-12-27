"""MCP + LLM composition in the SAME user-defined LangGraph box."""
from __future__ import annotations

import pytest
from code_mentor.llm import DemoMentor, AssignmentStatementOutput
from code_mentor.tasks import SelectedTask
from test_offline_scenarios import simulator, start


class MCPSpy:
    def __init__(self, problem="Прочитай два числа и выведи сумму"):
        self.calls = []
        self.problem = problem

    def select_task(self, concept, profile):
        self.calls.append({"concept": concept, "profile": profile})
        return SelectedTask(self.problem, "mcp_leetcode", "two-sum-example")


class AdaptationSpy(DemoMentor):
    def __init__(self, fail=False, blank=False):
        self.calls = []
        self.fail = fail
        self.blank = blank
        self.profile_calls = 0

    def analyze_profile(self, payload):
        self.profile_calls += 1
        return super().analyze_profile(payload)

    def compose_assignment(self, payload):
        self.calls.append(dict(payload))
        if self.fail:
            raise RuntimeError("model offline")
        return AssignmentStatementOutput(
            problem="" if self.blank else "Адаптированное условие: " + payload["mcp_task"]
        )


def test_mcp_used_before_llm_and_task_is_shown(simulator):
    build, *_ = simulator
    graph, _ = build()
    task = MCPSpy()
    model = AdaptationSpy()
    # The simulator captures the graph after construction, so replace only the
    # existing node's closed-over task provider via a separate graph instance.
    import code_mentor.graph as module
    from code_mentor.profile import StudentProfileStore
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        graph = module.make_graph(model, StudentProfileStore(folder + "/p.db"),
                                  task_provider=task)
        value, visited, pending = graph.simulate({
            "entry_mode": "practice", "task_concept": "списки", "student_id": "u1",
            "session_id": "generated1", "events": [], "code": "", "problem": "",
        }, [
            {"code": "print(1)"},
            {"action": "finish", "want_chat": False, "want_extra": False},
        ])
    assert len(task.calls) == 1
    assert len(model.calls) == 1
    assert model.profile_calls >= 2  # practice profile + solution profile
    assert task.calls[0]["concept"] == "списки"
    assert model.calls[0]["mcp_source"] == "mcp_leetcode"
    assert model.calls[0]["mcp_task_id"] == "two-sum-example"
    assert model.calls[0]["requested_concept"] == "списки"
    assert model.calls[0]["profile_analysis"]["limitations"]
    assert value["generated_task"].startswith("Адаптированное условие")
    assert visited.index("practice_profile") < visited.index("generate_assignment")
    assert visited.index("generate_assignment") < visited.index("student_input")
    assert pending == []


def test_original_student_task_never_calls_mcp_or_composer(simulator):
    build, *_ = simulator
    graph, _ = build()
    from code_mentor import graph as module
    from code_mentor.profile import StudentProfileStore
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        model, provider = AdaptationSpy(), MCPSpy()
        graph = module.make_graph(model, StudentProfileStore(folder + "/p.db"),
                                  task_provider=provider)
        value, visited, pending = graph.simulate(start(), [
            {"action": "finish", "want_chat": False, "want_extra": False},
        ])
    assert provider.calls == []
    assert model.calls == []
    assert "generate_assignment" not in visited
    assert pending == []


@pytest.mark.parametrize("bad_task, model_kwargs, error", [
    ("", {}, "MCP вернул пустое условие"),
    ("Найти сумму", {"blank": True}, "LLM вернула пустое условие"),
    ("Найти сумму", {"fail": True}, "model offline"),
])
def test_bad_mcp_or_llm_result_is_not_silently_shown(simulator, bad_task, model_kwargs, error):
    build, *_ = simulator
    build()
    from code_mentor import graph as module
    from code_mentor.profile import StudentProfileStore
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        llm, mcp = AdaptationSpy(**model_kwargs), MCPSpy(bad_task)
        graph = module.make_graph(llm, StudentProfileStore(folder + "/p.db"), task_provider=mcp)
        with pytest.raises((ValueError, RuntimeError), match=error):
            graph.simulate({"entry_mode": "practice", "task_concept": "списки",
                            "session_id": "bad-task", "student_id": "s", "events": [],
                            "code": "", "problem": ""}, [])
    if not bad_task:
        assert llm.calls == []


def test_llm_output_model_rejects_missing_problem():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        AssignmentStatementOutput.model_validate({"unrelated": "text"})
