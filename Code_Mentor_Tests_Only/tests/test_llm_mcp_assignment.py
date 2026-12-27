"""Existing generation node must use BOTH the MCP provider and LLM."""
import pytest
from code_mentor.llm import AssignmentStatementOutput, DemoMentor
from code_mentor.tasks import DemoTaskProvider, UnconfiguredLeetCodeTaskProvider
from test_offline_scenarios import simulator


def test_task_statement_schema():
    assert AssignmentStatementOutput(problem="Вывести сумму").problem == "Вывести сумму"


def test_generate_assignment_invokes_llm_with_mcp_output(simulator):
    build, _, _, _ = simulator
    from code_mentor.llm import DemoMentor

    class Spy(DemoMentor):
        seen = []
        def compose_assignment(self, payload):
            self.seen.append(payload)
            return AssignmentStatementOutput(problem="[LLM] " + payload["mcp_task"])

    llm = Spy()
    graph, _ = build(llm=llm)
    initial = {
        "session_id": "task-1", "student_id": "s1", "entry_mode": "practice",
        "task_concept": "циклы", "events": [], "problem": "", "code": ""
    }
    result, path, remaining = graph.simulate(initial, [
        {"code": "print(3)"},
        {"action": "finish", "want_chat": False, "want_extra": False},
    ])
    assert len(llm.seen) == 1
    assert llm.seen[0]["mcp_source"] == "demo"
    assert llm.seen[0]["requested_concept"] == "циклы"
    assert "циклы" in llm.seen[0]["mcp_task"]
    assert result["generated_task"].startswith("[LLM]")
    assert "generate_assignment" in path
    assert remaining == []


def test_unconfigured_mcp_fails_before_llm():
    # The provider itself must fail rather than fabricate a task.
    class Spy(DemoMentor):
        def compose_assignment(self, payload):
            pytest.fail("LLM must not compose a task when MCP has no result")
    with pytest.raises(RuntimeError, match="MCP LeetCode"):
        UnconfiguredLeetCodeTaskProvider().select_task("циклы", {})


def test_mock_assignment_without_real_llm():
    task = DemoTaskProvider().select_task("строки", {})
    output = DemoMentor().compose_assignment({"mcp_task": task.problem})
    assert output.problem == task.problem
