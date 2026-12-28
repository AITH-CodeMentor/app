"""Verify the compiled graph views used to interpret routes and traces."""
from langgraph.graph import END, START

from code_mentor.agent import TOOLS
from code_mentor.graph import BLOCK_LABELS, EDGE_SPEC
from code_mentor.llm import DemoMentor
from code_mentor.profile import StudentProfileStore
from code_mentor.service import MentorService


def assert_paths(compiled, *paths):
    expected = {(a, b) for path in paths for a, b in zip(path, path[1:])}
    graph = compiled.get_graph()
    assert set(graph.nodes) == {node for pair in expected for node in pair}
    assert sorted((e.source, e.target) for e in graph.edges) == sorted(expected)


def test_compiled_workflow_matches_diagram(tmp_path):
    service = MentorService(DemoMentor(), StudentProfileStore(tmp_path / "profiles.db"))
    aliases = {"START": START, "END": END}
    assert set(service.graph.get_graph().nodes) == set(BLOCK_LABELS) | {START, END}
    assert_paths(service.graph, *((aliases.get(a, a), aliases.get(b, b)) for a, b, _ in EDGE_SPEC))


def test_chat_and_tool_boundaries(tmp_path):
    tutor = MentorService(DemoMentor(), StudentProfileStore(tmp_path / "profiles.db")).tutor
    assert_paths(
        tutor.graph,
        (START, "classify_intent", "compact", "model", END),
        ("classify_intent", END),
        ("model", "tools", "commit_profile", "compact"),
        ("tools", "compact"),
    )
    tools = tutor.flows.graphs
    assert set(TOOLS) == set(tools) == {
        "get_user_profile", "grade_user_topic", "pick_task", "review_code", "get_hint", "get_solution", "run_code",
    }
    assert_paths(tools["get_user_profile"], (START, "read_profile", "summarize_evidence", END))
    assert_paths(tools["grade_user_topic"], (START, "load_profile", "collect_answer", "assess_answer", END))
    assert_paths(
        tools["pick_task"],
        (START, "practice_profile", "select_candidate", "compose_assignment", END),
        ("select_candidate", END),
    )
    assert_paths(
        tools["review_code"],
        (START, "intake", "load_profile", "analyze_solution", "enough_data",
         "need_run", "fix_hypothesis", "assess_attempt", END),
        ("intake", END),
        ("enough_data", END),
        ("need_run", "isolated_run", "analyze_solution"),
        ("isolated_run", "analyze_error", "enrich_context", "analyze_solution"),
        ("analyze_error", "save_audit", END),
    )
    assert_paths(
        tools["get_hint"],
        (START, "hint_gate", "load_profile", "current_hint", "check_hint_leak", END),
        ("hint_gate", END),
    )
    assert_paths(
        tools["get_solution"],
        (START, "solution_gate", "load_profile", "assess_attempt", "full_solution", "finishes", END),
        ("solution_gate", END),
    )
    assert_paths(
        tools["run_code"],
        (START, "validate_input", "isolated_run", "format_output", END),
        ("validate_input", END),
    )
