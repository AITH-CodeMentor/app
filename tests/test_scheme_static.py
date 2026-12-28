"""This test needs no LangGraph package: checks the exported diagram transcription."""
import ast
import csv
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "src/code_mentor/graph.py"


def _constant(key):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == key for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(key)


def test_all_original_boxes_have_one_node_and_no_unknown_endpoints():
    labels = _constant("BLOCK_LABELS")
    edges = _constant("EDGE_SPEC")
    assert len(labels) == 30
    endpoints = {v for edge in edges for v in edge[:2]}
    assert endpoints == set(labels) | {"START", "END"}
    assert len(edges) == len(set(edges))
    expected_special = [
        ("enough_data", "clarify_student", "Нет"),
        ("clarify_student", "enough_data", ""),
        ("fix_hypothesis", "current_hint", "До 3 раз"),
        ("fix_hypothesis", "full_solution", "Больше 3 раз"),
        ("container_error", "save_audit", ""),
        ("save_audit", "error_exit", ""),
        ("full_solution", "finishes", ""),
        ("finishes", "wants_free_dialogue", ""),
        ("wants_free_dialogue", "knowledge_dialogue", "Да"),
        ("wants_free_dialogue", "wants_extra", "Нет"),
        ("knowledge_dialogue", "wants_extra", ""),
        ("generate_assignment", "student_input", "Ожидаем решения задачи от студента"),
        ("START", "start_question", ""),
        ("start_question", "practice_profile", "От студента получаем тему, в которой он хочет тренироваться и обучаться"),
        ("practice_profile", "generate_assignment", ""),
        ("start_question", "student_input", "Получаем кейс с задачей от студента"),
    ]
    for arrow in expected_special:
        assert arrow in edges


def test_every_transition_and_caption_matches_the_transcription():
    with (SOURCE.parents[2] / "docs/edges.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        expected = [(row["from"], row["to"], row["label"]) for row in rows]
    assert len(expected) == 41
    assert sorted(_constant("EDGE_SPEC")) == sorted(expected)
