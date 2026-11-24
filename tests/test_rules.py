from code_mentor.rules import (initial_missing, syntax_error,
                               merge_fields, need_execution, code_hash, MAX_HINTS)


def test_input_gate():
    assert initial_missing("", "print(1)")
    assert initial_missing("Сложи числа", "")
    assert not initial_missing("Сложи числа", "print(1)")


def test_syntax_no_execution():
    assert "строка 1" in syntax_error("for x in:")
    assert syntax_error("for x in (1, 2):\n print(x)") == ""


def test_context_whitelist():
    result = merge_fields({}, {"student_id": "hacker", "problem": "New", "tests": [{"input":"", "expected":"1"}]})
    assert "student_id" not in result
    assert result["tests"][0]["expected"] == "1"


def test_execution_not_repeated_for_same_code():
    state = {"code": "print(1)", "diagnosis": {"needs_execution": True},
             "execution": {"code_hash": code_hash("print(1)")}}
    assert need_execution(state) is False
    assert MAX_HINTS == 3
