from unittest.mock import Mock

import pytest

from code_mentor.sandbox import DockerSandbox


@pytest.fixture
def execution(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr("code_mentor.sandbox.shutil.which", lambda _: "/mock/docker")
    run_one = Mock()
    monkeypatch.setattr(DockerSandbox, "_run_one", run_one)
    return run_one


@pytest.mark.parametrize(("second_output", "passes"), [(" 4\n", True), ("5\n", False)])
def test_grades_each_stdout_and_reports_overall_result(
    execution: Mock, second_output: str, passes: bool
) -> None:
    execution.side_effect = [
        {"status": "success", "stdout": "2\n", "stderr": ""},
        {"status": "success", "stdout": second_output, "stderr": ""},
    ]
    result = DockerSandbox().run(
        "print(int(input()) * 2)",
        [{"input": "1", "expected": "2"}, {"input": "2", "expected": "4"}],
    )

    assert [call.args[-1] for call in execution.call_args_list] == ["1", "2"]
    assert result["status"] == "success"
    assert [case["passed"] for case in result["cases"]] == [True, passes]
    assert result["passed_all"] is passes


@pytest.mark.parametrize("status", ["program_error", "container_error"])
def test_failure_returns_completed_cases_without_running_the_rest(
    execution: Mock, status: str
) -> None:
    execution.side_effect = [
        {"status": "success", "stdout": "first\n", "stderr": ""},
        {"status": status, "error": "failed on second input"},
    ]
    result = DockerSandbox().run(
        "print(input())",
        [
            {"input": "first", "expected": "first"},
            {"input": "second"},
            {"input": "third"},
        ],
    )

    assert [call.args[-1] for call in execution.call_args_list] == ["first", "second"]
    assert result["status"] == status
    assert result["error"] == "failed on second input"
    assert result["cases"] == [
        {"status": "success", "stdout": "first\n", "stderr": "", "passed": True}
    ]
