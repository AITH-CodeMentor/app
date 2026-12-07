"""Run the solution-analysis examples through the existing Code Mentor adapter."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


DEFAULT_DATASET = Path(__file__).with_name("solution_analysis.jsonl")
VERDICTS = {
    "code_only": "incorrect", "execution": "incorrect",
    "correct_solution": "correct", "clarification": "undetermined",
}


def read_cases(path: Path) -> list[dict]:
    cases = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            case = json.loads(line)
            case_id = case["id"]
            group = case["group"]
            source = case["source"]
            inputs = case["input"]
            expected = case["expected"]
            if not isinstance(case_id, str) or not case_id or case_id in ids or group not in VERDICTS:
                raise ValueError("invalid or duplicate ID or unknown group")
            if case["language"] != "python" or not all(
                isinstance(value, str) and value.strip()
                for value in (source["record_id"], inputs["problem"], inputs["code"], expected["diagnosis"])
            ):
                raise ValueError("missing source, Python code, problem or diagnosis")
            if expected["verdict"] != VERDICTS[group]:
                raise ValueError("verdict conflicts with group")
            execution = inputs["execution"]
            if group == "execution":
                for field in ("stdin", "expected_stdout", "stdout", "stderr"):
                    if not isinstance(execution[field], str):
                        raise ValueError(f"{field} must be a string")
                status, exit_code = execution["status"], execution["exit_code"]
                if type(exit_code) is not int or status not in {"runtime_error", "wrong_output"}:
                    raise ValueError("invalid status or exit code")
                if status == "runtime_error" and (exit_code == 0 or not execution["stderr"].strip()):
                    raise ValueError("runtime error needs a failed exit and stderr")
                if status == "wrong_output" and (
                    exit_code != 0 or execution["stdout"].strip() == execution["expected_stdout"].strip()
                ):
                    raise ValueError("wrong output needs a successful exit and different stdout")
            elif execution is not None:
                raise ValueError("unexpected execution data")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        ids.add(case_id)
        cases.append(case)
    if not cases:
        raise ValueError(f"{path}: empty dataset")
    return cases


def analyze(case: dict, mentor, syntax_error) -> dict:
    inputs = case["input"]
    problem, code = inputs["problem"], inputs["code"]
    syntax = syntax_error(code)
    if syntax:
        return {"analyzer": "python_ast", "runtime_note": None, "diagnosis": {
            "data_sufficient": True, "clarification_question": "", "needs_execution": False,
            "hypothesis": f"Ошибка синтаксиса: {syntax}", "issue_key": "syntax_error",
            "concept": "python_syntax", "evidence": "ast.parse обнаружил SyntaxError",
        }}

    execution = {}
    runtime_note = None
    observation = inputs["execution"]
    if observation:
        test = {"input": observation["stdin"], "expected": observation["expected_stdout"],
                "stdout": observation["stdout"], "stderr": observation["stderr"]}
        if observation["status"] == "runtime_error":
            execution = {**test, "status": "program_error", "cases": [],
                         "error": f"Exit code {observation['exit_code']}"}
            runtime_note = mentor.interpret_runtime_error({
                "problem": problem, "code": code, "execution": execution,
            }).note
        else:
            execution = {"status": "success", "passed_all": False,
                         "cases": [{**test, "status": "success", "passed": False}]}

    response = mentor.diagnose({
        "problem": problem, "code": code, "question": "", "profile": {},
        "execution": execution, "extra_context": f"Ошибка выполнения: {runtime_note}"[:10_000] if runtime_note else "",
    })
    return {"analyzer": "mentor", "runtime_note": runtime_note, "diagnosis": response.model_dump()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--mode", choices=("check", "mock", "real"), default="check")
    parser.add_argument("--output", type=Path, help="New JSONL file for responses and manual review")
    args = parser.parse_args()
    if args.mode != "check" and args.output is None:
        parser.error("--output is required in mock and real mode")

    try:
        cases = read_cases(args.dataset)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Dataset: {len(cases)} cases, {dict(sorted(Counter(case['group'] for case in cases).items()))}")
    if args.mode == "check":
        return 0

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini") if args.mode == "real" else None
    if args.mode == "real" and not os.getenv("OPENAI_API_KEY"):
        parser.exit(1, "Set OPENAI_API_KEY to run the real model.\n")
    try:
        from code_mentor.llm import DemoMentor, OpenAIMentor
        from code_mentor.rules import syntax_error

        tokens = os.getenv("OPENAI_MAX_TOKENS") if model else None
        mentor = OpenAIMentor(model=model, max_tokens=int(tokens) if tokens else None) if model else DemoMentor()
    except ModuleNotFoundError as exc:
        parser.exit(1, f"Missing dependency {exc.name}. Install the project with python -m pip install -e \".[all]\".\n")

    try:
        output = args.output.open("x", encoding="utf-8", newline="\n")
    except OSError as exc:
        parser.exit(1, f"{exc}\n")

    counts = Counter()
    with output:
        for case in cases:
            result = {"id": case["id"], "group": case["group"], "mode": args.mode,
                      "model": model, "expected": case["expected"]}
            try:
                result.update(analyze(case, mentor, syntax_error))
            except Exception as exc:
                result["error_type"] = type(exc).__name__
                counts["error"] += 1
            else:
                counts[result["analyzer"]] += 1
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            if "error_type" in result:
                print(f"{case['id']}: {result['error_type']}")
                if counts["error"] >= 3:
                    print("Stopped after three errors. Completed rows are preserved.")
                    break
    print(f"{args.mode}: {dict(counts)}; results: {args.output}")
    return int(bool(counts["error"]))


if __name__ == "__main__":
    raise SystemExit(main())
