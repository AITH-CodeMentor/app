from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from evals.run_solution_analysis import DEFAULT_DATASET, analyze, read_cases

sys.path.insert(0, str(DEFAULT_DATASET.parents[1] / "src"))
from code_mentor.rules import syntax_error


class SolutionAnalysisEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case["id"]: case for case in read_cases(DEFAULT_DATASET)}

    def test_syntax_error_uses_ast_without_calling_model(self):
        mentor = Mock()
        result = analyze(self.cases["sa-04"], mentor, syntax_error)
        self.assertEqual(result["analyzer"], "python_ast")
        self.assertEqual(result["diagnosis"]["issue_key"], "syntax_error")
        self.assertEqual(mentor.mock_calls, [])

    def test_wrong_output_diagnosis_receives_observation_without_gold(self):
        mentor = Mock()
        analyze(self.cases["sa-12"], mentor, syntax_error)
        mentor.interpret_runtime_error.assert_not_called()
        payload = mentor.diagnose.call_args.args[0]
        self.assertEqual(set(payload), {"problem", "code", "question", "profile", "execution", "extra_context"})
        self.assertFalse(payload["execution"]["passed_all"])
        observation = payload["execution"]["cases"][0]
        self.assertEqual(observation["stdout"].strip(), "120")
        self.assertEqual(observation["expected"].strip(), "24")
        self.assertNotIn(self.cases["sa-12"]["expected"]["diagnosis"], json.dumps(payload))

    def test_runtime_note_is_carried_into_diagnosis(self):
        mentor = Mock()
        mentor.interpret_runtime_error.return_value = SimpleNamespace(note="Undefined name")
        result = analyze(self.cases["sa-09"], mentor, syntax_error)
        execution = mentor.interpret_runtime_error.call_args.args[0]["execution"]
        self.assertEqual(execution["status"], "program_error")
        self.assertIn("NameError", execution["stderr"])
        self.assertEqual(result["runtime_note"], "Undefined name")
        self.assertIn("Undefined name", mentor.diagnose.call_args.args[0]["extra_context"])

    def test_duplicate_ids_include_line_number(self):
        row = json.dumps(self.cases["sa-01"])
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "duplicate.jsonl"
            dataset.write_text(f"{row}\n{row}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r":2: invalid or duplicate ID"):
                read_cases(dataset)
