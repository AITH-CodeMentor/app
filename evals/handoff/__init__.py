"""Inputs for the December 27 regressions, extracted from the export at 111daaa."""

import json
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures")


def load_lesson(case):
    return json.loads((FIXTURES / f"{case}.json").read_bytes())
