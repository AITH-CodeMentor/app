"""Make the src-layout importable for `python -m pytest` without pip install.

This only adjusts test discovery, never backend behavior.
"""
from pathlib import Path
import sys

from test_offline_scenarios import simulator as simulator

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
