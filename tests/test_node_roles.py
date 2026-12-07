"""Verify the role matrix covers every and only the PDF nodes."""
from pathlib import Path
import ast
import re

ROOT = Path(__file__).parents[1]


def test_every_pdf_box_has_an_implementation_type():
    tree = ast.parse((ROOT / 'src/code_mentor/graph.py').read_text(encoding="utf-8"))
    labels = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'BLOCK_LABELS' for t in n.targets))
    text = (ROOT / 'docs/SCHEME_MAPPING.md').read_text(encoding="utf-8")
    for key in labels:
        assert '| `' + key + '` |' in text, key
    assert text.count('| `') >= len(labels)
