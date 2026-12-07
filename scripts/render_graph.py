import csv
import json
import subprocess
import textwrap
from pathlib import Path


def render_graph() -> None:
    """Render the architecture's labeled transition table without loading the app."""
    docs = Path(__file__).resolve().parents[1] / "docs"
    lines = [
        "digraph workflow {",
        'graph [bgcolor="white", pad=0.25, nodesep=0.35, ranksep=0.4];',
        'node [shape=box, style="rounded,filled", fillcolor="#eff5fb", '
        'color="#62819b", fontcolor="#162f42", fontname="sans-serif", fontsize=12];',
        'edge [color="#50667a", fontcolor="#334b60", fontname="sans-serif", '
        'fontsize=10, arrowsize=0.75];',
        'START [shape=oval, fillcolor="#d9f1e6"];',
        'END [shape=oval, fillcolor="#d9f1e6"];',
    ]
    with (docs / "edges.csv").open(encoding="utf-8-sig", newline="") as source:
        for edge in csv.DictReader(source):
            start, end = json.dumps(edge["from"]), json.dumps(edge["to"])
            label = json.dumps(textwrap.fill(edge["label"], width=32), ensure_ascii=False)
            lines.append(f"{start} -> {end} [label={label}];")
    try:
        svg = subprocess.run(
            ["dot", "-Tsvg"], input="\n".join([*lines, "}"]).encode(),
            stdout=subprocess.PIPE, check=True,
        ).stdout
    except FileNotFoundError as exc:
        raise SystemExit("Install Graphviz and make sure 'dot' is on PATH.") from exc
    (docs / "workflow.svg").write_bytes(svg)


if __name__ == "__main__":
    render_graph()
