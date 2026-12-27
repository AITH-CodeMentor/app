# PROJECT KNOWLEDGE BASE

**Generated:** 2026-11-24 15:22 UTC  
**Commit:** `2d242fc`  
**Branch:** `main`

## OVERVIEW
Code Mentor is a Python 3.11+ tutoring backend. Its LangGraph workflow implements page 1 of `docs/Student_Code_Review_original.pdf`: 30 boxes and 41 transitions, including START and END. Students can bring their own code or request a practice problem.

## ARCHITECTURE APPROVAL
**Never change the project architecture without prior, explicit human approval of the specific change.** Describe what would change and why, then wait for approval before editing the implementation, specification, or tests.

For the tutoring graph, this includes adding, removing, or renaming a node; adding, removing, or redirecting an edge; and changing a branch condition or a node’s responsibility. Name the affected node IDs and show each affected transition as `source → destination`. A general feature request or a passing test is not approval.

The approved `dev` web chat (`mode=chat`) uses an outer graph in `src/code_mentor/agent.py`: `START → compact`, `compact → model`, `model → tools` on a tool call, `tools → commit_profile → compact` with evidence, `tools → compact` otherwise, `model → END` on a reply. The seven independent tools are `get_user_profile`, `grade_user_topic`, `pick_task`, `review_code`, `get_hint`, `get_solution` and `run_code`. The model decides whether to request a hint after review. `own` and `practice` still use the original 30-node graph. Keep the active task, submission and hint count separate from compacted dialogue.

## STRUCTURE
```text
docs/             Original diagram, its render, the node-role mapping, and edge transcription
src/code_mentor/  Import package; see its AGENTS.md for node and adapter contracts
tests/            Static diagram checks, simulated routes, and real LangGraph sessions
pyproject.toml    Setuptools src layout, optional extras, pytest discovery
```

## WHERE TO LOOK
| Task | Location | What it tells you |
|---|---|---|
| Trace a transition | `docs/edges.csv`, `src/code_mentor/graph.py` | Compare the transcription, `EDGE_SPEC`, and the registered routes. |
| Determine who performs a step | `docs/SCHEME_MAPPING.md` | Each box is assigned to the student, Python, a model, or an adapter. |
| Change an HTTP request or response | `src/code_mentor/api.py`, `src/code_mentor/service.py` | Request schemas live at the HTTP boundary; `present` builds the response. |
| Check diagram parity | `tests/test_scheme_static.py`, `tests/test_wiring_offline.py` | The former reads literal declarations via AST; the latter records graph registration. Neither compares the entire CSV. |
| Check a tutoring scenario | `tests/test_offline_scenarios.py` | Exercises node logic without a LangGraph runtime; useful for branching and fallback cases. |
| Check real pause/resume behavior | `tests/test_langgraph_integration.py` | Drives `MentorService` through LangGraph with demo dependencies; skips if LangGraph is unavailable. |

## CODE MAP
Refs below count direct, unqualified call sites in tracked Python source and tests (ast-grep), not imports, type annotations, or dynamic dispatch.

| Symbol | Type | Location | Refs | Role |
|---|---|---|---:|---|
| `MentorService` | class | `src/code_mentor/service.py` | 3 | Session interface used by HTTP, demo, and integration tests |
| `make_graph` | factory | `src/code_mentor/graph.py` | 1 | Binds adapters to node functions and compiles the graph |
| `StudentProfileStore` | class | `src/code_mentor/profile.py` | 7 | Reads and writes student evidence independently of graph checkpoints |
| `DemoMentor` | class | `src/code_mentor/llm.py` | 7 | Model substitute used to exercise routing without credentials |

## CONVENTIONS
- Use diagram node IDs for wiring comparisons, not translated captions: two distinct boxes have the same Russian label.
- Keep `BLOCK_LABELS` and `EDGE_SPEC` as literal declarations. The static test reads them without importing LangGraph.

## ANTI-PATTERNS (THIS PROJECT)
- Do not introduce a conceptual box merely to implement a retry, model call, or validation. Check the original diagram before changing topology.
- Do not treat a successful mock run as evidence about diagnosis quality, hint safety, or a live LeetCode connection.
- Do not execute student submissions in the backend process. The runner is disabled by default; the optional Docker runner is not a production isolation guarantee.

## UNIQUE STYLES
- Student-facing captions and interrupt prompts are Russian; routing and interrupt discriminators are stable English IDs.
- `CODE_MENTOR_MODE` selects real or mock adapters. Session `mode` selects `own` or `practice`; omitting it lets the student choose at the first interrupt.

## COMMANDS
From the repository root, in an activated Python 3.11+ virtual environment:
```bash
python -m pip install -e ".[all]"
python -m code_mentor.demo
CODE_MENTOR_MODE=mock uvicorn code_mentor.api:app --host 127.0.0.1 --port 8000
python -m pytest -q -rs
python -m pytest -q tests/test_scheme_static.py tests/test_wiring_offline.py
```

## NOTES
The demo constructs its own mock adapters. The API defaults to real mode. Set `CODE_MENTOR_AUTH=chatgpt` and use `python -m code_mentor.chatgpt` for local browser sign-in, or set `CODE_MENTOR_AUTH=api` and `OPENAI_API_KEY`. Real practice also needs `CODE_MENTOR_MCP_URL` and `CODE_MENTOR_MCP_TOOL`. The MCP server is not bundled.
