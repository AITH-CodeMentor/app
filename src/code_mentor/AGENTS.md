# `code_mentor` runtime

## OVERVIEW
This package owns the graph and its adapters (init-deep score: 11). Both HTTP requests and the demo reach the graph through `MentorService`.

## WHERE TO LOOK
| Change | Start here | Contract to check |
|---|---|---|
| Pause or resume | `graph.py` node and `service.py:MentorService.resume` | The HTTP body wraps the answer in `answer`; the service passes the inner value to `Command`. |
| Add session state | `state.py:MentorState` | Nodes return partial updates. `MentorService.present` selects the fields callers see. |
| Change a model response | `llm.py` | Update the Pydantic output, `MentorLLM` protocol, real adapter, demo adapter, and consuming node together. |
| Choose a practice problem | `tasks.py` and `graph.py:generate_assignment` (inside `make_graph`) | The provider selects the source task; `compose_assignment` adapts its wording. |
| Change execution routing | `rules.py:need_execution` and `sandbox.py` | Distinguish a program error (feeds analysis) from a container error (audit and exit). |
| Change student history | `profile.py:StudentProfileStore` | Events and dialogue turns have different identities and storage tables. |

## CONVENTIONS
- Before changing `make_graph` wiring or routing, follow the root architecture approval rule. Never add a node or edge without explicit human approval first. Changing a router to send students down a different path requires the same approval even if `EDGE_SPEC` is unchanged.
- Keep the same `session_id` across resumes: `MentorService.config` uses it as the LangGraph `thread_id`. `student_id` selects a profile across sessions.
- The API lifespan supplies `SqliteSaver` (`CODE_MENTOR_CHECKPOINT_DB`); direct graph construction uses `InMemorySaver` unless given a checkpointer.
- `CODE_MENTOR_PROFILE_DB` selects the evidence store, not the session checkpoint database.
- A resumed interrupt replays the node. Use stable event IDs for writes; dialogue replies are cached by `(session_id, turn)` so replay need not ask the model again.
- `practice_profile` and `load_profile` both read evidence and call `analyze_profile`. Their shared caption does not make them one node.
- `fix_hypothesis` tracks the issue and hypothesis version. A request for the next hint on the same issue is not a new diagnosis.

## ANTI-PATTERNS
- Do not publish `hint_candidate`. Only `hint_text` is intended for the student after `check_hint_leak`.
- The judge must approve both the content and the level. Allow at most one rewritten candidate and review it again; on failure use `rules.safe_fallback`.
- Do not put rejected hints or the judge's free-text explanation in public responses or student evidence: either may contain the answer.
- Do not route `full_solution` through the hint judge. It is a separate branch after the three hint levels.
- Do not count dialogue as evidence of mastery. `knowledge_chat_turns` is separate from `student_events`; `possible_difficulties` counts observations, not diagnoses.
- Do not substitute a demo task for a missing real provider. `UnconfiguredLeetCodeTaskProvider` makes configuration failure visible.
