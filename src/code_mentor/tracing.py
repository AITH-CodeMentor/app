"""Opt-in MLflow traces for visible turns and the LangGraph work behind them."""

from __future__ import annotations

import logging
import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from urllib.parse import unquote

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.errors import GraphInterrupt

from .chat_tools import TOOLS
from .intent import BLOCKED, CLARIFY, UNAVAILABLE


log = logging.getLogger(__name__)
_request = ContextVar("mentor_trace_request", default=None)
_node = ContextVar("mentor_trace_node", default=None)
EVAL_FIELDS = ("run", "case", "story", "lesson", "turn")


@contextmanager
def _best_effort(operation):
    """Keep telemetry failures and SDK exception payloads out of tutoring results."""
    try:
        yield
    except Exception as exc:
        log.warning("Could not %s (%s)", operation, type(exc).__name__)


def flush(mlflow):
    if mlflow is not None:
        with _best_effort("flush MLflow traces"):
            mlflow.flush_trace_async_logging()


def configure():
    if os.getenv("CODE_MENTOR_TRACING") != "1":
        return None
    try:
        import mlflow

        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT", "3")
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or "http://127.0.0.1:5001")
        experiment = mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME") or "Code Mentor")
        log.info("Tracing to MLflow experiment %s", experiment.experiment_id)
        return mlflow
    except Exception as exc:
        log.warning(
            "Tracing unavailable (%s). Check the tracing extra and MLflow server.", type(exc).__name__
        )
        return None


@contextmanager
def http_request(headers):
    tags = {
        f"eval.{key}": unquote(value)[:250]
        for key in EVAL_FIELDS
        if (value := headers.get(f"x-mentor-eval-{key}"))
    }
    response_headers = {}
    token = _request.set((tags, response_headers))
    try:
        yield response_headers
    finally:
        _request.reset(token)


class Turn:
    def __init__(self, config, mlflow=None, root=None):
        self.config = config
        self.mlflow = mlflow
        self.root = root

    def reply(self, text, **attributes):
        if self.root is not None:
            with _best_effort("trace reply"):
                self.root.set_outputs(text)
                self.root.set_attributes(attributes)
                self.mlflow.update_current_trace(response_preview=text)


def _field_diff(before, after):
    changes = {}
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key), after.get(key)
        if old == new and key in before and key in after:
            continue
        if isinstance(old, dict) and isinstance(new, dict):
            changes[key] = _field_diff(old, new)
        else:
            changes[key] = {"before": old, "after": new}
    return changes


def _profile_diff(before, after):
    previous, previous_ids = before
    current, current_ids = after
    diff = {}
    for key in ("learning_progress", "possible_difficulties"):
        if changes := _field_diff(previous[key], current[key]):
            diff[key] = changes

    old = {event["event_id"]: event for event in previous["events"]}
    new = {event["event_id"]: event for event in current["events"]}
    events = {}
    for key, event in new.items():
        if key not in previous_ids:
            events.setdefault("added", []).append(event)
        elif key not in old:
            events.setdefault("returned_to_window", []).append(key)
        elif old[key] != event:
            events.setdefault("updated", {})[key] = _field_diff(old[key], event)
    for key, event in old.items():
        if key not in current_ids:
            events.setdefault("removed", []).append(event)
        elif key not in new:
            events.setdefault("left_window", []).append(key)
    if events:
        diff["events"] = events
    return diff


def _read_snapshot(profiles, student_id):
    try:
        return profiles.evidence_snapshot(student_id)
    except Exception as exc:
        log.warning("Could not read profile snapshot (%s)", type(exc).__name__)
        return None


def _trace_profile(mlflow, root, profiles, student_id, before):
    span = mlflow.start_span_no_context("profile_snapshot", "CHAIN", parent_span=root)
    after = _read_snapshot(profiles, student_id)
    if before is None or after is None:
        span.end(
            status="ERROR",
            outputs={"changed": None, "diff": None, "snapshot": after[0] if after else None},
        )
        mlflow.update_current_trace(tags={"profile.changed": "unknown"})
        return
    diff = _profile_diff(before, after)
    span.end(outputs={"changed": bool(diff), "diff": diff, "snapshot": after[0]})
    mlflow.update_current_trace(
        tags={
            "profile.changed": str(bool(diff)).lower(),
            "profile.progress_changed": str("learning_progress" in diff).lower(),
            "profile.events_added": str(len(diff.get("events", {}).get("added", []))),
        }
    )


@contextmanager
def turn(mlflow, config, mode, session_id, student_id, inputs, *, profiles, **tags):
    if mlflow is None:
        yield Turn(config)
        return
    eval_tags, response_headers = _request.get() or ({}, {})
    tags = {"mode": mode, "source": "synthetic" if eval_tags else "app", **eval_tags, **tags}
    preview = "\n".join(str(value) for value in inputs.values() if value)
    scope = ExitStack()
    try:
        root = scope.enter_context(mlflow.start_span(f"mentor.{mode}", span_type="AGENT"))
        root.set_inputs(inputs)
        mlflow.update_current_trace(
            session_id=session_id, user=student_id, tags=tags, request_preview=preview
        )
        if root.trace_id:
            response_headers["X-MLflow-Trace-Id"] = root.trace_id
    except Exception as exc:
        with _best_effort("close partial MLflow trace"):
            scope.close()
        log.warning("Could not start MLflow trace (%s)", type(exc).__name__)
        yield Turn(config)
        return
    before = _read_snapshot(profiles, student_id)
    try:
        yield Turn({**config, "callbacks": [GraphTrace(mlflow, root)]}, mlflow, root)
    except Exception as exc:
        with _best_effort("trace error status"):
            root.set_status("ERROR")
            root.set_attribute("error.type", type(exc).__name__)
        raise
    finally:
        with _best_effort("trace profile snapshot"):
            _trace_profile(mlflow, root, profiles, student_id, before)
        # Close normally even when a node failed. The SDK would otherwise
        # capture the exception text and traceback, including provider payloads.
        with _best_effort("close MLflow trace"):
            scope.close()


def _select(data, *keys):
    return {k: data[k] for k in keys if k in data and data[k] != ""}


def _tool_args(call):
    """The model proposes arguments before the tools node validates them."""
    schema = TOOLS.get(call["name"])
    args = call.get("args")
    if schema is None or not isinstance(args, dict):
        return {}
    return {k: v for k, v in args.items() if k in schema.model_fields and isinstance(v, (str, bool))}


def _output(data):
    if not isinstance(data, dict):
        return {}
    if "classification" in data:
        result = _select(data, "classification", "reply")
        if "reply" in result:
            reasons = {BLOCKED: "blocked", CLARIFY: "ambiguous", UNAVAILABLE: "unavailable"}
            result["stop_reason"] = reasons.get(result["reply"], "unknown")
        return result
    if data.get("calls"):
        return data["calls"][-1]["result"]
    if data.get("call"):
        call = data["call"]
        return {"tool_call": {**_select(call, "id", "name"), "args": _tool_args(call)}}
    if "profile_commit" in data:
        return data["profile_commit"]
    if "reply" in data:
        return data["reply"]
    if "published" in data:
        return {"refused": data["published"]}
    if "summary" in data:
        return {"retained_turns": len(data["history"]), "summary_chars": len(data["summary"])}
    result = _select(
        data,
        "result",
        "refusal",
        "task_id",
        "generated_task",
        "attempt",
        "enough",
        "missing_question",
        "run_required",
        "run_outcome",
        "error_origin",
        "current_issue",
        "hint_level",
        "hints_given",
        "hint_review",
        "hint_text",
        "full_solution_text",
        "final_status",
        "student_intent",
    )
    if data.get("assessment"):
        result["grade"] = _select(data["assessment"], "result", "concept")
    if data.get("profile"):
        result["profile_events"] = len(data["profile"].get("events", []))
    return result


class GraphTrace(BaseCallbackHandler):
    run_inline = True

    def __init__(self, mlflow, parent, subflow=None):
        self.mlflow = mlflow
        self.parent = parent
        self.subflow = subflow
        self.spans = {}

    @_best_effort("start graph span")
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id, name=None, metadata=None, **kw):
        parent = self.parent
        kind = "CHAIN"
        attributes = {}
        if parent_run_id is None and self.subflow:
            name = f"subflow.{self.subflow}"
            fields = _select(inputs, "task_concept", "requested", "clarifying", "topic")
            if self.subflow == "review_code":
                fields.update(_select(inputs, "incoming_code", "problem"))
            elif self.subflow == "run_code":
                fields.update(_select(inputs, "code"))
        elif name and name == (metadata or {}).get("langgraph_node"):
            fields = _select(inputs, "stage", "attempt", "hints_given", "hint_level")
            if name == "tools":
                call = inputs["call"]
                name, kind, fields = call["name"], "TOOL", _tool_args(call)
                attributes["tool_call_id"] = call.get("id")
            elif name == "model":
                fields = _select(inputs, "text", "published", "stage")
            elif name == "classify_intent":
                fields = _select(inputs, "turn_id", "stage", "hints")
            elif name == "compact":
                fields = {"turns": len(inputs.get("history", []))}
            elif name == "commit_profile":
                fields = _select(
                    inputs["pending_evidence"],
                    "type",
                    "concept",
                    "grade",
                    "hint_level",
                    "observation",
                    "corrected_concept",
                    "correction",
                    "applied_concept",
                    "application",
                    "reported_difficulty",
                )
                fields["source"] = inputs["calls"][-1]["request"]["name"]
        else:
            return
        span = self.mlflow.start_span_no_context(
            name, kind, parent_span=parent, inputs=fields, attributes=attributes
        )
        if parent_run_id is None:
            self.parent = span
        self.spans[run_id] = (span, _node.set((self.mlflow, span)))

    @_best_effort("finish graph span")
    def on_chain_end(self, outputs, *, run_id, **kw):
        if item := self.spans.pop(run_id, None):
            span, token = item
            _node.reset(token)
            span.end(outputs=_output(outputs))

    @_best_effort("mark graph span failed")
    def on_chain_error(self, error, *, run_id, **kw):
        if item := self.spans.pop(run_id, None):
            span, token = item
            _node.reset(token)
            if isinstance(error, GraphInterrupt):
                span.end(outputs={"paused": True})
            else:
                span.end(status="ERROR", attributes={"error.type": type(error).__name__})

    @_best_effort("start model span")
    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kw):
        model = (metadata or {}).get("ls_model_name") or "chat"
        active = _node.get()
        parent = active[1] if active else self.parent
        span = self.mlflow.start_span_no_context(
            model,
            "LLM",
            parent_span=parent,
            inputs={"messages_count": len(messages[0])},
            attributes={"mlflow.llm.model": model},
        )
        self.spans[run_id] = (span, None)

    @_best_effort("finish model span")
    def on_llm_end(self, response, *, run_id, **kw):
        if item := self.spans.pop(run_id, None):
            message = response.generations[0][0].message
            usage = _select(message.usage_metadata or {}, "input_tokens", "output_tokens", "total_tokens")
            item[0].end(
                outputs={
                    "tools": [call["name"] for call in message.tool_calls],
                    "text_chars": len(message.text),
                },
                attributes={"mlflow.chat.tokenUsage": usage} if usage else {},
            )

    @_best_effort("mark model span failed")
    def on_llm_error(self, error, *, run_id, **kw):
        if item := self.spans.pop(run_id, None):
            item[0].end(status="ERROR", attributes={"error.type": type(error).__name__})


def subflow_config(name):
    if active := _node.get():
        return {"callbacks": [GraphTrace(*active, subflow=name)]}
    return None


@contextmanager
def mcp_call(name, arguments):
    if not (active := _node.get()):
        yield
        return
    mlflow, parent = active
    span = None
    with _best_effort("start MCP span"):
        span = mlflow.start_span_no_context(f"mcp.{name}", "TOOL", parent_span=parent, inputs=arguments)
    if span is None:
        yield
        return
    try:
        yield
    except Exception as exc:
        with _best_effort("mark MCP span failed"):
            span.end(status="ERROR", attributes={"error.type": type(exc).__name__})
        raise
    else:
        with _best_effort("finish MCP span"):
            span.end(outputs={"received": True})
