import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from code_mentor import tracing
from code_mentor.api import app
from code_mentor.llm import HintOutput, HintReviewOutput
from code_mentor.rules import safe_fallback
from evals.synthetic.schema import Action
from evals.synthetic.simulator import send

mlflow = pytest.importorskip("mlflow")
pytestmark = pytest.mark.usefixtures("scripted_intents")


@pytest.fixture
def settings(tmp_path):
    previous_uri = mlflow.get_tracking_uri()
    with patch.dict(
        os.environ,
        CODE_MENTOR_TRACING="1",
        CODE_MENTOR_MODE="mock",
        CODE_MENTOR_DOCKER="0",
        CODE_MENTOR_CHECKPOINT_DB=str(tmp_path / "chat.db"),
        CODE_MENTOR_PROFILE_DB=str(tmp_path / "profiles.db"),
        MLFLOW_TRACKING_URI=(tmp_path / "traces").as_uri(),
        MLFLOW_EXPERIMENT_NAME="test-mentor",
        MLFLOW_ALLOW_FILE_STORE="true",
    ):
        try:
            yield
        finally:
            mlflow.set_tracking_uri(previous_uri)


def snapshot(trace):
    (root,) = [s for s in trace.data.spans if not s.parent_id]
    (span,) = [s for s in trace.data.spans if s.name == "profile_snapshot"]
    assert span.parent_id == root.span_id
    assert all(s.end_time_ns <= span.start_time_ns for s in trace.data.spans if s not in (root, span))
    assert span.end_time_ns <= root.end_time_ns
    return span.outputs


def test_audit_catches_wrong_exercise_and_program_even_when_chat_text_matches():
    from evals.synthetic.audit import Audit

    program = "print(2 + 3)"
    question = f"Сложить покупки.\n{program}"
    task = "Сложить покупки."
    turn = SimpleNamespace(session="chat", action=Action(kind="submit", text=question))
    review = SimpleNamespace(
        name="review_code",
        span_id="review",
        inputs={"code": program, "problem": task, "different_task": True},
    )
    flow = SimpleNamespace(
        parent_id="review",
        name="subflow.review_code",
        inputs={"incoming_code": program, "problem": "Найти частоты."},
    )
    report = Audit()
    report.check_program("case", turn, review, [flow])
    assert report.counts["verbatim_selection"] == 1
    assert [issue for _, issue in report.mismatches] == ["different task used stale context"]
    flow.inputs.update(problem=task, incoming_code="print(5)")
    report = Audit()
    report.check_program("case", turn, review, [flow])
    assert [issue for _, issue in report.mismatches] == ["program not verbatim"]


def test_audit_distinguishes_declined_and_published_catalog_requests():
    from evals.synthetic.audit import Audit

    report = Audit()
    turn = SimpleNamespace(reply="Задача", task="Задача", hints=0, seconds=2.1)
    selection = SimpleNamespace(name="select_candidate", outputs={"task_id": "sum"})
    detail = SimpleNamespace(name="mcp.get_problem", inputs={"titleSlug": "sum"})
    composed = SimpleNamespace(name="compose_assignment", outputs={"generated_task": turn.reply})
    report.check_selection("ok", turn, [selection, detail, composed])
    assert not report.mismatches
    assert report.selections == [{
        "turn": "ok", "result": "published", "task_id": "sum", "detail_calls": 1, "reply_seconds": 2.1,
    }]
    selection.outputs = {"task_id": "invented"}
    report.check_selection("bad", turn, [selection, detail, detail, composed])
    assert len(report.mismatches) == 2
    turn.reply, turn.hints = "Попробуем пример?", 2
    selection.outputs = {"refusal": turn.reply}
    report.check_selection("none", turn, [selection, detail])
    assert report.selections[-1]["result"] == "no_match" and len(report.mismatches) == 2
    report.check_selection("bad", turn, [selection, detail, composed])
    assert report.mismatches[-1][1] == "declined task composed or published"


def test_audit_rejects_repeated_classifier_and_disallowed_publication():
    from evals.synthetic.audit import Audit

    turn = SimpleNamespace(
        action=Action(kind="explain", text="Только объясни, без подсказок."),
        profile_events=[{"type": "hint_received"}],
        reply="Изменённый ответ",
    )
    classification = SimpleNamespace(
        span_id="classifier",
        end_time_ns=2,
        outputs={
            "classification": {
                "intents": ["clarify_hint"],
                "restrictions": ["no_hints"],
                "has_learning_evidence": False,
            }
        },
    )
    model = SimpleNamespace(name="model", start_time_ns=1, span_type="CHAIN")
    call = SimpleNamespace(name="classifier call", span_type="LLM", parent_id="classifier", attributes={})
    hint = SimpleNamespace(name="get_hint", start_time_ns=3, span_type="TOOL")
    review = SimpleNamespace(
        name="check_hint_leak",
        span_type="CHAIN",
        outputs={"hint_review": {"approved": True}, "hint_text": "Проверенный ответ"},
    )
    report = Audit()
    report.check_intent("case", turn, classification, [call, call, model, hint, review], [model], [hint])
    assert {issue for _, issue in report.mismatches} == {
        "expected one classifier LLM call, got 2",
        "model/tool order relative to classification",
        "hint call without permission",
        "hint review, publication or evidence",
    }


def test_ambiguous_request_includes_classifier_usage_but_no_tutoring_model():
    from evals.synthetic.audit import Audit

    turn = SimpleNamespace(reply="Уточни вопрос", profile_events=[])
    span = SimpleNamespace(
        name="classify_intent",
        span_id="classifier",
        span_type="CHAIN",
        outputs={"classification": {}, "stop_reason": "ambiguous", "reply": turn.reply},
    )
    call = SimpleNamespace(
        name="classifier call",
        span_type="LLM",
        parent_id=span.span_id,
        attributes={"mlflow.chat.tokenUsage": {"total_tokens": 1481}},
    )
    report = Audit()
    report.check_intent("ambiguous", turn, span, [span, call], [], [])
    assert not report.mismatches
    assert report.counts["classifier_llm_calls"] == report.counts["stopped_before_model"] == 1
    assert report.counts["classifier_tokens"] == 1481


def test_trace_for_blocked_message_has_no_model_or_profile_effects(settings, monkeypatch, tmp_path):
    from contextlib import nullcontext

    from code_mentor.intent import BLOCKED, BlockedInput
    from evals.handoff import check_guard
    from evals.synthetic.audit import Audit
    from evals.synthetic.schema import Trace

    def block(payload):
        raise BlockedInput

    directory = tmp_path / "guard"
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.mentor.tutor.llm, "interpret_student_message", block)
        monkeypatch.setattr(check_guard, "live_platform", lambda _: nullcontext(client))
        check_guard.check_guard(directory)
    saved = Trace.model_validate_json((directory / "BLOCKED.trace.json").read_bytes())
    turn, = saved.turns()
    assert turn.reply == BLOCKED and not saved.episodes[0].after["events"]
    trace = mlflow.get_trace(turn.mlflow_trace_id)
    assert [s.name for s in trace.data.spans] == ["mentor.chat", "classify_intent", "profile_snapshot"]
    report = Audit()
    report.check_turn(saved.story.id, saved.student_id, turn, trace)
    assert not report.mismatches and report.counts["stopped_before_model"] == 1
    assert report.inspect[0][1] == "classifier stopped turn: blocked"


def test_refused_help_trace_keeps_feedback_and_replay(settings, label):
    from langchain_core.messages import AIMessage
    from code_mentor.agent import Disclosure
    from code_mentor.intent import Intent
    from code_mentor.llm import Assessment

    text = "Мне кажется, нужно сложить оба числа. Подскажи?"
    reply = "Да, оба числа входят в сумму. Покажешь свою попытку?"
    model = Mock()
    model.interpret_student_message.return_value = label(Intent.PROPOSE_IDEA, Intent.REQUEST_HINT, evidence=True)
    model.model.bind_tools.return_value.invoke.side_effect = [
        AIMessage("", tool_calls=[{"id": name, "name": name, "args": args}])
        for name, args in [("grade_user_topic", {"topic": "сумма"}), ("get_hint", {})]
    ]
    model.model.invoke.return_value = AIMessage(reply)
    model.judge_model.with_structured_output.return_value.invoke.return_value = Disclosure(
        reveals_solution_or_next_step=False
    )
    with TestClient(app) as client:
        client.post("/sessions", json=dict(student_id="me", session_id="chat", mode="chat", topic="сумма")).raise_for_status()
        tutor = app.state.mentor.tutor
        tutor.llm = model
        tutor.flows.llm.assess_answer = Mock(return_value=Assessment(
            result="partial", concept="sum", quote="сложить оба числа",
            evidence="Ученик выделил оба слагаемых.", next_question="Что дальше?"
        ))
        before = tutor.state("chat")["lesson"]
        turn, after = send(client, "me", "chat", Action(kind="message", text=text), False, 2, True, {"case": "mixed"})
        assert tutor.state("chat")["lesson"] == before
        assert turn.reply == reply and turn.hints == 0 and len(after["events"]) == 1
        model.interpret_student_message.assert_called_once()
        model.model.invoke.assert_called_once()
    trace = mlflow.get_trace(turn.mlflow_trace_id)
    names = [s.name for s in trace.data.spans]
    assert names.count("classify_intent") == 1
    assert names.index("grade_user_topic") < names.index("commit_profile") < names.index("hint_gate")
    assert "current_hint" not in names and trace.data.spans[0].outputs == reply
    assert len(snapshot(trace)["diff"]["events"]["added"]) == 1
    assert len(mlflow.search_traces(filter_string="tags.`eval.case` = 'mixed'", return_type="list")) == 1


def test_audit_catches_premature_solution_even_when_profile_and_reply_match():
    from evals.synthetic.audit import Audit

    turn = SimpleNamespace(profile_events=[{"type": "solution_received"}], reply="разбор")
    answer = SimpleNamespace(
        name="full_solution", inputs={"hints_given": 2}, outputs={"full_solution_text": turn.reply}
    )
    report = Audit()
    report.check_help("early", turn, [answer], ["get_solution"])
    assert report.mismatches == [("early", "solution budget, publication or evidence")]


def test_audit_distinguishes_dropped_assessment_from_an_ungrounded_profile_write():
    from evals.synthetic.audit import Audit

    turn = SimpleNamespace(action=Action(kind="hint", text="Есть ли ключ `'Катя'`?"), profile_events=[])
    assessment = {"result": "partial", "concept": "membership", "quote": "ключ 'Катя'"}
    report = Audit()
    report.check_assessment("discarded", turn, assessment)
    assert report.inspect == [("discarded", "assessment quote not verbatim")]
    assert not report.mismatches
    turn.profile_events.append({"source": "grade_user_topic", "concept": "membership"})
    report.check_assessment("stored", turn, assessment)
    assert report.mismatches == [("stored", "ungrounded or inconsistent assessment in profile")]
    report.check_assessment("grounded", turn, {**assessment, "quote": "ключ `'Катя'`"})
    assert report.counts["grounded_assessments"] == 1


def test_parallel_synthetic_turns_have_one_trace_each_with_separate_review_and_hint(settings):
    def submit(case):
        student, session = f"student-{case}", f"chat-{case}"
        tags = {"run": "run 1", "story": "S01", "case": case, "lesson": 1}
        first = send(
            client,
            student,
            session,
            Action(kind="submit", text=f"Вывести 42. Где ошибка?\nprint({case})"),
            True,
            1,
            False,
            tags,
        )
        second = send(
            client,
            student,
            session,
            Action(kind="hint", text="Дай подсказку"),
            False,
            2,
            True,
            tags,
        )
        return first, second

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        pairs = list(pool.map(submit, ["1", "2"]))
    traces = mlflow.search_traces(locations=[os.environ["MLFLOW_EXPERIMENT_ID"]], return_type="list")
    by_id = {t.info.trace_id: t for t in traces}
    assert len(by_id) == 4
    for case, pair in zip(["1", "2"], pairs):
        for turn, profile in pair:
            trace = by_id[turn.mlflow_trace_id]
            assert trace.info.trace_metadata["mlflow.trace.session"] == turn.session
            assert trace.info.trace_metadata["mlflow.trace.user"] == f"student-{case}"
            assert trace.info.tags["source"] == "synthetic"
            assert trace.info.tags["eval.run"] == "run 1"
            assert trace.info.tags["eval.case"] == case
            assert trace.info.tags["eval.turn"] == str(turn.number)
            assert "eval.move" not in trace.info.tags
            assert trace.info.response_preview == turn.reply
            root = next(s for s in trace.data.spans if not s.parent_id)
            assert root.inputs == {"text": turn.action.text}
            assert root.outputs == turn.reply
            expected_tools = ["review_code", "get_hint"] if turn.number == 1 else ["get_hint"]
            assert root.attributes["tools"] == expected_tools
            result = snapshot(trace)
            assert result["snapshot"] == {
                k: profile[k] for k in ("student_id", "events", "learning_progress", "possible_difficulties")
            }
            assert result["changed"] is True and trace.info.tags["profile.changed"] == "true"
            if turn.number == 1:
                assert result["diff"]["events"] == {"added": profile["events"]}
                assert result["diff"]["possible_difficulties"]["python_basics"] == {
                    "before": None,
                    "after": 1,
                }
                assert trace.info.tags["profile.progress_changed"] == "true"
                assert trace.info.tags["profile.events_added"] == "2"
            else:
                assert result["diff"] == {"events": {"added": profile["events"][-1:]}}
                assert trace.info.tags["profile.progress_changed"] == "false"
                assert trace.info.tags["profile.events_added"] == "1"
        first, _ = pair[0]
        spans = {s.name: s for s in by_id[first.mlflow_trace_id].data.spans}
        assert spans["classify_intent"].outputs["classification"]["intents"] == ["submit_code"]
        assert sum(s.name == "classify_intent" for s in by_id[first.mlflow_trace_id].data.spans) == 1
        tool = spans["review_code"]
        assert tool.span_type == "TOOL" and tool.inputs["code"] == f"print({case})"
        assert spans["subflow.review_code"].inputs["incoming_code"] == f"print({case})"
        assert tool.outputs["grade"] == "incorrect"
        assert spans["get_hint"].outputs == first.reply == spans["model"].outputs
        assert spans["subflow.review_code"].parent_id == tool.span_id
        assert spans["subflow.get_hint"].parent_id == spans["get_hint"].span_id
        assert spans["get_hint"].parent_id == tool.parent_id == spans["mentor.chat"].span_id
        assert spans["assess_attempt"].parent_id == spans["subflow.review_code"].span_id
        commits = [s for s in by_id[first.mlflow_trace_id].data.spans if s.name == "commit_profile"]
        assert [s.outputs["type"] for s in commits] == ["suspected_gap", "hint_received"]
        assert all(s.outputs["status"] == "inserted" and s.parent_id == tool.parent_id for s in commits)
        assert [s.outputs["source"] for s in commits] == ["review_code", "get_hint"]
        assert commits[0].inputs["observation"]
        assert spans["load_profile"].outputs["profile_events"] == 1
        assert spans["analyze_solution"].parent_id == spans["subflow.review_code"].span_id
        assert spans["check_hint_leak"].parent_id == spans["subflow.get_hint"].span_id


def test_snapshot_tracks_existing_skill_and_distinguishes_window_rollover_from_deletion(settings):
    with TestClient(app) as client:
        mentor = app.state.mentor
        store = mentor.profiles
        for i in range(40):
            store.record(
                student_id="me",
                session_id="earlier",
                event_id=f"e{i}",
                event_type="self_report",
                concept="python_basics",
                payload={"observation": "Знаю основы"},
            )
        store.save_chat_turn(student_id="me", session_id="earlier", turn=1, question="PRIVATE", answer="...")
        response = client.post(
            "/sessions",
            json={"session_id": "chat", "student_id": "me", "mode": "chat", "text": "Вывести 1\nprint(2)"},
        )
        profile = client.get("/students/me/profile").json()
        with tracing.turn(mentor.tracer, {}, "chat", "other", "me", {}, profiles=store) as turn:
            assert mentor.delete_session("chat", "me")
            deletion_id = turn.root.trace_id
    result = snapshot(mlflow.get_trace(response.headers["X-MLflow-Trace-Id"]))
    assert "PRIVATE" not in str(result)
    assert len(result["snapshot"]["events"]) == 40
    added = profile["events"][-2:]
    assert result["diff"]["events"] == {"added": added, "left_window": ["e0", "e1"]}
    change = result["diff"]["learning_progress"]["python_basics"]
    assert change["type"] == {"before": "self_report", "after": "suspected_gap"}
    assert change["observation"]["before"] == "Знаю основы"
    assert "self_report" not in change
    deletion = mlflow.get_trace(deletion_id)
    assert deletion.info.tags["profile.events_added"] == "0"
    assert snapshot(deletion)["diff"]["events"] == {"removed": added, "returned_to_window": ["e0", "e1"]}


def test_rejected_hint_and_private_failures_stay_out_of_spans(settings, monkeypatch):
    def fail(_):
        raise RuntimeError("PRIVATE_FAILURE")

    with TestClient(app) as client:
        llm = app.state.mentor.tutor.llm
        monkeypatch.setattr(llm, "hint", lambda _: HintOutput(hint="PRIVATE_CANDIDATE"))
        monkeypatch.setattr(
            llm,
            "review_hint",
            lambda _: HintReviewOutput(
                leaks_solution=True,
                follows_hint_level=False,
                reason="PRIVATE_JUDGE",
                revision_guidance="",
            ),
        )
        first = client.post(
            "/sessions",
            json={
                "session_id": "chat",
                "student_id": "me",
                "mode": "chat",
                "problem": "Вывести 1",
                "code": "print(2)",
            },
        )
        monkeypatch.setattr(llm, "hint", fail)
        failed = client.post(
            "/sessions/chat/resume", json={"answer": {"action": "message", "text": "Дай подсказку"}}
        )
        assert failed.status_code == 400
        assert "PRIVATE_" not in failed.text
    trace = mlflow.get_trace(first.headers["X-MLflow-Trace-Id"])
    assert trace.info.tags["source"] == "app" and trace.info.response_preview == safe_fallback(1)
    failure = mlflow.get_trace(failed.headers["X-MLflow-Trace-Id"])
    assert failure.info.state == "ERROR"
    assert snapshot(failure) == {"changed": False, "diff": {}, "snapshot": snapshot(trace)["snapshot"]}
    assert "PRIVATE_" not in str([trace.to_dict(), failure.to_dict()])
    assert any(
        s.name == "current_hint" and s.attributes["error.type"] == "RuntimeError" for s in failure.data.spans
    )


def test_practice_pauses_are_successful_spans(settings):
    with TestClient(app) as client:
        start = client.post(
            "/sessions",
            json={"session_id": "practice", "student_id": "me", "mode": "practice", "topic": "числа"},
        )
        resume = client.post("/sessions/practice/resume", json={"answer": {"code": "print(2)"}})
    for response in [start, resume]:
        trace = mlflow.get_trace(response.headers["X-MLflow-Trace-Id"])
        assert trace.info.state == "OK"
        assert all(s.status.status_code.name == "OK" for s in trace.data.spans)
        assert any(s.outputs == {"paused": True} for s in trace.data.spans)
        assert trace.info.tags["mode"] == "practice"
        assert trace.data.spans[0].attributes["next_nodes"] == response.json()["next_nodes"]
        assert trace.info.tags["profile.changed"] == "false"
        assert trace.info.tags["profile.events_added"] == "0"
        assert snapshot(trace) == {
            "changed": False,
            "diff": {},
            "snapshot": {
                "student_id": "me",
                "events": [],
                "learning_progress": {},
                "possible_difficulties": {},
            },
        }


def test_failed_snapshot_is_not_reported_as_unchanged_or_exposed_to_student(settings):
    with TestClient(app) as client:
        store = app.state.mentor.profiles
        with patch.object(store, "evidence_snapshot", side_effect=RuntimeError("PRIVATE")):
            response = client.post("/sessions", json={"session_id": "own", "student_id": "me", "mode": "own"})
    assert response.status_code == 200 and "PRIVATE" not in response.text
    trace = mlflow.get_trace(response.headers["X-MLflow-Trace-Id"])
    assert trace.info.tags["profile.changed"] == "unknown"
    assert snapshot(trace) == {"changed": None, "diff": None, "snapshot": None}
    assert "PRIVATE" not in str(trace.to_dict())


def test_unavailable_mlflow_does_not_prevent_chat(settings, monkeypatch):
    def unavailable(*args):
        raise ConnectionError

    monkeypatch.setattr(mlflow, "set_experiment", unavailable)
    with TestClient(app) as client:
        with patch.object(app.state.mentor.profiles, "evidence_snapshot") as read:
            response = client.post(
                "/sessions",
                json={
                    "session_id": "chat",
                    "student_id": "me",
                    "mode": "chat",
                    "question": "Что такое индекс?",
                },
            )
            read.assert_not_called()
    assert response.status_code == 200 and "X-MLflow-Trace-Id" not in response.headers


def test_export_failures_cannot_replace_a_reply_or_the_original_exception(caplog):
    tracer = Mock()
    scope = tracer.start_span.return_value = Mock()
    root = Mock(trace_id="trace")
    scope.__enter__ = Mock(return_value=root)
    scope.__exit__ = Mock(side_effect=RuntimeError("PRIVATE_CLOSE"))
    root.set_outputs.side_effect = RuntimeError("PRIVATE_REPLY")
    root.set_status.side_effect = RuntimeError("PRIVATE_STATUS")
    tracer.flush_trace_async_logging.side_effect = RuntimeError("PRIVATE_FLUSH")
    profiles = Mock()
    profiles.evidence_snapshot.return_value = ({"learning_progress": {}, "possible_difficulties": {}, "events": []}, set())

    def turn():
        return tracing.turn(tracer, {}, "chat", "session", "student", {}, profiles=profiles)

    with turn() as trace:
        trace.reply("Привет")
    with pytest.raises(ValueError, match="original"):
        with turn():
            raise ValueError("original")
    tracing.flush(tracer)
    assert scope.__exit__.call_count == 2
    assert "PRIVATE_" not in caplog.text


def test_unrecognized_tool_arguments_are_not_traced():
    call = {"name": "review_code", "args": {"code": "print(2)", "private": "PRIVATE_MODEL_DATA"}}
    handler = tracing.GraphTrace(Mock(), Mock())
    handler.on_chain_start(
        None, {"call": call}, name="tools", run_id="tool", parent_run_id="graph",
        metadata={"langgraph_node": "tools"},
    )
    handler.on_chain_end({}, run_id="tool")
    assert handler.mlflow.start_span_no_context.call_args.kwargs["inputs"] == {"code": "print(2)"}
    assert tracing._output({"call": call})["tool_call"]["args"] == {"code": "print(2)"}


@pytest.mark.parametrize("fail_at_start", [True, False])
def test_mcp_tracing_never_retries_or_masks_tool_errors(fail_at_start, monkeypatch, caplog):
    tracer = Mock()
    start = tracer.start_span_no_context
    if fail_at_start:
        start.side_effect = RuntimeError("PRIVATE_START")
    else:
        start.return_value.end.side_effect = RuntimeError("PRIVATE_END")
    monkeypatch.setattr(tracing, "_node", Mock(get=Mock(return_value=(tracer, Mock()))))
    execute = Mock()
    with tracing.mcp_call("search_problems", {}):
        execute()
    execute.assert_called_once()
    with pytest.raises(ValueError, match="original"):
        with tracing.mcp_call("get_problem", {}):
            raise ValueError("original")
    assert "PRIVATE_" not in caplog.text
