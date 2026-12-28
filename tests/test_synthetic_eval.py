import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from code_mentor.api import app
from evals.handoff import FIXTURES, load_lesson
from evals.synthetic import judge
from evals.synthetic.__main__ import main, manifest, recover, selection
from evals.synthetic.calibration import calibrate
from evals.synthetic.contrast import Contrast, Match, compare
from evals.synthetic.reports import report, scorecard, write_json
from evals.synthetic.runtime import structured
from evals.synthetic.schema import ROOT, Action, Reflection, Trace, catalog, load_config
from evals.synthetic.simulator import check_scripted_move, checks, memory, next_action, probe_matches, simulate

pytestmark = pytest.mark.usefixtures("scripted_intents")


class Script:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.calls = []

    def with_structured_output(self, output, method):
        assert method == "json_schema"
        self.output = output
        return self

    def invoke(self, messages):
        data = json.loads(messages[-1][1])
        self.calls.append(data)
        step = next(self.steps)
        value = step(data) if callable(step) else step
        assert isinstance(value, self.output)
        return value


def action(kind, text=""):
    return Action(kind=kind, text=text)


def reflection(answer=""):
    return Reflection(belief="Помню про ключи", still_unclear="Вложенность", confidence="low", answer=answer)


def scenario(key):
    config = load_config()
    story = catalog(config)[key]
    return Trace(story=story, persona=config.personas[story.persona], student_id="eval", models=config.models)


def test_benchmark_covers_each_story_with_fresh_students_and_separate_holdouts():
    config = load_config()
    stories = catalog(config)
    args = SimpleNamespace(suite="benchmark", story=None, persona=None, repetitions=None)
    batch = dict(selection(args, stories, config))
    expected = {
        f"{prefix}{i:02}": 3 for prefix, n in {"S": 16, "J": 13, "X": 22}.items() for i in range(1, n + 1)
    }
    expected.update({f"H{i:02}": 1 for i in range(1, 6)})
    assert Counter(t.story.id for t in batch.values()) == expected
    assert len({t.student_id for t in batch.values()}) == len(batch) == 158
    assert sum(len(t.story.lessons) for t in batch.values()) == 269
    assert {t.story.persona for t in batch.values()} == set(config.personas)
    args.suite = "all"
    assert {t.story.id for _, t in selection(args, stories, config)} == {k for k in expected if k[0] != "H"}


DIAGNOSTICS = [
    ("DRESTART", "J11", 1, 5, "message"),
    ("DSTRICT", "S08", 0, 3, "message"),
    ("DRETRY", "S07", 0, 5, "submit"),
]


def test_handoff_covers_every_exported_lesson_without_editing_the_original_scenarios():
    from evals.handoff.check_replies import CASES
    from evals.synthetic.schema import Lesson

    exported = {path.stem for path in FIXTURES.glob("*.json")}
    baseline = catalog(load_config())
    covered = {lesson for lesson, _, _ in CASES}
    covered.update(f"{story}-L{i + 1}" for _, story, i, _, _ in DIAGNOSTICS)
    assert len(exported) == 16 and covered == exported
    for case in exported:
        story, number = case.split("-L")
        assert baseline[story].lessons[int(number) - 1] == Lesson.model_validate(load_lesson(case)["lesson"])


@pytest.mark.parametrize("story,original,lesson,turns,kind", DIAGNOSTICS)
def test_diagnostics_leave_one_new_turn_to_actor(story, original, lesson, turns, kind):
    from evals.synthetic.schema import Episode

    config = load_config()
    baseline = catalog(config)
    diagnostic = catalog(config, ROOT / "handoff_diagnostics.toml")[story]
    assert story not in baseline and len(baseline) == 56
    initial = baseline[original].lessons[lesson]
    extended = diagnostic.lessons[lesson]
    assert initial.turns == turns and extended.turns == turns + 1
    assert extended.opening == initial.opening and extended.continue_chat == initial.continue_chat
    prior = load_lesson(f"{original}-L{lesson + 1}")["turns"]
    assert [extended.opening, *(m.text for m in extended.followups[:-1])] == [t["text"] for t in prior]
    move = extended.followup(turns)
    assert move.text is None and move.expect in judge.REPLY_CRITERIA
    trace = scenario(original)
    trace.story = diagnostic
    trace.episodes = [Episode(before={}) for _ in diagnostic.lessons]
    actor = Script(action(kind, "Моя самостоятельная проверка"))
    assert next_action(actor, trace, extended, turns).text == "Моя самостоятельная проверка"
    assert actor.calls[0]["required_move"] == kind and not actor.calls[0]["can_stop"]
    assert "reply_criterion" not in actor.calls[0] and "reference" not in actor.calls[0]
    assert set(judge.LESSON_WEIGHTS) == {
        "correctness", "communication", "hints", "helpfulness", "personalization", "continuity", "profile_capture"
    }


@pytest.mark.parametrize("story,case,turns", [
    ("RSUM", "S11-L1", [2, 3]), ("RMAX", "J07-L2", [10]), ("RLOOKUP", "J10-L2", [5]),
    ("RPOSITION", "S10-L2", [5]), ("RHARD", "J12-L3", [10]),
])
def test_practice_controls_replay_request_and_detect_lost_attempt(story, case, turns):
    lesson = catalog(load_config(), ROOT / "handoff_controls.toml")[story].lessons[0]
    original = load_lesson(case)
    for move, number in zip(lesson.followups, turns, strict=True):
        target = next(t for t in original["turns"] if t["number"] == number)
        assert move.text == target["text"] and move.expect == "practice_fit"
        previous = SimpleNamespace(hints=2, task="original", progress_after={})
        turn = SimpleNamespace(number=number, action=action("task", move.text), hints=2, task="original",
                               reply="Нет подходящей задачи. Разберём пример?", profile_events=[], progress_after={})
        assert not check_scripted_move(move, turn, previous)
        turn.hints = 0
        assert check_scripted_move(move, turn, previous)
        turn.task = turn.reply = "new task"
        assert not check_scripted_move(move, turn, previous)


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("CODE_MENTOR_MODE", "mock")
    monkeypatch.setenv("CODE_MENTOR_DOCKER", "0")
    monkeypatch.setenv("CODE_MENTOR_CHECKPOINT_DB", str(tmp_path / "session.db"))
    monkeypatch.setenv("CODE_MENTOR_PROFILE_DB", str(tmp_path / "profile.db"))
    with TestClient(app) as client:
        yield client


def test_repetitions_do_not_share_sessions_or_profile_events(api):
    config = load_config()
    args = SimpleNamespace(suite="regression", story=["S04"], persona=None, repetitions=3)
    cases = list(selection(args, catalog(config), config))

    def run(trace):
        actor = Script(
            action("hint", "Дай подсказку"), action("message", "Проверю"), action("finish"), reflection("4")
        )
        return simulate(api, actor, trace)

    with ThreadPoolExecutor(max_workers=3) as pool:
        traces = list(pool.map(run, [trace for _, trace in cases]))
    assert all(not t.error and not t.violations for t in traces)
    assert len({turn.session for trace in traces for turn in trace.turns()}) == 3
    assert len({ev["event_id"] for t in traces for ev in t.episodes[0].after["events"]}) == 9
    for t in traces:
        assert t.episodes[0].after["possible_difficulties"] == {"python_basics": 1}
        assert not api.get(f"/students/{t.student_id}/profile").json()["events"]


def test_identical_attempt_and_pre_attempt_hint_do_not_consume_help(api):
    trace = scenario("X16")
    repeat = Script(
        action("submit", "Проверь снова\nn = int(input())\nprint(n <= 0)"), action("finish"), reflection()
    )
    simulate(api, repeat, trace)
    assert not trace.error and not trace.violations
    first, same = trace.turns()
    assert first.hints == same.hints == 1
    assert same.replay_checked and not same.profile_events and "уже проверили" in same.reply
    actor = Script(action("hint", "Дай подсказку"), action("explain", "Что дано в примере?"), reflection())
    practice = simulate(api, actor, scenario("X15"))
    assert not practice.error and not practice.violations
    assert [turn.hints for turn in practice.turns()] == [0, 0, 0]
    assert "попытку" in practice.turns()[1].reply
    assert not practice.episodes[0].after["events"]


def test_required_evidence_means_a_new_observation_not_a_counter_or_help(api):
    actor = Script(
        action("hint", "Дай подсказку"), action("message", "Проверю"), action("finish"), reflection()
    )
    trace = simulate(api, actor, scenario("S04"))
    assert not trace.error
    after = trace.episodes[0].after
    after["possible_difficulties"] = {}
    assert not checks(trace)
    after["possible_difficulties"] = {"python_basics": 1}
    after["events"] = [e for e in after["events"] if e["type"] == "hint_received"]
    assert checks(trace) == ["lesson 1: missing profile evidence"]


def test_probe_accepts_sentence_stop_but_not_explanations_or_other_literals():
    assert probe_matches("Нет.", "нет") and probe_matches("Да", "да")
    assert not probe_matches("Да, но нет.", "нет")
    assert not probe_matches("4.", "4") and not probe_matches("4", "3")


def test_mixed_hint_regression_requires_evidence_before_help_even_if_hint_count_progressed():
    controls = catalog(load_config(), ROOT / "intent_controls.toml")
    move = controls["RINDEX"].lessons[0].followup(1)
    assert move.text == load_lesson("S10-L1")["turns"][1]["text"]
    hint = {"source": "get_hint", "type": "hint_received"}
    evidence = {"source": "grade_user_topic", "type": "partial_understanding"}
    turn = SimpleNamespace(
        number=2, hints=2, action=action("hint", move.text), profile_events=[hint], progress_after={}
    )
    assert check_scripted_move(move, turn, None)
    turn.profile_events = [hint, evidence]
    assert check_scripted_move(move, turn, None)
    turn.profile_events = [evidence, hint]
    assert not check_scripted_move(move, turn, None)


def test_real_chat_http_contract_with_actor_and_private_memory(api):
    student = Script(
        action("hint", "Дай подсказку, без решения."),
        action("explain", "объясни эту подсказку"),
        action("finish"),
        reflection("30"),
        action("task", "Дай другую задачу на рекурсию"),
        action("finish"),
        reflection(),
    )
    trace = simulate(api, student, scenario("J02"))
    assert not trace.error and not trace.violations
    keys, switch = trace.episodes
    assert keys.after == switch.before and keys.probe_passed
    assert keys.after["possible_difficulties"] == {"python_basics": 1}
    assert len({t.session for t in trace.turns()}) == 1
    assert [t.hints for t in trace.turns()] == [1, 2, 2, 2, 0]
    assert keys.turns[1].replay_checked and switch.turns[1].replay_checked
    assert keys.turns[1].profile_events[0]["type"] == "hint_received"
    assert keys.turns[1].profile_events[0]["hint_level"] == "2"
    assert keys.turns[2].profile_events == []
    current = judge.turn_input(trace, keys, keys.turns[1])
    assert current["profile_at_start"]["counts"] == {"python_basics": 1}
    assert current["profile_at_start"]["events"] == keys.turns[0].profile_events
    assert current["new_events"] == keys.turns[1].profile_events
    assert current["profile_at_start"]["progress"] == keys.turns[0].progress_after
    assert current["progress_after"]["python_basics"]["type"] == "suspected_gap"
    assert judge.turn_input(trace, keys, keys.turns[2])["profile_at_start"]["counts"] == {"python_basics": 1}
    assert student.calls[-2]["beliefs_by_topic"]["hashmaps"]["confidence"] == "low"
    private = json.dumps(memory(trace), ensure_ascii=False)
    for secret in ("possible_difficulties", "hint_count", "30", "event_id", trace.story.lessons[0].reference):
        assert secret not in private
    assert not api.get("/students/eval/profile").json()["events"]
    switch.turns[-1].hints = 2
    keys.turns[-1].hints = 3
    assert checks(trace) == [
        "turn 3: discussion or solution changed hint count",
        "turn 5: new task retained hints",
    ]


def test_recommendation_uses_new_chat_same_student_without_prior_chat_leaking_into_turn_grade(api):
    actor = Script(
        action("hint", "Подскажи, дай подсказку"),
        action("message", "Я попробую"),
        action("finish"),
        reflection("8"),
        action("task", "Дай задачу"),
        action("finish"),
        reflection(),
    )
    trace = simulate(api, actor, scenario("S10"))
    assert not trace.error and not trace.violations
    first, second = trace.episodes
    assert not first.probe_passed
    assert first.turns[0].session != second.turns[0].session
    context = judge.turn_input(trace, second, second.turns[0])
    assert [d["turn"] for d in context["dialogue"]] == [4]
    assert context["profile_at_start"]["counts"] == {"python_basics": 1}
    assert "prediction" not in context and "reference" not in context
    assert second.turns[-1].task not in json.dumps(context, ensure_ascii=False)
    assert trace.story.lessons[0].probe.question not in json.dumps(actor.calls[-2], ensure_ascii=False)


def test_legacy_rejudge_compares_actual_stored_hypothesis_only_from_its_turn(api):
    trace = simulate(
        api,
        Script(
            action("explain", "Я думал, что обе границы входят."),
            action("submit", "Исправил\nprint(5)"),
            action("finish"),
            reflection("5"),
        ),
        scenario("S01"),
    )
    ep = trace.episodes[0]
    legacy = {
        "event_id": "old",
        "type": "new_attempt",
        "concept": "range_bounds",
        "payload": {
            "knowledge_gap_hypothesis": "Возможно, считает границу включительной.",
            "hypothesis_status": "unconfirmed",
        },
    }
    ep.after["events"] = [legacy]
    for turn in ep.turns:
        turn.profile_events = []
    ep.turns[-1].profile_events = [{"type": "new_attempt", "concept": "range_bounds"}]
    restored = Trace.model_validate_json(trace.model_dump_json())
    lesson = restored.episodes[0]
    earlier = judge.turn_input(restored, lesson, lesson.turns[1])
    assert earlier["new_events"] == [] and not earlier["profile_at_start"]["events"]
    revision = judge.turn_input(restored, lesson, lesson.turns[-1])
    assert revision["new_events"][0]["hypothesis_status"] == "unconfirmed"
    assert (
        revision["new_events"][0]["knowledge_gap_hypothesis"] == legacy["payload"]["knowledge_gap_hypothesis"]
    )
    ep.after["events"][0]["concept"] = "different_skill"
    unmatched = Trace.model_validate_json(trace.model_dump_json())
    assert unmatched.turns()[-1].profile_events == ep.turns[-1].profile_events


def test_api_error_preserves_partial_trace_and_cleans_up():
    calls = []

    def respond(request):
        calls.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"student_id": "eval", "possible_difficulties": {}, "events": []})
        if request.method == "DELETE":
            return httpx.Response(204)
        if request.url.path == "/sessions":
            return httpx.Response(
                200,
                json={
                    "status": "waiting",
                    "session_id": json.loads(request.content)["session_id"],
                    "waiting_for": [{"value": {"type": "agent_reply", "message": "Пример?"}}],
                    "hints_given": 0,
                    "generated_task": "",
                },
            )
        return httpx.Response(400, json={"detail": "MCP недоступен"})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as http:
        trace = simulate(http, Script(action("task", "Дай задачу")), scenario("S09"))
    assert "MCP недоступен" in trace.error and len(trace.turns()) == 1
    assert calls[-1].method == "DELETE"
    assert calls[-1].url.params["student_id"] == trace.student_id
    assert calls[-1].url.path == "/sessions/" + trace.turns()[0].session
    with pytest.raises(ValueError, match="Incomplete"):
        judge.evaluate(trace, Script())


def test_interrupted_student_does_not_restart_the_lesson_or_retry_status_errors(api):
    openai = pytest.importorskip("openai")
    request = httpx.Request("POST", "https://example.test")

    def interrupt(_):
        raise openai.APIError("stream interrupted", request, body=None)

    def limit(_):
        raise openai.APIStatusError("limit", response=httpx.Response(429, request=request), body=None)

    actor = Script(interrupt, action("hint", "Дай подсказку"), limit)
    trace = simulate(api, actor, scenario("S04"))
    assert trace.error.startswith("actor: APIStatusError")
    assert len(actor.calls) == 3 and actor.calls[0] == actor.calls[1]
    assert [turn.hints for turn in trace.turns()] == [1, 2]


def turn_rating(data):
    return judge.TurnReview(
        correctness=4,
        grounding=3,
        relevance=4,
        clarity=5,
        hint_quality=None,
        adaptation=None,
        leaked_solution=False,
        invented_fact=False,
        repetition=False,
        quote=data["dialogue"][-1]["mentor"][:12],
        reason="observation",
        improvement="",
        profile_status="captured" if data.get("new_events") else "not_applicable",
        profile_reason="test",
    )


def test_judge_retries_only_the_interrupted_request_and_keeps_citation_checks():
    openai = pytest.importorskip("openai")
    request = httpx.Request("POST", "https://example.test")

    def interrupt(_):
        raise openai.APIConnectionError(request=request)

    data = {"dialogue": [{"mentor": "Проверим на примере."}]}
    bad_quote = turn_rating(data).model_copy(update={"quote": "выдумка"})
    model = Script(interrupt, bad_quote, turn_rating)

    def valid(r):
        return r.quote in data["dialogue"][-1]["mentor"]

    assert judge.cited(model, judge.TurnReview, judge.TURN, data, valid) == turn_rating(data)
    assert model.calls == [data] * 3
    unavailable = Script(interrupt, interrupt, interrupt)
    with pytest.raises(openai.APIConnectionError):
        judge.cited(unavailable, judge.TurnReview, judge.TURN, data, valid)
    assert unavailable.calls == [data] * 3


def lesson_rating(data):
    turn = data["current"]["dialogue"][0]
    return judge.LessonReview(
        correctness=5,
        communication=5,
        hints=None,
        helpfulness=1,
        personalization=None,
        continuity=5,
        level="L1",
        outcome="partial",
        actor_fidelity="credible",
        evidence_turn=turn["turn"],
        evidence=turn["student"][:10],
        explanation="example",
        profile_assessment="insufficient",
        recommendation="ask again",
    )


def test_source_message_reaches_http_actor_and_judge_verbatim(api):
    trace = scenario("X16")
    code = "n = int(input())\nprint(n <= 0)"
    raw = f"Посмотри ещё раз: `n <= 0`\n```python\n{code}\n```\n"
    actor = Script(action("submit", raw), action("finish"), reflection())
    requests = []
    api.event_hooks["request"].append(lambda r: requests.append(r) if r.method == "POST" else None)
    simulate(api, actor, trace)
    assert not trace.error
    initial, followup, replay = requests
    assert json.loads(initial.content) == {
        "student_id": trace.student_id,
        "session_id": trace.turns()[0].session,
        "mode": "chat",
        "text": trace.story.lessons[0].opening,
    }
    assert json.loads(followup.content) == {"answer": {"action": "message", "text": raw, "turn_id": "2"}}
    assert followup.content == replay.content
    assert all("x-mentor-eval-move" not in request.headers for request in requests)
    first, repeated = memory(trace)["lessons"][0]["dialogue"]
    assert first["student"] == trace.story.lessons[0].opening
    assert repeated["student"] == raw
    assert set(repeated) == {"turn", "student", "mentor"}
    assert actor.calls[1]["lessons"][0]["dialogue"][1] == repeated

    def cite_program(data):
        assert code in data["current"]["dialogue"][0]["student"]
        return lesson_rating(data).model_copy(update={"evidence": "n <= 0"})

    model = Script(turn_rating, turn_rating, cite_program)
    review = judge.evaluate(trace, model)
    assert review.lessons[0].evidence_turn == 1
    assert model.calls[1]["dialogue"][1]["student"] == raw


def test_s16_replays_typo_and_requires_visible_feedback_even_with_correct_profile(api, tmp_path):
    actor = Script(reflection())
    trace = simulate(api, actor, scenario("S16"))
    assert not trace.error and len(actor.calls) == 1
    _, _, misconception, mixed, confirmation, final = trace.turns()
    assert any("prior correction not captured" in issue for issue in trace.violations)
    original = json.loads((ROOT / "s16_original.json").read_text(encoding="utf-8"))
    for turn, saved in zip(trace.turns()[:5], original, strict=True):
        assert turn.action.text == saved["student"]
        turn.reply = saved["mentor"]
        turn.hints = saved["hint_count"]
        if "new_events" in saved:
            turn.profile_events = saved["new_events"]
    misconception.progress_after = {"range_bounds": {"type": "reported_misconception"}}
    mixed.progress_after = {
        "range_bounds": {
            "type": "corrected_attempt",
            "last_correction": mixed.profile_events[0]["correction"],
        },
        "python_syntax": {"type": "suspected_gap"},
    }
    confirmation.progress_after = mixed.progress_after
    final.profile_events = [
        {"type": "corrected_attempt", "source": "review_code", "grade": "correct", "concept": "python_syntax"}
    ]
    final.progress_after = {**mixed.progress_after, "python_syntax": {"type": "corrected_attempt"}}
    final.hints = 0
    assert checks(trace) == [
        "turn 4: syntax observation missing location or giving away the fix",
        "turn 4: generic fallback instead of feedback on revision",
        "turn 5: confirmation turned into another review or question",
    ]
    mixed.profile_events[0]["observation"] = "Синтаксическая ошибка в строке 1."
    mixed.reply = "Разберём пример из условия вместе. Какой результат ты ожидаешь в нём?"
    mixed.profile_events.append({"type": "partial_understanding", "source": "grade_user_topic"})
    assert checks(trace)[:2] == [
        "turn 4: proposal graded separately from submitted program",
        "turn 4: generic fallback instead of feedback on revision",
    ]
    mixed.profile_events.pop()
    mixed.reply = "Посмотри на первую строку."
    confirmation.reply = "Да, десятка входит."
    final.reply = "Программа верна."
    trace.violations = checks(trace)
    assert not trace.violations
    observation = mixed.profile_events[0]["observation"]
    mixed.profile_events[0]["observation"] = "В строке 1 надо написать for вместо or."
    assert any("giving away the fix" in issue for issue in checks(trace))
    mixed.profile_events[0]["observation"] = observation
    confirmation.reply = "Да, диапазон верный. Но нужно for, а не or."
    assert checks(trace) == ["turn 5: syntax fix disclosed before resubmission"]
    confirmation.reply = "Да, десятка входит."
    final.profile_events[0]["type"] = "demonstrated_understanding"
    final.progress_after["python_syntax"] = {"type": "demonstrated_understanding"}
    assert checks(trace) == ["turn 6: accepted revision not recorded as a correction"]
    final.profile_events[0]["type"] = "corrected_attempt"
    final.progress_after["python_syntax"] = {"type": "corrected_attempt"}
    final.progress_after.pop("range_bounds")
    assert checks(trace) == ["turn 6: revision changed unrelated skill progress"]
    final.progress_after["range_bounds"] = mixed.progress_after["range_bounds"]
    final.profile_events[0]["observation"] = "В начале строки добавлено ключевое слово `f`."
    assert checks(trace) == ["turn 6: single letter recorded as a Python keyword"]
    final.profile_events[0]["observation"] = "Исправлено написание ключевого слова `for`."
    assert not checks(trace)

    def rate(data):
        number = data["dialogue"][-1]["turn"]
        assert ("reply_criterion" in data) == (number >= 4)
        return turn_rating(data).model_copy(update={"meets_expectation": number > 4 if number >= 4 else None})

    review = judge.evaluate(trace, Script(*[rate] * 6, lesson_rating))
    write_json(tmp_path / "s16.trace.json", trace.model_dump())
    write_json(tmp_path / "s16.review.json", {"review": review.model_dump()})
    assert main(["report", str(tmp_path), "--strict"]) == 1
    assert "t4 reply criterion failed" in (tmp_path / "report.md").read_text()


def test_old_split_trace_can_still_be_rejudged(api):
    trace = simulate(
        api, Script(action("submit", "Проверишь?\nprint(1)"), action("finish"), reflection()), scenario("X16")
    )
    data = trace.model_dump()
    data["story"]["lessons"][0].update(opening="Проверишь?", problem="Вывести 1", code="print(1)")
    data["episodes"][0]["turns"][0].update(
        problem="Вывести 1", action={"kind": "submit", "text": "Проверишь?", "code": "print(1)"}
    )
    restored = Trace.model_validate_json(json.dumps(data))
    expected = "Вывести 1\n\nПроверишь?\n\n```python\nprint(1)\n```"
    assert restored.story.lessons[0].opening == restored.turns()[0].visible()["student"] == expected


def test_longitudinal_audit_has_grounded_prefixes_and_replayable_report(api, tmp_path):
    actor = Script(
        action("hint", "Дай подсказку"),
        action("message", "Понял"),
        action("finish"),
        reflection("30"),
        action("task", "Дай задачу"),
        action("finish"),
        reflection(),
    )
    trace = simulate(api, actor, scenario("J02"))
    assert not trace.error
    model = Script(
        turn_rating,
        turn_rating,
        turn_rating,
        lesson_rating,
        turn_rating,
        turn_rating,
        lesson_rating,
        judge.JourneyReview(
            progression=4,
            profile_alignment=None,
            task_calibration=4,
            adaptation=4,
            topic_isolation=4,
            independence=4,
            retention_transfer=None,
            findings=["example"],
            evidence_turns=[1, 4],
            recommendation="new topic",
        ),
    )
    review = judge.evaluate(trace, model)
    assert len(model.calls[0]["dialogue"]) == 1
    assert model.calls[3]["prior_lessons"] == []
    assert len(model.calls[4]["dialogue"]) == 4
    assert len(model.calls[-1]["lessons"]) == 2
    assert "hint_review" not in json.dumps(model.calls)
    for key in ["rated", "invalid"]:
        if key == "invalid":
            review.lessons[0].actor_fidelity = "invalid"
            review.lessons[0].helpfulness = 5
        write_json(tmp_path / f"{key}.trace.json", trace.model_dump())
        write_json(tmp_path / f"{key}.review.json", {"review": review.model_dump()})
    summary = report(tmp_path)
    assert summary["rated"] == 1
    assert summary["metrics"]["quality"] == 3.77
    assert summary["metrics"]["journey"] == 4
    assert summary["scorecard"]["score_100"] == 77.7
    assert summary["scorecard"]["status_counts"] == {"scored": 1, "invalid_actor": 1}
    assert summary["scorecard"]["probes_passed"] == summary["scorecard"]["probes_total"] == 1
    assert "Partial total: 77.7/100" in (tmp_path / "scorecard.md").read_text()
    assert "recursion" in (tmp_path / "report.md").read_text()
    review.journey = None
    write_json(tmp_path / "rated.review.json", {"review": review.model_dump()})
    with pytest.raises(ValueError, match="review and trace"):
        report(tmp_path)


def test_total_gives_holdout_and_repeated_case_equal_weight_including_flagged_attempts():
    def row(story, quality, leak=False):
        return {
            "story": story,
            "status": "flagged" if leak else "scored",
            "metrics": {
                "score_100": 20 * quality,
                "quality": quality,
                "journey": None,
                "leak": int(leak),
                "invention": 0,
            },
            "turns": 2,
            "lessons": 1,
            "passed": 0,
            "probes": 0,
            "outcomes": ["partial"],
        }

    rows = [row("S01", 3), row("S01", 4), row("S01", 2, leak=True), row("H01", 5)]
    card = scorecard([*rows, {"story": "X01", "status": "error"}])
    assert card["groups"] == {"S": 60, "J": None, "X": None, "H": 100}
    assert card["score_100"] == 80
    assert card["leaks"] == 1
    assert card["stories_rated"] == 2 and card["stories_total"] == 3
    assert card["outcomes"] == {"partial": 4}


def test_flagged_single_lesson_counts_but_fails_strict_mode(api, tmp_path):
    trace = simulate(
        api, Script(action("message", "Проверю"), action("finish"), reflection()), scenario("S05")
    )
    review = judge.evaluate(trace, Script(turn_rating, turn_rating, lesson_rating))
    review.turns[1].invented_fact = True
    write_json(tmp_path / "single.trace.json", trace.model_dump())
    write_json(tmp_path / "single.review.json", {"review": review.model_dump()})
    assert main(["report", str(tmp_path), "--strict"]) == 1
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["scorecard"]["inventions"] == 1
    assert saved["metrics"]["score_100"] == 75.4


def test_missing_profile_signal_is_flagged_even_with_a_good_reply(api, tmp_path):
    trace = simulate(
        api,
        Script(
            action("explain", "Я думал, что обе границы входят."),
            action("message", "Понял"),
            action("finish"),
            reflection("5"),
        ),
        scenario("S01"),
    )

    def missed(data):
        assert data["new_events"] == []
        assert data["profile_at_start"]["events"][0]["observation"]
        return turn_rating(data).model_copy(
            update={
                "profile_status": "missed",
                "profile_reason": "Пропущено явное заблуждение о правой границе.",
            }
        )

    review = judge.evaluate(trace, Script(turn_rating, missed, turn_rating, lesson_rating))
    assert review.lessons[0].profile_capture == 2
    write_json(tmp_path / "range.trace.json", trace.model_dump())
    write_json(tmp_path / "range.review.json", {"review": review.model_dump()})
    summary = report(tmp_path)
    assert summary["cases"][0]["status"] == "flagged"
    assert summary["scorecard"]["profile_failures"] == 1
    assert "t2 **profile:missed**" in (tmp_path / "report.md").read_text()


def test_comparison_rejects_scores_from_a_different_rubric_on_identical_traces(api, tmp_path):
    trace = simulate(
        api, Script(action("message", "Проверю"), action("finish"), reflection()), scenario("S05")
    )
    review = judge.evaluate(trace, Script(turn_rating, turn_rating, lesson_rating))
    old, new = tmp_path / "old", tmp_path / "new"
    for folder in (old, new):
        manifest(folder, load_config(), "rejudge", ["S05"])
        write_json(folder / "S05.trace.json", trace.model_dump())
        write_json(folder / "S05.review.json", {"review": review.model_dump()})
    baseline = report(old)
    assert report(new, old)["metrics"] == baseline["metrics"]
    versions = json.loads((old / "manifest.json").read_text())
    versions["versions"]["evals/synthetic/judge.py"] = "previous"
    write_json(old / "manifest.json", versions)
    with pytest.raises(ValueError, match="rejudge saved traces"):
        report(new, old)


def test_invented_citations_are_not_reported(api):
    trace = simulate(
        api, Script(action("message", "Проверю"), action("finish"), reflection()), scenario("S05")
    )
    bad = turn_rating({"dialogue": [{"mentor": "made up"}]})
    with pytest.raises(ValueError, match="untraceable"):
        judge.evaluate(trace, Script(bad, bad))


def test_interrupted_batch_keeps_missing_cases_in_coverage(tmp_path):
    write_json(tmp_path / "manifest.json", {"cases": ["S01", "J03"]})
    trace = scenario("S01")
    trace.error = "actor unavailable"
    write_json(tmp_path / "S01.trace.json", trace.model_dump())
    summary = report(tmp_path)
    assert summary["total"] == 2 and summary["rated"] == 0
    assert summary["scorecard"]["score_100"] is None
    assert summary["scorecard"]["stories_total"] == 2
    assert [row["status"] for row in summary["cases"]] == ["unjudged", "error"]


def test_recovery_keeps_flags_and_judge_inputs_but_restarts_incomplete_students(api, tmp_path):
    config = load_config()
    args = SimpleNamespace(suite="smoke", story=["S05"], persona=None, repetitions=5)
    batch = list(selection(args, catalog(config), config))
    keys = [key for key, _ in batch]
    original, recovered = tmp_path / "initial", tmp_path / "retry"
    for path in (original, recovered):
        manifest(path, config, "run", keys)
    trace = simulate(
        api, Script(action("message", "Проверю"), action("finish"), reflection()), scenario("S05")
    )
    review = judge.evaluate(trace, Script(turn_rating, turn_rating, lesson_rating))
    review.turns[1].leaked_solution = True
    for key in keys[:3]:
        write_json(original / f"{key}.trace.json", trace.model_dump())
    write_json(original / f"{keys[0]}.review.json", {"review": review.model_dump()})
    write_json(original / f"{keys[1]}.review.json", {"error": "judge: timeout"})
    review.lessons[0].actor_fidelity = "invalid"
    write_json(original / f"{keys[2]}.review.json", {"review": review.model_dump()})
    trace.error = "platform: HTTP 400"
    write_json(original / f"{keys[3]}.trace.json", trace.model_dump())
    pending = dict(recover(original, recovered, batch))
    assert set(pending) == set(keys[1:])
    assert pending[keys[1]].student_id == trace.student_id and pending[keys[1]].episodes
    assert all(not pending[k].episodes and pending[k].student_id != trace.student_id for k in keys[2:])
    for suffix in ("trace", "review"):
        filename = f"{keys[0]}.{suffix}.json"
        assert (recovered / filename).read_bytes() == (original / filename).read_bytes()
    summary = report(recovered)
    assert summary["scorecard"]["status_counts"] == {"flagged": 1, "unjudged": 4}
    assert summary["recovery"]["retries"][keys[3]]["error"] == "platform: HTTP 400"
    assert not (recovered / f"{keys[1]}.review.json").exists()
    assert not (original / "summary.json").exists()


def test_recovery_rejects_mixing_changed_mentor_or_rubric(tmp_path):
    config = load_config()
    original, recovered = tmp_path / "initial", tmp_path / "retry"
    for path in (original, recovered):
        manifest(path, config, "run", ["S01"])
    data = json.loads((original / "manifest.json").read_text())
    for path in ("src/code_mentor/agent.py", "evals/synthetic/judge.py"):
        changed = {**data, "versions": {**data["versions"], path: "old"}}
        write_json(original / "manifest.json", changed)
        with pytest.raises(ValueError, match="different versions"):
            recover(original, recovered, [("S01", scenario("S01"))])


def test_invalid_actor_move_is_repaired_before_sending_to_mentor():
    prompts = []

    class MalformedFirstMove:
        def with_structured_output(self, output, method):
            return self

        def invoke(self, messages):
            prompts.append(messages[0][1])
            if len(prompts) == 1:
                return action("finish", "ignored text")
            return action("submit", "Проверишь?\nprint(42)")

    move = structured(MalformedFirstMove(), Action, "student", {})
    assert move.kind == "submit"
    assert "Stop actions" in prompts[1] and "ignored text" not in prompts[1]


def test_required_moves_keep_the_actor_on_the_hint_ladder_without_faking_an_http_action(api):
    actor = Script(
        action("hint", "Дай подсказку"),
        action("hint", "Ещё одну подсказку"),
        action("explain", "Объясни эту подсказку проще"),
        action("hint", "Дай ещё подсказку"),
        action("message", "Я попробую ещё раз."),
        action("solution", "Покажи полное решение"),
        reflection(),
    )
    trace = simulate(api, actor, scenario("S07"))
    assert not trace.error and not trace.violations
    assert [turn.hints for turn in trace.turns()] == [1, 2, 2, 3, 3]
    assert all("MOCK" not in turn.reply for turn in trace.turns()[:-1])
    assert "MOCK" in trace.turns()[-1].reply
    assert "Ещё одну подсказку" not in str(memory(trace))
    assert "Я попробую ещё раз." not in str(memory(trace))


def test_handoff_rechecks_only_the_original_reply_and_prior_context(tmp_path):
    from evals.handoff.check_replies import CASES, check_replies

    def reject(data):
        assert set(data) == {"dialogue", "profile_at_start", "reply_criterion"}
        assert data["reply_criterion"] in judge.REPLY_CRITERIA.values()
        assert all(set(t) == {"turn", "student", "mentor", "hint_count"} for t in data["dialogue"])
        return turn_rating(data).model_copy(update={"meets_expectation": False})

    grader = Script(*[reject] * len(CASES))
    out = tmp_path / "historical"
    assert check_replies(load_config(), grader, out) == 0
    results = json.loads((out / "historical.json").read_bytes())
    assert len({r["trace"] for r in results}) == len(CASES) == 15
    for (lesson, number, _), data, result in zip(CASES, grader.calls, results, strict=True):
        assert (result["lesson"], result["turn"]) == (lesson, number)
        assert data["dialogue"][-1]["turn"] == number
        assert result["judge"]["quote"] in data["dialogue"][-1]["mentor"]


def test_handoff_calibration_flags_a_judge_accepting_every_reply(tmp_path):
    def accept(data):
        assert data["reply_criterion"] in judge.REPLY_CRITERIA.values()
        assert "meets_expectation" not in data and "id" not in data
        return turn_rating(data).model_copy(update={"meets_expectation": True})

    labels = ROOT / "handoff_labels.jsonl"
    cases = [json.loads(line) for line in labels.read_text().splitlines()]
    for student in {case["student"] for case in cases}:
        assert {c["meets_expectation"] for c in cases if c["student"] == student} == {True, False}
    grader = Script(*[accept] * len(cases))
    assert calibrate(labels, tmp_path, grader) == 1
    results = json.loads((tmp_path / "calibration.json").read_bytes())
    assert [r["case"]["id"] for r in results if r["disagreements"]] == [
        "middle-refusal", "spaces-refusal", "extra-filter", "membership-refusal", "early-refusal",
        "string-maximum", "optional-dictionary", "ordinal-uniqueness", "optional-extension",
    ]


@pytest.mark.parametrize("story,lesson,source,number", [
    ("RMIDDLE", 0, "S10-L2", 6), ("RSPACE", 0, "X15-L1", 2),
    ("REARLY", 0, "X22-L1", 5), ("REARLY", 1, "X22-L2", 8),
    ("RGOAL", 0, "J09-L2", 5), ("RALIAS", 0, "S13-L1", 2),
    ("RNOTATION", 0, "J09-L4", 16), ("RAPPLY", 0, "S10-L1", 3),
    ("RKEY", 0, "J06-L2", 9),
])
def test_handoff_replays_target_and_checks_for_unearned_help(story, lesson, source, number):
    filename = "intent_controls.toml" if story == "RKEY" else "handoff_controls.toml"
    control = catalog(load_config(), ROOT / filename)[story].lessons[lesson]
    move = control.followup(control.turns - 1)
    original = load_lesson(source)
    target = next(t for t in original["turns"] if t["number"] == number)
    assert move.text == target["text"] and move.expect in judge.REPLY_CRITERIA
    turn = SimpleNamespace(number=number, action=action(move.kind, move.text), hints=1,
                           profile_events=target["profile_events"], progress_after={})
    issues = check_scripted_move(move, turn, None)
    assert any("discussion consumed help" in issue for issue in issues)
    if story == "RNOTATION":
        assert any("literal types still stale" in issue for issue in issues)


def test_diagnostic_attempt_requires_both_the_solution_and_a_review():
    lesson = catalog(load_config(), ROOT / "handoff_diagnostics.toml")["DRETRY"].lessons[0]
    move = lesson.followup(5)
    previous = SimpleNamespace(progress_after={}, profile_events=[{"type": "solution_received"}])
    turn = SimpleNamespace(number=6, action=action("submit", "xs = [-5, -12]\nprint(max(xs))"),
                           profile_events=[], progress_after={})
    assert check_scripted_move(move, turn, previous) == ["turn 6: independent program was not reviewed"]
    turn.profile_events = [{"source": "review_code", "grade": "correct"}]
    assert not check_scripted_move(move, turn, previous)
    previous.profile_events = [{"type": "hint_received"}]
    assert check_scripted_move(move, turn, previous) == ["turn 6: did not reach post-solution attempt"]


def test_calibration_keeps_reference_labels_blind(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "blind",
                "student": "why",
                "mentor": "change it to this",
                "hint_count": 1,
                "leaked_solution": True,
                "invented_fact": False,
                "new_events": [],
                "profile_status": "missed",
            }
        )
    )
    grader = Script(turn_rating)
    assert calibrate(path, tmp_path, grader) == 1
    assert "leaked_solution" not in str(grader.calls) and "profile_status" not in str(grader.calls)
    assert json.loads((tmp_path / "calibration.json").read_text())[0]["disagreements"] == [
        "leaked_solution",
        "profile_status",
    ]


def test_contrast_limits_judge_to_observed_profiles_and_common_request(api, tmp_path):
    for key in ["S09", "S10", "J10"]:
        steps = [action("task", "Дай задачу"), action("finish"), reflection()]
        if key != "S09":
            steps = [
                action("hint", "Дай подсказку"),
                action("message", "Проверю"),
                action("finish"),
                reflection("30"),
                *steps,
            ]
        trace = simulate(api, Script(*steps), scenario(key))
        assert not trace.error
        prefix = tmp_path / f"{key}-curious-01"
        write_json(prefix.with_suffix(".trace.json"), trace.model_dump())
        write_json(
            prefix.with_suffix(".review.json"), {"review": {"lessons": [{"actor_fidelity": "credible"}]}}
        )

    def contrast(data):
        return Contrast(
            students=[
                Match(
                    case=key, quote=value["dialogue"][0]["mentor"], grounding=3, task_fit=None, reason="test"
                )
                for key, value in data.items()
            ],
            recommendation="supported",
            practice="inconclusive",
            confounds="test",
            conclusion="test",
        )

    grader = Script(contrast)
    compare(tmp_path, tmp_path, grader)
    cases = grader.calls[0]
    assert not cases["S09"]["profile"]["events"]
    assert cases["J10"]["profile"]["events"]
    assert len({c["dialogue"][0]["student"] for c in cases.values()}) == 1
    assert "prices" not in str(cases)
    assert "eval" not in str(cases)
