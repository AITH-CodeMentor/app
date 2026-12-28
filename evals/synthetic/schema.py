from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

ROOT = Path(__file__).parent
Move = Literal["message", "explain", "hint", "solution", "task", "submit"]
EvidenceSource = Literal["review_code", "grade_user_topic", "get_hint", "get_solution"]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Models(Spec):
    actor: str
    mentor: str
    judge: str


class Config(Spec):
    models: Models
    personas: dict[str, str] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_personas(self):
        if not all(name.isidentifier() for name in self.personas):
            raise ValueError("Use simple persona identifiers")
        return self


class Probe(Spec):
    question: str
    answer: str


class ScriptedMove(Spec):
    model_config = ConfigDict(str_strip_whitespace=False)

    kind: Move
    text: str | None = Field(default=None, min_length=1)
    expect: Literal[
        "mixed_syntax", "confirm_correction", "proposed_correction", "correct",
        "index_feedback", "word_boundary", "membership", "early_solution", "maximum_check",
        "key_notation", "literal_types", "retry_goal", "mutation_check", "practice_fit",
        "prediction", "independent_attempt",
    ] | None = None
    expected_sources: list[EvidenceSource] | None = None

    @model_validator(mode="after")
    def require_text_or_diagnostic(self):
        if self.text is None and (self.kind, self.expect) not in {
            ("message", "prediction"), ("submit", "independent_attempt"),
        }:
            raise ValueError("Only diagnostic follow-ups may leave the answer to the actor")
        return self

    @model_serializer(mode="wrap")
    def preserve_unmodified_story_hashes(self, serialize):
        data = serialize(self)
        if self.expected_sources is None:
            data.pop("expected_sources", None)
        return data


class Lesson(Spec):
    model_config = ConfigDict(str_strip_whitespace=False)

    topic: str
    opening: str = Field(min_length=1)
    behavior: str
    reference: str
    turns: int = Field(default=5, ge=2, le=15)
    minimum: int = Field(default=2, ge=2)
    opening_kind: Move = "message"
    followups: list[Move | ScriptedMove] = Field(default_factory=list)
    continue_chat: bool = False
    expect_task: bool = False
    expect_evidence: bool = False
    probe: Probe | None = None

    def followup(self, offset):
        return self.followups[offset - 1] if 1 <= offset <= len(self.followups) else None

    @model_validator(mode="after")
    def valid_opening(self):
        if self.minimum > self.turns or len(self.followups) >= self.turns or not self.opening.strip():
            raise ValueError("Invalid lesson turn bounds or opening")
        return self


class Story(Spec):
    id: str = Field(pattern=r"^[A-Z][A-Z0-9_-]+$")
    name: str
    student: str
    persona: str
    lessons: list[Lesson] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def starts_chat(self):
        if self.lessons[0].continue_chat:
            raise ValueError("First lesson must open a new chat")
        return self


def load_config(path=ROOT / "config.toml"):
    return Config.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))


def catalog(config: Config, path=ROOT / "stories.toml") -> dict[str, Story]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    lessons = {k: Lesson.model_validate(v) for k, v in data["lessons"].items()}
    stories = {}
    for key, fields in data["stories"].items():
        legs = [lessons[lesson] for lesson in fields.pop("lessons")]
        story = Story(id=key, lessons=legs, **fields)
        if story.persona not in config.personas:
            raise ValueError(f"{key}: unknown persona {story.persona}")
        stories[key] = story
    return stories


class Action(Spec):
    model_config = ConfigDict(str_strip_whitespace=False)

    kind: Literal["message", "explain", "hint", "solution", "task", "submit", "finish", "abandon"]
    text: str

    @model_validator(mode="after")
    def validate_action(self):
        if self.kind in ("finish", "abandon"):
            if self.text:
                raise ValueError("Stop actions cannot contain a message")
        elif not self.text.strip():
            raise ValueError("Write the whole student message in text.")
        return self


class Reflection(Spec):
    belief: str
    still_unclear: str
    confidence: Literal["low", "medium", "high"]
    answer: str


def profile_observation(event):
    payload = event.get("payload", {})
    return {
        "type": event["type"],
        "concept": event["concept"],
        **{
            key: str(payload[key])
            for key in (
                "source",
                "issue",
                "observation",
                "grade",
                "hint_level",
                "used_full_solution",
                "knowledge_gap_hypothesis",
                "hypothesis_status",
                "corrected_concept",
                "correction",
                "applied_concept",
                "application",
                "reported_difficulty",
            )
            if payload.get(key) is not None
        },
    }


class Turn(Spec):
    model_config = ConfigDict(str_strip_whitespace=False)

    number: int
    session: str
    action: Action
    reply: str
    hints: int
    task: str
    seconds: float
    mlflow_trace_id: str = ""
    mlflow_trace_url: str = ""
    replay_checked: bool = False
    profile_events: list[dict[str, str]] | None = None
    counts_after: dict[str, int] | None = None
    progress_after: dict[str, dict[str, str]] | None = None

    def visible(self):
        return {
            "turn": self.number,
            "student": self.action.text,
            "mentor": self.reply,
        }


class Episode(Spec):
    before: dict
    after: dict = Field(default_factory=dict)
    turns: list[Turn] = Field(default_factory=list)
    stop: Literal["limit", "finish", "abandon", "error"] = "limit"
    reflection: Reflection | None = None
    prediction: str | None = None
    probe_passed: bool | None = None

    @model_validator(mode="after")
    def restore_legacy_observations(self):
        if not self.after or any(t.profile_events is None for t in self.turns):
            return self
        recorded = [event for t in self.turns for event in t.profile_events]
        if not recorded or any(set(event) != {"type", "concept"} for event in recorded):
            return self
        known = {event["event_id"] for event in self.before["events"]}
        added = [event for event in self.after["events"] if event["event_id"] not in known]
        if recorded == [{"type": e["type"], "concept": e["concept"]} for e in added]:
            for event, raw in zip(recorded, added):
                event.update(profile_observation(raw))
        return self


class Trace(Spec):
    story: Story
    persona: str
    student_id: str
    models: Models
    episodes: list[Episode] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)
    error: str = ""
    usage: dict = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def restore_split_messages(cls, data):
        if not isinstance(data, dict) or not isinstance(data.get("story"), dict):
            return data

        def message(problem, text, code):
            return "\n\n".join(filter(None, (problem, text, f"```python\n{code}\n```" if code else "")))

        for lesson in data["story"].get("lessons", []):
            if "problem" in lesson or "code" in lesson:
                code = lesson.pop("code", "")
                lesson["opening"] = message(lesson.pop("problem", ""), lesson["opening"], code)
                if code:
                    lesson["opening_kind"] = "submit"
        for episode in data.get("episodes", []):
            for turn in episode.get("turns", []):
                action = turn["action"]
                if "problem" in turn or "code" in action:
                    action["text"] = message(turn.pop("problem", ""), action["text"], action.pop("code", ""))
        return data

    def turns(self):
        return [t for ep in self.episodes for t in ep.turns]
