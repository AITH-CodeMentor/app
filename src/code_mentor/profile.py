"""Small SQLite evidence log; does not claim to infer confirmed knowledge automatically."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StudentProfileStore:
    def __init__(self, path: str):
        self.path = str(Path(path))
        self._lock = threading.RLock()
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS student_events(
                event_id TEXT PRIMARY KEY, student_id TEXT NOT NULL,
                session_id TEXT NOT NULL, event_type TEXT NOT NULL,
                concept TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
            )""")
            con.execute("CREATE INDEX IF NOT EXISTS by_student ON student_events(student_id, created_at)")
            con.execute("""CREATE TABLE IF NOT EXISTS knowledge_chat_turns (
                session_id TEXT NOT NULL, turn INTEGER NOT NULL,
                student_id TEXT NOT NULL, question TEXT NOT NULL,
                answer TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(session_id, turn)
            )""")
            con.execute("CREATE INDEX IF NOT EXISTS chat_by_student ON knowledge_chat_turns(student_id, created_at)")
            con.execute("""CREATE TABLE IF NOT EXISTS tutoring_turns (
                student_id TEXT NOT NULL, session_id TEXT NOT NULL, turn INTEGER NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY(student_id, session_id, turn)
            )""")

    @contextmanager
    def _connect(self):
        # A connection's own context manager ends the transaction but leaves it open.
        with closing(sqlite3.connect(self.path, timeout=10)) as con, con:
            yield con

    def record(self, *, event_id: str, student_id: str, session_id: str,
               event_type: str, concept: str = "", payload: dict[str, Any] | None = None) -> bool:
        with self._lock, self._connect() as con:
            cursor = con.execute("""INSERT OR IGNORE INTO student_events
                (event_id,student_id,session_id,event_type,concept,payload,created_at)
                VALUES(?,?,?,?,?,?,?)""", (
                event_id, student_id, session_id, event_type, concept,
                json.dumps(payload or {}, ensure_ascii=False),
                datetime.now(timezone.utc).isoformat(),
            ))
            return cursor.rowcount == 1

    def get_chat_turn(self, session_id: str, turn: int) -> dict[str, str] | None:
        with self._lock, self._connect() as con:
            row = con.execute("SELECT question,answer FROM knowledge_chat_turns "
                              "WHERE session_id=? AND turn=?", (session_id, turn)).fetchone()
        return {"question": row[0], "answer": row[1]} if row else None

    def save_chat_turn(self, *, student_id: str, session_id: str, turn: int,
                       question: str, answer: str) -> None:
        with self._lock, self._connect() as con:
            con.execute("""INSERT OR IGNORE INTO knowledge_chat_turns
                (student_id,session_id,turn,question,answer,created_at)
                VALUES(?,?,?,?,?,?)""", (student_id, session_id, turn, question, answer,
                datetime.now(timezone.utc).isoformat()))

    def tutoring_turns(self, student_id: str, session_id: str, start: int) -> list[dict[str, str]]:
        with self._lock, self._connect() as con:
            rows = con.execute(
                "SELECT payload FROM tutoring_turns WHERE student_id=? AND session_id=? "
                "AND turn>=? ORDER BY turn", (student_id, session_id, start)
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def save_tutoring_turn(self, student_id: str, session_id: str, turn: int, payload: dict[str, str]) -> None:
        with self._lock, self._connect() as con:
            con.execute("INSERT OR IGNORE INTO tutoring_turns VALUES(?,?,?,?)",
                        (student_id, session_id, turn, json.dumps(payload, ensure_ascii=False)))

    def delete_session(self, session_id: str, student_id: str) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                "DELETE FROM tutoring_turns WHERE student_id=? AND session_id=?",
                (student_id, session_id),
            )
            con.execute(
                "DELETE FROM student_events WHERE student_id=? AND session_id=?",
                (student_id, session_id),
            )
            con.execute(
                "DELETE FROM knowledge_chat_turns WHERE student_id=? AND session_id=?",
                (student_id, session_id),
            )

    @staticmethod
    def _event_rows(con, student_id):
        return con.execute(
            """SELECT event_id,session_id,event_type,concept,payload,created_at
               FROM student_events WHERE student_id=? ORDER BY created_at, event_id""",
            (student_id,),
        ).fetchall()

    def read(self, student_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as con:
            rows = self._event_rows(con, student_id)
            chat_rows = con.execute(
                """SELECT question,answer FROM knowledge_chat_turns
                   WHERE student_id=? ORDER BY created_at DESC,session_id DESC,turn DESC LIMIT 10""",
                (student_id,),
            ).fetchall()
        return {
            **self._evidence(student_id, rows),
            "recent_chat": [{"question": q, "answer": a} for q, a in reversed(chat_rows)],
            "note": "Это наблюдения, не доказательство незнания или освоения темы.",
        }

    def evidence_snapshot(self, student_id: str) -> tuple[dict[str, Any], set[str]]:
        """Return the visible evidence and all event IDs from the same read."""
        with self._lock, self._connect() as con:
            rows = self._event_rows(con, student_id)
        return self._evidence(student_id, rows), {row[0] for row in rows}

    @staticmethod
    def _evidence(student_id, rows):
        events = [
            {"event_id": a, "session_id": b, "type": c, "concept": d,
             "payload": json.loads(e), "at": f}
            for a,b,c,d,e,f in rows
        ]
        counts: dict[str, int] = {}
        progress = {}
        seen = set()
        for event in events:
            concept, kind = event["concept"], event["type"]
            payload = event["payload"]
            if not concept:
                continue
            if kind == "ungraded_revision":
                if concept in progress and payload.get("observation"):
                    progress[concept]["last_ungraded_revision"] = payload["observation"]
                continue
            if kind == "self_report":
                observation = payload["observation"]
                entry = progress.setdefault(concept, {"type": kind, "observation": observation})
                entry["self_report"] = observation
                if entry["type"] == kind:
                    entry["observation"] = observation
                continue
            if payload.get("corrected_concept") and payload.get("correction"):
                correction = payload["correction"]
                progress.setdefault(payload["corrected_concept"], {}).update(
                    type="corrected_attempt", observation=correction, last_correction=correction
                )
            if payload.get("applied_concept") and payload.get("application"):
                progress.setdefault(payload["applied_concept"], {}).update(
                    type="demonstrated_understanding", observation=payload["application"]
                )
            key = (event["session_id"], concept)
            if kind in {"request_hint", "new_attempt"}:
                counts[concept] = counts.get(concept, 0) + 1
            reported = payload.get("reported_difficulty")
            difficulty = bool(reported) or kind in {"suspected_gap", "reported_misconception", "partial_understanding"}
            if difficulty and key not in seen:
                counts[concept] = counts.get(concept, 0) + 1
                seen.add(key)
            if difficulty or kind in {"demonstrated_understanding", "corrected_attempt"}:
                observation = payload.get("observation", "")
                entry = progress.setdefault(concept, {})
                entry.update(type=kind, observation=observation)
                if difficulty:
                    entry["last_difficulty"] = reported or observation
                if kind == "corrected_attempt":
                    entry["last_correction"] = observation
        return {
            "student_id": student_id,
            "learning_progress": progress,
            "possible_difficulties": counts,
            "events": events[-40:],
        }
