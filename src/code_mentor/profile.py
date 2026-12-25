"""Small SQLite evidence log; does not claim to infer confirmed knowledge automatically."""
from __future__ import annotations

import json
import sqlite3
import threading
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

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def record(self, *, event_id: str, student_id: str, session_id: str,
               event_type: str, concept: str = "", payload: dict[str, Any] | None = None) -> None:
        with self._lock, self._connect() as con:
            con.execute("""INSERT OR IGNORE INTO student_events
                (event_id,student_id,session_id,event_type,concept,payload,created_at)
                VALUES(?,?,?,?,?,?,?)""", (
                event_id, student_id, session_id, event_type, concept,
                json.dumps(payload or {}, ensure_ascii=False),
                datetime.now(timezone.utc).isoformat(),
            ))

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

    def read(self, student_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as con:
            rows = con.execute("""SELECT event_id,session_id,event_type,concept,payload,created_at
                    FROM student_events WHERE student_id=? ORDER BY created_at, event_id""",
                    (student_id,)).fetchall()
            chat_rows = con.execute("""SELECT question,answer FROM knowledge_chat_turns
                    WHERE student_id=? ORDER BY created_at DESC,session_id DESC,turn DESC LIMIT 10""",
                    (student_id,)).fetchall()
        events = [
            {"event_id": a, "session_id": b, "type": c, "concept": d,
             "payload": json.loads(e), "at": f}
            for a,b,c,d,e,f in rows
        ]
        counts: dict[str, int] = {}
        for event in events:
            if event["type"] in {"request_hint", "new_attempt"} and event["concept"]:
                counts[event["concept"]] = counts.get(event["concept"], 0) + 1
        return {"student_id": student_id, "events": events[-40:],
                "recent_chat": [{"question": q, "answer": a} for q,a in reversed(chat_rows)],
                "possible_difficulties": counts,
                "note": "Это наблюдения, не доказательство незнания или освоения темы."}
