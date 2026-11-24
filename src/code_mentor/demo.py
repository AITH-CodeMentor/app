"""Offline demo of routing / interrupts. Install project, then python -m code_mentor.demo"""
from __future__ import annotations

import tempfile
from pathlib import Path

from .llm import DemoMentor
from .profile import StudentProfileStore
from .sandbox import DisabledSandbox
from .service import MentorService
from .tasks import DemoTaskProvider


def main():
    with tempfile.TemporaryDirectory() as tmp:
        mentor = MentorService(DemoMentor(), StudentProfileStore(str(Path(tmp) / "profile.sqlite")),
                               DisabledSandbox(), task_provider=DemoTaskProvider())
        r = mentor.start("demo-1", "student-1", mode="own",
                         problem="Выведи числа от 1 до 5",
                         code="for i in range(1,5):\n print(i)", question="Где ошибка?")
        print("--- first hint ---", r)
        # Second and third hints, then the diagram's full-solution branch.
        for i in range(3):
            r = mentor.resume("demo-1", {"action": "request_hint"})
            print(f"--- request #{i+1} ---", r)
        if r["status"] == "waiting":
            print("--- no free dialogue ---", mentor.resume("demo-1", {"choice": "no"}))
            print("--- no extra task ---", mentor.resume("demo-1", {"choice": "no"}))


if __name__ == "__main__":
    main()
