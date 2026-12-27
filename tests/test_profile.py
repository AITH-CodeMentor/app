from code_mentor.profile import StudentProfileStore


def test_idempotent_events_and_isolation(tmp_path):
    db = StudentProfileStore(str(tmp_path / "p.sqlite3"))
    for _ in range(2):
        db.record(event_id="s1:1:1:new_attempt", student_id="studentA", session_id="s1",
                  event_type="new_attempt", concept="loops", payload={"hint_level": 1})
    p = db.read("studentA")
    assert len(p["events"]) == 1
    assert p["possible_difficulties"]["loops"] == 1
    assert db.read("studentB")["events"] == []


def test_chat_turn_idempotent_and_separate_from_knowledge_evidence(tmp_path):
    db = StudentProfileStore(str(tmp_path / 'chat.sqlite3'))
    db.save_chat_turn(student_id='u1', session_id='s1', turn=0, question='Как работают циклы?', answer='Посмотри на range.')
    db.save_chat_turn(student_id='u1', session_id='s1', turn=0, question='Как работают циклы?', answer='Посмотри на range.')
    assert db.get_chat_turn('s1', 0)['answer'] == 'Посмотри на range.'
    data = db.read('u1')
    assert len(data['recent_chat']) == 1
    assert data['possible_difficulties'] == {}


def test_ungraded_revision_preserves_reasoning_without_grading_the_attempt(tmp_path):
    db = StudentProfileStore(tmp_path / "profile.sqlite3")
    difficulty = "Ученик не знает, какой порог указан в задаче."
    revision = "Ученик объяснил, почему прежняя проверка исключала 18. Теперь 18 включено."
    for kind, observation in [("partial_understanding", difficulty), ("ungraded_revision", revision)]:
        db.record(event_id=kind, student_id="student", session_id="lesson", event_type=kind,
                  concept="boundary", payload={"observation": observation})

    profile = db.read("student")
    assert profile["possible_difficulties"] == {"boundary": 1}
    assert profile["learning_progress"]["boundary"] == {
        "type": "partial_understanding",
        "observation": difficulty,
        "last_difficulty": difficulty,
        "last_ungraded_revision": revision,
    }
