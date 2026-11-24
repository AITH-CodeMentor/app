"""Offline *simulation* of node-level routing, independent of LangGraph package.

Does not verify LangGraph checkpoint/interrupt internals; integration tests do.
"""
import importlib
import sys
import types

import pytest


@pytest.fixture
def simulator(monkeypatch, tmp_path):
    answers = []
    class FakeSaver:
        pass
    class FakeGraph:
        def __init__(self, _state):
            self.nodes = {}
            self.edges = {}
            self.conditions = {}
        def add_node(self, name, fn): self.nodes[name] = fn
        def add_edge(self, a, b): self.edges[a] = b
        def add_conditional_edges(self, a, route, path_map):
            self.conditions[a] = (route, path_map)
        def compile(self, checkpointer): return self
        def simulate(self, initial, reply_list, max_steps=100):
            answers[:] = list(reply_list)
            values = initial.copy()
            cursor = self.edges['__start__']
            visited = []
            for _ in range(max_steps):
                if cursor == '__end__':
                    return values, visited, answers.copy()
                visited.append(cursor)
                result = self.nodes[cursor](values)
                assert isinstance(result, dict), cursor
                values.update(result)
                if cursor in self.conditions:
                    route, path_map = self.conditions[cursor]
                    cursor = path_map[route(values)]
                else:
                    cursor = self.edges[cursor]
            raise AssertionError(f'graph exceeded {max_steps} steps; last={cursor}')
    g = types.ModuleType('langgraph'); g.__path__ = []
    g_graph = types.ModuleType('langgraph.graph')
    g_graph.StateGraph = FakeGraph; g_graph.START = '__start__'; g_graph.END = '__end__'
    g_check = types.ModuleType('langgraph.checkpoint'); g_check.__path__ = []
    g_mem = types.ModuleType('langgraph.checkpoint.memory'); g_mem.InMemorySaver = FakeSaver
    g_types = types.ModuleType('langgraph.types')
    def mock_interrupt(payload):
        assert answers, f'unexpected human-input event: {payload}'
        return answers.pop(0)
    g_types.interrupt = mock_interrupt
    for k,v in {
        'langgraph': g, 'langgraph.graph': g_graph, 'langgraph.checkpoint': g_check,
        'langgraph.checkpoint.memory': g_mem, 'langgraph.types': g_types,
    }.items():
        monkeypatch.setitem(sys.modules,k,v)
    sys.modules.pop('code_mentor.graph', None)
    model = importlib.import_module('code_mentor.graph')
    from code_mentor.llm import DemoMentor
    from code_mentor.profile import StudentProfileStore
    from code_mentor.tasks import DemoTaskProvider
    class Success:
        def run(self,code,tests): return {"status":"success", "cases":[{"stdout":"done"}]}
    class ProgramError:
        def run(self,code,tests): return {"status":"program_error", "stderr":"ValueError"}
    class ContainerError:
        def run(self,code,tests): return {"status":"container_error", "error":"docker failed"}
    def build(runner=None, llm=None):
        store = StudentProfileStore(str(tmp_path / 'profile.db'))
        return model.make_graph(llm or DemoMentor(),store,runner or Success(), task_provider=DemoTaskProvider()),store
    yield build, Success, ProgramError, ContainerError
    sys.modules.pop('code_mentor.graph', None)


def start(code='print(1)', problem='Вывести 1'):
    return {'session_id':'s1', 'student_id':'u1','code':code,'problem':problem,'question':'Где ошибка?',
            'tests':[], 'attempt':1, 'hints_given':0, 'events':[], 'extra_choice_set':False,
            'entry_mode':'own', 'case_received':True}


def test_incomplete_data_flows_through_clarify(simulator):
    build,_,_,_ = simulator
    g,store = build()
    state,route,left = g.simulate(start(problem=''),
                                   [{'problem':'Вывести 1'},{'action':'finish','want_extra':False,'want_chat':False}])
    assert 'clarify_student' in route
    assert route.count('enough_data') >= 2
    assert route[-1] == 'wants_extra'
    assert 'wants_free_dialogue' in route
    assert state['final_status'] == 'finished'
    assert left == []


def test_1_2_3_hints_then_full_answer(simulator):
    build,_,_,_ = simulator
    g,_ = build()
    state,route,left = g.simulate(start(),
                                   [{'action':'request_hint'}]*3+[{'choice':'no'}, {'choice':'no'}])
    assert route.count('current_hint') == 3
    assert 'full_solution' in route
    assert state['hints_given'] == 3
    assert left == []


def test_new_attempt_profile_reload(simulator):
    build,_,_,_ = simulator
    g,store = build()
    state,route,_ = g.simulate(start(),[
        {'action':'new_attempt','code':'print(2)'},
        {'action':'finish','want_extra':False,'want_chat':False}])
    assert route.count('load_profile') == 2
    assert state['attempt'] == 2
    assert len(store.read('u1')['events']) >= 2


def test_successful_run_then_fix_hypothesis(simulator):
    build,Success,_,_ = simulator
    g,_ = build(Success())
    state,route,_ = g.simulate(start(code='# RUN_ME\nprint(1)'),
                                 [{'action':'finish','want_extra':False,'want_chat':False}])
    assert 'isolated_run' in route and 'execution_result' in route
    assert route.count('analyze_solution') == 2
    assert state['execution']['status'] == 'success'


def test_program_failure_enriches_context(simulator):
    build,_,ProgramError,_ = simulator
    g,_ = build(ProgramError())
    state,route,_ = g.simulate(start(code='# RUN_ME\nraise ValueError()'),
                              [{'action':'finish','want_extra':False,'want_chat':False}])
    for node in ('crashed','analyze_error','logic_error','enrich_context','enough_data'):
        assert node in route
    assert 'Ошибка выполнения:' in state['extra_context']


def test_container_failure_saves_audit_and_exits(simulator):
    build,_,_,ContainerError = simulator
    g,store = build(ContainerError())
    state,route,left = g.simulate(start(code='# RUN_ME\nprint(1)'),[])
    assert route[-2:] == ['save_audit', 'error_exit']
    assert store.read('u1')['events'][0]['type'] == 'container_error'
    assert state['final_status'] == 'error_exit' and left == []


def test_extra_task_loops_to_original_input(simulator):
    build,_,_,_ = simulator
    g,_ = build()
    state,route,left = g.simulate(start(),[
        {'action':'finish','want_extra':True,'want_chat':False},
        {'code':'a=int(input());b=int(input());print(a+b)'},
        {'action':'finish','want_extra':False,'want_chat':False},
    ])
    assert 'extra_assignment' in route and 'generate_assignment' in route
    assert route.count('student_input') == 2
    assert state['final_status'] == 'finished'
    assert left == []


def test_free_dialogue_two_messages_then_extra_choice(simulator):
    build, _, _, _ = simulator
    g, store = build()
    values, route, left = g.simulate(start(), [
        {'action':'finish', 'want_chat': True},
        {'action': 'message', 'text': 'Какие темы мне повторить?'},
        {'action': 'message', 'text': 'А что с циклами?'},
        {'action': 'done'},
        {'choice': 'no'},
    ])
    assert route[-2:] == ['knowledge_dialogue', 'wants_extra']
    assert 'wants_free_dialogue' in route
    assert len(values['dialogue_history']) == 2
    assert '[DEMO]' in values['dialogue_history'][0]['answer']
    assert len(store.read('u1')['recent_chat']) == 2
    assert left == []


def test_dialogue_declined_then_extra_task(simulator):
    build, _, _, _ = simulator
    g, _ = build()
    values, route, left = g.simulate(start(), [
        {'action': 'finish'}, {'choice': 'no'}, {'choice': 'no'}
    ])
    assert 'knowledge_dialogue' not in route
    assert 'wants_free_dialogue' in route
    assert route[-1] == 'wants_extra' and not left


def test_llm_hypothesis_once_for_same_version(simulator):
    build, _, _, _ = simulator
    g, _ = build()
    from code_mentor.llm import DemoMentor
    # This test verifies the hypothesis was inserted and used in user-facing state.
    values, route, _ = g.simulate(start(), [
        {'action':'request_hint'}, {'action':'request_hint'},
        {'action':'finish','want_chat':False,'want_extra':False},
    ])
    assert route.count('fix_hypothesis') == 3
    assert values['knowledge_hypothesis']['knowledge_gap_hypothesis']
    assert values['hints_given'] == 3


def test_hypothesis_llm_called_not_on_each_hint(simulator):
    build, _, _, _ = simulator
    from code_mentor.llm import DemoMentor
    class CountingMentor(DemoMentor):
        calls = 0
        def form_hypothesis(self, payload):
            self.calls += 1
            return super().form_hypothesis(payload)
    llm = CountingMentor()
    g,_ = build(llm=llm)
    values,route,_ = g.simulate(start(), [
        {'action':'request_hint'}, {'action':'request_hint'},
        {'action':'finish','want_chat':False,'want_extra':False},
    ])
    assert route.count('fix_hypothesis') == 3
    assert llm.calls == 1
    assert values['knowledge_hypothesis']['knowledge_gap_hypothesis']


def test_chat_replay_does_not_repeat_model_calls(simulator, monkeypatch):
    build,_,_,_ = simulator
    from code_mentor.llm import DemoMentor
    from code_mentor import graph as model
    class CountingMentor(DemoMentor):
        calls = 0
        def knowledge_chat(self, payload):
            self.calls += 1
            return super().knowledge_chat(payload)
    llm = CountingMentor()
    g,store = build(llm=llm)
    node = g.nodes['knowledge_dialogue']
    values = start()
    values['diagnosis'] = {'issue_key': 'for_boundaries'}
    # Simulate the replay model of LangGraph: at every resume,
    # all earlier interrupt values are fed back in the original order.
    inputs = [
        {'action':'message','text':'Почему цикл не работает?'},
        {'action':'message','text':'Как практиковаться?'},
        {'action':'done'},
    ]
    class WouldPause(Exception):
        pass
    for count in (0,1,2):
        it = iter(inputs[:count])
        def fake_interrupt(payload):
            try: return next(it)
            except StopIteration: raise WouldPause()
        monkeypatch.setattr(model,'interrupt',fake_interrupt)
        import pytest
        with pytest.raises(WouldPause):
            node(values)
        assert llm.calls == count
    monkeypatch.setattr(model,'interrupt',lambda payload: next(final_answers))
    final_answers = iter(inputs)
    result = node(values)
    assert len(result['dialogue_history']) == 2
    assert llm.calls == 2
    assert len(store.read('u1')['recent_chat']) == 2


def test_top_choice_own_task_not_skipped(simulator):
    build, _, _, _ = simulator
    g, _ = build()
    initial = {'session_id': 'a', 'student_id': 'u', 'entry_mode': '',
               'problem': '', 'code': '', 'events': []}
    result, path, left = g.simulate(initial, [
        {'mode': 'own', 'problem': 'Выведи 1', 'code': 'print(0)'},
        {'action': 'finish', 'want_chat': False, 'want_extra': False},
    ])
    assert path[:4] == ['start_question', 'student_input', 'load_profile', 'analyze_solution']
    assert result['entry_mode'] == 'own' and not left


def test_practice_path_loads_profile_then_mcp_adapter(simulator):
    build, _, _, _ = simulator
    g, _ = build()
    initial = {'session_id': 'b', 'student_id': 'u', 'entry_mode': 'practice',
               'task_concept': 'loops', 'problem': '', 'code': '', 'events': []}
    result, path, left = g.simulate(initial, [
        {'code': 'print(1)'},
        {'action': 'finish', 'want_chat': False, 'want_extra': False},
    ])
    assert path[:5] == ['start_question', 'practice_profile', 'generate_assignment',
                        'student_input', 'load_profile']
    assert 'loops' in result['generated_task'] and not left


def test_practice_choice_collected_from_student(simulator):
    build, _, _, _ = simulator
    g, _ = build()
    result, path, left = g.simulate({
        'session_id': 'c', 'student_id': 'u', 'events': [],
        'problem': '', 'code': '',
    }, [
        {'mode': 'practice', 'topic': 'lists'},
        {'code': 'print([1, 2])'},
        {'action': 'finish', 'want_chat': False, 'want_extra': False},
    ])
    assert path[1] == 'practice_profile'
    assert result['task_concept'] == 'lists'
    assert not left


def test_profile_loading_nodes_call_llm(simulator):
    from code_mentor.llm import DemoMentor
    build, _, _, _ = simulator

    class CountingMentor(DemoMentor):
        calls = 0
        def analyze_profile(self, payload):
            self.calls += 1
            return super().analyze_profile(payload)

    llm = CountingMentor()
    g, _ = build(llm=llm)
    state = {"session_id": "profiletest", "student_id": "user1",
             "entry_mode": "own", "case_received": True,
             "problem": "Вывести 1", "code": "print(0)", "question": "Почему?",
             "tests": [], "attempt": 1, "hints_given": 0, "events": []}
    values, path, remaining = g.simulate(state, [{"action": "finish", "want_chat": False, "want_extra": False}])
    assert not remaining
    assert path.count("load_profile") == 1
    assert llm.calls == 1
    assert "llm_analysis" in values["profile"]
    assert values["profile"]["llm_analysis"]["summary"]

    state = {"session_id": "practiceprofiletest", "student_id": "user2",
             "entry_mode": "practice", "task_concept": "loops",
             "problem": "", "code": "", "events": []}
    values, path, remaining = g.simulate(state, [
        {"code": "print(1)"},
        {"action": "finish", "want_chat": False, "want_extra": False},
    ])
    assert not remaining
    assert "practice_profile" in path and "load_profile" in path
    assert llm.calls == 3
    assert "llm_analysis" in values["profile"]


def test_llm_judge_rejects_semantic_fix_without_code_then_approves_rewrite(simulator):
    """No regex can reliably catch this semantics; judge must be consulted."""
    build, _, _, _ = simulator
    from code_mentor.llm import DemoMentor, HintOutput, HintReviewOutput

    class SemanticJudgeMentor(DemoMentor):
        def __init__(self):
            self.generations = 0
            self.reviews = 0
        def hint(self, payload):
            self.generations += 1
            if self.generations == 1:
                return HintOutput(hint="Увеличь правую границу range() на единицу.")
            assert payload['review_feedback']
            return HintOutput(hint="Какие именно числа перебирает range(1, 5)?")
        def review_hint(self, payload):
            self.reviews += 1
            bad = "Увеличь" in payload['candidate_hint']
            return HintReviewOutput(
                leaks_solution=bad, follows_hint_level=not bad,
                reason="Говорит точное исправление" if bad else "Нет утечки",
                revision_guidance="Сформулируй вопрос без исправления")

    llm = SemanticJudgeMentor()
    graph, store = build(llm=llm)
    values, route, leftovers = graph.simulate(
        start(code='for i in range(1,5): print(i)', problem='Вывести 1..5 включительно'),
        [{'action': 'finish', 'want_extra': False, 'want_chat': False}]
    )
    assert llm.generations == 2
    assert llm.reviews == 2
    assert route.count('check_hint_leak') == 1
    assert values['hint_review']['approved'] is True
    assert values['hint_text'] == "Какие именно числа перебирает range(1, 5)?"
    assert values['leak_detected'] is True  # the initial candidate leaked
    assert 'Увеличь' not in str(values['events'])
    assert 'Увеличь' not in str(store.read('u1'))
    assert leftovers == []


def test_llm_judge_rejects_wrong_level_even_without_solution_leak(simulator):
    build, _, _, _ = simulator
    from code_mentor.llm import DemoMentor, HintOutput, HintReviewOutput

    class LevelJudge(DemoMentor):
        calls = 0
        def hint(self, payload):
            self.calls += 1
            return HintOutput(hint="Очень длинная и чрезмерно подробная подсказка" if self.calls == 1
                              else "Посмотри на условие цикла.")
        def review_hint(self, payload):
            wrong = "чрезмерно" in payload['candidate_hint']
            return HintReviewOutput(leaks_solution=False, follows_hint_level=not wrong,
                                    reason="Не соответствует уровню", revision_guidance="Кратко")

    llm = LevelJudge()
    graph, _ = build(llm=llm)
    values, _, _ = graph.simulate(start(), [{'action':'finish','want_chat':False,'want_extra':False}])
    assert llm.calls == 2
    assert values['hint_text'] == 'Посмотри на условие цикла.'
    assert values['hint_review']['approved'] is True
    assert values['leak_detected'] is False


def test_llm_judge_fail_closed_after_repeated_rejection(simulator):
    build, _, _, _ = simulator
    from code_mentor.llm import DemoMentor, HintOutput, HintReviewOutput
    from code_mentor.rules import safe_fallback

    class AlwaysReject(DemoMentor):
        def __init__(self): self.checks = 0
        def hint(self, payload): return HintOutput(hint="Поставь точную правую границу: 6")
        def review_hint(self, payload):
            self.checks += 1
            return HintReviewOutput(leaks_solution=True, follows_hint_level=False,
                                    reason="Раскрыто готовое исправление",
                                    revision_guidance="Не называй точную границу")

    llm = AlwaysReject()
    graph, store = build(llm=llm)
    values, _, _ = graph.simulate(start(),
                                  [{'action':'finish','want_chat':False,'want_extra':False}])
    assert llm.checks == 2
    assert values['hint_text'] == safe_fallback(1)
    assert values['hint_review']['approved'] is False
    assert values['hint_review']['used_fallback'] is True
    assert 'точную правую границу' not in str(store.read('u1'))


def test_llm_judge_error_never_shows_unreviewed_candidate(simulator):
    build, _, _, _ = simulator
    from code_mentor.llm import DemoMentor, HintOutput
    from code_mentor.rules import safe_fallback

    class BrokenJudge(DemoMentor):
        def hint(self, payload):
            return HintOutput(hint="Сразу замените 5 на 6")
        def review_hint(self, payload):
            raise RuntimeError('judge is down')

    graph, _ = build(llm=BrokenJudge())
    values, _, _ = graph.simulate(start(),
                                  [{'action':'finish','want_chat':False,'want_extra':False}])
    assert values['hint_text'] == safe_fallback(1)
    assert values['hint_review']['used_fallback'] is True
    assert values['hint_review']['checks'] == []
