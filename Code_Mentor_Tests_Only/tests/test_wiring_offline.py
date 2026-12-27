"""Validate implementation uses the same nodes and arrows as EDGE_SPEC.

Fake StateGraph records wiring only. This is NOT a replacement for
LangGraph integration tests, which run separately when installed.
"""
import importlib
import sys
import types


def test_implemented_edges_equal_original_spec(monkeypatch, tmp_path):
    class FakeGraph:
        def __init__(self, state_type):
            self.nodes = {}
            self.links = []
        def add_node(self, name, fn):
            self.nodes[name] = fn
        def add_edge(self, a, b):
            self.links.append((a, b))
        def add_conditional_edges(self, a, route, mapping):
            for b in mapping.values():
                self.links.append((a, b))
        def compile(self, checkpointer):
            return self

    langgraph = types.ModuleType('langgraph')
    langgraph.__path__ = []
    graphmod = types.ModuleType('langgraph.graph')
    graphmod.START = '__start__'
    graphmod.END = '__end__'
    graphmod.StateGraph = FakeGraph
    checkpoints = types.ModuleType('langgraph.checkpoint')
    checkpoints.__path__ = []
    mem = types.ModuleType('langgraph.checkpoint.memory')
    mem.InMemorySaver = lambda: object()
    typesmod = types.ModuleType('langgraph.types')
    typesmod.interrupt = lambda x: x
    for name, fake in {
        'langgraph': langgraph, 'langgraph.graph': graphmod,
        'langgraph.checkpoint': checkpoints, 'langgraph.checkpoint.memory': mem,
        'langgraph.types': typesmod,
    }.items():
        monkeypatch.setitem(sys.modules, name, fake)
    # Fresh import of graph.py with stubs; do not leave it cached afterwards.
    sys.modules.pop('code_mentor.graph', None)
    try:
        model = importlib.import_module('code_mentor.graph')
        from code_mentor.llm import DemoMentor
        from code_mentor.profile import StudentProfileStore
        instance = model.make_graph(DemoMentor(), StudentProfileStore(str(tmp_path / 'profile.db')))
        expected_pairs = {(model.BLOCK_LABELS.get(a, a), model.BLOCK_LABELS.get(b, b))
                          for a, b, _ in model.EDGE_SPEC}
        # Compare node IDs, not labels, to avoid Russian-content comparisons.
        expected_raw = {(a.replace('START', '__start__').replace('END', '__end__'),
                         b.replace('START', '__start__').replace('END', '__end__'))
                        for a, b, _ in model.EDGE_SPEC}
        assert set(instance.nodes) == set(model.BLOCK_LABELS)
        assert set(instance.links) == expected_raw
        assert len(instance.links) == len(model.EDGE_SPEC)
    finally:
        sys.modules.pop('code_mentor.graph', None)
