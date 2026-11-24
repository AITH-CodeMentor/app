import pytest
from code_mentor.tasks import DemoTaskProvider, UnconfiguredLeetCodeTaskProvider


def test_demo_task_is_marked_as_demo():
    task = DemoTaskProvider().select_task('conditions', {})
    assert task.source == 'demo' and 'conditions' in task.problem


def test_missing_mcp_never_pretends_to_return_leetcode_task():
    with pytest.raises(RuntimeError, match='MCP LeetCode'):
        UnconfiguredLeetCodeTaskProvider().select_task('lists', {})
