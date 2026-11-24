"""LLM profile interpretation is in BOTH existing PDF boxes, no new nodes."""
from code_mentor.llm import DemoMentor, ProfileAnalysisOutput


def test_empty_history_is_not_assumed_to_be_mastered():
    model = DemoMentor()
    view = model.analyze_profile({"events": [], "recent_chat": [], "possible_difficulties": {}})
    assert isinstance(view, ProfileAnalysisOutput)
    assert not view.possible_knowledge_gaps
    assert not view.recommended_focus

