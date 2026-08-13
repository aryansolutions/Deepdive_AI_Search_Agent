from unittest.mock import MagicMock

from deepdive.agents.planner import plan
from deepdive.agents.researcher import research
from deepdive.agents.synthesizer import synthesize
from deepdive.agents.critic import critique
from deepdive.schemas import (
    SubQuestionList, Source, ResearchFinding, SynthesisOutput, Citation,
    VerificationOutput, ClaimCheck,
)


def _mock_structured_llm(return_value):
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = return_value
    return llm


def test_plan_returns_subquestions_capped_at_max():
    llm = _mock_structured_llm(SubQuestionList(sub_questions=["a?", "b?", "c?", "d?", "e?"]))
    result = plan("some query", llm=llm)
    assert len(result) <= 4  # settings.max_sub_questions default
    assert result[0] == "a?"


def test_research_returns_no_sources_message_when_search_empty():
    finding = research("q?", search_fn=lambda q, max_results: [])
    assert finding.sources == []
    assert "No sources" in finding.summary


def test_research_summarizes_with_llm_when_sources_found():
    fake_sources = [Source(url="http://x.com", title="X", snippet="info")]
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="a grounded summary")
    finding = research("q?", llm=llm, search_fn=lambda q, max_results: fake_sources)
    assert finding.summary == "a grounded summary"
    assert finding.sources == fake_sources


def test_synthesize_builds_numbered_sources_and_calls_llm():
    findings = [
        ResearchFinding(
            sub_question="q1",
            summary="s1",
            sources=[Source(url="http://a.com", title="A", snippet="snip")],
        )
    ]
    expected = SynthesisOutput(report="Report [1]", citations=[Citation(claim="c", source_url="http://a.com")])
    llm = _mock_structured_llm(expected)
    result = synthesize("main query", findings, llm=llm)
    assert result == expected
    # confirm the prompt actually included the source
    _, kwargs_or_args = llm.with_structured_output.return_value.invoke.call_args
    sent_messages = llm.with_structured_output.return_value.invoke.call_args[0][0]
    human_msg = sent_messages[1][1]
    assert "http://a.com" in human_msg


def test_synthesize_includes_revision_notes_in_prompt():
    findings = [ResearchFinding(sub_question="q1", summary="s1", sources=[])]
    llm = _mock_structured_llm(SynthesisOutput(report="r", citations=[]))
    synthesize("main query", findings, revision_notes="fix the intro", llm=llm)
    sent_messages = llm.with_structured_output.return_value.invoke.call_args[0][0]
    human_msg = sent_messages[1][1]
    assert "fix the intro" in human_msg


def test_critique_returns_structured_verification():
    expected = VerificationOutput(
        claim_checks=[ClaimCheck(claim="c", supported=True, reason="ok")],
        overall_verified=True,
    )
    llm = _mock_structured_llm(expected)
    synthesis = SynthesisOutput(report="r [1]", citations=[Citation(claim="c", source_url="http://a.com")])
    result = critique(synthesis, "http://a.com: some source text", llm=llm)
    assert result.overall_verified is True
