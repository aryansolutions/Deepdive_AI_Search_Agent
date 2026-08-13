from deepdive.schemas import (
    SubQuestionList, Source, ResearchFinding, Citation,
    SynthesisOutput, ClaimCheck, VerificationOutput,
)


def test_subquestionlist_roundtrip():
    sq = SubQuestionList(sub_questions=["a?", "b?"])
    assert sq.model_dump()["sub_questions"] == ["a?", "b?"]


def test_research_finding_defaults_empty_sources():
    f = ResearchFinding(sub_question="q", summary="s")
    assert f.sources == []


def test_synthesis_output_requires_report():
    s = SynthesisOutput(report="text [1]", citations=[Citation(claim="c", source_url="http://x.com")])
    assert s.citations[0].source_url == "http://x.com"


def test_verification_output_revision_notes_optional():
    v = VerificationOutput(claim_checks=[], overall_verified=True)
    assert v.revision_notes is None
