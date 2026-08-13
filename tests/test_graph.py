from unittest.mock import patch

from deepdive.graph import build_graph
from deepdive.schemas import (
    ResearchFinding, Source, SynthesisOutput, Citation,
    VerificationOutput, ClaimCheck,
)


def test_graph_end_to_end_verified_first_pass():
    with patch("deepdive.graph.plan", return_value=["sub-q 1", "sub-q 2"]), \
         patch("deepdive.graph.research") as mock_research, \
         patch("deepdive.graph.synthesize") as mock_synthesize, \
         patch("deepdive.graph.critique") as mock_critique:

        mock_research.side_effect = lambda q: ResearchFinding(
            sub_question=q,
            summary=f"summary for {q}",
            sources=[Source(url="http://example.com", title="Example", snippet="snippet")],
        )
        mock_synthesize.return_value = SynthesisOutput(
            report="Report body [1]",
            citations=[Citation(claim="claim", source_url="http://example.com")],
        )
        mock_critique.return_value = VerificationOutput(
            claim_checks=[ClaimCheck(claim="claim", supported=True, reason="ok")],
            overall_verified=True,
        )

        graph = build_graph()
        result = graph.invoke({"query": "test query", "revision_count": 0})

        assert result["final_report"] == "Report body [1]"
        assert len(result["findings"]) == 2  # fan-out over both sub-questions
        assert result["revision_count"] == 1  # critic ran once, was satisfied
        mock_synthesize.assert_called_once()


def test_graph_loops_once_on_failed_verification_then_finalizes():
    with patch("deepdive.graph.plan", return_value=["sub-q 1"]), \
         patch("deepdive.graph.research") as mock_research, \
         patch("deepdive.graph.synthesize") as mock_synthesize, \
         patch("deepdive.graph.critique") as mock_critique:

        mock_research.return_value = ResearchFinding(
            sub_question="sub-q 1", summary="s",
            sources=[Source(url="http://example.com", title="Ex", snippet="snip")],
        )
        mock_synthesize.side_effect = [
            SynthesisOutput(report="draft 1", citations=[]),
            SynthesisOutput(report="draft 2 (revised)", citations=[]),
        ]
        mock_critique.side_effect = [
            VerificationOutput(claim_checks=[], overall_verified=False, revision_notes="add citations"),
            VerificationOutput(claim_checks=[], overall_verified=True),
        ]

        graph = build_graph()
        result = graph.invoke({"query": "test query", "revision_count": 0})

        assert result["final_report"] == "draft 2 (revised)"
        assert mock_synthesize.call_count == 2
        assert mock_critique.call_count == 2
        # second synthesize call should have received the revision notes
        second_call_kwargs = mock_synthesize.call_args_list[1]
        assert second_call_kwargs.args[2] == "add citations" or second_call_kwargs.kwargs.get("revision_notes") == "add citations"


def test_graph_stops_after_max_revisions_even_if_never_verified():
    with patch("deepdive.graph.plan", return_value=["sub-q 1"]), \
         patch("deepdive.graph.research") as mock_research, \
         patch("deepdive.graph.synthesize") as mock_synthesize, \
         patch("deepdive.graph.critique") as mock_critique:

        mock_research.return_value = ResearchFinding(sub_question="sub-q 1", summary="s", sources=[])
        mock_synthesize.return_value = SynthesisOutput(report="never good enough", citations=[])
        mock_critique.return_value = VerificationOutput(
            claim_checks=[], overall_verified=False, revision_notes="still bad"
        )

        graph = build_graph()
        result = graph.invoke({"query": "test query", "revision_count": 0})

        # settings.max_revisions defaults to 2 -> critic runs exactly twice, then finalizes
        assert mock_critique.call_count == 2
        assert result["final_report"] == "never good enough"
