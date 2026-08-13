"""LangGraph orchestration: wires the four agents into a graph.

Flow:
    planner --(fan-out via Send)--> researcher (one call per sub-question, run
    in parallel) --(fan-in)--> synthesizer -> critic -> either finalize, or
    loop back to synthesizer with revision notes (bounded by max_revisions).
"""
import operator
from typing import Annotated, List, Optional, TypedDict

from langgraph.graph import StateGraph, END
from langgraph.types import Send

from .agents.planner import plan
from .agents.researcher import research
from .agents.synthesizer import synthesize
from .agents.critic import critique
from .schemas import ResearchFinding, SynthesisOutput, VerificationOutput
from .config import settings


class ResearchState(TypedDict, total=False):
    query: str
    sub_questions: List[str]
    # `operator.add` lets multiple parallel researcher branches each append
    # their single finding without clobbering each other's writes.
    findings: Annotated[List[ResearchFinding], operator.add]
    synthesis: Optional[SynthesisOutput]
    verification: Optional[VerificationOutput]
    revision_count: int
    final_report: Optional[str]


class ResearcherInput(TypedDict):
    sub_question: str


def planner_node(state: ResearchState) -> dict:
    sub_questions = plan(state["query"])
    return {"sub_questions": sub_questions, "findings": []}


def researcher_node(state: ResearcherInput) -> dict:
    finding = research(state["sub_question"])
    return {"findings": [finding]}


def route_to_researchers(state: ResearchState):
    return [Send("researcher", {"sub_question": q}) for q in state["sub_questions"]]


def synthesizer_node(state: ResearchState) -> dict:
    verification = state.get("verification")
    revision_notes = verification.revision_notes if verification else None
    synthesis = synthesize(state["query"], state["findings"], revision_notes)
    return {"synthesis": synthesis}


def critic_node(state: ResearchState) -> dict:
    sources_context = "\n".join(
        f"{s.url}: {s.snippet}" for f in state["findings"] for s in f.sources
    )
    verification = critique(state["synthesis"], sources_context)
    return {
        "verification": verification,
        "revision_count": state.get("revision_count", 0) + 1,
    }


def route_after_critic(state: ResearchState) -> str:
    verified = state["verification"].overall_verified
    revisions_used_up = state.get("revision_count", 0) >= settings.max_revisions
    if verified or revisions_used_up:
        return "finalize"
    return "revise"


def finalize_node(state: ResearchState) -> dict:
    return {"final_report": state["synthesis"].report}


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("planner")
    graph.add_conditional_edges("planner", route_to_researchers, ["researcher"])
    graph.add_edge("researcher", "synthesizer")
    graph.add_edge("synthesizer", "critic")
    graph.add_conditional_edges(
        "critic", route_after_critic, {"finalize": "finalize", "revise": "synthesizer"}
    )
    graph.add_edge("finalize", END)

    return graph.compile()
