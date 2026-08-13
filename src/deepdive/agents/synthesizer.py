"""Synthesizer agent: merges all research findings into one cited report."""
from typing import List, Optional

from ..schemas import SynthesisOutput, ResearchFinding
from ..config import settings

SYNTH_SYSTEM_PROMPT = """You are a research report writer.

Given a research question and a set of findings (each with a summary and \
numbered sources), write a well-organized markdown report that directly \
answers the question. Use inline citation markers like [1], [2] that refer \
to the numbered source list you are given. Every non-obvious factual claim \
must carry a citation. Do not fabricate sources or claims beyond what the \
findings support. Also return a `citations` list mapping each key claim to \
the exact source URL that supports it."""


def _build_numbered_sources(findings: List[ResearchFinding]) -> tuple[str, str]:
    """Return (findings_text, numbered_sources_text) for the prompt."""
    findings_text = []
    numbered_sources = []
    counter = 1
    for f in findings:
        findings_text.append(f"Sub-question: {f.sub_question}\nSummary: {f.summary}")
        for s in f.sources:
            numbered_sources.append(f"[{counter}] {s.title} - {s.url}")
            counter += 1
    return "\n\n".join(findings_text), "\n".join(numbered_sources)


def synthesize(
    query: str,
    findings: List[ResearchFinding],
    revision_notes: Optional[str] = None,
    llm=None,
) -> SynthesisOutput:
    findings_text, numbered_sources = _build_numbered_sources(findings)

    prompt = f"Research question: {query}\n\nFindings:\n{findings_text}"
    prompt += f"\n\nAvailable sources:\n{numbered_sources}"
    if revision_notes:
        prompt += f"\n\nA previous draft had issues flagged by a fact-checker. Revise to address:\n{revision_notes}"

    if llm is None:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=settings.openai_model, temperature=0.2, api_key=settings.openai_api_key)

    structured_llm = llm.with_structured_output(SynthesisOutput)
    return structured_llm.invoke(
        [
            ("system", SYNTH_SYSTEM_PROMPT),
            ("human", prompt),
        ]
    )
