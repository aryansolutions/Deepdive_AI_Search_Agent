"""Critic agent: fact-checks the synthesized report against the actual
retrieved sources and decides whether it needs another revision pass.
This is the piece that turns 'agent writes a report' into a system with a
real quality gate, and it's the part most demo projects skip.
"""
from ..schemas import VerificationOutput, SynthesisOutput
from ..config import settings

CRITIC_SYSTEM_PROMPT = """You are a strict fact-checking critic.

Given a research report (with inline citation markers) and the raw source \
material it was built from, extract the key factual claims from the report \
and check whether each is genuinely supported by the cited sources. A claim \
is only 'supported' if the source text plausibly backs it up - do not give \
credit for claims that merely sound plausible. Set overall_verified to true \
only if there are no meaningfully unsupported claims. If overall_verified is \
false, write concise, actionable revision_notes explaining exactly what to \
fix or remove."""


def critique(synthesis: SynthesisOutput, sources_context: str, llm=None) -> VerificationOutput:
    if llm is None:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=settings.openai_model, temperature=0, api_key=settings.openai_api_key)

    structured_llm = llm.with_structured_output(VerificationOutput)
    prompt = f"Report:\n{synthesis.report}\n\nCited source material:\n{sources_context}"
    return structured_llm.invoke(
        [
            ("system", CRITIC_SYSTEM_PROMPT),
            ("human", prompt),
        ]
    )
