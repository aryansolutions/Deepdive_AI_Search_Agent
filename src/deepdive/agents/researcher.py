"""Researcher agent: answers one sub-question using live web search,
grounded strictly in the retrieved sources.
"""
from ..schemas import ResearchFinding
from ..tools import web_search
from ..config import settings

RESEARCHER_SYSTEM_PROMPT = """You are a careful research analyst.

You are given a sub-question and a numbered list of web sources (title, url, \
snippet). Write a concise, factual summary (3-6 sentences) that answers the \
sub-question using ONLY information present in the provided sources. Do not \
add outside knowledge or invent facts. If the sources do not adequately \
answer the sub-question, say so plainly instead of guessing."""


def research(sub_question: str, llm=None, search_fn=None) -> ResearchFinding:
    """Search the web for `sub_question` and summarize the findings.

    `llm` and `search_fn` are injectable for testing.
    """
    search_fn = search_fn or web_search
    sources = search_fn(sub_question, max_results=settings.max_sources_per_question)

    if not sources:
        return ResearchFinding(
            sub_question=sub_question,
            summary="No sources were found for this sub-question.",
            sources=[],
        )

    if llm is None:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=settings.openai_model, temperature=0, api_key=settings.openai_api_key)

    context = "\n\n".join(f"[{i + 1}] {s.title}\n{s.url}\n{s.snippet}" for i, s in enumerate(sources))
    response = llm.invoke(
        [
            ("system", RESEARCHER_SYSTEM_PROMPT),
            ("human", f"Sub-question: {sub_question}\n\nSources:\n{context}"),
        ]
    )
    summary = response.content if hasattr(response, "content") else str(response)
    return ResearchFinding(sub_question=sub_question, summary=summary, sources=sources)
