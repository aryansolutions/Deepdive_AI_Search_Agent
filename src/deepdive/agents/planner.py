"""Planner agent: decomposes a research query into focused sub-questions."""
from ..schemas import SubQuestionList
from ..config import settings

PLANNER_SYSTEM_PROMPT = """You are a meticulous research planner.

Given a research question, break it down into {n} focused, non-overlapping \
sub-questions such that, if each were answered well with sourced evidence, \
together they would let someone write a comprehensive report answering the \
original question. Sub-questions should be concrete and easy to search for \
on the web (avoid vague or overly broad phrasing)."""


def plan(query: str, llm=None) -> list[str]:
    """Return an ordered list of sub-questions for `query`.

    `llm` is injectable for testing; defaults to a real ChatOpenAI client.
    """
    if llm is None:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=settings.openai_model, temperature=0, api_key=settings.openai_api_key)

    structured_llm = llm.with_structured_output(SubQuestionList)
    result: SubQuestionList = structured_llm.invoke(
        [
            ("system", PLANNER_SYSTEM_PROMPT.format(n=settings.max_sub_questions)),
            ("human", query),
        ]
    )
    return result.sub_questions[: settings.max_sub_questions]
