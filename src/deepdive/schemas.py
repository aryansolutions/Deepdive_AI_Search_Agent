"""Pydantic schemas shared across agents. These double as structured-output
contracts enforced via OpenAI function/tool calling (langchain's
`with_structured_output`), so agent outputs are always well-typed JSON,
never free text we have to hope is parseable.
"""
from typing import List, Optional
from pydantic import BaseModel, Field


class SubQuestionList(BaseModel):
    sub_questions: List[str] = Field(
        ...,
        description="3-5 focused, non-overlapping sub-questions that together "
        "fully answer the main research query.",
    )


class Source(BaseModel):
    url: str
    title: str
    snippet: str


class ResearchFinding(BaseModel):
    sub_question: str
    summary: str
    sources: List[Source] = Field(default_factory=list)


class Citation(BaseModel):
    claim: str = Field(..., description="The specific claim being cited.")
    source_url: str


class SynthesisOutput(BaseModel):
    report: str = Field(
        ...,
        description="Full research report in markdown, with inline citation "
        "markers like [1], [2] referencing the numbered source list.",
    )
    citations: List[Citation] = Field(default_factory=list)


class ClaimCheck(BaseModel):
    claim: str
    supported: bool
    reason: str


class VerificationOutput(BaseModel):
    claim_checks: List[ClaimCheck] = Field(default_factory=list)
    overall_verified: bool
    revision_notes: Optional[str] = Field(
        default=None,
        description="If overall_verified is False, concise notes on what to "
        "fix in the next draft.",
    )
