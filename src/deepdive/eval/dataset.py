"""A small labeled evaluation set for DeepDive.

Each item is a research question plus `expected_keywords`: terms a
reasonable, well-researched answer should mention. This is a coarse but
honest and fully automatable proxy for topical coverage - it will not catch
everything (a report can mention a keyword out of context), which is exactly
why it's paired with the citation-validity check in `run_eval.py` rather than
used alone.
"""
from typing import TypedDict, List


class EvalItem(TypedDict):
    question: str
    expected_keywords: List[str]


EVAL_SET: List[EvalItem] = [
    {
        "question": "What are the main differences between REST and GraphQL APIs?",
        "expected_keywords": ["over-fetching", "endpoint", "schema", "query"],
    },
    {
        "question": "How does retrieval-augmented generation (RAG) reduce hallucination in LLMs?",
        "expected_keywords": ["retrieval", "context", "embedding", "grounding"],
    },
    {
        "question": "What caused the 2008 global financial crisis?",
        "expected_keywords": ["subprime", "mortgage", "housing", "banks"],
    },
    {
        "question": "What are the health benefits and risks of intermittent fasting?",
        "expected_keywords": ["insulin", "metabolism", "weight", "eating window"],
    },
    {
        "question": "How does the LangGraph framework handle parallel agent execution?",
        "expected_keywords": ["state", "graph", "node", "parallel"],
    },
    {
        "question": "What is the current scientific consensus on the health effects of microplastics?",
        "expected_keywords": ["microplastic", "exposure", "research", "health"],
    },
]
