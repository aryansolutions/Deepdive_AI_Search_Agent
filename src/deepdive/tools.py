"""Web search tool. Uses Tavily (purpose-built for LLM agents) when an API
key is configured, and falls back to DuckDuckGo (no key required) so the
project runs out of the box with just an OpenAI key.
"""
from typing import List

from .schemas import Source
from .config import settings


def _search_tavily(query: str, max_results: int) -> List[Source]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=settings.tavily_api_key)
    response = client.search(query=query, max_results=max_results)
    results = response.get("results", [])
    return [
        Source(
            url=r.get("url", ""),
            title=r.get("title") or query,
            snippet=(r.get("content") or "")[:500],
        )
        for r in results
    ]


def _search_duckduckgo(query: str, max_results: int) -> List[Source]:
    from ddgs import DDGS

    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    return [
        Source(
            url=r.get("href", ""),
            title=r.get("title") or query,
            snippet=(r.get("body") or "")[:500],
        )
        for r in results
    ]


def web_search(query: str, max_results: int = 4) -> List[Source]:
    """Search the web and return normalized `Source` objects.

    Tries Tavily first if configured (better relevance for agentic search),
    then falls back to DuckDuckGo. Never raises: on total failure it returns
    an empty list, and downstream agents are written to handle that gracefully
    rather than fabricating an answer.
    """
    if settings.tavily_api_key:
        try:
            return _search_tavily(query, max_results)
        except Exception as exc:  # noqa: BLE001 - deliberate broad fallback
            print(f"[deepdive.tools] Tavily search failed ({exc!r}); falling back to DuckDuckGo")

    try:
        return _search_duckduckgo(query, max_results)
    except Exception as exc:  # noqa: BLE001
        print(f"[deepdive.tools] DuckDuckGo search failed ({exc!r}); returning no sources")
        return []
