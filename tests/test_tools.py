from unittest.mock import patch, MagicMock

from deepdive.tools import web_search
from deepdive.schemas import Source


def test_web_search_uses_duckduckgo_when_no_tavily_key(monkeypatch):
    monkeypatch.setattr("deepdive.tools.settings.tavily_api_key", "")
    fake_results = [{"href": "http://a.com", "title": "A", "body": "snippet a"}]
    with patch("deepdive.tools._search_duckduckgo") as mock_ddg:
        mock_ddg.return_value = [Source(url="http://a.com", title="A", snippet="snippet a")]
        results = web_search("test query", max_results=2)
        mock_ddg.assert_called_once_with("test query", 2)
        assert results[0].url == "http://a.com"


def test_web_search_falls_back_on_tavily_failure(monkeypatch):
    monkeypatch.setattr("deepdive.tools.settings.tavily_api_key", "fake-key")
    with patch("deepdive.tools._search_tavily", side_effect=RuntimeError("boom")), \
         patch("deepdive.tools._search_duckduckgo") as mock_ddg:
        mock_ddg.return_value = [Source(url="http://b.com", title="B", snippet="snippet b")]
        results = web_search("test query")
        assert results[0].url == "http://b.com"


def test_web_search_returns_empty_list_on_total_failure(monkeypatch):
    monkeypatch.setattr("deepdive.tools.settings.tavily_api_key", "")
    with patch("deepdive.tools._search_duckduckgo", side_effect=RuntimeError("down")):
        results = web_search("test query")
        assert results == []
