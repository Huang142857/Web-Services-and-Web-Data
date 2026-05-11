"""Tests for src.crawler."""

from __future__ import annotations

import time
from typing import Dict
from unittest.mock import MagicMock

import pytest
import requests

from src.crawler import Crawler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_response(text: str, status_code: int = 200, content_type: str = "text/html"):
    response = MagicMock(spec=requests.Response)
    response.text = text
    response.status_code = status_code
    response.headers = {"Content-Type": content_type}
    return response


class FakeSession:
    """Deterministic stand-in for ``requests.Session``."""

    def __init__(self, pages: Dict[str, MagicMock]):
        self.pages = pages
        self.headers: Dict[str, str] = {}
        self.calls = []

    def get(self, url, timeout=None):  # noqa: D401 - mimic requests API
        self.calls.append(url)
        if url in self.pages:
            return self.pages[url]
        # Default to 404 for unknown URLs.
        response = MagicMock(spec=requests.Response)
        response.text = ""
        response.status_code = 404
        response.headers = {"Content-Type": "text/html"}
        return response


# ---------------------------------------------------------------------------
# Configuration / construction
# ---------------------------------------------------------------------------
def test_constructor_rejects_short_politeness_window():
    """The 6-second politeness window is a coursework requirement."""
    with pytest.raises(ValueError):
        Crawler(politeness_seconds=1.0)


def test_constructor_accepts_six_seconds():
    crawler = Crawler(politeness_seconds=6.0, session=FakeSession({}))
    assert crawler.politeness_seconds == 6.0
    assert "User-Agent" in crawler.session.headers


# ---------------------------------------------------------------------------
# Link extraction & domain filtering
# ---------------------------------------------------------------------------
def test_extract_links_filters_external_and_login(tmp_path):
    crawler = Crawler(session=FakeSession({}))
    html = """
    <a href="/page/2/">Next</a>
    <a href="https://other.example/foo">External</a>
    <a href="/login">Login</a>
    <a href="https://quotes.toscrape.com/tag/inspirational/">Tag</a>
    <a href="mailto:test@example.com">Email</a>
    """
    links = list(crawler._extract_links("https://quotes.toscrape.com/", html))
    assert "https://quotes.toscrape.com/page/2/" in links
    assert "https://quotes.toscrape.com/tag/inspirational/" in links
    assert all("other.example" not in link for link in links)
    assert all("/login" not in link for link in links)
    assert all(not link.startswith("mailto:") for link in links)


def test_normalise_strips_fragment():
    assert (
        Crawler._normalise("https://quotes.toscrape.com/page/2/#top")
        == "https://quotes.toscrape.com/page/2/"
    )


# ---------------------------------------------------------------------------
# Crawling behaviour
# ---------------------------------------------------------------------------
def test_crawl_visits_linked_pages_and_dedupes():
    pages = {
        "https://quotes.toscrape.com/": _make_response(
            '<a href="/page/2/">2</a><a href="/">Home</a>'
        ),
        "https://quotes.toscrape.com/page/2/": _make_response(
            '<a href="/">Home</a>'
        ),
    }
    session = FakeSession(pages)
    crawler = Crawler(politeness_seconds=6.0, session=session)
    crawler._wait_for_politeness = lambda: None  # type: ignore[assignment]

    results = crawler.crawl()
    urls = [url for url, _ in results]
    assert urls == [
        "https://quotes.toscrape.com/",
        "https://quotes.toscrape.com/page/2/",
    ]
    # The home page must have been requested only once even though it was
    # linked back to.
    assert session.calls.count("https://quotes.toscrape.com/") == 1


def test_crawl_skips_non_html_responses():
    pages = {
        "https://quotes.toscrape.com/": _make_response(
            'image', content_type="image/png"
        ),
    }
    crawler = Crawler(session=FakeSession(pages))
    crawler._wait_for_politeness = lambda: None  # type: ignore[assignment]
    assert crawler.crawl() == []


def test_crawl_skips_failed_responses():
    pages = {
        "https://quotes.toscrape.com/": _make_response("oops", status_code=500),
    }
    crawler = Crawler(session=FakeSession(pages))
    crawler._wait_for_politeness = lambda: None  # type: ignore[assignment]
    assert crawler.crawl() == []


def test_crawl_recovers_from_request_exceptions():
    class BoomSession(FakeSession):
        def get(self, url, timeout=None):
            raise requests.ConnectionError("boom")

    crawler = Crawler(session=BoomSession({}))
    crawler._wait_for_politeness = lambda: None  # type: ignore[assignment]
    assert crawler.crawl() == []


def test_crawl_respects_max_pages():
    home = _make_response(
        '<a href="/a">a</a><a href="/b">b</a><a href="/c">c</a>'
    )
    leaf = _make_response("<p>leaf</p>")
    pages = {
        "https://quotes.toscrape.com/": home,
        "https://quotes.toscrape.com/a": leaf,
        "https://quotes.toscrape.com/b": leaf,
        "https://quotes.toscrape.com/c": leaf,
    }
    crawler = Crawler(session=FakeSession(pages), max_pages=2)
    crawler._wait_for_politeness = lambda: None  # type: ignore[assignment]
    results = crawler.crawl()
    assert len(results) == 2


# ---------------------------------------------------------------------------
# Politeness window
# ---------------------------------------------------------------------------
def test_politeness_window_sleeps_between_requests(monkeypatch):
    pages = {
        "https://quotes.toscrape.com/": _make_response(
            '<a href="/page/2/">2</a>'
        ),
        "https://quotes.toscrape.com/page/2/": _make_response("<p>2</p>"),
    }
    crawler = Crawler(politeness_seconds=6.0, session=FakeSession(pages))

    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda secs: sleeps.append(secs))

    # Pretend the previous request happened "just now" so we are forced to wait.
    fake_now = [1000.0]

    def fake_monotonic():
        return fake_now[0]

    monkeypatch.setattr(time, "monotonic", fake_monotonic)

    # First request: no wait (no previous request yet).
    crawler._fetch("https://quotes.toscrape.com/")
    # Advance time by only 1 second; second fetch must sleep ~5 seconds.
    fake_now[0] += 1.0
    crawler._fetch("https://quotes.toscrape.com/page/2/")

    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(5.0, rel=1e-3)
