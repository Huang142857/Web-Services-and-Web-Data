"""
crawler.py
----------
A polite web crawler for https://quotes.toscrape.com/.

Key features:
    * Observes a politeness window of at least 6 seconds between requests.
    * Stays within the target domain (no external links).
    * Robust to network errors and non-HTML responses.
    * Returns a list of (url, html_text) tuples for downstream indexing.

Author: Coursework 2 - Search Engine Tool
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Iterable, List, Optional, Set, Tuple
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class Crawler:
    """A polite breadth-first crawler restricted to a single host."""

    DEFAULT_USER_AGENT = (
        "COMP3011-SearchEngineBot/1.0 "
        "(Educational coursework crawler; respects 6s politeness window)"
    )

    def __init__(
        self,
        seed_url: str = "https://quotes.toscrape.com/",
        politeness_seconds: float = 6.0,
        request_timeout: float = 15.0,
        max_pages: Optional[int] = None,
        user_agent: Optional[str] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        if politeness_seconds < 6.0:
            raise ValueError(
                "politeness_seconds must be at least 6 seconds "
                "(coursework requirement)."
            )
        self.seed_url = seed_url
        self.politeness_seconds = politeness_seconds
        self.request_timeout = request_timeout
        self.max_pages = max_pages
        self.user_agent = user_agent or self.DEFAULT_USER_AGENT

        # Allow dependency injection of a session for testing.
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})

        self._allowed_host = urlparse(seed_url).netloc
        self._last_request_time: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def crawl(self) -> List[Tuple[str, str]]:
        """Crawl the website starting from ``seed_url``.

        Returns:
            List of (url, html) tuples for every successfully-fetched page.
        """
        visited: Set[str] = set()
        queue: deque[str] = deque([self._normalise(self.seed_url)])
        results: List[Tuple[str, str]] = []

        while queue:
            if self.max_pages is not None and len(results) >= self.max_pages:
                logger.info("Reached max_pages limit (%s)", self.max_pages)
                break

            url = queue.popleft()
            if url in visited:
                continue
            visited.add(url)

            html = self._fetch(url)
            if html is None:
                continue

            results.append((url, html))
            logger.info("Crawled (%d) %s", len(results), url)

            for link in self._extract_links(url, html):
                if link not in visited:
                    queue.append(link)

        logger.info("Crawl finished. %d pages fetched.", len(results))
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _wait_for_politeness(self) -> None:
        """Block until the politeness window has elapsed."""
        elapsed = time.monotonic() - self._last_request_time
        remaining = self.politeness_seconds - elapsed
        if remaining > 0 and self._last_request_time > 0:
            logger.debug("Sleeping %.2fs to respect politeness window", remaining)
            time.sleep(remaining)

    def _fetch(self, url: str) -> Optional[str]:
        """Fetch a single URL respecting the politeness window."""
        self._wait_for_politeness()
        try:
            response = self.session.get(url, timeout=self.request_timeout)
            self._last_request_time = time.monotonic()
        except requests.RequestException as exc:
            logger.warning("Request failed for %s: %s", url, exc)
            self._last_request_time = time.monotonic()
            return None

        if response.status_code != 200:
            logger.warning("Non-200 status %s for %s", response.status_code, url)
            return None

        content_type = response.headers.get("Content-Type", "")
        if "html" not in content_type.lower():
            logger.debug("Skipping non-HTML resource (%s) %s", content_type, url)
            return None

        return response.text

    def _extract_links(self, base_url: str, html: str) -> Iterable[str]:
        """Yield in-domain links found in ``html``."""
        soup = BeautifulSoup(html, "html.parser")
        for anchor in soup.find_all("a", href=True):
            absolute = urljoin(base_url, anchor["href"])
            absolute = self._normalise(absolute)
            if absolute and self._is_allowed(absolute):
                yield absolute

    def _is_allowed(self, url: str) -> bool:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False
        if parsed.netloc != self._allowed_host:
            return False
        # Skip the login page – it's a form, not crawlable content of interest.
        if parsed.path.startswith("/login"):
            return False
        return True

    @staticmethod
    def _normalise(url: str) -> str:
        """Strip URL fragments and trailing whitespace."""
        if not url:
            return ""
        cleaned, _ = urldefrag(url.strip())
        return cleaned
