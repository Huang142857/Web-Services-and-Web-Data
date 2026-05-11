"""
indexer.py
----------
Builds, persists and reloads an inverted index from crawled HTML pages.

Inverted index data model
-------------------------
The index is a JSON-serialisable dictionary of the following shape::

    {
        "documents": {
            "<doc_id>": {
                "url": "<page url>",
                "title": "<page <title> text>",
                "length": <total token count>
            },
            ...
        },
        "postings": {
            "<token>": {
                "df": <document frequency>,
                "documents": {
                    "<doc_id>": {
                        "tf": <term frequency in this doc>,
                        "positions": [<int>, <int>, ...]
                    },
                    ...
                }
            },
            ...
        }
    }

Searches are case-insensitive: tokens are lower-cased before insertion.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# A simple Unicode-aware word tokeniser.
# It captures runs of letters/digits, allowing apostrophes inside words
# (so contractions like "don't" stay together).
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*", re.UNICODE)


def tokenise(text: str) -> List[str]:
    """Split *text* into lower-cased word tokens."""
    if not text:
        return []
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def extract_visible_text(html: str) -> Tuple[str, str]:
    """Return ``(title, body_text)`` extracted from *html*.

    Script, style and template tags are stripped so they do not pollute the
    index.
    """
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    title_tag = soup.find("title")
    title = title_tag.get_text(" ", strip=True) if title_tag else ""
    body = soup.get_text(" ", strip=True)
    return title, body


class InvertedIndex:
    """An in-memory inverted index with disk persistence."""

    def __init__(self) -> None:
        self.documents: Dict[str, Dict] = {}
        self.postings: Dict[str, Dict] = {}
        self._next_doc_id = 0

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def add_document(self, url: str, html: str) -> str:
        """Tokenise *html* and add it to the index.

        Returns the doc_id assigned to this page.
        """
        title, body = extract_visible_text(html)
        # Title tokens are indexed *and* receive position numbers continuing
        # into the body, so phrase queries spanning title+body still work.
        tokens = tokenise(title) + tokenise(body)

        doc_id = str(self._next_doc_id)
        self._next_doc_id += 1
        self.documents[doc_id] = {
            "url": url,
            "title": title,
            "length": len(tokens),
        }

        for position, token in enumerate(tokens):
            posting = self.postings.setdefault(
                token, {"df": 0, "documents": {}}
            )
            doc_postings = posting["documents"]
            if doc_id not in doc_postings:
                doc_postings[doc_id] = {"tf": 0, "positions": []}
                posting["df"] += 1
            doc_postings[doc_id]["tf"] += 1
            doc_postings[doc_id]["positions"].append(position)

        logger.debug(
            "Indexed doc_id=%s url=%s tokens=%d unique=%d",
            doc_id,
            url,
            len(tokens),
            len({t for t in tokens}),
        )
        return doc_id

    def build(self, pages: Iterable[Tuple[str, str]]) -> None:
        """Index a stream of ``(url, html)`` pages."""
        count = 0
        for url, html in pages:
            self.add_document(url, html)
            count += 1
        logger.info(
            "Index built. documents=%d unique_terms=%d",
            count,
            len(self.postings),
        )

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------
    def get_postings(self, term: str) -> Optional[Dict]:
        """Return the postings dict for *term* (case-insensitive) or None."""
        return self.postings.get(term.lower())

    def num_documents(self) -> int:
        return len(self.documents)

    def num_terms(self) -> int:
        return len(self.postings)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Serialise the index to *path* as UTF-8 JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "documents": self.documents,
            "postings": self.postings,
            "next_doc_id": self._next_doc_id,
        }
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        logger.info("Index saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        """Load an index previously written by :meth:`save`."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"No index file found at {path}. Run 'build' first."
            )
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        index = cls()
        index.documents = payload.get("documents", {})
        index.postings = payload.get("postings", {})
        index._next_doc_id = payload.get(
            "next_doc_id", len(index.documents)
        )
        logger.info(
            "Index loaded from %s (documents=%d, terms=%d)",
            path,
            index.num_documents(),
            index.num_terms(),
        )
        return index
