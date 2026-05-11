"""Tests for src.indexer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.indexer import InvertedIndex, extract_visible_text, tokenise


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------
def test_tokenise_lowercases_words():
    assert tokenise("Hello WORLD") == ["hello", "world"]


def test_tokenise_keeps_contractions_together():
    assert tokenise("don't stop") == ["don't", "stop"]


def test_tokenise_splits_punctuation():
    assert tokenise("Hello, world! It's 2026.") == [
        "hello",
        "world",
        "it's",
        "2026",
    ]


def test_tokenise_returns_empty_for_empty_text():
    assert tokenise("") == []
    assert tokenise(None) == []  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# HTML extraction
# ---------------------------------------------------------------------------
def test_extract_visible_text_strips_scripts_and_styles():
    html = """
    <html>
        <head>
            <title>My Page</title>
            <style>body { color: red; }</style>
        </head>
        <body>
            <script>alert('hi');</script>
            <p>Hello world</p>
        </body>
    </html>
    """
    title, body = extract_visible_text(html)
    assert title == "My Page"
    assert "alert" not in body
    assert "color: red" not in body
    assert "Hello world" in body


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------
def _build_basic_index() -> InvertedIndex:
    pages = [
        (
            "https://example.com/a",
            "<title>Page A</title><body>Good friends are good.</body>",
        ),
        (
            "https://example.com/b",
            "<title>Page B</title><body>Friends forever.</body>",
        ),
        (
            "https://example.com/c",
            "<title>Quote</title><body>Indifference is the worst.</body>",
        ),
    ]
    index = InvertedIndex()
    index.build(pages)
    return index


def test_index_records_term_frequency_and_positions():
    index = _build_basic_index()
    posting = index.get_postings("good")
    assert posting is not None
    # Only page A contains "good".
    assert posting["df"] == 1
    doc_ids = list(posting["documents"].keys())
    assert len(doc_ids) == 1
    stats = posting["documents"][doc_ids[0]]
    assert stats["tf"] == 2
    assert len(stats["positions"]) == 2
    assert stats["positions"] == sorted(stats["positions"])


def test_index_is_case_insensitive_for_lookup():
    index = _build_basic_index()
    assert index.get_postings("GOOD") is not None
    assert index.get_postings("Good") is index.get_postings("good")


def test_index_document_frequency_for_shared_term():
    index = _build_basic_index()
    posting = index.get_postings("friends")
    assert posting is not None
    assert posting["df"] == 2  # appears in pages A and B


def test_unknown_term_returns_none():
    index = _build_basic_index()
    assert index.get_postings("dragon") is None


def test_document_metadata_contains_url_and_title():
    index = _build_basic_index()
    assert index.num_documents() == 3
    titles = {meta["title"] for meta in index.documents.values()}
    assert {"Page A", "Page B", "Quote"} <= titles
    urls = {meta["url"] for meta in index.documents.values()}
    assert urls == {
        "https://example.com/a",
        "https://example.com/b",
        "https://example.com/c",
    }


def test_document_length_matches_total_token_count():
    index = _build_basic_index()
    for doc_id, meta in index.documents.items():
        total_tokens_for_doc = 0
        for posting in index.postings.values():
            stats = posting["documents"].get(doc_id)
            if stats is not None:
                total_tokens_for_doc += stats["tf"]
        assert meta["length"] == total_tokens_for_doc


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def test_save_and_load_round_trip(tmp_path: Path):
    index = _build_basic_index()
    target = tmp_path / "nested" / "index.json"

    index.save(target)
    assert target.exists()

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert "postings" in payload and "documents" in payload

    reloaded = InvertedIndex.load(target)
    assert reloaded.num_documents() == index.num_documents()
    assert reloaded.num_terms() == index.num_terms()
    assert reloaded.get_postings("friends") == index.get_postings("friends")


def test_load_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        InvertedIndex.load(tmp_path / "does-not-exist.json")
