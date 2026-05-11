"""Tests for src.search and the integration between SearchShell components."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from src.indexer import InvertedIndex
from src.main import SearchShell
from src.search import SearchEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def index() -> InvertedIndex:
    pages = [
        (
            "https://example.com/a",
            "<title>Friends</title><body>Good friends are good. Good times.</body>",
        ),
        (
            "https://example.com/b",
            "<title>Forever</title><body>Friends forever and ever.</body>",
        ),
        (
            "https://example.com/c",
            "<title>Indifference</title>"
            "<body>Indifference is the essence of inhumanity.</body>",
        ),
        (
            "https://example.com/d",
            "<title>Nonsense</title>"
            "<body>This page contains the word nonsense exactly once.</body>",
        ),
    ]
    idx = InvertedIndex()
    idx.build(pages)
    return idx


@pytest.fixture()
def engine(index: InvertedIndex) -> SearchEngine:
    return SearchEngine(index)


# ---------------------------------------------------------------------------
# print_term
# ---------------------------------------------------------------------------
def test_print_term_for_known_word(engine: SearchEngine):
    output = engine.print_term("nonsense")
    assert "nonsense" in output.lower()
    assert "df" in output
    assert "https://example.com/d" in output
    assert "positions" in output


def test_print_term_is_case_insensitive(engine: SearchEngine):
    assert engine.print_term("NONSENSE") == engine.print_term("nonsense")


def test_print_term_for_unknown_word(engine: SearchEngine):
    output = engine.print_term("dragons")
    assert "does not appear" in output


def test_print_term_rejects_empty_input(engine: SearchEngine):
    assert "Usage" in engine.print_term("")
    assert "Usage" in engine.print_term("   ")


def test_print_term_rejects_multi_word_input(engine: SearchEngine):
    output = engine.print_term("good friends")
    assert "exactly one word" in output


# ---------------------------------------------------------------------------
# find – single and multi-word queries
# ---------------------------------------------------------------------------
def test_find_single_word_returns_only_matching_pages(engine: SearchEngine):
    results = engine.find("indifference")
    assert len(results) == 1
    assert results[0].url == "https://example.com/c"


def test_find_multi_word_uses_and_semantics(engine: SearchEngine):
    results = engine.find("good friends")
    urls = [r.url for r in results]
    # Page A has both words; page B only has "friends" -> excluded.
    assert urls == ["https://example.com/a"]


def test_find_returns_empty_for_unknown_term(engine: SearchEngine):
    assert engine.find("dragons") == []


def test_find_returns_empty_for_empty_query(engine: SearchEngine):
    assert engine.find("") == []
    assert engine.find("    ") == []


def test_find_is_case_insensitive(engine: SearchEngine):
    upper = engine.find("GOOD FRIENDS")
    lower = engine.find("good friends")
    assert [r.url for r in upper] == [r.url for r in lower]


def test_find_ranks_results_by_tf_idf(engine: SearchEngine):
    """The page that mentions 'good' more times should rank higher."""
    results = engine.find("good")
    # Page A mentions "good" three times and is the only candidate.
    assert results[0].url == "https://example.com/a"
    # Score must be positive and finite.
    assert results[0].score > 0


def test_find_results_are_sorted_descending_by_score(engine: SearchEngine):
    results = engine.find("friends")
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_find_respects_limit(engine: SearchEngine):
    results = engine.find("friends", limit=1)
    assert len(results) == 1


# ---------------------------------------------------------------------------
# SearchShell – CLI behaviour
# ---------------------------------------------------------------------------
def _shell_with_index(index: InvertedIndex, tmp_path: Path) -> SearchShell:
    shell = SearchShell(index_path=tmp_path / "index.json")
    shell.index = index
    shell.engine = SearchEngine(index)
    return shell


def test_shell_help_lists_all_commands():
    output = SearchShell.cmd_help()
    for command in ("build", "load", "print", "find", "exit"):
        assert command in output


def test_shell_print_without_index_returns_helpful_message(tmp_path):
    shell = SearchShell(index_path=tmp_path / "index.json")
    out = shell.execute("print nonsense")
    assert "No index is loaded" in out


def test_shell_find_without_index_returns_helpful_message(tmp_path):
    shell = SearchShell(index_path=tmp_path / "index.json")
    out = shell.execute("find good")
    assert "No index is loaded" in out


def test_shell_find_multi_word(index, tmp_path):
    shell = _shell_with_index(index, tmp_path)
    out = shell.execute("find good friends")
    assert "https://example.com/a" in out
    assert "https://example.com/b" not in out


def test_shell_find_no_arguments(index, tmp_path):
    shell = _shell_with_index(index, tmp_path)
    out = shell.execute("find")
    assert "Usage" in out


def test_shell_print_no_arguments(index, tmp_path):
    shell = _shell_with_index(index, tmp_path)
    out = shell.execute("print")
    assert "Usage" in out


def test_shell_unknown_command(index, tmp_path):
    shell = _shell_with_index(index, tmp_path)
    out = shell.execute("frobnicate")
    assert "Unknown command" in out


def test_shell_exit_returns_none(index, tmp_path):
    shell = _shell_with_index(index, tmp_path)
    assert shell.execute("exit") is None
    assert shell.execute("quit") is None


def test_shell_load_reads_saved_index(tmp_path, index):
    path = tmp_path / "index.json"
    index.save(path)
    shell = SearchShell(index_path=path)

    out = shell.execute("load")
    assert "Index loaded" in out
    # After loading, find should work.
    find_out = shell.execute("find indifference")
    assert "https://example.com/c" in find_out


def test_shell_load_missing_file(tmp_path):
    shell = SearchShell(index_path=tmp_path / "missing.json")
    out = shell.execute("load")
    assert "No index file" in out


def test_shell_run_processes_stream(index, tmp_path):
    shell = _shell_with_index(index, tmp_path)
    stream = io.StringIO("help\nfind indifference\nexit\n")
    # Should terminate cleanly without raising.
    shell.run(stream=stream)
