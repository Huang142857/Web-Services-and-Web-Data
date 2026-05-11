"""
main.py
-------
Command-line shell for the search engine tool.

Supported commands:
    > build               crawl the website and write the index file
    > load                load a previously-built index from disk
    > print <word>        show the inverted-index entry for a word
    > find <words...>     list pages containing all the given words
    > help                show command help
    > exit / quit         leave the shell

Run with ``python -m src.main`` from the repository root, or
``python src/main.py`` (a ``sys.path`` shim is provided for the latter).
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from pathlib import Path
from typing import List, Optional

# Allow ``python src/main.py`` (no package context) to still resolve siblings.
if __package__ in (None, ""):  # pragma: no cover - import shim
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.crawler import Crawler  # type: ignore
    from src.indexer import InvertedIndex  # type: ignore
    from src.search import SearchEngine  # type: ignore
else:
    from .crawler import Crawler
    from .indexer import InvertedIndex
    from .search import SearchEngine


DEFAULT_SEED_URL = "https://quotes.toscrape.com/"
DEFAULT_INDEX_PATH = Path("data") / "index.json"


class SearchShell:
    """Interactive shell tying the crawler, indexer and search together."""

    def __init__(
        self,
        seed_url: str = DEFAULT_SEED_URL,
        index_path: Path = DEFAULT_INDEX_PATH,
        max_pages: Optional[int] = None,
        politeness_seconds: float = 6.0,
    ) -> None:
        self.seed_url = seed_url
        self.index_path = Path(index_path)
        self.max_pages = max_pages
        self.politeness_seconds = politeness_seconds

        self.index: Optional[InvertedIndex] = None
        self.engine: Optional[SearchEngine] = None

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def cmd_build(self) -> str:
        crawler = Crawler(
            seed_url=self.seed_url,
            politeness_seconds=self.politeness_seconds,
            max_pages=self.max_pages,
        )
        pages = crawler.crawl()
        if not pages:
            return "No pages were crawled. Index was NOT updated."

        index = InvertedIndex()
        index.build(pages)
        index.save(self.index_path)

        self.index = index
        self.engine = SearchEngine(index)
        return (
            f"Build complete: crawled {len(pages)} page(s), "
            f"{index.num_terms()} unique term(s). "
            f"Index saved to {self.index_path}."
        )

    def cmd_load(self) -> str:
        try:
            index = InvertedIndex.load(self.index_path)
        except FileNotFoundError as exc:
            return str(exc)
        self.index = index
        self.engine = SearchEngine(index)
        return (
            f"Index loaded from {self.index_path} "
            f"(documents={index.num_documents()}, terms={index.num_terms()})."
        )

    def cmd_print(self, args: List[str]) -> str:
        if not self._require_engine():
            return self._no_index_message()
        if len(args) != 1:
            return "Usage: print <word>"
        assert self.engine is not None  # for type-checkers
        return self.engine.print_term(args[0])

    def cmd_find(self, args: List[str]) -> str:
        if not self._require_engine():
            return self._no_index_message()
        if not args:
            return "Usage: find <word> [<word> ...]"
        assert self.engine is not None
        query = " ".join(args)
        results = self.engine.find(query)
        return self.engine.format_find_results(query, results)

    @staticmethod
    def cmd_help() -> str:
        return (
            "Available commands:\n"
            "  build               crawl the site and create the index\n"
            "  load                load the index from disk\n"
            "  print <word>        show the inverted-index entry for a word\n"
            "  find <words...>     list pages containing all the given words\n"
            "  help                show this message\n"
            "  exit | quit         leave the shell"
        )

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def execute(self, line: str) -> Optional[str]:
        """Run a single command line. Returns ``None`` to signal exit."""
        line = line.strip()
        if not line:
            return ""
        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            return f"Could not parse command: {exc}"

        command, *args = tokens
        command = command.lower()

        if command in {"exit", "quit"}:
            return None
        if command == "help":
            return self.cmd_help()
        if command == "build":
            if args:
                return "The 'build' command takes no arguments."
            return self.cmd_build()
        if command == "load":
            if args:
                return "The 'load' command takes no arguments."
            return self.cmd_load()
        if command == "print":
            return self.cmd_print(args)
        if command == "find":
            return self.cmd_find(args)
        return f"Unknown command: {command!r}. Type 'help' for options."

    def run(self, stream=None) -> None:
        """Start the REPL. ``stream`` is mainly for testing."""
        stream = stream or sys.stdin
        is_tty = stream.isatty() if hasattr(stream, "isatty") else False
        if is_tty:
            print(
                "Search Engine Tool – type 'help' for commands, "
                "'exit' to quit."
            )
        while True:
            if is_tty:
                try:
                    line = input("> ")
                except EOFError:
                    print()
                    break
                except KeyboardInterrupt:
                    print("\n(use 'exit' to quit)")
                    continue
            else:
                line = stream.readline()
                if not line:
                    break
                line = line.rstrip("\n")
                if line:
                    print(f"> {line}")

            output = self.execute(line)
            if output is None:
                if is_tty:
                    print("Goodbye.")
                break
            if output:
                print(output)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _require_engine(self) -> bool:
        return self.engine is not None

    def _no_index_message(self) -> str:
        return (
            "No index is loaded. Run 'build' first, "
            "or 'load' if an index file already exists."
        )


def _parse_cli_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive search engine for quotes.toscrape.com"
    )
    parser.add_argument(
        "--seed-url",
        default=DEFAULT_SEED_URL,
        help="URL where crawling starts (default: %(default)s).",
    )
    parser.add_argument(
        "--index-path",
        default=str(DEFAULT_INDEX_PATH),
        help="Where to store/load the index (default: %(default)s).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional cap on the number of crawled pages (debug/testing).",
    )
    parser.add_argument(
        "--politeness-seconds",
        type=float,
        default=6.0,
        help="Politeness window between requests (>= 6.0).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Verbosity (default: %(default)s).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_cli_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    shell = SearchShell(
        seed_url=args.seed_url,
        index_path=Path(args.index_path),
        max_pages=args.max_pages,
        politeness_seconds=args.politeness_seconds,
    )
    shell.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
