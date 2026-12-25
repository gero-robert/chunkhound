"""Research command argument parser for ChunkHound CLI."""

import argparse
from pathlib import Path
from typing import Any, cast

from .common_arguments import (
    PATH_FILTER_HELP,
    add_common_arguments,
    add_config_arguments,
    add_git_diff_arguments,
    nonempty_path_filter,
)
from .doc_metadata import add_documented_argument, set_command_docs


def add_research_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add research command subparser to the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser

    Returns:
        The configured research subparser
    """
    research_parser = subparsers.add_parser(
        "research",
        help="Perform deep code research",
        description=(
            "Answer complex questions about codebase architecture and patterns. "
            "Synthesis budgets scale automatically based on repository size."
        ),
    )
    set_command_docs(
        research_parser,
        examples=(
            'chunkhound research "How does the auth system work?"',
            'chunkhound research "How are database migrations handled?" '
            "--path-filter src/db/",
            'chunkhound research "Summarize behavior changes for reviewers" '
            "--commit-range main..HEAD",
            'chunkhound research "What changed in billing since v2.4?" '
            "--commit-range v2.4..HEAD",
            'chunkhound research "How does auth work?" --scope all',
            'chunkhound research "How does auth work?" --scope group --group search',
            'chunkhound research "How does auth work?" '
            "--scope repos --repos chunkhound",
            'chunkhound research "How does auth work?" --expand',
        ),
        notes=(
            "`research` needs an embedding provider for reranking and an LLM provider "
            "for the answer. The configuration page explains how to set them up.",
            "`.chunkhound-workspace.json` follows the global config locations "
            "and lists repositories and optional `groups`. A file of the same "
            "name in the project directory adds groups. A `repos` key there is "
            "an error while the central file exists, and a groups-only project "
            "file is an error when no central file exists. `--scope group "
            "--group NAME` researches one group. Omit `--scope` to stay on the "
            "repository that contains the current directory. Index each "
            "repository with `chunkhound index`.",
        ),
    )

    # Required query argument
    research_parser.add_argument(
        "query",
        help="Question to research about the codebase",
    )

    # Optional positional argument with default to current directory
    research_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Directory path to research (default: current directory)",
    )

    add_documented_argument(
        research_parser,
        "--path-filter",
        type=nonempty_path_filter,
        help=PATH_FILTER_HELP,
        examples=("--path-filter src/db/",),
    )

    add_documented_argument(
        research_parser,
        "--previous-query",
        type=str,
        default=None,
        help=(
            "Earlier question in the same topic. The answer is framed in that "
            "topic's context. It does not change which code is searched"
        ),
        examples=('--previous-query "How does the auth system work?"',),
    )

    # Git diff / commit-range arguments
    add_git_diff_arguments(research_parser)

    add_documented_argument(
        research_parser,
        "--scope",
        choices=("focus", "group", "repos", "all"),
        default=None,
        help=(
            "Catalog scope. Omit it to research the focus repository when "
            ".chunkhound-workspace.json is present"
        ),
        examples=("--scope focus", "--scope all"),
    )
    add_documented_argument(
        research_parser,
        "--group",
        default=None,
        help=(
            "Catalog group to research. Name a key in the catalog groups object, "
            "or a repo group field"
        ),
        examples=("--group search",),
    )
    add_documented_argument(
        research_parser,
        "--repos",
        nargs="+",
        default=None,
        help="Repository ids when --scope repos is set, in request order",
        examples=("--repos chunkhound",),
    )
    add_documented_argument(
        research_parser,
        "--expand",
        action="store_true",
        help=(
            "After the initial search, add at most one catalog repository "
            "outside the scope. Has no effect with --scope all"
        ),
        examples=("--expand",),
    )

    # Add common arguments
    add_common_arguments(research_parser)

    # Add config-specific arguments: database, embedding (reranking), llm, research
    add_config_arguments(research_parser, ["database", "embedding", "llm", "research"])

    return cast(argparse.ArgumentParser, research_parser)


__all__: list[str] = ["add_research_subparser"]
