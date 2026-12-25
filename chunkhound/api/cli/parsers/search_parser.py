"""Search command argument parser for ChunkHound CLI."""

import argparse
from pathlib import Path
from typing import Any, cast

from .common_arguments import (
    PATH_FILTER_HELP,
    add_common_arguments,
    add_config_arguments,
    add_git_diff_arguments,
)
from .doc_metadata import add_documented_argument, set_command_docs


def add_search_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add search command subparser to the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser

    Returns:
        The configured search subparser
    """
    search_parser = subparsers.add_parser(
        "search",
        help="Search indexed codebase",
        description="Perform semantic or regex search on indexed code",
    )
    set_command_docs(
        search_parser,
        examples=(
            'chunkhound search "authentication flow"',
            'chunkhound search --regex "def.*auth"',
            'chunkhound search "database connection" --path-filter src/db/',
            'chunkhound search "error handling" --page-size 5 --offset 10',
            'chunkhound search "database migration" --commit-range main..HEAD',
            'chunkhound search "auth" --scope focus',
            'chunkhound search "auth" --scope group --group search',
            'chunkhound search "auth" --scope repos --repos chunkhound',
            'chunkhound search "auth" --scope all',
        ),
        notes=(
            "Pass the project directory as the positional `path` so its "
            "`.chunkhound.json` resolves. A wrong `--db` subpath silently returns "
            "0 results, so verify with a regex search first.",
            "`--regex` ignores git diff flags (`--last-n`, `--commit-range`, "
            "`--commit-hash`). For diff-scoped search, use semantic search (default).",
            "`.chunkhound-workspace.json` follows the global config locations "
            "and lists repositories and optional `groups`. A file of the same "
            "name in the project directory adds groups. A `repos` key there is "
            "an error while the central file exists, and a groups-only project "
            "file is an error when no central file exists. `--scope group "
            "--group NAME` searches one group. Omit `--scope` to stay on the "
            "repository that contains the current directory. Index each "
            "repository with `chunkhound index`.",
        ),
    )

    # Required query argument
    search_parser.add_argument(
        "query",
        help="Search query (text for semantic search, pattern for regex search)",
    )

    # Optional positional argument with default to current directory
    search_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Directory path to search (default: current directory)",
    )

    # Search type - mutually exclusive group
    search_type = search_parser.add_mutually_exclusive_group()
    search_type.add_argument(
        "--semantic",
        action="store_true",
        help="Perform semantic search (default)",
    )
    search_type.add_argument(
        "--single-hop",
        action="store_true",
        help="Force single-hop semantic search",
    )
    search_type.add_argument(
        "--multi-hop",
        action="store_true",
        help="Force multi-hop semantic search",
    )
    search_type.add_argument(
        "--regex",
        action="store_true",
        help="Perform regex pattern search",
    )

    # Search parameters (matching MCP server parameters)
    add_documented_argument(
        search_parser,
        "--page-size",
        type=int,
        default=10,
        help="Number of results per page (default: 10)",
        examples=("--page-size 5",),
    )
    add_documented_argument(
        search_parser,
        "--offset",
        type=int,
        default=0,
        help="Starting offset for pagination (default: 0)",
        examples=("--offset 10",),
    )
    add_documented_argument(
        search_parser,
        "--path-filter",
        type=str,
        help=PATH_FILTER_HELP,
        examples=("--path-filter src/db/",),
    )

    # Git diff / commit-range arguments
    add_git_diff_arguments(search_parser)

    add_documented_argument(
        search_parser,
        "--scope",
        choices=("focus", "group", "repos", "all"),
        default=None,
        help=(
            "Catalog scope. Omit it to search the focus repository when "
            ".chunkhound-workspace.json is present"
        ),
        examples=("--scope focus", "--scope all"),
    )
    add_documented_argument(
        search_parser,
        "--group",
        default=None,
        help=(
            "Catalog group to search. Name a key in the catalog groups object, "
            "or a repo group field"
        ),
        examples=("--group search",),
    )
    add_documented_argument(
        search_parser,
        "--repos",
        nargs="+",
        default=None,
        help="Repository ids when --scope repos is set, in request order",
        examples=("--repos chunkhound",),
    )

    # Add common arguments
    add_common_arguments(search_parser)

    # Add config-specific arguments - only database and embedding needed for search
    add_config_arguments(search_parser, ["database", "embedding"])

    return cast(argparse.ArgumentParser, search_parser)


__all__: list[str] = ["add_search_subparser"]
