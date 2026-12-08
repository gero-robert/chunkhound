"""Chunk utility functions for cross-layer use.

This module provides utilities for working with chunk dictionaries
that are used across multiple layers (database, embedding, research).
"""


def get_chunk_id(chunk: dict) -> int | str | None:
    """Extract chunk ID from a chunk dictionary.

    Chunks may have their ID in either 'chunk_id' or 'id' field depending
    on the source (database vs search results).

    Args:
        chunk: Chunk dictionary

    Returns:
        Chunk ID (int from DB or str) or None if not found
    """
    return chunk.get("chunk_id") or chunk.get("id")


def chunk_dedup_key(chunk: dict) -> int | str | None:
    """Identity when a federated hit has one; otherwise the bare chunk id.

    Two repositories can both store chunk 1842. The bare id is still what
    provider calls use.
    """
    identity = chunk.get("identity")
    if isinstance(identity, str) and identity:
        return identity
    return get_chunk_id(chunk)


def file_map_key(chunk: dict) -> str | None:
    """Dict key for a file. Never pass the result to Path()."""
    stored = chunk.get("file_path") or chunk.get("path")
    if not isinstance(stored, str) or not stored:
        return None
    repo = chunk.get("repo")
    if isinstance(repo, str) and repo:
        return f"{repo}:{stored}"
    return stored
