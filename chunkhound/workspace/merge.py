"""Quota merge for a scope of two or more repositories."""

from __future__ import annotations

from typing import Any


def take_page(
    cursors: dict[str, list[dict[str, Any]]],
    focus: str,
    page_size: int,
    *,
    regex: bool = False,
) -> list[dict[str, Any]]:
    """Take one quota block. Mutates ``cursors``.

    Semantic fill picks the greatest ``(similarity, repo, chunk_id)``.
    Regex fill picks the least ``(file_path, start_line, repo)``, which is
    the order each database already returned.
    """
    if page_size <= 0:
        return []
    focus_rows = cursors.get(focus, [])
    quota = min((page_size + 1) // 2, len(focus_rows))
    page: list[dict[str, Any]] = []
    for _ in range(quota):
        page.append(cursors[focus].pop(0))
    while len(page) < page_size:
        heads = [rows[0] for rows in cursors.values() if rows]
        if not heads:
            break
        if regex:
            best = min(heads, key=_regex_key)
        else:
            best = max(heads, key=_semantic_key)
        cursors[str(best["repo"])].pop(0)
        page.append(best)
    return page


def replay(
    cursors: dict[str, list[dict[str, Any]]],
    focus: str,
    page_size: int,
    offset: int,
    *,
    regex: bool = False,
) -> list[dict[str, Any]]:
    """Replay quota blocks from offset 0 and return the requested slice."""
    if page_size <= 0:
        return []
    safe_offset = max(0, offset)
    target = safe_offset + page_size
    work = {repo_id: list(rows) for repo_id, rows in cursors.items()}
    merged: list[dict[str, Any]] = []
    while len(merged) < target:
        block = take_page(work, focus, page_size, regex=regex)
        if not block:
            break
        merged.extend(block)
    return merged[safe_offset : safe_offset + page_size]


def _semantic_key(row: dict[str, Any]) -> tuple[float, str, int]:
    chunk_id = row.get("chunk_id")
    if isinstance(chunk_id, bool) or not isinstance(chunk_id, int):
        chunk_id = 0
    return (float(row.get("similarity") or 0.0), str(row.get("repo") or ""), chunk_id)


def _regex_key(row: dict[str, Any]) -> tuple[str, int, str]:
    start_line = row.get("start_line")
    if isinstance(start_line, bool) or not isinstance(start_line, int):
        start_line = 0
    return (str(row.get("file_path") or ""), start_line, str(row.get("repo") or ""))
