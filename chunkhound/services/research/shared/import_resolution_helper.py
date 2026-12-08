"""Shared helper for import resolution across V2 research phases.

This module provides a shared implementation of import resolution to avoid
code duplication across Phase 1, 1.5, 2, and 3 services.

The helper resolves imports in retrieved chunks and fetches additional chunks
from the import source files, providing cross-file dependency context for
better research quality.
"""

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

from loguru import logger

from chunkhound.core.utils.chunk_utils import get_chunk_id
from chunkhound.core.utils.path_utils import get_relative_path_safe
from chunkhound.services.research.shared.file_reader import SourceReader


async def resolve_and_fetch_imports(
    chunks: list[dict],
    import_resolver: Any,  # ImportResolverService
    db_services: Any,  # DatabaseServices
    config: Any,  # ResearchConfig
    path_filter: str | None = None,
    default_score: float = 0.3,
    source_reader: SourceReader | None = None,
    provider_for: Callable[[str], Awaitable[Any]] | None = None,
) -> list[dict]:
    """Resolve imports and fetch chunks from source files.

    Shared across Phase 1, 1.5, 2, and 3 to avoid code duplication.

    This function:
    1. Extracts unique file paths from input chunks
    2. Resolves imports for each file using ImportResolverService
    3. Fetches chunks from resolved import source files
    4. Assigns default rerank score to import chunks
    5. Returns deduplicated list of import chunks

    Args:
        chunks: Chunks to analyze for imports (must have file_path)
        import_resolver: Import resolver service for resolving imports
        db_services: Database services for file/chunk access
        config: Research config (needs import_resolution_max_files attribute)
        path_filter: Optional path filter for scope limiting (e.g., "src/")
        default_score: Default rerank score for import chunks (0.2-0.3)

    Returns:
        List of chunks from import source files, with rerank_score added

    Example:
        >>> import_chunks = await resolve_and_fetch_imports(
        ...     chunks=phase1_chunks,
        ...     import_resolver=self._import_resolver,
        ...     db_services=self._db_services,
        ...     config=self._config,
        ...     path_filter="src/",
        ...     default_score=0.3,
        ... )
    """
    if not import_resolver:
        return []

    grouped: dict[str | None, list[dict]] = {}
    for chunk in chunks:
        repo = chunk.get("repo")
        repo_key = repo if isinstance(repo, str) and repo else None
        stored = chunk.get("file_path")
        if not isinstance(stored, str) or not stored:
            continue
        grouped.setdefault(repo_key, []).append(chunk)

    import_chunks: list[dict] = []
    file_total = 0
    for repo_key, group in grouped.items():
        if repo_key is not None and provider_for is not None:
            provider = await provider_for(repo_key)
            if provider is None:
                continue
        else:
            provider = db_services.provider
        base_dir = provider.get_base_directory()
        found, file_count = await _imports_for_repo(
            group,
            repo_key,
            provider,
            base_dir,
            import_resolver,
            config,
            path_filter,
            default_score,
            source_reader,
        )
        import_chunks.extend(found)
        file_total += file_count

    logger.debug(
        f"Import resolution: fetched {len(import_chunks)} chunks from "
        f"{file_total} import files"
    )
    return import_chunks


async def _imports_for_repo(
    chunks: list[dict],
    repo_key: str | None,
    provider: Any,
    base_dir: Path,
    import_resolver: Any,
    config: Any,
    path_filter: str | None,
    default_score: float,
    source_reader: SourceReader | None,
) -> tuple[list[dict], int]:
    file_paths: set[str] = set()
    for chunk in chunks:
        stored = chunk.get("file_path")
        if isinstance(stored, str) and stored:
            file_paths.add(stored)

    import_files: set[Path] = set()
    for file_path in file_paths:
        try:
            if repo_key is not None and source_reader is not None:
                content_text = source_reader(repo_key, file_path)
                if content_text is None:
                    logger.debug(f"File not found for import resolution: {file_path}")
                    continue
            else:
                if Path(file_path).is_absolute():
                    path = Path(file_path)
                else:
                    path = base_dir / file_path
                if not path.exists():
                    logger.debug(f"File not found for import resolution: {file_path}")
                    continue
                content_text = path.read_text(encoding="utf-8", errors="ignore")

            resolved = await import_resolver.resolve_imports(
                file_path, content_text, base_dir
            )
            for resolved_path in resolved[: config.import_resolution_max_files]:
                if path_filter:
                    try:
                        relative_str = str(
                            get_relative_path_safe(resolved_path, base_dir)
                        )
                    except ValueError as e:
                        logger.warning(f"Skipping import {resolved_path}: {e}")
                        continue
                    if not relative_str.startswith(path_filter):
                        continue
                import_files.add(resolved_path)
                if len(import_files) >= config.import_resolution_max_files:
                    break
            if len(import_files) >= config.import_resolution_max_files:
                break
        except Exception as e:
            logger.warning(f"Import resolution failed for {file_path}: {e}")
            continue

    import_chunks: list[dict] = []
    for import_file in list(import_files)[: config.import_resolution_max_files]:
        try:
            relative_path = str(get_relative_path_safe(import_file, base_dir))
            file_record_result = provider.get_file_by_path(
                relative_path, as_model=False
            )
            if not file_record_result:
                logger.debug(f"Import file not indexed: {relative_path}")
                continue
            file_record = cast(dict, file_record_result)
            file_chunks_result = provider.get_chunks_by_file_id(
                file_record["id"], as_model=False
            )
            for chunk_result in file_chunks_result:
                chunk = cast(dict, chunk_result)
                chunk["rerank_score"] = default_score
                if repo_key is not None:
                    chunk["repo"] = repo_key
                    chunk["identity"] = f"{repo_key}:{get_chunk_id(chunk)}"
                import_chunks.append(chunk)
        except Exception as e:
            logger.warning(f"Failed to fetch chunks for import {import_file}: {e}")
            continue
    return import_chunks, len(import_files)
