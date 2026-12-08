"""Query-time union over the repositories a catalog scope selects."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any, Literal

from loguru import logger

from chunkhound.workspace.catalog import invocation_directory, load_catalog
from chunkhound.workspace.merge import replay
from chunkhound.workspace.open import (
    FederationError,
    OpenedRepository,
    OwnerSearchError,
    RepoFailure,
    open_repository,
    owner_merge_rows,
    owner_search,
    repository_access,
)
from chunkhound.workspace.scope import ResolvedScope, ScopeError, resolve_scope

SearchType = Literal["regex", "semantic"]
_DIFF_BATCH = 100
_DIFF_CHARS = 10_000


async def federated_search(
    *,
    services: Any,
    embedding_manager: Any,
    config: Any,
    search_type: SearchType,
    query: str,
    path_filter: str | None,
    page_size: int,
    offset: int,
    scope: str | None,
    group: str | None,
    repos: list[str] | None,
    strategy: str | None,
    vector_source: str,
    commit_range: str | None,
    commit_hash: str | None,
    last_n_commits: int | None,
    time_limit: float | None = None,
    result_limit: int | None = None,
    already_for: Any = None,
) -> dict[str, Any]:
    """Search the resolved catalog scope.

    One selected repository uses ``SearchService`` with the caller's page.
    Two or more use a quota merge. The caller does not clamp catalog page size.
    """
    directory = invocation_directory(config, services)
    catalog = load_catalog(directory)
    if catalog is None:
        raise ScopeError("A workspace catalog is required")
    resolved = resolve_scope(
        catalog,
        scope=scope,
        group=group,
        repos=repos,
    )
    if resolved is None:
        raise ScopeError("A workspace catalog is required")

    scope_name = scope or "focus"
    commit_names = _commit_names(commit_range, commit_hash, last_n_commits)
    if commit_names and vector_source != "db" and len(resolved.repos) != 1:
        names = ", ".join(commit_names)
        raise ValueError(f"{names} search one repository; git history is single-repo")

    safe_offset = max(0, offset)
    multi = len(resolved.repos) >= 2
    space: tuple[str, str, int] | None = None
    vector: list[float] | None = None
    if search_type == "semantic":
        vector, space = await _embed(embedding_manager, query)

    opened: list[OpenedRepository] = []
    failures: list[RepoFailure] = []
    included: list[str] = []
    excluded: list[str] = []
    cursors: dict[str, list[dict[str, Any]]] = {}
    source_meta: list[_Source] = []
    one_repo_page: tuple[list[dict[str, Any]], dict[str, Any]] | None = None
    reranked = False
    query_times: list[tuple[str, float]] = []
    try:
        if not multi:
            repo = resolved.repos[0]
            if commit_names and vector_source != "db":
                access = await repository_access(repo)
                if access.mode == "forward":
                    names = ", ".join(commit_names)
                    raise ValueError(
                        f"{names} cannot read daemon-owned repository "
                        f"{repo.id}; git history is single-repo"
                    )
            one_repo_page = await _search_one(
                resolved,
                services,
                embedding_manager,
                config,
                search_type,
                query,
                path_filter,
                page_size,
                offset,
                strategy,
                vector_source,
                commit_range,
                commit_hash,
                last_n_commits,
                vector,
                space,
                opened,
                failures,
                included,
                excluded,
                query_times,
                time_limit,
                result_limit,
                already_for,
            )
        else:
            await _search_many(
                resolved,
                services,
                search_type,
                query,
                path_filter,
                safe_offset,
                page_size,
                vector,
                space,
                opened,
                failures,
                included,
                excluded,
                cursors,
                source_meta,
                query_times,
                already_for,
            )
    finally:
        for item in opened:
            item.close()

    skipped = [{"id": item.id, "reason": item.reason} for item in failures]
    if not included:
        logger.info(
            "federated search scope={} included=[] skipped={} space={}",
            scope_name,
            skipped,
            space,
        )
        raise FederationError(failures)

    if one_repo_page is not None:
        rows, pagination = one_repo_page
        page_kind = "search_service"
    else:
        rows = replay(
            cursors,
            resolved.quota_id,
            page_size,
            safe_offset,
            regex=search_type == "regex",
        )
        if search_type == "regex":
            for row in rows:
                row.pop("similarity", None)
        elif _should_rerank(strategy, embedding_manager) and rows:
            await _rerank_page(embedding_manager, query, rows)
            reranked = True
        pagination = _multi_pagination(
            source_meta, rows, page_size, safe_offset, search_type
        )
        page_kind = "quota"

    logger.info(
        "federated search scope={} included={} skipped={} space={} path={} "
        "reranked={} open_query_ms={}",
        scope_name,
        included,
        skipped,
        space,
        page_kind,
        reranked,
        [(item.repo.id, round(item.open_ms, 1)) for item in opened]
        + [(repo_id, round(elapsed, 1)) for repo_id, elapsed in query_times],
    )
    return {
        "results": rows,
        "pagination": pagination,
        "repos": {
            "included": included,
            "skipped": skipped,
            "excluded_spaces": excluded if search_type == "semantic" else [],
        },
    }


class _Source:
    def __init__(
        self,
        provider_name: str,
        rows: list[dict[str, Any]],
        pagination: dict[str, Any],
        window: int,
    ) -> None:
        self.provider_name = provider_name
        self.rows = rows
        self.pagination = pagination
        self.window = window


async def _embed(
    embedding_manager: Any, query: str
) -> tuple[list[float], tuple[str, str, int]]:
    if not embedding_manager or not embedding_manager.list_providers():
        raise ValueError(
            "Semantic search requires embedding provider. "
            "Configure via .chunkhound.json or CHUNKHOUND_EMBEDDING__API_KEY."
        )
    provider = embedding_manager.get_provider()
    vectors = await provider.embed_query([query])
    if not vectors:
        raise ValueError("Embedding provider returned no query vector")
    vector = list(vectors[0])
    return vector, (str(provider.name), str(provider.model), len(vector))


async def _search_one(
    resolved: ResolvedScope,
    services: Any,
    embedding_manager: Any,
    config: Any,
    search_type: SearchType,
    query: str,
    path_filter: str | None,
    page_size: int,
    offset: int,
    strategy: str | None,
    vector_source: str,
    commit_range: str | None,
    commit_hash: str | None,
    last_n_commits: int | None,
    vector: list[float] | None,
    space: tuple[str, str, int] | None,
    opened: list[OpenedRepository],
    failures: list[RepoFailure],
    included: list[str],
    excluded: list[str],
    query_times: list[tuple[str, float]],
    time_limit: float | None,
    result_limit: int | None,
    already_for: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    repo = resolved.repos[0]
    result = await open_repository(
        repo, _candidate_provider(services, repo, already_for)
    )
    if isinstance(result, RepoFailure):
        failures.append(result)
        return None
    opened.append(result)
    started = time.perf_counter()
    try:
        if result.owner is not None:
            payload = await owner_search(
                result.owner,
                query=query,
                search_type=search_type,
                page_size=page_size,
                offset=offset,
                path_filter=path_filter,
                strategy=strategy,
                merge=False,
                time_limit=time_limit,
                result_limit=result_limit,
            )
            if search_type == "semantic" and not _owner_space_matches(payload, space):
                failures.append(RepoFailure(repo.id, "excluded_space"))
                excluded.append(repo.id)
                return None
            rows = _stamp(list(payload.get("results") or []), repo.id)
            pagination = dict(payload.get("pagination") or {})
        else:
            search_service = _service_for(result, services, embedding_manager, config)
            revision = await _revision(
                repo.root,
                vector_source,
                commit_range,
                commit_hash,
                last_n_commits,
            )
            if revision is not None:
                search_service = _wrap_diff(
                    search_service,
                    repo.root,
                    revision,
                    vector_source,
                    embedding_manager,
                )
            if search_type == "semantic":
                rows, pagination = await search_service.search_semantic(
                    query=query,
                    page_size=page_size,
                    offset=offset,
                    path_filter=path_filter,
                    force_strategy=strategy,
                    time_limit=time_limit,
                    result_limit=result_limit,
                    raise_on_error=True,
                )
            else:
                rows, pagination = await search_service.search_regex_async(
                    pattern=query,
                    page_size=page_size,
                    offset=offset,
                    path_filter=path_filter,
                    query=query,
                    raise_on_error=True,
                )
            rows = _stamp(list(rows), repo.id)
            pagination = dict(pagination)
    except OwnerSearchError as exc:
        failures.append(RepoFailure(repo.id, "search_failed", str(exc)))
        return None
    except Exception as exc:
        failures.append(RepoFailure(repo.id, "search_failed", str(exc)))
        return None
    finally:
        query_times.append((repo.id, (time.perf_counter() - started) * 1000))
    included.append(repo.id)
    return rows, pagination


async def _search_many(
    resolved: ResolvedScope,
    services: Any,
    search_type: SearchType,
    query: str,
    path_filter: str | None,
    safe_offset: int,
    page_size: int,
    vector: list[float] | None,
    space: tuple[str, str, int] | None,
    opened: list[OpenedRepository],
    failures: list[RepoFailure],
    included: list[str],
    excluded: list[str],
    cursors: dict[str, list[dict[str, Any]]],
    source_meta: list[_Source],
    query_times: list[tuple[str, float]],
    already_for: Any,
) -> None:
    k = safe_offset + max(page_size, 0)
    for repo in resolved.repos:
        result = await open_repository(
            repo, _candidate_provider(services, repo, already_for)
        )
        if isinstance(result, RepoFailure):
            failures.append(result)
            continue
        opened.append(result)
        started = time.perf_counter()
        try:
            rows, pagination, kept = await _source_page(
                result,
                search_type,
                query,
                path_filter,
                k,
                vector,
                space,
            )
        except OwnerSearchError as exc:
            failures.append(RepoFailure(repo.id, "search_failed", str(exc)))
            continue
        except Exception as exc:
            failures.append(RepoFailure(repo.id, "search_failed", str(exc)))
            continue
        finally:
            query_times.append((repo.id, (time.perf_counter() - started) * 1000))
        if not kept:
            failures.append(RepoFailure(repo.id, "excluded_space"))
            excluded.append(repo.id)
            continue
        stamped = _stamp(rows, repo.id)
        cursors[repo.id] = stamped
        included.append(repo.id)
        source_meta.append(
            _Source(
                repo.provider,
                stamped,
                pagination,
                k,
            )
        )


async def _source_page(
    opened: OpenedRepository,
    search_type: SearchType,
    query: str,
    path_filter: str | None,
    k: int,
    vector: list[float] | None,
    space: tuple[str, str, int] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    if k <= 0 and opened.owner is not None:
        return [], {"offset": 0, "page_size": 0, "has_more": False, "total": 0}, True
    if opened.owner is not None:
        rows, pagination, payload = await owner_merge_rows(
            opened.owner,
            query=query,
            search_type=search_type,
            k=k,
            path_filter=path_filter,
        )
        if search_type == "semantic" and not _owner_space_matches(payload, space):
            return [], pagination, False
        return rows, pagination, True

    provider = opened.provider
    if search_type == "semantic":
        groups = provider.get_embedding_model_counts()
        if not _groups_match(groups, space):
            return [], {}, False
        if k <= 0:
            return (
                [],
                {"offset": 0, "page_size": 0, "has_more": False, "total": 0},
                True,
            )
        assert vector is not None and space is not None
        fetched, pagination = provider.search_semantic(
            query_embedding=vector,
            provider=space[0],
            model=space[1],
            page_size=k,
            offset=0,
            threshold=None,
            path_filter=path_filter,
            raise_on_error=True,
        )
        return list(fetched), dict(pagination), True

    if k <= 0:
        return [], {"offset": 0, "page_size": 0, "has_more": False, "total": 0}, True
    fetched, pagination = provider.search_regex(
        pattern=query,
        page_size=k,
        offset=0,
        path_filter=path_filter,
        raise_on_error=True,
    )
    return list(fetched), dict(pagination), True


def _owner_space_matches(
    payload: dict[str, Any], space: tuple[str, str, int] | None
) -> bool:
    if space is None:
        return False
    reported = payload.get("embedding_space")
    if not isinstance(reported, dict):
        return False
    dims = reported.get("dims")
    if isinstance(dims, bool) or not isinstance(dims, int):
        return False
    if (
        reported.get("provider") != space[0]
        or reported.get("model") != space[1]
        or dims != space[2]
    ):
        return False
    return _groups_match(payload.get("embedding_groups"), space)


def _groups_match(groups: Any, space: tuple[str, str, int] | None) -> bool:
    if space is None or not isinstance(groups, list):
        return False
    name, model, dims = space
    for row in groups:
        if not isinstance(row, dict):
            continue
        row_dims = row.get("dims")
        count = row.get("count")
        if isinstance(row_dims, bool) or not isinstance(row_dims, int):
            continue
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            continue
        if (
            row.get("provider") == name
            and row.get("model") == model
            and row_dims == dims
            and count > 0
        ):
            return True
    return False


def _candidate_provider(services: Any, repo: Any, already_for: Any) -> Any | None:
    """Prefer a provider this process already holds for ``repo``.

    A second connection to a DuckDB file this process already opened is the
    same failure as a file held by another process.
    """
    if already_for is not None:
        found = already_for(repo)
        if found is not None:
            return found
    if services is None:
        return None
    return getattr(services, "provider", None)


async def single_hop_top(
    *,
    services: Any,
    repo: Any,
    query: str,
    path_filter: str | None,
    vector: list[float],
    space: tuple[str, str, int],
    already_for: Any = None,
) -> float | None:
    """Top cosine similarity for one repository. Not a multi-hop page."""
    opened = await open_repository(
        repo, _candidate_provider(services, repo, already_for)
    )
    if isinstance(opened, RepoFailure):
        return None
    try:
        rows, _pagination, kept = await _source_page(
            opened,
            "semantic",
            query,
            path_filter,
            1,
            vector,
            space,
        )
    except Exception:
        logger.info("single-hop top failed for {}", getattr(repo, "id", ""))
        return None
    finally:
        opened.close()
    if not kept or not rows:
        return None
    value = rows[0].get("similarity")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _service_for(
    opened: OpenedRepository,
    services: Any,
    embedding_manager: Any,
    config: Any,
) -> Any:
    existing = (
        getattr(services, "search_service", None) if services is not None else None
    )
    # A federated wrapper searching one open repo would call this function again.
    if (
        existing is not None
        and opened.provider is getattr(services, "provider", None)
        and getattr(existing, "_chunkhound_federated", False) is not True
    ):
        return existing
    from chunkhound.services.search_service import SearchService

    embedding = None
    if embedding_manager is not None and embedding_manager.list_providers():
        embedding = embedding_manager.get_provider()
    research = getattr(config, "research", None)
    if research is not None and hasattr(research, "exhaustive_mode"):
        strategy_config = research
    elif config is not None and hasattr(config, "exhaustive_mode"):
        strategy_config = config
    else:
        strategy_config = None
    return SearchService(opened.provider, embedding, strategy_config)


async def _revision(
    root: Any,
    vector_source: str,
    commit_range: str | None,
    commit_hash: str | None,
    last_n_commits: int | None,
) -> str | None:
    if vector_source == "db":
        return None
    selected = sum(
        item is not None for item in (commit_range, commit_hash, last_n_commits)
    )
    if selected == 0:
        return None
    if selected > 1:
        raise ValueError(
            "Provide at most one of: commit_range, commit_hash, last_n_commits."
        )
    if commit_hash is not None:
        if not str(commit_hash).strip():
            raise ValueError("commit_hash must not be empty.")
        return f"{commit_hash}^..{commit_hash}"
    if last_n_commits is not None:
        if last_n_commits <= 0:
            raise ValueError("last_n_commits must be a positive integer.")
        from chunkhound.core.git_diff import resolve_last_n_commits_range

        return await resolve_last_n_commits_range(last_n_commits, root)
    return commit_range


def _wrap_diff(
    search_service: Any,
    root: Any,
    revision: str,
    vector_source: str,
    embedding_manager: Any,
) -> Any:
    from chunkhound.core.git_diff import (
        stream_diff_to_chunks,
        stream_git_diff_fragments,
    )
    from chunkhound.services.transient_search_service import TransientSearchService

    async def chunk_stream() -> AsyncIterator[list[Any]]:
        fragments = stream_git_diff_fragments(revision, cwd=root)
        batch: list[Any] = []
        async for chunk in stream_diff_to_chunks(
            fragments, max_chunk_chars=_DIFF_CHARS
        ):
            batch.append(chunk)
            if len(batch) == _DIFF_BATCH:
                yield batch
                batch = []
        if batch:
            yield batch

    return TransientSearchService(
        original=search_service,
        chunk_stream=chunk_stream,
        vector_source=vector_source,
        embedding_manager=embedding_manager,
        source_revision=revision,
    )


def _stamp(rows: list[dict[str, Any]], repo_id: str) -> list[dict[str, Any]]:
    stamped: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["repo"] = repo_id
        item["identity"] = f"{repo_id}:{item.get('chunk_id')}"
        stamped.append(item)
    return stamped


def _should_rerank(strategy: str | None, embedding_manager: Any) -> bool:
    if strategy == "single_hop":
        return False
    if embedding_manager is None or not embedding_manager.list_providers():
        return False
    provider = embedding_manager.get_provider()
    return bool(
        hasattr(provider, "supports_reranking") and provider.supports_reranking()
    )


async def _rerank_page(
    embedding_manager: Any, query: str, page: list[dict[str, Any]]
) -> None:
    provider = embedding_manager.get_provider()
    for row in page:
        row["score"] = float(row.get("similarity") or 0.0)
    try:
        ranked = await provider.rerank(
            query,
            [str(row.get("content") or "") for row in page],
            top_k=len(page),
        )
    except Exception as exc:
        logger.info("page rerank failed: {}", type(exc).__name__)
        return
    for item in ranked:
        index = getattr(item, "index", None)
        if isinstance(index, int) and 0 <= index < len(page):
            page[index]["score"] = item.score
    page.sort(key=lambda row: float(row.get("score") or 0.0), reverse=True)


def _multi_pagination(
    sources: list[_Source],
    page: list[dict[str, Any]],
    page_size: int,
    offset: int,
    search_type: SearchType,
) -> dict[str, Any]:
    all_corpus = True
    total = 0
    source_more = False
    for source in sources:
        pagination = source.pagination
        lance_semantic = search_type == "semantic" and source.provider_name == "lancedb"
        if lance_semantic or "total" not in pagination:
            all_corpus = False
        else:
            total += int(pagination["total"])
        if pagination.get("has_more") or len(source.rows) >= source.window:
            source_more = True
    if all_corpus:
        has_more = page_size > 0 and offset + page_size < total
        result: dict[str, Any] = {
            "offset": offset,
            "page_size": page_size,
            "has_more": has_more,
            "next_offset": offset + page_size if has_more else None,
            "total": total,
        }
        return result
    full = page_size > 0 and len(page) >= page_size
    has_more = full and source_more
    return {
        "offset": offset,
        "page_size": page_size,
        "has_more": has_more,
        "next_offset": offset + page_size if has_more else None,
    }


def _commit_names(
    commit_range: str | None,
    commit_hash: str | None,
    last_n_commits: int | None,
) -> list[str]:
    names: list[str] = []
    if commit_range is not None:
        names.append("commit_range")
    if commit_hash is not None:
        names.append("commit_hash")
    if last_n_commits is not None:
        names.append("last_n_commits")
    return names
