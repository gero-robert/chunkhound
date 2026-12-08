"""Research scope, one-repo expand, and repo-rooted file reads."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from loguru import logger

from chunkhound.workspace.catalog import invocation_directory, load_catalog
from chunkhound.workspace.open import (
    OpenedRepository,
    RepoFailure,
    open_repository,
)
from chunkhound.workspace.orchestrator import (
    _candidate_provider,
    _commit_names,
    _embed,
    federated_search,
    single_hop_top,
)
from chunkhound.workspace.scope import resolve_scope


def read_repo_source(root: Path, repo_id: str, stored_path: str) -> str | None:
    """Read ``root / stored_path``.

    ``repo_id:relative_path`` is a dict key. Path() would treat the colon as
    a drive on Windows, so that string is refused before any join.
    """
    if f"{repo_id}:" in stored_path:
        raise ValueError(
            "stored path contains the repo id and a colon; it is a map key"
        )
    if Path(stored_path).is_absolute():
        return None
    root_resolved = Path(root).resolve()
    candidate = (root_resolved / stored_path).resolve()
    if not candidate.is_relative_to(root_resolved):
        return None
    if not candidate.is_file():
        return None
    return candidate.read_text(encoding="utf-8", errors="ignore")


class _UnownedProvider:
    """Provider stand-in when this process does not open a local database."""

    def __init__(self, base: Path) -> None:
        self._base = base
        self.db_path = None

    def get_base_directory(self) -> Path:
        return self._base

    def is_connected(self) -> bool:
        return False

    def connect(self) -> None:
        raise RuntimeError("no local database")

    def disconnect(self) -> None:
        return None


class ResearchWorkspace:
    """Mutable repo list, reader, and sibling providers for one research call."""

    def __init__(
        self,
        *,
        catalog: Any,
        repo_ids: list[str],
        scope_name: str,
        services: Any,
        embedding_manager: Any,
        config: Any,
        vector_source: str,
        commit_range: str | None,
        commit_hash: str | None,
        last_n_commits: int | None,
    ) -> None:
        self.catalog = catalog
        self.repo_ids = list(repo_ids)
        self.scope_name = scope_name
        self.services = services
        self.embedding_manager = embedding_manager
        self.config = config
        self.vector_source = vector_source
        self.commit_range = commit_range
        self.commit_hash = commit_hash
        self.last_n_commits = last_n_commits
        self.skipped: set[str] = set()
        self._by_id = {repo.id: repo for repo in catalog.repos}
        self._opens: dict[str, OpenedRepository] = {}
        self._expanded = False
        self.search = FederatedSearchService(self)

    def source_reader(self, repo_id: str, stored_path: str) -> str | None:
        repo = self._by_id.get(repo_id)
        if repo is None:
            return None
        return read_repo_source(repo.root, repo_id, stored_path)

    def already_for(self, repo: Any) -> Any | None:
        opened = self._opens.get(repo.id)
        if opened is not None and opened.provider is not None:
            return opened.provider
        return None

    async def provider_for(self, repo_id: str) -> Any | None:
        opened = self._opens.get(repo_id)
        if opened is not None and opened.provider is not None:
            return opened.provider
        repo = self._by_id.get(repo_id)
        if repo is None:
            return None
        result = await open_repository(
            repo, _candidate_provider(self.services, repo, self.already_for)
        )
        if isinstance(result, RepoFailure):
            self.skipped.add(repo_id)
            return None
        self._opens[repo_id] = result
        return result.provider

    async def close_siblings(self) -> None:
        """Disconnect siblings this call opened. The focus provider stays up."""
        retained: dict[str, OpenedRepository] = {}
        for repo_id, opened in list(self._opens.items()):
            if opened.owns_provider:
                opened.close()
            else:
                retained[repo_id] = opened
        self._opens = retained

    async def expand(self, query: str, path_filter: str | None) -> None:
        """Add at most one outside repo. A second call does not search again."""
        if self._expanded or self.scope_name == "all":
            return
        self._expanded = True
        vector, space = await _embed(self.embedding_manager, query)
        best_id: str | None = None
        best_score: float | None = None
        selected = set(self.repo_ids)
        for repo in self.catalog.repos:
            if repo.id in selected or repo.id in self.skipped:
                continue
            score = await single_hop_top(
                services=self.services,
                repo=repo,
                query=query,
                path_filter=path_filter,
                vector=vector,
                space=space,
                already_for=self.already_for,
            )
            if score is None:
                continue
            if best_score is None or score > best_score:
                best_score = score
                best_id = repo.id
        if best_id is None:
            return
        self.repo_ids.append(best_id)
        logger.info("research expand added {}", best_id)


class FederatedSearchService:
    """SearchServiceProtocol that follows the workspace's current repo list."""

    _chunkhound_federated = True

    def __init__(self, workspace: ResearchWorkspace) -> None:
        self._workspace = workspace

    def _note(self, result: dict[str, Any]) -> None:
        repos = result.get("repos") or {}
        for item in repos.get("skipped") or []:
            if isinstance(item, dict) and item.get("id"):
                self._workspace.skipped.add(str(item["id"]))
        for repo_id in repos.get("excluded_spaces") or []:
            self._workspace.skipped.add(str(repo_id))

    async def _search(
        self,
        *,
        search_type: str,
        query: str,
        path_filter: str | None,
        page_size: int,
        offset: int,
        strategy: str | None,
        time_limit: float | None = None,
        result_limit: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        workspace = self._workspace
        result = await federated_search(
            services=workspace.services,
            embedding_manager=workspace.embedding_manager,
            config=workspace.config,
            search_type=search_type,  # type: ignore[arg-type]
            query=query,
            path_filter=path_filter,
            page_size=page_size,
            offset=offset,
            scope="repos",
            group=None,
            repos=list(workspace.repo_ids),
            strategy=strategy,
            vector_source=workspace.vector_source,
            commit_range=workspace.commit_range,
            commit_hash=workspace.commit_hash,
            last_n_commits=workspace.last_n_commits,
            time_limit=time_limit,
            result_limit=result_limit,
            already_for=workspace.already_for,
        )
        self._note(result)
        return list(result["results"]), dict(result["pagination"])

    async def search_semantic(
        self,
        query: str,
        page_size: int = 10,
        offset: int = 0,
        threshold: float | None = None,
        provider: str | None = None,
        model: str | None = None,
        path_filter: str | None = None,
        force_strategy: str | None = None,
        time_limit: float | None = None,
        result_limit: int | None = None,
        raise_on_error: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        del threshold, provider, model, raise_on_error
        return await self._search(
            search_type="semantic",
            query=query,
            path_filter=path_filter,
            page_size=page_size,
            offset=offset,
            strategy=force_strategy,
            time_limit=time_limit,
            result_limit=result_limit,
        )

    def search_regex(
        self,
        pattern: str,
        page_size: int = 10,
        offset: int = 0,
        path_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        del pattern, page_size, offset, path_filter
        raise RuntimeError("regex search is asynchronous")

    async def search_regex_async(
        self,
        pattern: str,
        page_size: int = 10,
        offset: int = 0,
        path_filter: str | None = None,
        query: str | None = None,
        raise_on_error: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        del query, raise_on_error
        return await self._search(
            search_type="regex",
            query=pattern,
            path_filter=path_filter,
            page_size=page_size,
            offset=offset,
            strategy=None,
        )

    async def search_hybrid(
        self,
        query: str,
        regex_pattern: str | None = None,
        page_size: int = 10,
        offset: int = 0,
        semantic_weight: float = 0.7,
        threshold: float | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        del regex_pattern, semantic_weight, threshold
        return await self.search_semantic(query, page_size=page_size, offset=offset)

    async def get_chunk_similarities_async(
        self,
        chunk_ids: list[int],
        query_embedding: list[float],
        provider: str,
        model: str,
    ) -> dict[int, float]:
        del chunk_ids, query_embedding, provider, model
        return {}

    def get_chunk_context(
        self, chunk_id: Any, context_lines: int = 5
    ) -> dict[str, Any]:
        del chunk_id, context_lines
        return {}

    def get_file_chunks(self, file_path: str) -> list[dict[str, Any]]:
        del file_path
        return []


def bind_research(
    *,
    services: Any,
    embedding_manager: Any,
    config: Any,
    scope: str | None,
    group: str | None,
    repos: list[str] | None,
    expand: bool,
    vector_source: str,
    commit_range: str | None,
    commit_hash: str | None,
    last_n_commits: int | None,
) -> ResearchWorkspace | None:
    """Attach a federated search service when a catalog is present.

    ``None`` means there is no catalog. Scope arguments without a catalog
    raise ``ScopeError``.
    """
    directory = invocation_directory(config, services)
    catalog = load_catalog(directory)
    resolved = resolve_scope(
        catalog,
        scope=scope,
        group=group,
        repos=repos,
        expand=expand,
        allow_expand=True,
    )
    if resolved is None:
        return None
    names = _commit_names(commit_range, commit_hash, last_n_commits)
    if names and vector_source != "db" and len(resolved.repos) != 1:
        joined = ", ".join(names)
        raise ValueError(f"{joined} search one repository; git history is single-repo")
    workspace = ResearchWorkspace(
        catalog=resolved.catalog,
        repo_ids=[repo.id for repo in resolved.repos],
        scope_name=scope or "focus",
        services=services,
        embedding_manager=embedding_manager,
        config=config,
        vector_source=vector_source,
        commit_range=commit_range,
        commit_hash=commit_hash,
        last_n_commits=last_n_commits,
    )
    workspace.services = _with_search(services, workspace.search, directory)
    return workspace


def _with_search(services: Any, search: FederatedSearchService, directory: Path) -> Any:
    if services is not None:
        return services._replace(search_service=search)
    from chunkhound.database_factory import DatabaseServices

    return DatabaseServices(
        provider=cast(Any, _UnownedProvider(directory)),
        indexing_coordinator=cast(Any, None),
        search_service=cast(Any, search),
        embedding_service=cast(Any, None),
    )
