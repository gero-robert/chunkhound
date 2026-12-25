"""Contract: catalog search unions existing databases without a shared index."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from chunkhound.core.config.config import Config
from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.database_factory import DatabaseServices
from chunkhound.embeddings import EmbeddingManager
from chunkhound.interfaces.embedding_provider import RerankResult
from chunkhound.mcp_server.tools import TOOL_REGISTRY, search_impl
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator
from chunkhound.services.search_service import SearchService
from chunkhound.workspace.catalog import catalog_path
from chunkhound.workspace.open import (
    FederationError,
    RepoFailure,
    open_repository,
)
from chunkhound.workspace.orchestrator import federated_search

_SKIPS = {"env", "global", "local_config", "config_file", "cli"}


class FixedEmbed:
    """Query vector is constant so stored vectors decide cosine order."""

    def __init__(
        self,
        *,
        name: str = "test",
        model: str = "mini",
        vector: list[float] | None = None,
        rerank: bool = False,
        reverse: bool = False,
    ) -> None:
        self.name = name
        self.model = model
        self.dims = 4
        self.native_dims = 4
        self._vector = vector or [1.0, 0.0, 0.0, 0.0]
        self._rerank = rerank
        self._reverse = reverse

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vector) for _ in texts]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_query(texts)

    def supports_reranking(self) -> bool:
        return self._rerank

    async def rerank(
        self, query: str, documents: list[str], top_k: int | None = None
    ) -> list[RerankResult]:
        del query, top_k
        if self._reverse:
            return [
                RerankResult(index=index, score=float(index))
                for index in range(len(documents))
            ]
        return [
            RerankResult(
                index=index,
                score=1.0 if "authentication" in document else 0.0,
            )
            for index, document in enumerate(documents)
        ]


def _manager(embed: FixedEmbed) -> EmbeddingManager:
    manager = EmbeddingManager()
    manager.register_provider(embed, set_default=True)
    return manager


def _config(directory: Path, database: Path | None = None) -> Config:
    kwargs: dict[str, Any] = {}
    if database is not None:
        kwargs["database"] = {"path": str(database), "provider": "duckdb"}
    return Config(target_dir=directory, skip_layers=_SKIPS, **kwargs)


def _write_catalog(directory: Path, repos: list[dict[str, Any]]) -> None:
    catalog_path(directory).write_text(
        json.dumps({"version": 1, "repos": repos}),
        encoding="utf-8",
    )


def _unit(score: float) -> list[float]:
    return [score, (1.0 - score * score) ** 0.5, 0.0, 0.0]


def _index(
    root: Path,
    count: int,
    vector: list[float] | None = None,
    *,
    provider: str = "test",
    vectors: list[list[float]] | None = None,
) -> Path:
    pytest.importorskip("duckdb")
    root.mkdir(parents=True, exist_ok=True)
    sources = []
    for index in range(count):
        source = root / f"f{index}.py"
        source.write_text(f"def fn_{index}(value):\n    return value + {index}\n")
        sources.append(source)
    db_path = root / ".chunkhound" / "db" / "chunks.db"
    db_path.parent.mkdir(parents=True)
    db = DuckDBProvider(db_path=db_path, base_directory=root)
    db.connect()
    try:
        coordinator = IndexingCoordinator(db, root)
        chunks: list[dict[str, Any]] = []
        for source in sources:
            result = asyncio.run(coordinator.process_file(source, skip_embeddings=True))
            chunks.extend(db.get_chunks_by_file_id(result["file_id"], as_model=False))
        assert len(chunks) >= count
        db.insert_embeddings_batch(
            [
                {
                    "chunk_id": int(chunk["id"]),
                    "provider": provider,
                    "model": "mini",
                    "embedding": (
                        vectors[min(index, len(vectors) - 1)]
                        if vectors is not None
                        else list(vector or [])
                    ),
                    "dims": 4,
                }
                for index, chunk in enumerate(chunks)
            ]
        )
    finally:
        db.disconnect()
    return db_path


def _pair(
    tmp_path: Path, *, other_provider: str = "test", unique: bool = False
) -> tuple[Path, Path]:
    focus = tmp_path / "focus"
    other = tmp_path / "other"
    if unique:
        _index(focus, 12, vectors=[_unit(0.20 - index * 0.01) for index in range(12)])
        _index(
            other,
            12,
            vectors=[_unit(0.95 - index * 0.01) for index in range(12)],
            provider=other_provider,
        )
    else:
        _index(focus, 12, [0.0, 1.0, 0.0, 0.0])
        _index(other, 12, [1.0, 0.0, 0.0, 0.0], provider=other_provider)
    _write_catalog(
        focus,
        [
            {"id": "focus", "root": "."},
            {"id": "other", "root": str(other.resolve())},
        ],
    )
    return focus, other


def _run(**kwargs: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "services": None,
        "path_filter": None,
        "page_size": 10,
        "offset": 0,
        "scope": "all",
        "group": None,
        "repos": None,
        "strategy": "single_hop",
        "vector_source": "db",
        "commit_range": None,
        "commit_hash": None,
        "last_n_commits": None,
    }
    defaults.update(kwargs)
    return asyncio.run(federated_search(**defaults))


def _ids(rows: list[dict[str, Any]]) -> list[tuple[str, int]]:
    return [(str(row["repo"]), int(row["chunk_id"])) for row in rows]


def test_search_schema_hides_the_owner_channel() -> None:
    schema = TOOL_REGISTRY["search"].parameters
    assert "chunkhound_owner_rows" not in schema["properties"]
    assert "chunkhound_owner_merge" not in schema["properties"]
    assert schema.get("additionalProperties") is not False
    assert "scope" in schema["properties"]


def test_no_catalog_search_keeps_today_keys(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _index(root, 2, [1.0, 0.0, 0.0, 0.0])
    db_path = root / ".chunkhound" / "db" / "chunks.db"
    provider = DuckDBProvider(db_path=db_path, base_directory=root)
    provider.connect()
    try:
        embed = FixedEmbed(rerank=False)
        service = SearchService(provider, embed, None)
        services = DatabaseServices(provider, None, service, None)
        config = _config(root)
        semantic = asyncio.run(
            search_impl(
                services,
                _manager(embed),
                "semantic",
                "fn",
                page_size=5,
                config=config,
            )
        )
        regex = asyncio.run(
            search_impl(
                services,
                _manager(embed),
                "regex",
                "def fn_",
                page_size=5,
                config=config,
            )
        )
    finally:
        provider.disconnect()
    for page in (semantic, regex):
        assert set(page) == {"results", "pagination"}
        assert page["results"]
        assert "repo" not in page["results"][0]


def test_focus_matches_search_service_not_a_wider_merge(tmp_path: Path) -> None:
    focus, _other = _pair(tmp_path)
    db_path = focus / ".chunkhound" / "db" / "chunks.db"
    embed = FixedEmbed(rerank=False)
    provider = DuckDBProvider(
        db_path=db_path,
        base_directory=focus,
        config=DatabaseConfig(path=db_path.parent, provider="duckdb", read_only=True),
    )
    provider.connect()
    try:
        service = SearchService(provider, embed, None)
        services = DatabaseServices(provider, None, service, None)
        direct, _pagination = asyncio.run(
            service.search_semantic(
                query="fn",
                page_size=4,
                offset=0,
                force_strategy="single_hop",
                raise_on_error=True,
            )
        )
        page = _run(
            services=services,
            embedding_manager=_manager(embed),
            config=_config(focus),
            search_type="semantic",
            query="fn",
            page_size=4,
            scope=None,
            strategy="single_hop",
        )
    finally:
        provider.disconnect()
    assert [int(row["chunk_id"]) for row in page["results"]] == [
        int(row["chunk_id"]) for row in direct
    ]
    assert [row["similarity"] for row in page["results"]] == [
        row["similarity"] for row in direct
    ]
    assert all(row["identity"] == f"focus:{row['chunk_id']}" for row in page["results"])
    assert {row["repo"] for row in page["results"]} == {"focus"}


def test_reranking_search_service_differs_from_raw_cosine(tmp_path: Path) -> None:
    root = tmp_path / "focus"
    root.mkdir()
    (root / "mod.py").write_text(
        'def auth_gate(value):\n    return "authentication"\n\n'
        "def other(value):\n    return value\n"
    )
    db_path = root / ".chunkhound" / "db" / "chunks.db"
    db_path.parent.mkdir(parents=True)
    db = DuckDBProvider(db_path=db_path, base_directory=root)
    db.connect()
    try:
        coordinator = IndexingCoordinator(db, root)
        result = asyncio.run(
            coordinator.process_file(root / "mod.py", skip_embeddings=True)
        )
        chunks = db.get_chunks_by_file_id(result["file_id"], as_model=False)
        by_symbol = {str(chunk["symbol"]): chunk for chunk in chunks}
        db.insert_embeddings_batch(
            [
                {
                    "chunk_id": int(by_symbol["auth_gate"]["id"]),
                    "provider": "test",
                    "model": "mini",
                    "embedding": [0.0, 1.0, 0.0, 0.0],
                    "dims": 4,
                },
                {
                    "chunk_id": int(by_symbol["other"]["id"]),
                    "provider": "test",
                    "model": "mini",
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                    "dims": 4,
                },
            ]
        )
    finally:
        db.disconnect()
    _write_catalog(root, [{"id": "focus", "root": "."}])
    embed = FixedEmbed(rerank=True)
    provider = DuckDBProvider(
        db_path=db_path,
        base_directory=root,
        config=DatabaseConfig(path=db_path.parent, provider="duckdb", read_only=True),
    )
    provider.connect()
    try:
        raw, _pagination = provider.search_semantic(
            [1.0, 0.0, 0.0, 0.0],
            provider="test",
            model="mini",
            page_size=2,
        )
        service = SearchService(provider, embed, None)
        services = DatabaseServices(provider, None, service, None)
        direct, _direct_page = asyncio.run(
            service.search_semantic(query="authentication", page_size=2, offset=0)
        )
        page = _run(
            services=services,
            embedding_manager=_manager(embed),
            config=_config(root),
            search_type="semantic",
            query="authentication",
            page_size=2,
            scope=None,
            strategy=None,
        )
    finally:
        provider.disconnect()
    assert int(raw[0]["chunk_id"]) == int(by_symbol["other"]["id"])
    assert [int(row["chunk_id"]) for row in page["results"]] == [
        int(row["chunk_id"]) for row in direct
    ]
    assert int(page["results"][0]["chunk_id"]) == int(by_symbol["auth_gate"]["id"])


def test_two_repo_quota_offset_and_rerank_keep_the_set(tmp_path: Path) -> None:
    focus, _other = _pair(tmp_path, unique=True)
    embed = FixedEmbed(rerank=False)
    config = _config(focus)
    manager = _manager(embed)
    common = {
        "embedding_manager": manager,
        "config": config,
        "search_type": "semantic",
        "query": "fn",
    }
    first = _run(**common, page_size=2)
    assert [row["repo"] for row in first["results"]] == ["focus", "other"]
    block0 = _run(**common, page_size=10)
    block1 = _run(**common, page_size=10, offset=10)
    window = _run(**common, page_size=10, offset=5)
    assert (
        _ids(window["results"])
        == _ids(block0["results"])[5:] + _ids(block1["results"])[:5]
    )
    assert window["pagination"]["offset"] == 5
    assert window["pagination"]["total"] == block0["pagination"]["total"]
    assert "total" in window["pagination"]

    reversing = FixedEmbed(rerank=True, reverse=True)
    original = _run(**common, page_size=4)
    reranked = _run(
        **{**common, "embedding_manager": _manager(reversing)},
        page_size=4,
        strategy=None,
    )
    assert set(_ids(reranked["results"])) == set(_ids(original["results"]))
    assert _ids(reranked["results"]) != _ids(original["results"])
    assert all("score" in row for row in reranked["results"])
    assert [row["similarity"] for row in reranked["results"]] != [
        row["score"] for row in reranked["results"]
    ]
    empty = _run(**common, page_size=0)
    assert empty["results"] == []


def test_different_space_is_excluded_from_semantic_not_regex(tmp_path: Path) -> None:
    focus, _other = _pair(tmp_path, other_provider="other")
    config = _config(focus)
    embed = FixedEmbed()
    semantic = _run(
        embedding_manager=_manager(embed),
        config=config,
        search_type="semantic",
        query="fn",
        page_size=10,
    )
    assert semantic["repos"]["excluded_spaces"] == ["other"]
    assert {"id": "other", "reason": "excluded_space"} in semantic["repos"]["skipped"]
    assert {row["repo"] for row in semantic["results"]} == {"focus"}
    regex = _run(
        embedding_manager=_manager(embed),
        config=config,
        search_type="regex",
        query="def fn_",
        page_size=30,
    )
    assert regex["repos"]["excluded_spaces"] == []
    assert "other" in regex["repos"]["included"]
    assert all("similarity" not in row for row in regex["results"])
    assert any(row["repo"] == "other" for row in regex["results"])


def test_one_repo_regex_keeps_similarity(tmp_path: Path) -> None:
    root = tmp_path / "focus"
    _index(root, 2, [1.0, 0.0, 0.0, 0.0])
    _write_catalog(root, [{"id": "focus", "root": "."}])
    page = _run(
        embedding_manager=_manager(FixedEmbed()),
        config=_config(root),
        search_type="regex",
        query="def fn_",
        scope=None,
        page_size=5,
    )
    assert page["results"]
    assert all("similarity" in row for row in page["results"])
    assert all(row["identity"] == f"focus:{row['chunk_id']}" for row in page["results"])


def test_wider_commit_range_errors_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    focus, _other = _pair(tmp_path)

    def fail_connect(self: DuckDBProvider) -> None:
        raise AssertionError("connect")

    monkeypatch.setattr(DuckDBProvider, "connect", fail_connect)
    with pytest.raises(ValueError, match="single-repo"):
        _run(
            embedding_manager=_manager(FixedEmbed()),
            config=_config(focus),
            search_type="regex",
            query="def fn_",
            vector_source="diff",
            commit_range="HEAD~1..HEAD",
        )


def test_single_repo_commit_range_builds_transient_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "focus"
    root.mkdir()
    _git_commit(root, "def a():\n    return 1\n")
    _git_commit(root, "def a():\n    return 2\n")
    _index_existing(root)
    _write_catalog(root, [{"id": "focus", "root": "."}])
    constructed: list[Any] = []
    from chunkhound.services.transient_search_service import TransientSearchService

    class Spy(TransientSearchService):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            constructed.append(kwargs or args)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        "chunkhound.services.transient_search_service.TransientSearchService",
        Spy,
    )
    try:
        _run(
            embedding_manager=_manager(FixedEmbed()),
            config=_config(root),
            search_type="semantic",
            query="return",
            scope=None,
            strategy="single_hop",
            vector_source="diff",
            commit_range="HEAD~1..HEAD",
        )
    except FederationError:
        pass
    assert constructed


def test_held_connect_skips_without_wal_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    focus, other = _pair(tmp_path)
    calls: list[str] = []
    real = DuckDBProvider.connect

    def connect(self: DuckDBProvider) -> None:
        if self.db_path == (other / ".chunkhound" / "db" / "chunks.db").resolve() or (
            Path(self.db_path).resolve()
            == (other / ".chunkhound" / "db" / "chunks.db").resolve()
        ):
            raise RuntimeError(
                "Cannot open file: The process cannot access the file "
                "because it is being used by another process"
            )
        real(self)

    def wal(self: Any) -> None:
        calls.append("wal")

    monkeypatch.setattr(DuckDBProvider, "connect", connect)
    monkeypatch.setattr(
        "chunkhound.providers.database.duckdb.connection_manager."
        "DuckDBConnectionManager._handle_wal_corruption",
        wal,
    )
    page = _run(
        embedding_manager=_manager(FixedEmbed()),
        config=_config(focus),
        search_type="regex",
        query="def fn_",
        page_size=5,
    )
    assert calls == []
    assert {"id": "other", "reason": "held"} in page["repos"]["skipped"]
    assert "focus" in page["repos"]["included"]


def test_lease_errors_skip_one_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chunkhound_native as native

    focus, other = _pair(tmp_path)
    other_db = str((other / ".chunkhound" / "db" / "chunks.db").resolve())
    real = native.acquire_database_lease

    def acquire(path: str) -> Any:
        if str(Path(path).resolve()) == other_db:
            raise native.DatabaseBusyError("busy")
        return real(path)

    monkeypatch.setattr(native, "acquire_database_lease", acquire)
    page = _run(
        embedding_manager=_manager(FixedEmbed()),
        config=_config(focus),
        search_type="regex",
        query="def fn_",
        page_size=5,
    )
    assert {"id": "other", "reason": "busy"} in page["repos"]["skipped"]
    assert "focus" in page["repos"]["included"]

    def filesystem(path: str) -> Any:
        if str(Path(path).resolve()) == other_db:
            raise native.DatabaseFilesystemError("fs")
        return real(path)

    monkeypatch.setattr(native, "acquire_database_lease", filesystem)
    page = _run(
        embedding_manager=_manager(FixedEmbed()),
        config=_config(focus),
        search_type="regex",
        query="def fn_",
        page_size=5,
    )
    assert {"id": "other", "reason": "filesystem"} in page["repos"]["skipped"]

    def interrupted(path: str) -> Any:
        if str(Path(path).resolve()) == other_db:
            raise native.DatabaseInterruptedError("stop")
        return real(path)

    monkeypatch.setattr(native, "acquire_database_lease", interrupted)
    page = _run(
        embedding_manager=_manager(FixedEmbed()),
        config=_config(focus),
        search_type="regex",
        query="def fn_",
        page_size=5,
    )
    assert {"id": "other", "reason": "interrupted"} in page["repos"]["skipped"]

    def layout(path: str) -> Any:
        if str(Path(path).resolve()) == other_db:
            raise native.DatabaseLayoutError("layout")
        return real(path)

    monkeypatch.setattr(native, "acquire_database_lease", layout)
    page = _run(
        embedding_manager=_manager(FixedEmbed()),
        config=_config(focus),
        search_type="regex",
        query="def fn_",
        page_size=5,
    )
    assert {"id": "other", "reason": "layout"} in page["repos"]["skipped"]


def test_shared_lease_blocks_install_until_disconnect(tmp_path: Path) -> None:
    import chunkhound_native as native
    from chunkhound.workspace.catalog import load_catalog

    root = tmp_path / "focus"
    _index(root, 1, [1.0, 0.0, 0.0, 0.0])
    _write_catalog(root, [{"id": "focus", "root": "."}])
    catalog = load_catalog(root)
    assert catalog is not None
    opened = asyncio.run(open_repository(catalog.repos[0]))
    assert not isinstance(opened, RepoFailure)
    try:
        with pytest.raises(native.DatabaseBusyError):
            native.acquire_install_lease(str(catalog.repos[0].db_path), "duckdb")
    finally:
        opened.close()
    native.acquire_install_lease(str(catalog.repos[0].db_path), "duckdb").close()


def test_non_member_without_a_database_does_not_mkdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunkhound.api.cli.commands.search import search_command
    from chunkhound.workspace.open import classify_cli_database

    invocation = tmp_path / "workspace"
    invocation.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _write_catalog(invocation, [{"id": "out", "root": str(outside.resolve())}])
    missing = tmp_path / "missing-db"
    config = _config(invocation, missing)

    action = asyncio.run(classify_cli_database(config))
    assert action.kind == "skip_absent"
    assert not missing.exists()

    def fail_verify(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("verify_database_exists")

    async def empty(**_kwargs: Any) -> dict[str, Any]:
        return {
            "results": [],
            "pagination": {},
            "repos": {"included": [], "skipped": [], "excluded_spaces": []},
        }

    monkeypatch.setattr(
        "chunkhound.api.cli.commands.search.verify_database_exists",
        fail_verify,
    )
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.search.federated_search",
        empty,
    )
    asyncio.run(search_command(_search_args(invocation, regex=True), config))
    assert not missing.exists()


def test_catalog_cli_keeps_parser_page_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunkhound.api.cli.commands.search import search_command

    focus, _other = _pair(tmp_path)
    seen: dict[str, Any] = {}

    async def capture(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {
            "results": [],
            "pagination": {},
            "repos": {
                "included": ["focus", "other"],
                "skipped": [],
                "excluded_spaces": [],
            },
        }

    monkeypatch.setattr(
        "chunkhound.api.cli.commands.search.federated_search",
        capture,
    )
    config = _config(focus, focus / ".chunkhound" / "db")
    args = _search_args(focus, page_size=500, scope="all", multi_hop=True)
    asyncio.run(search_command(args, config))
    assert seen["page_size"] == 500
    assert seen["scope"] == "all"
    assert seen["strategy"] == "multi_hop"


def test_mcp_search_impl_clamps_catalog_page_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    focus, _other = _pair(tmp_path)
    seen: dict[str, Any] = {}

    async def capture(**kwargs: Any) -> dict[str, Any]:
        seen["page_size"] = kwargs["page_size"]
        return {
            "results": [],
            "pagination": {
                "offset": 0,
                "page_size": kwargs["page_size"],
                "has_more": False,
            },
            "repos": {"included": ["focus"], "skipped": [], "excluded_spaces": []},
        }

    monkeypatch.setattr(
        "chunkhound.workspace.orchestrator.federated_search",
        capture,
    )
    page = asyncio.run(
        search_impl(
            None,
            _manager(FixedEmbed()),
            "regex",
            "def fn_",
            page_size=500,
            scope="all",
            config=_config(focus),
        )
    )
    assert seen["page_size"] == 100
    assert "repos" in page


def test_owner_channel_returns_rows_and_public_search_stays_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "focus"
    _index(root, 2, [1.0, 0.0, 0.0, 0.0])
    db_path = root / ".chunkhound" / "db" / "chunks.db"
    embed = FixedEmbed(rerank=True)
    provider = DuckDBProvider(db_path=db_path, base_directory=root)
    provider.connect()
    seen: list[dict[str, Any]] = []
    real = provider.search_semantic

    def search_semantic(*args: Any, **kwargs: Any) -> Any:
        seen.append(
            {
                "page_size": kwargs.get("page_size"),
                "raise_on_error": kwargs.get("raise_on_error"),
            }
        )
        return real(*args, **kwargs)

    monkeypatch.setattr(provider, "search_semantic", search_semantic)
    try:
        service = SearchService(provider, embed, None)
        services = DatabaseServices(provider, None, service, None)
        seen_limits: list[dict[str, Any]] = []
        real_semantic = service.search_semantic

        async def wrapped_semantic(*args: Any, **kwargs: Any) -> Any:
            seen_limits.append(kwargs)
            return await real_semantic(*args, **kwargs)

        service.search_semantic = wrapped_semantic  # type: ignore[method-assign]
        public = asyncio.run(
            _call(tmp_path, services, embed, {"type": "semantic", "query": "fn"})
        )
        owner = asyncio.run(
            _call(
                tmp_path,
                services,
                embed,
                {
                    "type": "semantic",
                    "query": "fn",
                    "chunkhound_owner_rows": True,
                    "page_size": 500,
                    "strategy": "single_hop",
                },
            )
        )
        unclamped = len(seen)
        merged = asyncio.run(
            _call(
                tmp_path,
                services,
                embed,
                {
                    "type": "semantic",
                    "query": "fn",
                    "chunkhound_owner_rows": True,
                    "chunkhound_owner_merge": True,
                    "page_size": 500,
                },
            )
        )
        bad_filter = asyncio.run(
            _call(
                tmp_path,
                services,
                embed,
                {
                    "type": "semantic",
                    "query": "fn",
                    "chunkhound_owner_rows": True,
                    "chunkhound_owner_merge": True,
                    "path": "../secret",
                },
            )
        )
        limited = asyncio.run(
            _call(
                tmp_path,
                services,
                embed,
                {
                    "type": "semantic",
                    "query": "fn",
                    "chunkhound_owner_rows": True,
                    "strategy": "multi_hop",
                    "time_limit": 9.0,
                    "result_limit": 100,
                },
            )
        )
    finally:
        provider.disconnect()

    assert public.is_error is False
    public_text = public.content[0].text
    assert public_text.startswith("## `")
    payload = json.loads(owner.content[0].text)
    row = payload["results"][0]
    assert isinstance(row["chunk_id"], int)
    assert isinstance(row["similarity"], float)
    assert row["content"]
    assert "\\" not in row["file_path"]
    assert row["file_path"].endswith(".py")
    assert "start_line" in row and "end_line" in row
    assert payload["embedding_space"] == {
        "provider": "test",
        "model": "mini",
        "dims": 4,
    }
    assert payload["embedding_groups"][0]["latest"] is not None
    assert any(call["page_size"] == 500 for call in seen[:unclamped])
    merged_payload = json.loads(merged.content[0].text)
    assert merged_payload["results"]
    assert seen[unclamped]["page_size"] == 100
    assert seen[unclamped]["raise_on_error"] is True
    assert bad_filter.is_error is True
    assert limited.is_error is False
    assert any(
        item.get("time_limit") == 9.0 and item.get("result_limit") == 100
        for item in seen_limits
    )


def test_daemon_owner_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import duckdb

    from chunkhound.daemon.discovery import DaemonDiscovery
    from tests.helpers.daemon_test_helpers import runtime_dir_env

    focus, other = _pair(tmp_path)
    focus_db = focus / ".chunkhound" / "db" / "chunks.db"
    calls: list[dict[str, Any]] = []

    async def owner(lock: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        offset = int(kwargs["offset"])
        batch = [
            {
                "chunk_id": offset + index,
                "content": "fn",
                "similarity": 0.2,
                "file_path": "mod.py",
                "start_line": 1,
                "end_line": 2,
            }
            for index in range(100)
        ]
        return {
            "results": batch,
            "pagination": {
                "offset": offset,
                "page_size": kwargs["page_size"],
                "has_more": offset < 100,
                "total": 250,
            },
            "embedding_space": {"provider": "test", "model": "mini", "dims": 4},
            "embedding_groups": [
                {
                    "provider": "test",
                    "model": "mini",
                    "dims": 4,
                    "count": 12,
                    "latest": "2020-01-01T00:00:00",
                }
            ],
        }

    async def ping(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr("chunkhound.workspace.orchestrator.owner_search", owner)
    monkeypatch.setattr("chunkhound.workspace.open.owner_search", owner)
    monkeypatch.setattr("chunkhound.daemon.ipc.authenticated_ping", ping)
    runtime = tmp_path / "runtime"
    real_connect = duckdb.connect

    def fail_focus(database: str = ":memory:", *args: Any, **kwargs: Any) -> Any:
        if "focus" in str(database) and str(database).endswith("chunks.db"):
            raise AssertionError("duckdb.connect")
        return real_connect(database, *args, **kwargs)

    with runtime_dir_env(runtime):
        DaemonDiscovery(focus).write_lock(
            os.getpid(),
            "tcp:127.0.0.1:9",
            db_path=str(focus_db.resolve()),
            provider="duckdb",
        )
        monkeypatch.setattr(duckdb, "connect", fail_focus)
        page = _run(
            embedding_manager=_manager(FixedEmbed()),
            config=_config(focus),
            search_type="semantic",
            query="fn",
            page_size=500,
            scope=None,
            strategy="multi_hop",
        )
        assert len(calls) == 1
        assert calls[0]["page_size"] == 500
        assert calls[0]["merge"] is False
        assert calls[0]["strategy"] == "multi_hop"
        assert page["results"]
        assert page["results"][0]["repo"] == "focus"

        calls.clear()
        _run(
            embedding_manager=_manager(FixedEmbed()),
            config=_config(focus),
            search_type="semantic",
            query="fn",
            page_size=10,
            scope=None,
            strategy="multi_hop",
            time_limit=9.0,
            result_limit=100,
        )
        assert len(calls) == 1
        assert calls[0]["merge"] is False
        assert calls[0]["time_limit"] == 9.0
        assert calls[0]["result_limit"] == 100

        calls.clear()
        _run(
            embedding_manager=_manager(FixedEmbed()),
            config=_config(focus),
            search_type="semantic",
            query="fn",
            page_size=150,
            scope="all",
            strategy=None,
        )
        assert calls
        assert all(item["page_size"] == 100 and item["merge"] is True for item in calls)
        assert all(item["strategy"] == "single_hop" for item in calls)
        assert all("time_limit" not in item for item in calls)
        assert all("result_limit" not in item for item in calls)
        assert [item["offset"] for item in calls] == list(
            range(0, 100 * len(calls), 100)
        )

        calls.clear()

        async def mismatch(lock: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            payload = await owner(lock, **kwargs)
            payload["embedding_space"] = {
                "provider": "other",
                "model": "mini",
                "dims": 4,
            }
            return payload

        monkeypatch.setattr("chunkhound.workspace.orchestrator.owner_search", mismatch)
        monkeypatch.setattr("chunkhound.workspace.open.owner_search", mismatch)
        with pytest.raises(FederationError, match="excluded_space"):
            _run(
                embedding_manager=_manager(FixedEmbed()),
                config=_config(focus),
                search_type="semantic",
                query="fn",
                scope=None,
            )

        discovery = DaemonDiscovery(focus)
        lock_path = discovery.get_lock_path()
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        lock.pop("db_path", None)
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        ping_calls: list[int] = []

        async def count_ping(*_args: Any, **_kwargs: Any) -> bool:
            ping_calls.append(1)
            return True

        monkeypatch.setattr("chunkhound.daemon.ipc.authenticated_ping", count_ping)
        with pytest.raises(FederationError, match="unverified_owner"):
            _run(
                embedding_manager=_manager(FixedEmbed()),
                config=_config(focus),
                search_type="regex",
                query="def fn_",
                scope=None,
            )
        assert ping_calls == []

        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        lock["db_path"] = str(focus_db.resolve())
        lock["process_started_at"] = 0
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        monkeypatch.setattr(duckdb, "connect", real_connect)
        page = _run(
            embedding_manager=_manager(FixedEmbed()),
            config=_config(focus),
            search_type="regex",
            query="def fn_",
            scope=None,
            page_size=3,
        )
        assert ping_calls == []
        assert page["results"]

        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        lock["pid"] = 2**22
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        page = _run(
            embedding_manager=_manager(FixedEmbed()),
            config=_config(focus),
            search_type="regex",
            query="def fn_",
            scope=None,
            page_size=3,
        )
        assert ping_calls == []
        assert page["results"]

        DaemonDiscovery(focus).write_lock(
            os.getpid(),
            "tcp:127.0.0.1:9",
            db_path=str(focus_db.resolve()),
            provider="duckdb",
        )
        lock = json.loads(discovery.get_lock_path().read_text(encoding="utf-8"))
        lock["project_dir"] = str(other.resolve())
        discovery.get_lock_path().write_text(json.dumps(lock), encoding="utf-8")
        with pytest.raises(FederationError, match="nested_catalog"):
            _run(
                embedding_manager=_manager(FixedEmbed()),
                config=_config(focus),
                search_type="regex",
                query="def fn_",
                scope=None,
            )
        assert ping_calls == []


def test_one_repo_search_uses_research_config(tmp_path: Path) -> None:
    """A new one-repo SearchService reads config.research, not the 100-row cap."""
    focus = tmp_path / "focus"
    count = 101
    _index(focus, count, [1.0, 0.0, 0.0, 0.0])
    _write_catalog(focus, [{"id": "focus", "root": "."}])
    config = Config(
        target_dir=focus,
        skip_layers=_SKIPS,
        research={"exhaustive_mode": True},
    )
    page = _run(
        embedding_manager=_manager(FixedEmbed(rerank=True)),
        config=config,
        search_type="semantic",
        query="fn",
        page_size=40,
        scope=None,
        strategy="multi_hop",
    )
    assert page["pagination"]["total"] > 100
    assert len(page["results"]) == 40
    assert page["results"][0]["repo"] == "focus"


def test_cli_search_output_names_repo_and_skips() -> None:
    from chunkhound.api.cli.commands.search import _format_search_results
    from chunkhound.api.cli.utils.rich_output import RichOutputFormatter

    lines: list[str] = []
    formatter = RichOutputFormatter(verbose=False)
    formatter.info = lines.append  # type: ignore[method-assign]
    _format_search_results(
        formatter,
        {
            "results": [
                {
                    "file_path": "pkg/auth.py",
                    "content": "def authenticate():\n    return 1\n",
                    "repo": "focus",
                    "similarity": 0.5,
                    "start_line": 1,
                    "end_line": 2,
                }
            ],
            "pagination": {
                "offset": 0,
                "page_size": 10,
                "has_more": False,
                "total": 1,
            },
            "repos": {
                "included": ["focus"],
                "skipped": [{"id": "other", "reason": "held"}],
                "excluded_spaces": ["tail"],
            },
        },
        "auth",
        False,
    )
    text = "\n".join(lines)
    assert "focus:" in text
    assert "auth.py" in text
    assert "Skipped: other (held)" in text
    assert "Excluded embedding spaces: tail" in text

    lines.clear()
    _format_search_results(
        formatter,
        {
            "results": [],
            "pagination": {},
            "repos": {
                "skipped": [{"id": "other", "reason": "ping_failed"}],
                "excluded_spaces": ["tail"],
            },
        },
        "auth",
        False,
    )
    empty = "\n".join(lines)
    assert "No results found" in empty
    assert "Skipped: other (ping_failed)" in empty
    assert "Excluded embedding spaces: tail" in empty


def test_live_unpingable_focus_is_not_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunkhound.api.cli.commands.research import research_command
    from chunkhound.api.cli.commands.search import search_command
    from chunkhound.daemon.discovery import DaemonDiscovery
    from chunkhound.workspace.open import classify_cli_database
    from tests.helpers.daemon_test_helpers import runtime_dir_env

    focus = tmp_path / "focus"
    _index(focus, 1, [1.0, 0.0, 0.0, 0.0])
    _write_catalog(focus, [{"id": "focus", "root": "."}])
    database = focus / ".chunkhound" / "db" / "chunks.db"
    config = _config(focus, focus / ".chunkhound" / "db")

    async def no_ping(*_args: Any, **_kwargs: Any) -> bool:
        return False

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("local database open")

    async def empty_search(**_kwargs: Any) -> dict[str, Any]:
        return {
            "results": [],
            "pagination": {},
            "repos": {"included": ["focus"], "skipped": [], "excluded_spaces": []},
        }

    async def empty_research(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr("chunkhound.daemon.ipc.authenticated_ping", no_ping)
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.search.verify_database_exists", fail
    )
    monkeypatch.setattr("chunkhound.api.cli.commands.search.create_services", fail)
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.verify_database_exists", fail
    )
    monkeypatch.setattr("chunkhound.api.cli.commands.research.create_services", fail)
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.setup_embedding_manager",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.setup_llm_manager",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.search.federated_search", empty_search
    )
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.run_research", empty_research
    )

    research_args = Namespace(
        query="how does auth work?",
        path_filter=None,
        verbose=False,
        commit_range=None,
        commit_hash=None,
        last_n_commits=None,
        vector_source="db",
        previous_query=None,
        scope=None,
        group=None,
        repos=None,
        expand=False,
    )
    with runtime_dir_env(tmp_path / "runtime"):
        DaemonDiscovery(focus).write_lock(
            os.getpid(),
            "tcp:127.0.0.1:9",
            db_path=str(database.resolve()),
            provider="duckdb",
        )
        action = asyncio.run(classify_cli_database(config))
        assert action.kind == "skip_owner"
        asyncio.run(search_command(_search_args(focus, regex=True), config))
        asyncio.run(research_command(research_args, config))

        discovery = DaemonDiscovery(focus)
        lock = json.loads(discovery.get_lock_path().read_text(encoding="utf-8"))
        lock["process_started_at"] = "unknown"
        discovery.get_lock_path().write_text(json.dumps(lock), encoding="utf-8")
        action = asyncio.run(classify_cli_database(config))
        assert action.kind == "skip_owner"
        asyncio.run(search_command(_search_args(focus, regex=True), config))
        asyncio.run(research_command(research_args, config))


def _search_args(
    path: Path,
    *,
    regex: bool = False,
    page_size: int = 10,
    scope: str | None = None,
    multi_hop: bool = False,
) -> Namespace:
    return Namespace(
        query="fn",
        path=path,
        regex=regex,
        semantic=not regex and not multi_hop,
        single_hop=False,
        multi_hop=multi_hop,
        page_size=page_size,
        offset=0,
        path_filter=None,
        verbose=False,
        scope=scope,
        group=None,
        repos=None,
        commit_range=None,
        commit_hash=None,
        last_n_commits=None,
        vector_source="db",
    )


async def _call(
    tmp_path: Path,
    services: DatabaseServices,
    embed: FixedEmbed,
    arguments: dict[str, Any],
) -> Any:
    from chunkhound.mcp_server.stdio import StdioMCPServer
    from tests.utils.mcp_session import call_tool

    server = StdioMCPServer(_config(tmp_path))
    server.services = services
    server.embedding_manager = _manager(embed)
    server._initialization_complete.set()
    return await call_tool(server, "search", arguments)


def _git_commit(root: Path, text: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "mod.py").write_text(text)
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = "Test"
    env["GIT_AUTHOR_EMAIL"] = "t@example.com"
    env["GIT_COMMITTER_NAME"] = "Test"
    env["GIT_COMMITTER_EMAIL"] = "t@example.com"
    if not (root / ".git").exists():
        subprocess.run(
            ["git", "init"], cwd=root, check=True, env=env, capture_output=True
        )
    subprocess.run(
        ["git", "add", "mod.py"], cwd=root, check=True, env=env, capture_output=True
    )
    subprocess.run(
        ["git", "commit", "-m", "update"],
        cwd=root,
        check=True,
        env=env,
        capture_output=True,
    )


def _index_existing(root: Path) -> None:
    pytest.importorskip("duckdb")
    db_path = root / ".chunkhound" / "db" / "chunks.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = DuckDBProvider(db_path=db_path, base_directory=root)
    db.connect()
    try:
        coordinator = IndexingCoordinator(db, root)
        result = asyncio.run(
            coordinator.process_file(root / "mod.py", skip_embeddings=True)
        )
        chunks = db.get_chunks_by_file_id(result["file_id"], as_model=False)
        assert chunks
        db.insert_embeddings_batch(
            [
                {
                    "chunk_id": int(chunk["id"]),
                    "provider": "test",
                    "model": "mini",
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                    "dims": 4,
                }
                for chunk in chunks
            ]
        )
    finally:
        db.disconnect()


def test_project_groups_file_does_not_block_a_forwarded_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A groups overlay at a repo root is not a nested catalog."""
    from chunkhound.daemon.discovery import DaemonDiscovery
    from chunkhound.workspace.catalog import CatalogRepo
    from chunkhound.workspace.open import repository_access
    from tests.helpers.daemon_test_helpers import runtime_dir_env

    root = tmp_path / "repo"
    db = root / ".chunkhound" / "db" / "chunks.db"
    db.parent.mkdir(parents=True)
    db.write_text("", encoding="utf-8")
    overlay = root / ".chunkhound-workspace.json"
    overlay.write_text(
        json.dumps({"version": 1, "groups": {"daily": ["repo"]}}),
        encoding="utf-8",
    )
    repo = CatalogRepo(
        id="repo",
        root=root.resolve(),
        groups=("daily",),
        db_path=db.resolve(),
        provider="duckdb",
    )

    async def ping(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr("chunkhound.daemon.ipc.authenticated_ping", ping)
    with runtime_dir_env(tmp_path / "runtime"):
        discovery = DaemonDiscovery(root)
        discovery.write_lock(
            os.getpid(),
            "tcp:127.0.0.1:9",
            db_path=str(db.resolve()),
            provider="duckdb",
        )
        lock_path = discovery.get_lock_path()
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        lock["project_dir"] = str((tmp_path / "other").resolve())
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        access = asyncio.run(repository_access(repo))
        assert access.mode == "forward"

        overlay.write_text(
            json.dumps({"version": 1, "repos": [{"id": "repo", "root": "."}]}),
            encoding="utf-8",
        )
        blocked = asyncio.run(repository_access(repo))
    assert blocked.mode == "skip"
    assert blocked.failure is not None
    assert blocked.failure.reason == "nested_catalog"
