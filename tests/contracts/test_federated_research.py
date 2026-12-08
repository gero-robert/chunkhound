"""Contract: research keeps two repos apart and expands by one."""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from chunkhound.api.cli.parsers import create_parser
from chunkhound.api.cli.parsers.doc_metadata import get_command_examples
from chunkhound.core.config.config import Config
from chunkhound.embeddings import EmbeddingManager
from chunkhound.interfaces.embedding_provider import RerankResult
from chunkhound.llm_manager import LLMManager
from chunkhound.mcp_server.tools import deep_research_impl
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator
from chunkhound.workspace.catalog import catalog_path
from chunkhound.workspace.research import read_repo_source
from tests.fixtures.fake_providers import FakeLLMProvider

_SKIPS = {"env", "global", "local_config", "config_file", "cli"}
_QUERY = "how does authentication work"
_RELATIVE = "pkg/auth.py"


class _Embed:
    """Constant query vector. Rerank keeps chunks that mention authentication."""

    def __init__(self) -> None:
        self.name = "test"
        self.model = "mini"
        self.dims = 4
        self.native_dims = 4

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_query(texts)

    async def embed_batch(
        self, texts: list[str], batch_size: int | None = None
    ) -> list[list[float]]:
        del batch_size
        # Distinct points so clustering two short files does not see one vector.
        vectors = (
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )
        return [list(vectors[index % len(vectors)]) for index in range(len(texts))]

    def supports_reranking(self) -> bool:
        return True

    async def rerank(
        self, query: str, documents: list[str], top_k: int | None = None
    ) -> list[RerankResult]:
        del query, top_k
        return [
            RerankResult(
                index=index,
                score=1.0 if "authentication" in document else 0.0,
            )
            for index, document in enumerate(documents)
        ]


class _MarkerLLM(FakeLLMProvider):
    """Echo file markers that reached the synthesis prompt."""

    async def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_completion_tokens: int = 4096,
        timeout: int | None = None,
    ):
        response = await super().complete(
            prompt, system, max_completion_tokens, timeout
        )
        found = [
            marker
            for marker in (
                "FOCUS_MARKER",
                "OTHER_MARKER",
                "EXTRA_MARKER",
                "TAIL_MARKER",
            )
            if marker in prompt or (system is not None and marker in system)
        ]
        if found:
            response.content = response.content + "\n" + " ".join(found)
        return response

    async def complete_structured(
        self,
        prompt: str,
        json_schema: dict[str, Any],
        system: str | None = None,
        max_completion_tokens: int = 4096,
    ) -> dict[str, Any]:
        del prompt, system, max_completion_tokens
        properties = json_schema.get("properties") or {}
        if "gaps" in properties:
            return {
                "gaps": [
                    {
                        "query": _QUERY,
                        "rationale": "authentication",
                        "confidence": 0.9,
                    }
                ]
            }
        if "questions" in properties:
            return {"questions": [_QUERY], "reasoning": "authentication"}
        if "unified_query" in properties:
            return {"unified_query": _QUERY}
        return {"queries": [_QUERY]}


def _manager() -> EmbeddingManager:
    manager = EmbeddingManager()
    manager.register_provider(_Embed(), set_default=True)
    return manager


def _config(directory: Path, algorithm: str, database: Path | None = None) -> Config:
    kwargs: dict[str, Any] = {"research": {"algorithm": algorithm}}
    if database is not None:
        kwargs["database"] = {"path": str(database), "provider": "duckdb"}
    return Config(target_dir=directory, skip_layers=_SKIPS, **kwargs)


def _write_catalog(directory: Path, repos: list[dict[str, Any]]) -> None:
    catalog_path(directory).write_text(
        json.dumps({"version": 1, "repos": repos}),
        encoding="utf-8",
    )


def _source(marker: str) -> str:
    return (
        "def authenticate(user):\n"
        f'    """authentication {marker}"""\n'
        "    import os\n"
        "    return os.name\n"
    )


async def _index(root: Path, marker: str, vector: list[float]) -> Path:
    pytest.importorskip("duckdb")
    root.mkdir(parents=True, exist_ok=True)
    source = root / _RELATIVE
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(_source(marker), encoding="utf-8")
    db_path = root / ".chunkhound" / "db" / "chunks.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = DuckDBProvider(db_path=db_path, base_directory=root)
    db.connect()
    try:
        coordinator = IndexingCoordinator(db, root)
        result = await coordinator.process_file(source, skip_embeddings=True)
        chunks = db.get_chunks_by_file_id(result["file_id"], as_model=False)
        assert chunks
        db.insert_embeddings_batch(
            [
                {
                    "chunk_id": int(chunk["id"]),
                    "provider": "test",
                    "model": "mini",
                    "embedding": list(vector),
                    "dims": 4,
                }
                for chunk in chunks
            ]
        )
    finally:
        db.disconnect()
    return db_path


def _llm() -> LLMManager:
    def _fake_create_provider(self: Any, provider_config: dict[str, Any]) -> _MarkerLLM:
        del self, provider_config
        return _MarkerLLM()

    original = LLMManager._create_provider
    LLMManager._create_provider = _fake_create_provider  # type: ignore[method-assign]
    try:
        return LLMManager(
            {"provider": "fake", "model": "fake-gpt"},
            {"provider": "fake", "model": "fake-gpt"},
        )
    finally:
        LLMManager._create_provider = original  # type: ignore[method-assign]


async def _research(**kwargs: Any) -> dict[str, Any]:
    return await deep_research_impl(
        services=None,
        embedding_manager=_manager(),
        llm_manager=_llm(),
        query=_QUERY,
        vector_source="db",
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("algorithm", ["v2", "v3"])
async def test_two_repos_keep_the_same_path(tmp_path: Path, algorithm: str) -> None:
    focus = tmp_path / "focus"
    other = tmp_path / "other"
    await _index(focus, "FOCUS_MARKER", [1.0, 0.0, 0.0, 0.0])
    other_db = await _index(other, "OTHER_MARKER", [1.0, 0.0, 0.0, 0.0])
    _write_catalog(
        focus,
        [
            {"id": "focus", "root": "."},
            {"id": "other", "root": str(other.resolve())},
        ],
    )
    import chunkhound.workspace.research as research_mod

    hops: list[str] = []
    original = research_mod.single_hop_top

    async def spy(**kwargs: Any) -> float | None:
        hops.append(str(kwargs["repo"].id))
        return await original(**kwargs)

    research_mod.single_hop_top = spy  # type: ignore[method-assign]
    try:
        result = await _research(
            config=_config(focus, algorithm),
            scope="all",
        )
    finally:
        research_mod.single_hop_top = original  # type: ignore[method-assign]

    answer = result["answer"]
    assert "focus:" in answer
    assert "other:" in answer
    assert "auth.py" in answer
    assert "FOCUS_MARKER" in answer
    assert "OTHER_MARKER" in answer
    metadata = result["metadata"]
    assert metadata["chunks_analyzed"] >= 2
    assert metadata["aggregation_stats"]["unique_chunks"] >= 2
    assert metadata["depth_reached"] <= 1
    assert hops == []

    import chunkhound_native as native

    native.acquire_install_lease(str(other_db), "duckdb").close()


@pytest.mark.asyncio
async def test_expand_adds_one_outsider_and_searches_each_once(
    tmp_path: Path,
) -> None:
    focus = tmp_path / "focus"
    other = tmp_path / "other"
    extra = tmp_path / "extra"
    tail = tmp_path / "tail"
    await _index(focus, "FOCUS_MARKER", [1.0, 0.0, 0.0, 0.0])
    await _index(other, "OTHER_MARKER", [1.0, 0.0, 0.0, 0.0])
    await _index(extra, "EXTRA_MARKER", [1.0, 0.0, 0.0, 0.0])
    await _index(tail, "TAIL_MARKER", [0.0, 1.0, 0.0, 0.0])
    _write_catalog(
        focus,
        [
            {"id": "focus", "root": "."},
            {"id": "other", "root": str(other.resolve())},
            {"id": "extra", "root": str(extra.resolve())},
            {"id": "tail", "root": str(tail.resolve())},
        ],
    )
    import chunkhound.workspace.research as research_mod

    hops: list[str] = []
    original = research_mod.single_hop_top

    async def spy(**kwargs: Any) -> float | None:
        hops.append(str(kwargs["repo"].id))
        return await original(**kwargs)

    research_mod.single_hop_top = spy  # type: ignore[method-assign]
    try:
        result = await _research(
            config=_config(focus, "v2"),
            scope="repos",
            repos=["focus", "other"],
            expand=True,
        )
    finally:
        research_mod.single_hop_top = original  # type: ignore[method-assign]

    answer = result["answer"]
    assert "EXTRA_MARKER" in answer
    assert "TAIL_MARKER" not in answer
    assert hops.count("tail") == 1
    assert hops.count("extra") == 1
    assert "focus" not in hops
    assert "other" not in hops
    assert result["metadata"]["depth_reached"] <= 1


def test_read_repo_source_refuses_map_keys_and_escapes(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    source = root / "pkg" / "auth.py"
    source.parent.mkdir(parents=True)
    source.write_text("token\n", encoding="utf-8")
    assert read_repo_source(root, "focus", "pkg/auth.py") == "token\n"
    with pytest.raises(ValueError):
        read_repo_source(root, "focus", "focus:pkg/auth.py")
    assert read_repo_source(root, "focus", "../auth.py") is None
    assert read_repo_source(root, "focus", str(source.resolve())) is None


def test_research_examples_parse() -> None:
    root = create_parser()
    sub = None
    for action in root._actions:
        if isinstance(action, argparse._SubParsersAction):
            sub = action.choices["research"]
            break
    assert sub is not None
    examples = get_command_examples(sub)
    assert any("--scope all" in example for example in examples)
    assert any("--expand" in example for example in examples)
    for example in examples:
        tokens = shlex.split(example)
        assert tokens[:2] == ["chunkhound", "research"]
        root.parse_args(tokens[1:])
    root.parse_args(["research", "q", "--scope", "group", "--group", "search"])
    root.parse_args(["research", "q", "--scope", "repos", "--repos", "chunkhound"])


def test_non_member_research_does_not_mkdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunkhound.api.cli.commands.research import research_command
    from chunkhound.workspace.open import classify_cli_database

    invocation = tmp_path / "workspace"
    invocation.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _write_catalog(invocation, [{"id": "out", "root": str(outside.resolve())}])
    missing = tmp_path / "missing-db"
    config = _config(invocation, "v1", missing)

    action = asyncio.run(classify_cli_database(config))
    assert action.kind == "skip_absent"
    assert not missing.exists()

    captured: dict[str, Any] = {}

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("local database setup")

    async def spy(*_args: Any, **kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.verify_database_exists",
        fail,
    )
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.create_services",
        fail,
    )
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.setup_embedding_manager",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.setup_llm_manager",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "chunkhound.api.cli.commands.research.run_research",
        spy,
    )
    args = argparse.Namespace(
        query="how does auth work?",
        path_filter=None,
        verbose=False,
        commit_range=None,
        commit_hash=None,
        last_n_commits=None,
        vector_source="db",
        previous_query=None,
        scope="repos",
        group=None,
        repos=["out"],
        expand=True,
    )
    asyncio.run(research_command(args, config))
    assert not missing.exists()
    assert captured["scope"] == "repos"
    assert captured["group"] is None
    assert captured["repos"] == ["out"]
    assert captured["expand"] is True


@pytest.mark.asyncio
async def test_one_open_repo_research_does_not_recurse(tmp_path: Path) -> None:
    """Research keeps using the database this process already opened."""
    from chunkhound.database_factory import DatabaseServices
    from chunkhound.services.search_service import SearchService

    focus = tmp_path / "focus"
    await _index(focus, "FOCUS_MARKER", [1.0, 0.0, 0.0, 0.0])
    _write_catalog(focus, [{"id": "focus", "root": "."}])
    db_path = focus / ".chunkhound" / "db" / "chunks.db"
    provider = DuckDBProvider(db_path=db_path, base_directory=focus)
    provider.connect()
    config = _config(focus, "v2")
    embedding_manager = _manager()
    service = SearchService(provider, embedding_manager.get_provider(), config.research)
    services = DatabaseServices(provider, None, service, None)
    try:
        result = await deep_research_impl(
            services=services,
            embedding_manager=embedding_manager,
            llm_manager=_llm(),
            query=_QUERY,
            config=config,
            vector_source="db",
        )
    finally:
        provider.disconnect()
    assert "FOCUS_MARKER" in result["answer"]
