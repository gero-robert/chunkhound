"""Contract: read-only semantic search does not rebuild HNSW or hide errors."""

import asyncio
from pathlib import Path

import pytest

from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator


def _index(tmp_path: Path) -> tuple[Path, Path]:
    pytest.importorskip("duckdb")
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "mod.py"
    source.write_text(
        "def alpha(value):\n    return value + 1\n\n"
        "def beta(value):\n    return value + 2\n"
    )
    db_path = tmp_path / "chunks.db"
    provider = DuckDBProvider(db_path=db_path, base_directory=root)
    provider.connect()
    coordinator = IndexingCoordinator(provider, root)
    result = asyncio.run(coordinator.process_file(source, skip_embeddings=True))
    chunks = provider.get_chunks_by_file_id(result["file_id"], as_model=False)
    assert chunks
    dims = 4
    provider.insert_embeddings_batch(
        [
            {
                "chunk_id": int(chunk["id"]),
                "provider": "test",
                "model": "mini",
                "embedding": [1.0, 0.0, 0.0, float(index)],
                "dims": dims,
            }
            for index, chunk in enumerate(chunks)
        ]
    )
    provider.execute_query("DROP INDEX IF EXISTS idx_hnsw_4")
    provider.disconnect()
    return root, db_path


def _hnsw_names(provider: DuckDBProvider) -> list[str]:
    rows = provider.execute_query(
        "SELECT index_name FROM duckdb_indexes() WHERE sql ILIKE '%HNSW%'"
    )
    return [str(row["index_name"]) for row in rows]


def test_readonly_search_returns_rows_without_creating_hnsw(tmp_path: Path) -> None:
    root, db_path = _index(tmp_path)
    provider = DuckDBProvider(
        db_path=db_path,
        base_directory=root,
        config=DatabaseConfig(path=tmp_path, provider="duckdb", read_only=True),
    )
    provider.connect()
    try:
        assert _hnsw_names(provider) == []
        results, pagination = provider.search_semantic(
            [1.0, 0.0, 0.0, 0.0],
            provider="test",
            model="mini",
            page_size=10,
        )
        assert results
        assert pagination["total"] >= len(results)
        assert _hnsw_names(provider) == []
    finally:
        provider.disconnect()


def test_raise_on_error_reraises_only_when_asked(tmp_path: Path) -> None:
    root, db_path = _index(tmp_path)
    provider = DuckDBProvider(db_path=db_path, base_directory=root)
    provider.connect()
    try:
        with pytest.raises(ValueError):
            provider.search_semantic(
                [1.0, 0.0, 0.0, 0.0],
                provider="test",
                model="mini",
                path_filter="../secret",
                raise_on_error=True,
            )
        results, pagination = provider.search_semantic(
            [1.0, 0.0, 0.0, 0.0],
            provider="test",
            model="mini",
            path_filter="../secret",
        )
        assert results == []
        assert pagination["total"] == 0
    finally:
        provider.disconnect()
