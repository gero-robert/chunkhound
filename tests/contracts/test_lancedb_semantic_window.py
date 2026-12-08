"""Contract: Lance semantic search pages unique ids and honors path filters."""

from pathlib import Path

import pytest

from chunkhound.core.models import Chunk, File
from chunkhound.core.types.common import ChunkType, Language


def _provider(tmp_path: Path):
    pytest.importorskip("lancedb")
    from chunkhound.core.config.database_config import DatabaseConfig
    from chunkhound.providers.database.lancedb_provider import LanceDBProvider

    config = DatabaseConfig(path=tmp_path, provider="lancedb")
    provider = LanceDBProvider(str(config.get_db_path()), base_directory=tmp_path)
    provider.connect()
    return provider


def _file(provider, path: str) -> int:
    return provider.insert_file(
        File(path=path, mtime=1.0, language=Language.PYTHON, size_bytes=10)
    )


def _chunk(file_id: int, name: str) -> Chunk:
    return Chunk(
        file_id=file_id,
        code=f"def {name}(): return {name!r}",
        start_line=1,
        end_line=1,
        chunk_type=ChunkType.FUNCTION,
        language=Language.PYTHON,
        symbol=name,
    )


def test_provider_past_the_first_hundred_rows_is_searchable(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    try:
        file_id = _file(provider, "mod.py")
        chunks = [_chunk(file_id, f"early_{index}") for index in range(100)]
        chunks.append(_chunk(file_id, "late_only"))
        chunk_ids = provider.insert_chunks_batch(chunks)
        dims = 4
        embeddings = [
            {
                "chunk_id": chunk_id,
                "provider": "early",
                "model": "mini",
                "dims": dims,
                "embedding": [1.0, 0.0, 0.0, 0.0],
            }
            for chunk_id in chunk_ids[:-1]
        ]
        embeddings.append(
            {
                "chunk_id": chunk_ids[-1],
                "provider": "late",
                "model": "mini",
                "dims": dims,
                "embedding": [0.0, 1.0, 0.0, 0.0],
            }
        )
        provider.insert_embeddings_batch(embeddings)
        groups = provider.get_embedding_model_counts()
        assert any(
            group["provider"] == "late" and group["model"] == "mini" and group["count"]
            for group in groups
        )

        def _head_must_not_run(*_args, **_kwargs):
            raise RuntimeError("semantic search must not sample head()")

        provider._chunks_table.head = _head_must_not_run
        results, _pagination = provider.search_semantic(
            [0.0, 1.0, 0.0, 0.0],
            provider="late",
            model="mini",
            page_size=5,
        )
        assert [row["chunk_id"] for row in results] == [chunk_ids[-1]]
        assert results[0]["content"]
    finally:
        provider.disconnect()


def test_path_filter_matches_segments_not_prefixes(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    try:
        src_id = _file(provider, "src/a.py")
        backup_id = _file(provider, "src_backup/b.py")
        chunk_ids = provider.insert_chunks_batch(
            [_chunk(src_id, "kept"), _chunk(backup_id, "dropped")]
        )
        provider.insert_embeddings_batch(
            [
                {
                    "chunk_id": chunk_id,
                    "provider": "test",
                    "model": "mini",
                    "dims": 4,
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                }
                for chunk_id in chunk_ids
            ]
        )
        results, _pagination = provider.search_semantic(
            [1.0, 0.0, 0.0, 0.0],
            provider="test",
            model="mini",
            page_size=10,
            path_filter="src/",
        )
        assert [row["file_path"].replace("\\", "/") for row in results] == ["src/a.py"]
    finally:
        provider.disconnect()


def test_has_more_survives_a_duplicate_in_the_extra_slot(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    try:
        file_id = _file(provider, "mod.py")
        chunk_ids = provider.insert_chunks_batch(
            [_chunk(file_id, f"item_{index}") for index in range(4)]
        )
        provider.insert_embeddings_batch(
            [
                {
                    "chunk_id": chunk_id,
                    "provider": "test",
                    "model": "mini",
                    "dims": 4,
                    "embedding": [1.0, 0.0, 0.0, float(index)],
                }
                for index, chunk_id in enumerate(chunk_ids)
            ]
        )

        import chunkhound.providers.database.lancedb_provider as lance_module

        real_dedup = lance_module._deduplicate_by_id
        calls = {"count": 0}

        def drop_one_unique_on_the_first_page(rows):
            calls["count"] += 1
            unique = real_dedup(rows)
            if calls["count"] == 1 and len(unique) > 1:
                return unique[:-1]
            return unique

        lance_module._deduplicate_by_id = drop_one_unique_on_the_first_page
        try:
            results, pagination = provider.search_semantic(
                [1.0, 0.0, 0.0, 0.0],
                provider="test",
                model="mini",
                page_size=2,
            )
        finally:
            lance_module._deduplicate_by_id = real_dedup

        assert calls["count"] > 1
        assert pagination["has_more"] is True
        assert len(results) == 2
        assert pagination["total"] > 2
    finally:
        provider.disconnect()


def test_zero_threshold_is_applied(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    try:
        file_id = _file(provider, "mod.py")
        exact_id, other_id = provider.insert_chunks_batch(
            [_chunk(file_id, "exact"), _chunk(file_id, "other")]
        )
        provider.insert_embeddings_batch(
            [
                {
                    "chunk_id": exact_id,
                    "provider": "test",
                    "model": "mini",
                    "dims": 4,
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                },
                {
                    "chunk_id": other_id,
                    "provider": "test",
                    "model": "mini",
                    "dims": 4,
                    "embedding": [0.0, 1.0, 0.0, 0.0],
                },
            ]
        )
        results, _pagination = provider.search_semantic(
            [1.0, 0.0, 0.0, 0.0],
            provider="test",
            model="mini",
            page_size=10,
            threshold=0,
        )
        assert [row["chunk_id"] for row in results] == [exact_id]
    finally:
        provider.disconnect()
