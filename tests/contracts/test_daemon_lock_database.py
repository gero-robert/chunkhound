"""Contract: daemon locks record the open database and still read old files."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from chunkhound.core.config.config import Config
from chunkhound.daemon.discovery import DaemonDiscovery
from chunkhound.daemon.server import ChunkHoundDaemon
from tests.helpers.daemon_test_helpers import runtime_dir_env


def test_write_lock_omits_database_keys_until_they_are_passed(tmp_path: Path) -> None:
    with runtime_dir_env(tmp_path / "runtime"):
        discovery = DaemonDiscovery(tmp_path / "project")
        discovery.write_lock(os.getpid(), "tcp:127.0.0.1:1", auth_token="token")
        bare = discovery.read_lock()
        assert bare is not None
        assert "db_path" not in bare
        assert "provider" not in bare
        assert bare["pid"] == os.getpid()
        assert bare["auth_token"] == "token"

        db_path = tmp_path / "project" / ".chunkhound" / "db" / "chunks.db"
        discovery.write_lock(
            os.getpid(),
            "tcp:127.0.0.1:1",
            auth_token="token",
            db_path=str(db_path),
            provider="duckdb",
        )
        recorded = discovery.read_lock()
        assert recorded is not None
        assert recorded["db_path"] == str(db_path)
        assert recorded["provider"] == "duckdb"
        assert "model" not in recorded


def test_read_lock_accepts_an_old_lock_without_database_keys(tmp_path: Path) -> None:
    with runtime_dir_env(tmp_path / "runtime"):
        discovery = DaemonDiscovery(tmp_path / "project")
        payload = {
            "pid": 4321,
            "socket_path": "tcp:127.0.0.1:9",
            "started_at": 1.0,
            "process_started_at": 1.0,
            "project_dir": str(tmp_path / "project"),
            "auth_token": "old",
        }
        discovery.get_lock_path().parent.mkdir(parents=True, exist_ok=True)
        discovery.get_lock_path().write_text(json.dumps(payload), encoding="utf-8")
        loaded = discovery.read_lock()
        assert loaded is not None
        assert loaded["pid"] == 4321
        assert loaded["auth_token"] == "old"
        assert "db_path" not in loaded
        assert "provider" not in loaded


@pytest.mark.asyncio
async def test_daemon_run_publishes_the_open_database(tmp_path: Path) -> None:
    db_path = tmp_path / ".chunkhound" / "db" / "chunks.db"
    config = Config(
        target_dir=tmp_path,
        database={"path": str(db_path.parent), "provider": "duckdb"},
    )
    with runtime_dir_env(tmp_path / "runtime"):
        daemon = ChunkHoundDaemon(
            config,
            args=MagicMock(path=tmp_path),
            socket_path="tcp:127.0.0.1:1",
            project_dir=tmp_path,
        )
        daemon.services = SimpleNamespace(provider=SimpleNamespace(db_path=db_path))  # type: ignore[assignment]

        async def mock_initialize() -> None:
            daemon._initialized = True

        daemon.initialize = mock_initialize  # type: ignore[method-assign]

        async def mock_barrier() -> None:
            return None

        daemon.await_startup_barrier = mock_barrier  # type: ignore[method-assign]
        daemon._shutdown_event.set()
        recorded: dict[str, object] = {}
        original = daemon._discovery.write_lock

        def spy(*args, **kwargs):
            recorded["kwargs"] = kwargs
            return original(*args, **kwargs)

        daemon._discovery.write_lock = spy  # type: ignore[method-assign]
        daemon._discovery.read_lock = MagicMock(return_value={"pid": os.getpid()})  # type: ignore[method-assign]
        daemon._discovery.write_registry_entry = MagicMock()  # type: ignore[method-assign]
        daemon._discovery.remove_lock = MagicMock()  # type: ignore[method-assign]

        mock_server = AsyncMock()
        mock_server.__aenter__ = AsyncMock(return_value=None)
        mock_server.__aexit__ = AsyncMock(return_value=None)
        with patch(
            "chunkhound.daemon.server.ipc.create_server",
            new_callable=AsyncMock,
        ) as mock_create:
            mock_create.return_value = (mock_server, "tcp:127.0.0.1:1")
            await daemon.run()

        kwargs = recorded["kwargs"]
        assert isinstance(kwargs, dict)
        assert kwargs["db_path"] == str(db_path)
        assert kwargs["provider"] == "duckdb"
        assert "model" not in kwargs
